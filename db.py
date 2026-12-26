"""Zero-dependency SQLite prediction history store (built-in sqlite3 only).

Design notes:
  * Short-lived connection per operation (`timeout=5.0`) avoids FastAPI
    sync-threadpool sharing issues without needing `check_same_thread=False`.
  * All queries use parameterized `?` placeholders plus strict Python allowlists.
  * Default DELETE journal mode is used instead of WAL so sidecar files (-wal/-shm)
    cannot complicate Windows temp-file cleanup or small single-container backups.
  * Zero PII is stored: only the 8 anonymized model inputs, derived ratios,
    decision metadata, and top SHAP reasons snapshot.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "predictions.db"

ALLOWED_DECISIONS = frozenset({"approve", "reject"})
ALLOWED_STRATEGIES = frozenset({"cost_based", "f1", "default_05"})
ALLOWED_SOURCES = frozenset({"prediction", "what_if_scenario"})


def get_db_path(db_path: Optional[Path | str] = None) -> Path:
    """Resolve DB path from explicit arg, DB_PATH env var, or default repo location."""
    if db_path is not None:
        return Path(db_path)
    env_val = os.getenv("DB_PATH", "").strip()
    if env_val:
        return Path(env_val)
    return DEFAULT_DB_PATH


def _connect(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path | str] = None) -> Path:
    """Create the predictions table and helpful indexes if they do not exist."""
    path = get_db_path(db_path)
    conn = _connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'prediction',
                inputs_json TEXT NOT NULL,
                derived_features_json TEXT NOT NULL,
                probability REAL NOT NULL,
                decision TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                threshold_used REAL NOT NULL,
                threshold_strategy TEXT NOT NULL,
                cost_fn REAL NOT NULL,
                cost_fp REAL NOT NULL,
                model_version TEXT NOT NULL,
                feature_set TEXT NOT NULL,
                top_reasons_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_decision ON predictions (decision)"
        )
        conn.commit()
    finally:
        conn.close()
    return path


def save_prediction(
    *,
    source: str,
    inputs: dict[str, Any],
    derived_features: dict[str, Any],
    probability: float,
    decision: str,
    risk_level: str,
    threshold_used: float,
    threshold_strategy: str,
    cost_fn: float,
    cost_fp: float,
    model_version: str,
    feature_set: str,
    top_reasons: list[dict[str, Any]],
    db_path: Optional[Path | str] = None,
) -> int:
    """Insert one anonymized prediction record and return its integer ID."""
    if source not in ALLOWED_SOURCES:
        raise ValueError(f"Unsupported source: {source}")
    if decision not in ALLOWED_DECISIONS:
        raise ValueError(f"Unsupported decision: {decision}")
    if threshold_strategy not in ALLOWED_STRATEGIES:
        raise ValueError(f"Unsupported strategy: {threshold_strategy}")

    created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                created_at, source, inputs_json, derived_features_json,
                probability, decision, risk_level, threshold_used,
                threshold_strategy, cost_fn, cost_fp, model_version,
                feature_set, top_reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                source,
                json.dumps(inputs),
                json.dumps(derived_features),
                float(probability),
                decision,
                risk_level,
                float(threshold_used),
                threshold_strategy,
                float(cost_fn),
                float(cost_fp),
                model_version,
                feature_set,
                json.dumps(top_reasons),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row, include_reasons: bool = False) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": int(row["id"]),
        "created_at": row["created_at"],
        "source": row["source"],
        "inputs": json.loads(row["inputs_json"]),
        "derived_features": json.loads(row["derived_features_json"]),
        "probability": float(row["probability"]),
        "decision": row["decision"],
        "risk_level": row["risk_level"],
        "threshold_used": float(row["threshold_used"]),
        "threshold_strategy": row["threshold_strategy"],
        "cost_fn": float(row["cost_fn"]),
        "cost_fp": float(row["cost_fp"]),
        "model_version": row["model_version"],
        "feature_set": row["feature_set"],
    }
    if include_reasons:
        record["top_reasons"] = json.loads(row["top_reasons_json"])
    return record


def list_predictions(
    limit: int = 25,
    offset: int = 0,
    decision: Optional[str] = None,
    strategy: Optional[str] = None,
    source: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Return paginated filtered records plus overall KPI summary over all saved rows."""
    clauses: list[str] = []
    params: list[Any] = []

    if decision is not None:
        if decision not in ALLOWED_DECISIONS:
            raise ValueError(f"Invalid decision filter: {decision}")
        clauses.append("decision = ?")
        params.append(decision)
    if strategy is not None:
        if strategy not in ALLOWED_STRATEGIES:
            raise ValueError(f"Invalid strategy filter: {strategy}")
        clauses.append("threshold_strategy = ?")
        params.append(strategy)
    if source is not None:
        if source not in ALLOWED_SOURCES:
            raise ValueError(f"Invalid source filter: {source}")
        clauses.append("source = ?")
        params.append(source)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    conn = _connect(db_path)
    try:
        # Filtered total for pagination
        total_row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM predictions {where_sql}", params
        ).fetchone()
        filtered_total = int(total_row["cnt"]) if total_row else 0

        # Overall KPI summary across ALL saved rows (regardless of active filter)
        sum_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                COALESCE(SUM(CASE WHEN decision = 'reject' THEN 1 ELSE 0 END), 0) AS flagged_count,
                COALESCE(SUM(CASE WHEN decision = 'approve' THEN 1 ELSE 0 END), 0) AS approved_count,
                AVG(probability) AS avg_probability
            FROM predictions
            """
        ).fetchone()

        rows = conn.execute(
            f"""
            SELECT id, created_at, source, inputs_json, derived_features_json,
                   probability, decision, risk_level, threshold_used,
                   threshold_strategy, cost_fn, cost_fp, model_version, feature_set
            FROM predictions
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, int(limit), int(offset)],
        ).fetchall()

        return {
            "items": [_row_to_dict(r, include_reasons=False) for r in rows],
            "total": filtered_total,
            "limit": int(limit),
            "offset": int(offset),
            "summary": {
                "total_predictions": int(sum_row["total_predictions"]),
                "flagged_count": int(sum_row["flagged_count"]),
                "approved_count": int(sum_row["approved_count"]),
                "avg_probability": (
                    float(sum_row["avg_probability"])
                    if sum_row["avg_probability"] is not None
                    else None
                ),
            },
        }
    finally:
        conn.close()


def get_prediction(
    prediction_id: int,
    db_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch one full saved prediction record (with parsed top_reasons) by ID."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT id, created_at, source, inputs_json, derived_features_json,
                   probability, decision, risk_level, threshold_used,
                   threshold_strategy, cost_fn, cost_fp, model_version,
                   feature_set, top_reasons_json
            FROM predictions
            WHERE id = ?
            """,
            (int(prediction_id),),
        ).fetchone()
        return _row_to_dict(row, include_reasons=True) if row is not None else None
    finally:
        conn.close()
