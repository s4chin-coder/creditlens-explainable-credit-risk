"""FastAPI service serving CreditLens (leak-free XGBoost, live TreeSHAP, and web UI)."""
from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from db import get_prediction, init_db, list_predictions, save_prediction
from explain import BUNDLE_PATH, EnsembledTreeShapExplainer
from features import (
    MAX_AGE,
    MAX_EMP_LENGTH,
    MIN_AGE,
    MIN_WORK_AGE,
    RAW_LEAK_FREE_FEATURES,
    add_derived_features,
)

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
METRICS_PATH = ROOT / "metrics.json"

state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    bundle = joblib.load(BUNDLE_PATH)
    explainer = EnsembledTreeShapExplainer(bundle["model"])
    state["bundle"] = bundle
    state["explainer"] = explainer
    state["db_ready"] = True
    yield
    state.clear()


app = FastAPI(title="CreditLens — Explainable Credit Risk Assessment", version="2.0.0", lifespan=lifespan)


def _sanitize_for_json(obj: Any) -> Any:
    """Replace non-finite floats (NaN/Infinity) and exceptions so 422 JSON responses never 500."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, BaseException):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def safe_validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": _sanitize_for_json(exc.errors())})


class LoanApplication(BaseModel):
    """Leak-free application-time input schema.

    extra="forbid" explicitly rejects leaked underwriting fields (loan_grade,
    loan_int_rate, raw loan_percent_income) with HTTP 422 instead of silently
    ignoring them.
    """

    model_config = ConfigDict(extra="forbid")

    person_age: int = Field(ge=MIN_AGE, le=MAX_AGE)
    person_income: float = Field(gt=0, allow_inf_nan=False)
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: Optional[float] = Field(default=None, ge=0, le=MAX_EMP_LENGTH, allow_inf_nan=False)
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_amnt: float = Field(gt=0, allow_inf_nan=False)
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(ge=0, le=MAX_EMP_LENGTH)
    threshold_strategy: Literal["cost_based", "f1", "default_05"] = "cost_based"
    is_what_if: bool = False
    save_scenario: bool = False

    @model_validator(mode="after")
    def validate_tenure_against_age(self) -> "LoanApplication":
        max_tenure = self.person_age - MIN_WORK_AGE
        if self.person_emp_length is not None and self.person_emp_length > max_tenure:
            raise ValueError(
                f"person_emp_length ({self.person_emp_length}) cannot exceed "
                f"person_age - {MIN_WORK_AGE} ({max_tenure})."
            )
        if self.cb_person_cred_hist_length > max_tenure:
            raise ValueError(
                f"cb_person_cred_hist_length ({self.cb_person_cred_hist_length}) cannot exceed "
                f"person_age - {MIN_WORK_AGE} ({max_tenure})."
            )
        return self


@app.get("/health")
def health() -> dict[str, Any]:
    bundle = state.get("bundle")
    loaded = bundle is not None and "explainer" in state
    return {
        "status": "ok" if loaded else "loading",
        "model_loaded": loaded,
        "db_ready": bool(state.get("db_ready", False)),
        "model_version": bundle["model_version"] if bundle else None,
        "feature_set": bundle["feature_set"] if bundle else None,
    }


@app.post("/predict")
def predict(data: LoanApplication) -> dict[str, Any]:
    bundle = state.get("bundle")
    explainer: Optional[EnsembledTreeShapExplainer] = state.get("explainer")
    if bundle is None or explainer is None:
        raise HTTPException(status_code=503, detail="Model bundle not loaded.")

    payload = data.model_dump()
    strategy = payload.pop("threshold_strategy")
    is_what_if = bool(payload.pop("is_what_if"))
    save_scenario = bool(payload.pop("save_scenario"))
    row = {col: payload[col] for col in RAW_LEAK_FREE_FEATURES}

    X_one = pd.DataFrame([row])[RAW_LEAK_FREE_FEATURES]
    X_derived = add_derived_features(X_one)
    probability = float(bundle["model"].predict_proba(X_one)[:, 1][0])

    threshold_used = float(bundle["thresholds"][strategy])
    prediction = int(probability >= threshold_used)
    risk_level = "High Risk" if prediction == 1 else "Low Risk"
    decision = "reject" if prediction == 1 else "approve"

    derived_features = {
        "loan_to_income": round(float(X_derived["loan_to_income"].iloc[0]), 4),
        "emp_length_missing": row["person_emp_length"] is None,
    }
    explanation = explainer.explain_one(row, top_k=8)

    # Persist real predictions automatically; persist What-If only when explicitly saved.
    saved = False
    prediction_id: Optional[int] = None
    source: Optional[str] = None
    if not is_what_if:
        source = "prediction"
    elif save_scenario:
        source = "what_if_scenario"

    if source is not None:
        prediction_id = save_prediction(
            source=source,
            inputs=row,
            derived_features=derived_features,
            probability=probability,
            decision=decision,
            risk_level=risk_level,
            threshold_used=threshold_used,
            threshold_strategy=strategy,
            cost_fn=float(bundle["cost_assumption"]["cost_fn"]),
            cost_fp=float(bundle["cost_assumption"]["cost_fp"]),
            model_version=bundle["model_version"],
            feature_set=bundle["feature_set"],
            top_reasons=explanation["top_reasons"],
        )
        saved = True

    return {
        # Legacy keys retained for backward compatibility.
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold_used,
        "Result": risk_level,
        # Phase 2/3/5 structured fields.
        "probability": probability,
        "decision": decision,
        "risk_level": risk_level,
        "threshold_used": threshold_used,
        "threshold_strategy": strategy,
        "is_what_if": is_what_if,
        "saved": saved,
        "prediction_id": prediction_id,
        "source": source,
        "available_thresholds": bundle["thresholds"],
        "cost_assumption": bundle["cost_assumption"],
        "model_version": bundle["model_version"],
        "feature_set": bundle["feature_set"],
        "derived_features": derived_features,
        "explanation": explanation,
    }


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    """Read-only summary from metrics.json for dynamic UI KPIs and Model Insights."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found.")
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ds = data["data_summary"]
    fa = data["fix_a_leakage_benchmark"]
    fb = data["fix_b_threshold_optimization"]
    mc = data["model_comparison"]
    lf = fa["leak_free_xgboost_calibrated"]
    full = fa["full_xgboost_calibrated"]
    bundle = state.get("bundle")

    compact_models = []
    for key in (
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "blend_xgb_lgbm",
        "blend_lr_xgb",
    ):
        m = mc["models"][key]
        compact_models.append(
            {
                "key": key,
                "display_name": m["display_name"],
                "selected_calibrator": m["selected_calibrator"],
                "oof_pr_auc": m["oof_selected_metrics"]["pr_auc"],
                "oof_roc_auc": m["oof_selected_metrics"]["roc_auc"],
                "oof_brier": m["oof_selected_metrics"]["brier"],
                "oof_ece": m["oof_selected_metrics"]["ece"],
                "oof_cost_per_app": m["oof_selected_metrics"]["cost_5_to_1"]["cost_per_applicant"],
                "test_pr_auc": m["test_selected_metrics"]["pr_auc"],
                "test_roc_auc": m["test_selected_metrics"]["roc_auc"],
                "test_brier": m["test_selected_metrics"]["brier"],
                "fit_time_5fold_s": m["fit_time_5fold_s"],
                "latency_ms": m["inference_latency_ms_median"],
                "artifact_size_mb": m["artifact_size_mb"],
            }
        )

    return {
        "model_version": bundle["model_version"] if bundle else "leak_free_xgb_v1",
        "feature_set": bundle["feature_set"] if bundle else "leak_free_v1",
        "dataset": {
            "raw_rows": ds["cleaning_audit"]["raw_rows"],
            "cleaned_rows": ds["cleaning_audit"]["cleaned_rows"],
            "default_rate": ds["cleaning_audit"]["default_rate"],
            "train_rows": ds["split"]["train_rows"],
            "test_rows": ds["split"]["test_rows"],
            "emp_missing_default_rate": ds["cleaning_audit"]["notes"]["emp_length_missing_default_rate"],
            "emp_present_default_rate": ds["cleaning_audit"]["notes"]["emp_length_present_default_rate"],
        },
        "cost_assumption": {
            "cost_fn": fb["cost_fn"],
            "cost_fp": fb["cost_fp"],
            "bayes_threshold": fb["theoretical_bayes_threshold"],
            "label": "Illustrative assumption (not real lender LGD / P&L).",
        },
        "deployed": {
            "roc_auc": lf["roc_auc"],
            "pr_auc": lf["pr_auc"],
            "brier": lf["brier"],
            "cost_threshold": fb["oof_empirical_cost_threshold"],
            "f1_threshold": fb["oof_f1_threshold"],
        },
        "leakage_benchmark": {
            "full_xgb": {
                "roc_auc": full["roc_auc"],
                "pr_auc": full["pr_auc"],
                "f1": full["f1"],
                "brier": full["brier"],
            },
            "leak_free_xgb": {
                "roc_auc": lf["roc_auc"],
                "pr_auc": lf["pr_auc"],
                "f1": lf["f1"],
                "brier": lf["brier"],
            },
            "delta": {
                "roc_auc": fa["delta_full_minus_leak_free"]["xgboost_roc_auc"],
                "pr_auc": fa["delta_full_minus_leak_free"]["xgboost_pr_auc"],
                "f1": fa["delta_full_minus_leak_free"]["xgboost_f1"],
                "brier": fa["delta_full_minus_leak_free"]["xgboost_brier"],
            },
        },
        "thresholds_on_test": fb["thresholds_on_test"],
        "model_comparison": {
            "champion_key": mc["champion"]["key"],
            "champion_name": mc["champion"]["display_name"],
            "rationale": mc["champion"]["rationale"],
            "models": compact_models,
        },
        "plots": {
            "calibration_curve": "/plots/calibration_curve.png",
            "roc_pr_curve": "/plots/model_comparison_roc_pr.png",
            "shap_summary": "/plots/shap_summary.png",
        },
    }


@app.get("/api/fairness")
def get_fairness() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="metrics.json not found. Run `python fairness.py` first.",
        )
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    fairness = data.get("fairness")
    if fairness is None:
        raise HTTPException(
            status_code=404,
            detail="Fairness audit not found in metrics.json. Run `python fairness.py` first.",
        )
    return fairness


@app.get("/api/history")
def api_list_history(
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    decision: Optional[Literal["approve", "reject"]] = None,
    strategy: Optional[Literal["cost_based", "f1", "default_05"]] = None,
    source: Optional[Literal["prediction", "what_if_scenario"]] = None,
) -> dict[str, Any]:
    return list_predictions(
        limit=limit,
        offset=offset,
        decision=decision,
        strategy=strategy,
        source=source,
    )


@app.get("/api/history/{prediction_id}")
def api_get_history_item(prediction_id: int) -> dict[str, Any]:
    item = get_prediction(prediction_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Prediction #{prediction_id} not found.")
    return item


@app.get("/history")
def history_page() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "history.html"), media_type="text/html; charset=utf-8")


# Must be last: serves the front-end from /
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
