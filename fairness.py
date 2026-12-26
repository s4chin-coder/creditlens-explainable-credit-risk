"""Phase 4 Fairness Audit across Age & Income groups (audit-only, zero new deps).

Uses ONLY pandas, numpy, and scikit-learn on the exact held-out Phase 1 X_test
split (6,482 rows, 1,418 defaults) and deployed artifacts/model_bundle.pkl.

Run:  python fairness.py
Saves structured results into metrics.json["fairness"] using strict JSON
(no NaN/Infinity). Existing Phase 1/2 keys are preserved unchanged.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from features import RAW_LEAK_FREE_FEATURES, TARGET_COL, clean_dataset

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "credit_risk_dataset.csv"
BUNDLE_PATH = ROOT / "artifacts" / "model_bundle.pkl"
METRICS_PATH = ROOT / "metrics.json"

SEED = 42
TEST_SIZE = 0.2
LOW_SAMPLE_THRESHOLD = 50
DI_REFERENCE = 0.80

AGE_BINS = [17, 24, 29, 39, 49, 59, 100]
AGE_LABELS = ["18-24", "25-29", "30-39", "40-49", "50-59", "60+"]

INCOME_BINS = [0, 35_000, 50_000, 75_000, 100_000, float("inf")]
INCOME_LABELS = ["<$35k", "$35k-$50k", "$50k-$75k", "$75k-$100k", "$100k+"]


def _safe_float(val: float | None) -> float | None:
    """Return finite Python float or None (strict JSON compatible)."""
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _safe_div(num: float, den: float) -> float | None:
    return _safe_float(num / den) if den > 0 else None


def _compute_group_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    total_n: int,
) -> dict[str, Any]:
    n = int(len(y_true))
    pred = (probs >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))

    pos = tp + fn
    neg = tn + fp
    flagged = tp + fp
    actual_rate = _safe_div(pos, n)
    mean_pred = _safe_float(np.mean(probs)) if n > 0 else None
    flagged_rate = _safe_div(flagged, n)
    approval_rate = _safe_float(1.0 - flagged_rate) if flagged_rate is not None else None
    cal_gap = (
        _safe_float(mean_pred - actual_rate)
        if mean_pred is not None and actual_rate is not None
        else None
    )
    low_sample = bool(n < LOW_SAMPLE_THRESHOLD or pos == 0 or neg == 0)

    return {
        "n": n,
        "share_of_test": _safe_div(n, total_n),
        "positives": pos,
        "negatives": neg,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "base_default_rate": actual_rate,
        "flagged_rate": flagged_rate,
        "approval_rate": approval_rate,
        "precision": _safe_div(tp, flagged),
        "recall_tpr": _safe_div(tp, pos),
        "fpr": _safe_div(fp, neg),
        "mean_pred_prob": mean_pred,
        "calibration_gap": cal_gap,
        "low_sample": low_sample,
    }


def _compute_disparity(groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute disparity metrics across the supplied list of group dicts."""
    if not groups:
        return {
            "n_groups": 0,
            "demographic_parity_diff": None,
            "disparate_impact_approval_ratio": None,
            "disparate_impact_flagged_ratio": None,
            "equal_opportunity_tpr_gap": None,
            "equalized_odds_fpr_gap": None,
            "max_abs_calibration_gap": None,
            "approval_di_below_0_80": None,
        }

    flagged = [g["flagged_rate"] for g in groups if g["flagged_rate"] is not None]
    approval = [g["approval_rate"] for g in groups if g["approval_rate"] is not None]
    tprs = [g["recall_tpr"] for g in groups if g["recall_tpr"] is not None]
    fprs = [g["fpr"] for g in groups if g["fpr"] is not None]
    cal_gaps = [abs(g["calibration_gap"]) for g in groups if g["calibration_gap"] is not None]

    approval_di = _safe_div(min(approval), max(approval)) if approval and max(approval) > 0 else None
    flagged_di = _safe_div(min(flagged), max(flagged)) if flagged and max(flagged) > 0 else None

    return {
        "n_groups": len(groups),
        "demographic_parity_diff": _safe_float(max(flagged) - min(flagged)) if flagged else None,
        "disparate_impact_approval_ratio": approval_di,
        "disparate_impact_flagged_ratio": flagged_di,
        "equal_opportunity_tpr_gap": _safe_float(max(tprs) - min(tprs)) if tprs else None,
        "equalized_odds_fpr_gap": _safe_float(max(fprs) - min(fprs)) if fprs else None,
        "max_abs_calibration_gap": _safe_float(max(cal_gaps)) if cal_gaps else None,
        "approval_di_below_0_80": (bool(approval_di < DI_REFERENCE) if approval_di is not None else None),
    }


def _audit_attribute(
    series: pd.Series,
    bins: list[float],
    labels: list[str],
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    regulatory_note: str,
) -> dict[str, Any]:
    bucketed = pd.cut(series, bins=bins, labels=labels, include_lowest=True)
    total_n = len(y_true)
    groups: list[dict[str, Any]] = []

    for label in labels:
        mask = (bucketed == label).to_numpy()
        g = _compute_group_metrics(y_true[mask], probs[mask], threshold, total_n)
        g["group"] = str(label)
        groups.append(g)

    non_sparse = [g for g in groups if not g["low_sample"]]
    return {
        "regulatory_note": regulatory_note,
        "low_sample_rule": f"n < {LOW_SAMPLE_THRESHOLD} or zero positives/negatives",
        "groups": groups,
        "disparity_all_groups": _compute_disparity(groups),
        "disparity_non_sparse": _compute_disparity(non_sparse),
        "sparse_groups": [g["group"] for g in groups if g["low_sample"]],
    }


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    bundle = joblib.load(BUNDLE_PATH)

    # 1. Reproduce exact Phase 1 cleaned split.
    raw_df = pd.read_csv(DATA_PATH)
    cleaned, _ = clean_dataset(raw_df)
    X = cleaned[RAW_LEAK_FREE_FEATURES]
    y = cleaned[TARGET_COL]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    y_arr = y_test.to_numpy()

    # 2. Split & metric drift guard against metrics.json.
    expected_split = metrics["data_summary"]["split"]
    assert len(X_test) == expected_split["test_rows"], (
        f"Test row count mismatch: {len(X_test)} vs {expected_split['test_rows']}"
    )
    assert int(y_arr.sum()) == expected_split["test_positives"], (
        f"Test positives mismatch: {int(y_arr.sum())} vs {expected_split['test_positives']}"
    )

    probs = bundle["model"].predict_proba(X_test)[:, 1]
    roc_auc = float(roc_auc_score(y_arr, probs))
    pr_auc = float(average_precision_score(y_arr, probs))
    exp_xgb = metrics["fix_a_leakage_benchmark"]["leak_free_xgboost_calibrated"]
    roc_diff = abs(roc_auc - exp_xgb["roc_auc"])
    pr_diff = abs(pr_auc - exp_xgb["pr_auc"])
    assert roc_diff < 1e-6, f"ROC-AUC drift detected: {roc_auc} vs {exp_xgb['roc_auc']}"
    assert pr_diff < 1e-6, f"PR-AUC drift detected: {pr_auc} vs {exp_xgb['pr_auc']}"

    print(
        f"Split guard PASSED: X_test={len(X_test)}, defaults={int(y_arr.sum())}, "
        f"ROC-AUC={roc_auc:.6f} (diff={roc_diff:.2e}), PR-AUC={pr_auc:.6f} (diff={pr_diff:.2e})"
    )

    # 3. Audit both cost_based (primary) and f1 (secondary) thresholds.
    age_note = (
        "Age is directly regulated under fair-lending laws in many jurisdictions "
        "(e.g., ECOA in the US). Audit-only here; no algorithmic mitigation applied."
    )
    income_note = (
        "Income is a standard affordability underwriting factor (loan_to_income depends "
        "on it), yet still audited here for disparate impact and calibration equity."
    )

    strategies = {
        "cost_based": float(bundle["thresholds"]["cost_based"]),
        "f1": float(bundle["thresholds"]["f1"]),
    }

    audit_results: dict[str, Any] = {}
    for strat_name, thr in strategies.items():
        age_res = _audit_attribute(
            X_test["person_age"], AGE_BINS, AGE_LABELS, y_arr, probs, thr, age_note
        )
        inc_res = _audit_attribute(
            X_test["person_income"], INCOME_BINS, INCOME_LABELS, y_arr, probs, thr, income_note
        )
        audit_results[strat_name] = {
            "threshold_used": thr,
            "age": age_res,
            "income": inc_res,
        }

        print(f"\n=== STRATEGY: {strat_name} (threshold={thr:.4f}) ===")
        for attr_name, attr_data in [("AGE", age_res), ("INCOME", inc_res)]:
            print(f"\n-- {attr_name} --")
            for g in attr_data["groups"]:
                flag = " [LOW_SAMPLE]" if g["low_sample"] else ""
                print(
                    f"  {g['group']:10s} n={g['n']:4d} base={g['base_default_rate']:.4f} "
                    f"flag={g['flagged_rate']:.4f} appr={g['approval_rate']:.4f} "
                    f"TPR={g['recall_tpr']:.4f} FPR={g['fpr']:.4f} P={g['precision']:.4f} "
                    f"pred={g['mean_pred_prob']:.4f} gap={g['calibration_gap']:+.4f}{flag}"
                )
            d_all = attr_data["disparity_all_groups"]
            d_ns = attr_data["disparity_non_sparse"]
            print(
                f"  Disparity (all groups):      DP_diff={d_all['demographic_parity_diff']:.4f} "
                f"DI_appr={d_all['disparate_impact_approval_ratio']:.4f} "
                f"DI_flag={d_all['disparate_impact_flagged_ratio']:.4f} "
                f"TPR_gap={d_all['equal_opportunity_tpr_gap']:.4f} "
                f"FPR_gap={d_all['equalized_odds_fpr_gap']:.4f} "
                f"max|cal|={d_all['max_abs_calibration_gap']:.4f}"
            )
            print(
                f"  Disparity (non-sparse n>=50): DP_diff={d_ns['demographic_parity_diff']:.4f} "
                f"DI_appr={d_ns['disparate_impact_approval_ratio']:.4f} "
                f"DI_flag={d_ns['disparate_impact_flagged_ratio']:.4f} "
                f"TPR_gap={d_ns['equal_opportunity_tpr_gap']:.4f} "
                f"FPR_gap={d_ns['equalized_odds_fpr_gap']:.4f} "
                f"max|cal|={d_ns['max_abs_calibration_gap']:.4f}"
            )

    fairness_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": bundle["model_version"],
        "feature_set": bundle["feature_set"],
        "dataset_split": "held-out X_test (20% stratified, seed=42)",
        "test_rows": int(len(X_test)),
        "test_positives": int(y_arr.sum()),
        "verified_roc_auc": roc_auc,
        "verified_pr_auc": pr_auc,
        "primary_strategy": "cost_based",
        "secondary_strategy": "f1",
        "di_reference_rule": DI_REFERENCE,
        "low_sample_threshold": LOW_SAMPLE_THRESHOLD,
        "caveats": [
            "Audit-only diagnostic: no fairness mitigation/reweighing/post-processing was applied.",
            "Historical labels (loan_status) may encode prior lending/macroeconomic bias.",
            (
                "When base default rates differ across groups, it is generally mathematically "
                "impossible to simultaneously satisfy demographic parity, equalized odds, and "
                "group calibration (Chouldechova / impossibility theorem)."
            ),
            (
                "Income is a legitimate underwriting affordability factor (still audited for "
                "disparate impact), whereas age is directly regulated in fair-lending laws "
                "across many jurisdictions."
            ),
        ],
        "strategies": audit_results,
    }

    # Update ONLY metrics["fairness"]; preserve all Phase 1/2 keys intact.
    metrics["fairness"] = fairness_payload
    serialized = json.dumps(metrics, indent=2, allow_nan=False)
    METRICS_PATH.write_text(serialized, encoding="utf-8")
    print("\nSaved strict JSON fairness section to metrics.json[\"fairness\"].")


if __name__ == "__main__":
    main()
