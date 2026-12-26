"""Consistent averaged TreeSHAP explainer and unified artifact bundle builder.

Explains the EXACT 5 deployed XGBClassifier fold pipelines inside the saved
CalibratedClassifierCV model (never an unsaved refit).

Key math (exact 2-step link per fold k = 0..4):
  1. f_k(x) = base_k + sum_j(shap_{k,j}(x))     # raw XGBoost log-odds margin
  2. p_raw_k = sigmoid(f_k(x))                  # uncalibrated fold probability
  3. p_cal_k = expit(-(a_k * p_raw_k + b_k))    # Platt-calibrated fold probability
  4. p_deployed = mean_k(p_cal_k)               # exact API /predict probability

Note: Because sigmoid and Platt scaling are nonlinear, sigmoid(mean_k f_k(x))
does NOT in general equal p_deployed. SHAP values are strictly additive in
mean 5-fold raw log-odds margin space.

Run directly:  python explain.py
Builds artifacts/model_bundle.pkl (wrapping the Phase 1 model without retraining),
verifies numerical consistency against xgb.Booster.predict(pred_contribs=True),
measures single-row latency, and regenerates assets/shap_*.png.
"""
from __future__ import annotations

import json
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

from features import (
    DERIVED_FEATURES,
    RAW_LEAK_FREE_FEATURES,
    TARGET_COL,
    clean_dataset,
    clean_feature_names,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "credit_risk_dataset.csv"
MODEL_PATH = ROOT / "credit_risk_model.pkl"
THRESHOLD_PATH = ROOT / "best_threshold.pkl"
METRICS_PATH = ROOT / "metrics.json"
ARTIFACTS_DIR = ROOT / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.pkl"
ASSETS_DIR = ROOT / "assets"

MODEL_VERSION = "leak_free_xgb_v1"
FEATURE_SET = "leak_free_v1"

# Mapping from transformed feature prefixes/names back to human-readable raw/derived
# features so one-hot columns (and person_emp_length + missing indicator) partition
# the 19 transformed features disjointly — preserving exact SHAP additivity.
RAW_DISPLAY_LABELS = {
    "person_age": "Age",
    "person_income": "Annual income",
    "person_emp_length": "Employment length",
    "loan_amnt": "Loan amount",
    "cb_person_cred_hist_length": "Credit history length",
    "loan_to_income": "Loan-to-income ratio",
    "person_home_ownership": "Home ownership",
    "loan_intent": "Loan purpose",
    "cb_person_default_on_file": "Prior default on file",
}
CATEGORICAL_RAW_COLS = ("person_home_ownership", "loan_intent", "cb_person_default_on_file")

CALIBRATION_NOTE = (
    "SHAP values are exact additive contributions in mean 5-fold raw log-odds margin space. "
    "Each fold k maps its raw margin f_k(x) through p_raw_k = sigmoid(f_k(x)) and Platt scaling "
    "p_cal_k = 1 / (1 + exp(a_k * p_raw_k + b_k)), and the API averages p_cal_k across all 5 folds "
    "to produce the deployed calibrated probability."
)


def _to_dense(matrix: Any) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix, dtype=float)


def _map_transformed_to_raw(feature_name: str) -> str:
    """Map one transformed column name to its original raw/derived feature name."""
    if feature_name == "missingindicator_person_emp_length":
        return "person_emp_length"
    if feature_name.startswith("missingindicator_"):
        return feature_name.split("missingindicator_", 1)[1]
    for cat in CATEGORICAL_RAW_COLS:
        if feature_name.startswith(f"{cat}_"):
            return cat
    return feature_name


def _format_display_value(raw_feature: str, row_dict: dict[str, Any], loan_to_income: float) -> Any:
    if raw_feature == "loan_to_income":
        return round(float(loan_to_income), 4)
    val = row_dict.get(raw_feature)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "Missing"
    if raw_feature == "cb_person_default_on_file":
        return "Yes (Y)" if val == "Y" else "No (N)"
    if raw_feature in ("person_income", "loan_amnt"):
        return float(val)
    if raw_feature == "person_emp_length":
        return float(val)
    return val


class EnsembledTreeShapExplainer:
    """Exact averaged TreeSHAP explainer over a 5-fold CalibratedClassifierCV(XGB)."""

    def __init__(self, calibrated_model: CalibratedClassifierCV):
        self.model = calibrated_model
        self.folds = list(calibrated_model.calibrated_classifiers_)
        self.n_folds = len(self.folds)
        self.fold_explainers: list[shap.TreeExplainer] = []
        self.fold_feature_names: list[list[str]] = []
        self.fold_calibrators: list[tuple[float, float]] = []

        for cc in self.folds:
            clf = cc.estimator.named_steps["clf"]
            pre = cc.estimator.named_steps["pre"]
            cal = cc.calibrators[0]
            self.fold_explainers.append(shap.TreeExplainer(clf))
            self.fold_feature_names.append(clean_feature_names(pre.get_feature_names_out()))
            self.fold_calibrators.append((float(cal.a_), float(cal.b_)))

        # Verify all folds share identical transformed feature order.
        self.feature_names = self.fold_feature_names[0]
        for names in self.fold_feature_names[1:]:
            if names != self.feature_names:
                raise ValueError("Fold feature names do not match across calibrated_classifiers_.")

    def _transform_fold(self, fold_idx: int, X_raw: pd.DataFrame) -> np.ndarray:
        est = self.folds[fold_idx].estimator
        X_der = est.named_steps["derive"].transform(X_raw)
        Xt = est.named_steps["pre"].transform(X_der)
        return _to_dense(Xt)

    def explain_batch(self, X_raw: pd.DataFrame) -> dict[str, Any]:
        """Compute per-fold and averaged TreeSHAP values, margins, and Platt probs."""
        n_rows = len(X_raw)
        n_feat = len(self.feature_names)

        fold_shap = np.zeros((self.n_folds, n_rows, n_feat), dtype=float)
        fold_base = np.zeros(self.n_folds, dtype=float)
        fold_margin = np.zeros((self.n_folds, n_rows), dtype=float)
        fold_p_cal = np.zeros((self.n_folds, n_rows), dtype=float)
        fold_Xt = []

        for k, cc in enumerate(self.folds):
            Xt = self._transform_fold(k, X_raw)
            fold_Xt.append(Xt)
            clf = cc.estimator.named_steps["clf"]
            dm = xgb.DMatrix(Xt)

            sv = np.asarray(self.fold_explainers[k].shap_values(Xt), dtype=float)
            ev = float(np.asarray(self.fold_explainers[k].expected_value).ravel()[0])
            margins = np.asarray(clf.get_booster().predict(dm, output_margin=True), dtype=float)

            a_k, b_k = self.fold_calibrators[k]
            p_raw_k = expit(margins)
            p_cal_k = expit(-(a_k * p_raw_k + b_k))

            fold_shap[k] = sv
            fold_base[k] = ev
            fold_margin[k] = margins
            fold_p_cal[k] = p_cal_k

        return {
            "fold_shap": fold_shap,
            "fold_base": fold_base,
            "fold_margin": fold_margin,
            "fold_p_cal": fold_p_cal,
            "fold_Xt": fold_Xt,
            "mean_shap": fold_shap.mean(axis=0),
            "mean_base": float(fold_base.mean()),
            "mean_margin": fold_margin.mean(axis=0),
            "mean_p_cal": fold_p_cal.mean(axis=0),
        }

    def explain_one(self, row_dict: dict[str, Any], top_k: int = 8) -> dict[str, Any]:
        """Return API-ready explanation with exact one-hot & missing-flag aggregation."""
        X_one = pd.DataFrame([row_dict])[RAW_LEAK_FREE_FEATURES]
        res = self.explain_batch(X_one)
        mean_sv = res["mean_shap"][0]
        mean_base = res["mean_base"]
        mean_margin = float(res["mean_margin"][0])
        loan_to_income = float(row_dict["loan_amnt"]) / float(row_dict["person_income"])

        # Disjoint partition aggregation -> sum stays exact.
        agg: dict[str, float] = {k: 0.0 for k in RAW_DISPLAY_LABELS}
        for fname, sval in zip(self.feature_names, mean_sv):
            raw_key = _map_transformed_to_raw(fname)
            agg[raw_key] = agg.get(raw_key, 0.0) + float(sval)

        items = [
            {
                "feature": RAW_DISPLAY_LABELS.get(raw_key, raw_key),
                "raw_feature": raw_key,
                "value": _format_display_value(raw_key, row_dict, loan_to_income),
                "shap_value": float(sval),
                "direction": "increases_risk" if sval >= 0 else "decreases_risk",
            }
            for raw_key, sval in agg.items()
        ]
        items.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
        top_reasons = items[:top_k]
        remaining_sum = float(sum(d["shap_value"] for d in items[top_k:]))

        return {
            "space": "log-odds (mean 5-fold raw margin)",
            "calibration_note": CALIBRATION_NOTE,
            "base_value": float(mean_base),
            "explained_output": mean_margin,
            "total_features": len(items),
            "sum_top_reasons": float(sum(d["shap_value"] for d in top_reasons)),
            "remaining_shap_sum": remaining_sum,
            "feature_shap_map": {d["raw_feature"]: float(d["shap_value"]) for d in items},
            "aggregation_note": (
                "One-hot categories and person_emp_length + missingness indicator are "
                "summed back to original features so each applicant attribute appears once "
                "with exact additivity."
            ),
            "top_reasons": top_reasons,
        }


def build_bundle(
    calibrated_model: CalibratedClassifierCV | None = None,
    metrics: dict[str, Any] | None = None,
    output_path: Path = BUNDLE_PATH,
) -> dict[str, Any]:
    """Create and save the unified versioned model bundle without retraining."""
    if calibrated_model is None:
        calibrated_model = joblib.load(MODEL_PATH)
    if metrics is None:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    fix_b = metrics["fix_b_threshold_optimization"]
    lf_xgb = metrics["fix_a_leakage_benchmark"]["leak_free_xgboost_calibrated"]
    pre0 = calibrated_model.calibrated_classifiers_[0].estimator.named_steps["pre"]
    transformed_names = clean_feature_names(pre0.get_feature_names_out())

    fold_calibrators = [
        {"fold": i, "a_": float(cc.calibrators[0].a_), "b_": float(cc.calibrators[0].b_)}
        for i, cc in enumerate(calibrated_model.calibrated_classifiers_)
    ]

    bundle: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "feature_set": FEATURE_SET,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": calibrated_model,
        "thresholds": {
            "cost_based": float(fix_b["oof_empirical_cost_threshold"]),
            "f1": float(fix_b["oof_f1_threshold"]),
            "default_05": 0.5,
        },
        "cost_assumption": {
            "cost_fn": float(fix_b["cost_fn"]),
            "cost_fp": float(fix_b["cost_fp"]),
            "ratio": f"{int(fix_b['cost_fn'])}:{int(fix_b['cost_fp'])}",
            "bayes_threshold": float(fix_b["theoretical_bayes_threshold"]),
            "note": "Illustrative business assumption (not real lender LGD/P&L).",
        },
        "raw_features": list(RAW_LEAK_FREE_FEATURES),
        "derived_features": list(DERIVED_FEATURES),
        "transformed_features": transformed_names,
        "reference_baseline": {
            "space": "log-odds (mean 5-fold raw margin)",
            "calibration_formula": "p_raw_k = sigmoid(f_k(x)); p_cal_k = expit(-(a_k * p_raw_k + b_k)); p_deployed = mean(p_cal_k)",
            "fold_calibrators": fold_calibrators,
            "train_default_rate": float(metrics["data_summary"]["split"]["train_default_rate"]),
            "oof_mean_prob": float(lf_xgb["oof_mean_prob"]),
            "test_mean_prob": float(lf_xgb["test_mean_prob"]),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    return bundle


def verify_consistency(
    bundle: dict[str, Any],
    explainer: EnsembledTreeShapExplainer,
    X_sample: pd.DataFrame,
    latency_runs: int = 50,
) -> dict[str, Any]:
    """Run automated identity, additivity, pred_contribs, Platt-link, and latency checks."""
    model = bundle["model"]

    # (a) Exact estimator object identity check.
    identity_ok = all(
        explainer.folds[k] is model.calibrated_classifiers_[k]
        and explainer.fold_explainers[k].model is not None
        for k in range(explainer.n_folds)
    )
    booster_identity_ok = all(
        explainer.folds[k].estimator.named_steps["clf"]
        is model.calibrated_classifiers_[k].estimator.named_steps["clf"]
        for k in range(explainer.n_folds)
    )

    res = explainer.explain_batch(X_sample)
    max_fold_additivity_err = 0.0
    max_contribs_shap_err = 0.0
    max_contribs_bias_err = 0.0

    for k in range(explainer.n_folds):
        sv_k = res["fold_shap"][k]
        ev_k = res["fold_base"][k]
        margin_k = res["fold_margin"][k]
        fold_err = float(np.max(np.abs((ev_k + sv_k.sum(axis=1)) - margin_k)))
        max_fold_additivity_err = max(max_fold_additivity_err, fold_err)

        clf_k = explainer.folds[k].estimator.named_steps["clf"]
        dm_k = xgb.DMatrix(res["fold_Xt"][k])
        contribs_k = clf_k.get_booster().predict(dm_k, pred_contribs=True)
        max_contribs_shap_err = max(
            max_contribs_shap_err, float(np.max(np.abs(sv_k - contribs_k[:, :-1])))
        )
        max_contribs_bias_err = max(
            max_contribs_bias_err, float(np.max(np.abs(ev_k - contribs_k[:, -1])))
        )

    # (c) Ensemble mean additivity vs mean raw margin.
    mean_additivity_err = float(
        np.max(np.abs((res["mean_base"] + res["mean_shap"].sum(axis=1)) - res["mean_margin"]))
    )

    # (d) Exact 2-step Platt link vs model.predict_proba().
    deployed_probs = model.predict_proba(X_sample)[:, 1]
    platt_link_err = float(np.max(np.abs(res["mean_p_cal"] - deployed_probs)))

    # (e) Demonstrate why sigmoid(mean_margin) != p_deployed.
    naive_sigmoid_diff = float(np.max(np.abs(expit(res["mean_margin"]) - deployed_probs)))

    # (f) Measure single-row live SHAP latency (warmed up).
    one_row = X_sample.iloc[0].to_dict()
    _ = explainer.explain_one(one_row)
    latencies_ms = []
    for _ in range(latency_runs):
        t0 = time.perf_counter()
        _ = explainer.explain_one(one_row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # (g) Verify aggregated explain_one additivity matches mean_margin.
    exp_one = explainer.explain_one(one_row)
    agg_sum = exp_one["base_value"] + exp_one["sum_top_reasons"] + exp_one["remaining_shap_sum"]
    agg_err = abs(agg_sum - exp_one["explained_output"])

    return {
        "n_rows_checked": int(len(X_sample)),
        "fold_object_identity_ok": bool(identity_ok and booster_identity_ok),
        "max_fold_additivity_err": max_fold_additivity_err,
        "max_shap_vs_pred_contribs_err": max_contribs_shap_err,
        "max_base_vs_pred_contribs_bias_err": max_contribs_bias_err,
        "max_mean_additivity_err": mean_additivity_err,
        "max_platt_link_vs_predict_proba_err": platt_link_err,
        "max_naive_sigmoid_vs_deployed_diff": naive_sigmoid_diff,
        "explain_one_agg_additivity_err": float(agg_err),
        "latency_ms_median": float(np.median(latencies_ms)),
        "latency_ms_p95": float(np.percentile(latencies_ms, 95)),
    }


def regenerate_plots(
    bundle: dict[str, Any],
    explainer: EnsembledTreeShapExplainer,
    X_test: pd.DataFrame,
    sample_idx: int = 5,
    summary_rows: int = 1000,
) -> dict[str, Any]:
    """Regenerate assets/shap_summary.png and assets/shap_waterfall.png from deployed folds."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    # Deterministic subset for clean, fast summary rendering.
    X_sub = X_test.iloc[:summary_rows]
    res = explainer.explain_batch(X_sub)
    mean_sv = res["mean_shap"]
    # Display transformed values from fold 0 (identical column order; imputations ~identical).
    X_disp = pd.DataFrame(res["fold_Xt"][0], columns=explainer.feature_names)

    # 1. Global summary plot (mean 5-fold raw log-odds margin).
    plt.figure(figsize=(9, 6.5))
    shap.summary_plot(mean_sv, X_disp, show=False)
    plt.xlabel("Mean 5-fold SHAP value (raw log-odds margin; before per-fold Platt scaling)")
    plt.title(
        f"Leak-Free 5-Fold XGBoost — Global SHAP Summary (n={len(X_sub)} test rows)",
        fontsize=11,
        pad=12,
    )
    plt.tight_layout()
    summary_path = ASSETS_DIR / "shap_summary.png"
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Local waterfall plot for X_test.iloc[sample_idx].
    p_dep = float(bundle["model"].predict_proba(X_test.iloc[[sample_idx]])[:, 1][0])
    mean_margin = float(res["mean_margin"][sample_idx])
    mean_base = res["mean_base"]
    explanation = shap.Explanation(
        values=mean_sv[sample_idx],
        base_values=mean_base,
        data=X_disp.iloc[sample_idx],
        feature_names=explainer.feature_names,
    )
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(explanation, show=False)
    plt.title(
        f"Test Row #{sample_idx} — Mean 5-Fold Raw Log-Odds Margin = {mean_margin:.3f}\n"
        f"Deployed Platt-Calibrated Default Prob = {p_dep:.4f} ({p_dep * 100:.2f}%)",
        fontsize=10.5,
        pad=14,
    )
    plt.tight_layout()
    waterfall_path = ASSETS_DIR / "shap_waterfall.png"
    plt.savefig(waterfall_path, dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "summary_plot": str(summary_path.relative_to(ROOT)),
        "waterfall_plot": str(waterfall_path.relative_to(ROOT)),
        "summary_rows": int(len(X_sub)),
        "waterfall_row_idx": int(sample_idx),
        "waterfall_mean_base": float(mean_base),
        "waterfall_mean_margin": mean_margin,
        "waterfall_deployed_prob": p_dep,
    }


def main() -> None:
    tracemalloc.start()
    raw_df = pd.read_csv(DATA_PATH)
    cleaned, _ = clean_dataset(raw_df)
    X_all = cleaned[RAW_LEAK_FREE_FEATURES]
    y = cleaned[TARGET_COL]
    _, X_test, _, _ = train_test_split(X_all, y, test_size=0.2, random_state=42, stratify=y)

    # Wrap exact Phase 1 model into unified versioned bundle (no retraining).
    bundle = build_bundle()
    # Re-load bundle from disk to verify the exact serialized artifact.
    loaded_bundle = joblib.load(BUNDLE_PATH)
    explainer = EnsembledTreeShapExplainer(loaded_bundle["model"])

    # Run consistency checks on 200 test rows.
    checks = verify_consistency(loaded_bundle, explainer, X_test.iloc[:200], latency_runs=50)
    plots = regenerate_plots(loaded_bundle, explainer, X_test, sample_idx=5, summary_rows=1000)

    # Save exact mean_fold_base_value into bundle reference baseline.
    loaded_bundle["reference_baseline"]["mean_fold_base_value"] = float(plots["waterfall_mean_base"])
    loaded_bundle["reference_baseline"]["fold_base_values"] = [
        float(np.asarray(e.expected_value).ravel()[0]) for e in explainer.fold_explainers
    ]
    joblib.dump(loaded_bundle, BUNDLE_PATH)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    report = {
        "bundle_path": str(BUNDLE_PATH.relative_to(ROOT)),
        "bundle_size_bytes": BUNDLE_PATH.stat().st_size,
        "consistency_checks": checks,
        "plots": plots,
        "python_tracemalloc_peak_mb": round(peak_bytes / (1024 * 1024), 2),
    }
    print(json.dumps(report, indent=2))

    # Strict assertions so script fails loudly on any inconsistency.
    assert checks["fold_object_identity_ok"], "Explainer does not wrap exact deployed folds!"
    assert checks["max_fold_additivity_err"] < 1e-4, "Per-fold SHAP additivity failed!"
    assert checks["max_shap_vs_pred_contribs_err"] < 1e-5, "TreeSHAP vs pred_contribs mismatch!"
    assert checks["max_mean_additivity_err"] < 1e-4, "Ensemble mean SHAP additivity failed!"
    assert checks["max_platt_link_vs_predict_proba_err"] < 1e-6, "Platt link mismatch!"
    assert checks["explain_one_agg_additivity_err"] < 1e-4, "Aggregated explain_one additivity failed!"
    print("\nALL SHAP CONSISTENCY CHECKS PASSED.")


if __name__ == "__main__":
    main()
