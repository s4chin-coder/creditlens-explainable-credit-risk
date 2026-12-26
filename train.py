"""Phase 1 reproducible training script for CreditLens (Explainable Credit Risk Assessment).

Run:  python train.py
Outputs:
  * credit_risk_model.pkl  (leak-free 5-fold CalibratedClassifierCV over XGBClassifier)
  * best_threshold.pkl     (OOF cost-optimal threshold for illustrative 5:1 cost ratio)
  * metrics.json           (complete audit metadata, Fix A leakage benchmark, Fix B cost analysis)

Notes:
  * Logistic Regression is trained strictly as a standalone baseline (NOT ensembled).
  * Fix A uses the repo's frozen XGBoost hyperparameters so removing loan_grade
    and loan_int_rate is isolated cleanly (no retuning confound).
  * Fix B selects thresholds ONLY on out-of-fold calibrated probabilities from
    X_train (never X_test).
  * SHAP plots, main.py, static/, and README.md are intentionally left for Phase 2.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, _SigmoidCalibration
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from features import (
    CATEGORICAL_FULL_FEATURES,
    CATEGORICAL_LEAK_FREE_FEATURES,
    DERIVED_FEATURES,
    FULL_BENCHMARK_RAW_FEATURES,
    LEAKAGE_FEATURES,
    NUMERIC_FULL_FEATURES,
    NUMERIC_LEAK_FREE_FEATURES,
    RAW_LEAK_FREE_FEATURES,
    TARGET_COL,
    build_pipeline,
    clean_dataset,
    clean_feature_names,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "credit_risk_dataset.csv"
MODEL_PATH = ROOT / "credit_risk_model.pkl"
THRESHOLD_PATH = ROOT / "best_threshold.pkl"
METRICS_PATH = ROOT / "metrics.json"

SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.2

# Illustrative business cost assumption (NOT real lender LGD / P&L).
COST_FN = 5.0  # approving a defaulter (missed default)
COST_FP = 1.0  # rejecting a good applicant (lost margin)
SENSITIVITY_RATIOS = [3.0, 5.0, 10.0]

# Frozen hyperparameters from the pre-Phase-1 deployed XGBoost model so Fix A
# isolates underwriting feature leakage without retuning confounds.
FROZEN_XGB_PARAMS = {
    "n_estimators": 442,
    "max_depth": 8,
    "learning_rate": 0.02906750508580709,
    "subsample": 0.8918424713352255,
    "colsample_bytree": 0.8493192507310232,
    "min_child_weight": 8,
    "gamma": 1.654490124263246,
    "random_state": SEED,
    "n_jobs": -1,
}

# Pre-Phase-1 metrics.json snapshot kept for audit trail.
LEGACY_PRE_PHASE1_METRICS = {
    "note": "Pre-Phase-1 run with loan_grade, loan_int_rate, raw loan_percent_income, F1 threshold.",
    "logistic_regression": {
        "roc_auc": 0.8715641481560705,
        "pr_auc": 0.7081974594210094,
        "precision": 0.5388726919339164,
        "recall": 0.7820874471086037,
        "f1": 0.6380897583429229,
        "threshold": 0.5,
    },
    "xgboost_calibrated": {
        "roc_auc": 0.9531227370058177,
        "pr_auc": 0.9121576459432288,
        "precision": 0.9474145486415425,
        "recall": 0.7623413258110014,
        "f1": 0.8448612739351309,
        "threshold": 0.5609239647872377,
    },
}


def compute_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> dict:
    """Compute classification, calibration, confusion-matrix, and cost metrics."""
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    total_cost = float(cost_fn * fn + cost_fp * fp)
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "brier": float(brier_score_loss(y_true, prob)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "total_cost": total_cost,
        "cost_per_applicant": float(total_cost / len(y_true)),
    }


def cross_val_oof_calibrated(
    pipe,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    calibrate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free OOF probabilities on a single shared StratifiedKFold.

    1. Fit base pipeline on 4 folds, predict uncalibrated OOF probs on the 5th.
    2. If calibrate=True, fit Platt sigmoid (_SigmoidCalibration) on the OTHER
       4 folds' OOF raw probs and apply to the held-out fold. This avoids both
       calibrator target leakage and nested 5x5=25 tree fits.
    """
    y_arr = y_train.to_numpy()
    folds = list(cv.split(X_train, y_arr))
    oof_raw = np.zeros(len(X_train), dtype=float)

    for tr_idx, va_idx in folds:
        est = clone(pipe)
        est.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
        oof_raw[va_idx] = est.predict_proba(X_train.iloc[va_idx])[:, 1]

    if not calibrate:
        return oof_raw, oof_raw

    oof_cal = np.zeros(len(X_train), dtype=float)
    for tr_idx, va_idx in folds:
        cal = _SigmoidCalibration()
        cal.fit(oof_raw[tr_idx], y_arr[tr_idx])
        oof_cal[va_idx] = cal.predict(oof_raw[va_idx])
    return oof_raw, oof_cal


def find_f1_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Return threshold maximizing F1 on the given (OOF) probabilities."""
    p, r, t = precision_recall_curve(y_true, prob)
    f1 = 2 * p * r / (p + r + 1e-9)
    return float(t[int(np.argmax(f1[:-1]))])


def find_cost_threshold(
    y_true: np.ndarray,
    prob: np.ndarray,
    cost_fn: float,
    cost_fp: float,
    grid_points: int = 999,
) -> tuple[float, float]:
    """Grid-search threshold in [0.001, 0.999] minimizing cost_fn*FN + cost_fp*FP."""
    thresholds = np.linspace(0.001, 0.999, grid_points)
    y_arr = np.asarray(y_true)
    best_t = 0.5
    best_cost = float("inf")
    for t in thresholds:
        pred = (prob >= t).astype(int)
        fp = int(np.sum((pred == 1) & (y_arr == 0)))
        fn = int(np.sum((pred == 0) & (y_arr == 1)))
        cost = float(cost_fn * fn + cost_fp * fp)
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t, float(best_cost / len(y_arr))


def top_feature_importances_xgb(calibrated_model: CalibratedClassifierCV, top_k: int = 10) -> list[dict]:
    """Average gain-based feature importance across all 5 deployed fold pipelines."""
    all_imps = []
    names = None
    for cc in calibrated_model.calibrated_classifiers_:
        pre = cc.estimator.named_steps["pre"]
        clf = cc.estimator.named_steps["clf"]
        if names is None:
            names = clean_feature_names(pre.get_feature_names_out())
        all_imps.append(clf.feature_importances_)
    mean_imp = np.mean(all_imps, axis=0)
    order = np.argsort(mean_imp)[::-1][:top_k]
    return [{"feature": names[i], "importance": float(mean_imp[i])} for i in order]


def top_feature_importances_lr(lr_pipe, top_k: int = 10) -> list[dict]:
    """Top features by absolute standardized coefficient magnitude."""
    names = clean_feature_names(lr_pipe.named_steps["pre"].get_feature_names_out())
    coefs = lr_pipe.named_steps["clf"].coef_[0]
    order = np.argsort(np.abs(coefs))[::-1][:top_k]
    return [{"feature": names[i], "coefficient": float(coefs[i])} for i in order]


def run_benchmark_pair(
    label: str,
    raw_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    X_train_all: pd.DataFrame,
    X_test_all: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: StratifiedKFold,
    scale_pos_weight: float,
) -> tuple[dict, dict, CalibratedClassifierCV, np.ndarray, np.ndarray]:
    """Train standalone LR baseline and 5-fold calibrated XGBoost for a feature set."""
    X_tr = X_train_all[raw_cols]
    X_te = X_test_all[raw_cols]
    y_tr_arr = y_train.to_numpy()
    y_te_arr = y_test.to_numpy()

    # 1. Standalone Logistic Regression baseline (NOT ensembled with XGBoost).
    lr_pipe = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        num_cols,
        cat_cols,
        scale_numeric=True,
    )
    _, lr_oof = cross_val_oof_calibrated(lr_pipe, X_tr, y_train, cv, calibrate=False)
    lr_pipe.fit(X_tr, y_train)
    lr_test_prob = lr_pipe.predict_proba(X_te)[:, 1]
    lr_metrics = compute_metrics(y_te_arr, lr_test_prob, threshold=0.5)
    lr_metrics["oof_roc_auc"] = float(roc_auc_score(y_tr_arr, lr_oof))
    lr_metrics["oof_pr_auc"] = float(average_precision_score(y_tr_arr, lr_oof))
    lr_metrics["oof_brier"] = float(brier_score_loss(y_tr_arr, lr_oof))
    lr_metrics["top_10_features"] = top_feature_importances_lr(lr_pipe)
    lr_metrics["n_transformed_features"] = int(len(lr_pipe.named_steps["pre"].get_feature_names_out()))
    lr_metrics["transformed_feature_names"] = clean_feature_names(
        lr_pipe.named_steps["pre"].get_feature_names_out()
    )

    # 2. XGBoost with 5-fold Platt sigmoid calibration (single consistent CV splitter).
    xgb_pipe = build_pipeline(
        XGBClassifier(scale_pos_weight=scale_pos_weight, **FROZEN_XGB_PARAMS),
        num_cols,
        cat_cols,
        scale_numeric=False,
    )
    oof_raw, oof_cal = cross_val_oof_calibrated(xgb_pipe, X_tr, y_train, cv, calibrate=True)
    f1_thr = find_f1_threshold(y_tr_arr, oof_cal)

    calibrated = CalibratedClassifierCV(xgb_pipe, method="sigmoid", cv=cv)
    calibrated.fit(X_tr, y_train)
    xgb_test_prob = calibrated.predict_proba(X_te)[:, 1]

    xgb_metrics = compute_metrics(y_te_arr, xgb_test_prob, threshold=f1_thr)
    xgb_metrics["oof_roc_auc"] = float(roc_auc_score(y_tr_arr, oof_cal))
    xgb_metrics["oof_pr_auc"] = float(average_precision_score(y_tr_arr, oof_cal))
    xgb_metrics["oof_brier"] = float(brier_score_loss(y_tr_arr, oof_cal))
    xgb_metrics["oof_raw_brier"] = float(brier_score_loss(y_tr_arr, oof_raw))
    xgb_metrics["oof_mean_prob"] = float(oof_cal.mean())
    xgb_metrics["test_mean_prob"] = float(xgb_test_prob.mean())
    xgb_metrics["top_10_features"] = top_feature_importances_xgb(calibrated)
    pre0 = calibrated.calibrated_classifiers_[0].estimator.named_steps["pre"]
    xgb_metrics["transformed_feature_names"] = clean_feature_names(pre0.get_feature_names_out())
    xgb_metrics["n_transformed_features"] = int(len(xgb_metrics["transformed_feature_names"]))
    xgb_metrics["fold_calibrators"] = [
        {"fold": i, "a_": float(cc.calibrators[0].a_), "b_": float(cc.calibrators[0].b_)}
        for i, cc in enumerate(calibrated.calibrated_classifiers_)
    ]

    print(f"\n--- {label} ---")
    print(
        f"LogReg (baseline, thr=0.50): ROC-AUC={lr_metrics['roc_auc']:.4f} "
        f"PR-AUC={lr_metrics['pr_auc']:.4f} Brier={lr_metrics['brier']:.4f} "
        f"P={lr_metrics['precision']:.4f} R={lr_metrics['recall']:.4f} F1={lr_metrics['f1']:.4f}"
    )
    print(
        f"XGB-Cal (OOF F1 thr={f1_thr:.4f}): ROC-AUC={xgb_metrics['roc_auc']:.4f} "
        f"PR-AUC={xgb_metrics['pr_auc']:.4f} Brier={xgb_metrics['brier']:.4f} "
        f"P={xgb_metrics['precision']:.4f} R={xgb_metrics['recall']:.4f} F1={xgb_metrics['f1']:.4f}"
    )
    return lr_metrics, xgb_metrics, calibrated, oof_cal, xgb_test_prob


def main() -> None:
    print("Note: Logistic Regression is a standalone baseline; deployed model is "
          "5-fold CalibratedClassifierCV over XGBClassifier (NOT an LR+XGB ensemble).")

    # ---------- 1. Load + clean ----------
    raw_df = pd.read_csv(DATA_PATH)
    df, cleaning_audit = clean_dataset(raw_df)
    print(f"Rows: raw={cleaning_audit['raw_rows']} -> cleaned={cleaning_audit['cleaned_rows']} "
          f"(dropped={cleaning_audit['total_dropped']}, default_rate={cleaning_audit['default_rate']:.4f})")
    print("Drops:", cleaning_audit["drops"])
    print("Documented quirks (kept):", cleaning_audit["notes"])

    # ---------- 2. Stratified split + single consistent CV splitter ----------
    X_all = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train_all, X_test_all, y_train, y_test = train_test_split(
        X_all, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    neg, pos = np.bincount(y_train)
    scale_pos_weight = float(neg / pos)
    print(f"Split: X_train={len(X_train_all)} (pos={int(pos)}), "
          f"X_test={len(X_test_all)} (pos={int(y_test.sum())}), scale_pos_weight={scale_pos_weight:.4f}")

    # ---------- 3. Fix A: Apples-to-apples leakage benchmark ----------
    full_lr, full_xgb, _, _, _ = run_benchmark_pair(
        label="FIX A (a): FULL FEATURES (with loan_grade + loan_int_rate, derived loan_to_income)",
        raw_cols=FULL_BENCHMARK_RAW_FEATURES,
        num_cols=NUMERIC_FULL_FEATURES,
        cat_cols=CATEGORICAL_FULL_FEATURES,
        X_train_all=X_train_all,
        X_test_all=X_test_all,
        y_train=y_train,
        y_test=y_test,
        cv=cv,
        scale_pos_weight=scale_pos_weight,
    )

    lf_lr, lf_xgb, lf_calibrated, lf_oof_cal, lf_test_prob = run_benchmark_pair(
        label="FIX A (b): LEAK-FREE FEATURES (no loan_grade, no loan_int_rate, derived loan_to_income)",
        raw_cols=RAW_LEAK_FREE_FEATURES,
        num_cols=NUMERIC_LEAK_FREE_FEATURES,
        cat_cols=CATEGORICAL_LEAK_FREE_FEATURES,
        X_train_all=X_train_all,
        X_test_all=X_test_all,
        y_train=y_train,
        y_test=y_test,
        cv=cv,
        scale_pos_weight=scale_pos_weight,
    )

    delta = {
        "xgboost_roc_auc": float(full_xgb["roc_auc"] - lf_xgb["roc_auc"]),
        "xgboost_pr_auc": float(full_xgb["pr_auc"] - lf_xgb["pr_auc"]),
        "xgboost_f1": float(full_xgb["f1"] - lf_xgb["f1"]),
        "xgboost_brier": float(full_xgb["brier"] - lf_xgb["brier"]),
        "logreg_roc_auc": float(full_lr["roc_auc"] - lf_lr["roc_auc"]),
        "logreg_pr_auc": float(full_lr["pr_auc"] - lf_lr["pr_auc"]),
        "logreg_f1": float(full_lr["f1"] - lf_lr["f1"]),
    }
    print(
        f"\nFix A Leakage Delta (Full - Leak-Free, XGB): "
        f"ROC-AUC={delta['xgboost_roc_auc']:+.4f}, PR-AUC={delta['xgboost_pr_auc']:+.4f}, "
        f"F1={delta['xgboost_f1']:+.4f}, Brier={delta['xgboost_brier']:+.4f}"
    )

    # ---------- 4. Fix B: Cost-based threshold on leak-free OOF probs ----------
    y_tr_arr = y_train.to_numpy()
    y_te_arr = y_test.to_numpy()

    bayes_thr = float(COST_FP / (COST_FP + COST_FN))
    oof_cost_thr, oof_cost_per_app = find_cost_threshold(y_tr_arr, lf_oof_cal, COST_FN, COST_FP)
    oof_f1_thr = find_f1_threshold(y_tr_arr, lf_oof_cal)

    print("\n--- FIX B: THRESHOLD OPTIMIZATION (Leak-Free XGB, illustrative 5:1 cost) ---")
    print(f"Theoretical Bayes threshold t* = C_FP / (C_FP + C_FN) = {bayes_thr:.4f}")
    print(f"Empirical OOF cost-optimal threshold = {oof_cost_thr:.4f} "
          f"(gap = {oof_cost_thr - bayes_thr:+.4f}, OOF cost/applicant = {oof_cost_per_app:.4f})")

    thresholds_on_test = {
        "default_0_50": compute_metrics(y_te_arr, lf_test_prob, 0.5, COST_FN, COST_FP),
        "f1_optimal_oof": compute_metrics(y_te_arr, lf_test_prob, oof_f1_thr, COST_FN, COST_FP),
        "cost_optimal_5_to_1_oof": compute_metrics(y_te_arr, lf_test_prob, oof_cost_thr, COST_FN, COST_FP),
        "bayes_theoretical_1_6": compute_metrics(y_te_arr, lf_test_prob, bayes_thr, COST_FN, COST_FP),
    }
    for name, m in thresholds_on_test.items():
        cm = m["confusion_matrix"]
        print(
            f"  {name:25s} thr={m['threshold']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} cost={m['total_cost']:.1f} cost/app={m['cost_per_applicant']:.4f} "
            f"CM=(TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']})"
        )

    # Sensitivity table across 3:1, 5:1, 10:1 cost ratios.
    sensitivity = []
    print("\nCost-ratio sensitivity table (thresholds chosen on OOF, evaluated on X_test):")
    for ratio in SENSITIVITY_RATIOS:
        theo = float(1.0 / (1.0 + ratio))
        oof_t, oof_c = find_cost_threshold(y_tr_arr, lf_oof_cal, cost_fn=ratio, cost_fp=1.0)
        te_m = compute_metrics(y_te_arr, lf_test_prob, oof_t, cost_fn=ratio, cost_fp=1.0)
        row = {
            "ratio_fn_to_fp": f"{int(ratio)}:1",
            "cost_fn": float(ratio),
            "cost_fp": 1.0,
            "theoretical_bayes_threshold": theo,
            "oof_threshold": oof_t,
            "oof_cost_per_applicant": oof_c,
            "test_precision": te_m["precision"],
            "test_recall": te_m["recall"],
            "test_f1": te_m["f1"],
            "test_total_cost": te_m["total_cost"],
            "test_cost_per_applicant": te_m["cost_per_applicant"],
            "test_confusion_matrix": te_m["confusion_matrix"],
        }
        sensitivity.append(row)
        print(
            f"  {row['ratio_fn_to_fp']:4s} theo={theo:.4f} oof_thr={oof_t:.4f} "
            f"P={te_m['precision']:.4f} R={te_m['recall']:.4f} F1={te_m['f1']:.4f} "
            f"cost={te_m['total_cost']:.1f} cost/app={te_m['cost_per_applicant']:.4f}"
        )

    # ---------- 5. Save leak-free artifacts + complete metrics.json ----------
    joblib.dump(lf_calibrated, MODEL_PATH)
    joblib.dump(float(oof_cost_thr), THRESHOLD_PATH)

    metrics_payload = {
        "meta": {
            "phase": "phase_1_fix_a_fix_b",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "python_version": sys.version,
            "packages": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "xgboost": xgboost.__version__,
                "joblib": joblib.__version__,
            },
            "model_architecture": (
                "5-fold CalibratedClassifierCV(method='sigmoid') over XGBClassifier "
                "(Logistic Regression is a standalone baseline, NOT ensembled)."
            ),
            "cv_scheme": (
                f"Single StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED}) "
                "shared across OOF uncalibrated predictions, nested-free cross-fitted Platt calibration, "
                "and final CalibratedClassifierCV(cv=cv)."
            ),
            "calibration_formula": "expit(-(a_ * p_raw + b_)) = 1 / (1 + exp(a_ * p_raw + b_))",
            "calibration_method": "sigmoid",
            "xgboost_params_frozen": FROZEN_XGB_PARAMS,
            "scale_pos_weight": scale_pos_weight,
            "cost_assumption": {
                "cost_fn": COST_FN,
                "cost_fp": COST_FP,
                "label": "illustrative business assumption (not real lender LGD/P&L)",
            },
            "notes": [
                "Phase 1 intentionally leaves main.py, static/, README.md, and SHAP plots unchanged until Phase 2.",
                "main.py currently expects loan_grade and loan_int_rate and will be updated in Phase 2.",
            ],
        },
        "data_summary": {
            "cleaning_audit": cleaning_audit,
            "split": {
                "test_size": TEST_SIZE,
                "train_rows": int(len(X_train_all)),
                "train_positives": int(pos),
                "train_default_rate": float(y_train.mean()),
                "test_rows": int(len(X_test_all)),
                "test_positives": int(y_test.sum()),
                "test_default_rate": float(y_test.mean()),
            },
            "features": {
                "raw_leak_free": RAW_LEAK_FREE_FEATURES,
                "leakage_removed": LEAKAGE_FEATURES,
                "raw_redundant_dropped": ["loan_percent_income"],
                "derived_in_pipeline": DERIVED_FEATURES,
                "numeric_leak_free": NUMERIC_LEAK_FREE_FEATURES,
                "categorical_leak_free": CATEGORICAL_LEAK_FREE_FEATURES,
            },
        },
        "legacy_pre_phase1": LEGACY_PRE_PHASE1_METRICS,
        "fix_a_leakage_benchmark": {
            "full_logistic_regression": full_lr,
            "full_xgboost_calibrated": full_xgb,
            "leak_free_logistic_regression": lf_lr,
            "leak_free_xgboost_calibrated": lf_xgb,
            "delta_full_minus_leak_free": delta,
        },
        "fix_b_threshold_optimization": {
            "cost_fn": COST_FN,
            "cost_fp": COST_FP,
            "theoretical_bayes_threshold": bayes_thr,
            "oof_empirical_cost_threshold": oof_cost_thr,
            "oof_empirical_cost_per_applicant": oof_cost_per_app,
            "threshold_gap_empirical_minus_bayes": float(oof_cost_thr - bayes_thr),
            "oof_f1_threshold": oof_f1_thr,
            "thresholds_on_test": thresholds_on_test,
            "cost_sensitivity": sensitivity,
        },
        # Convenience top-level summary for the deployed leak-free model.
        "logistic_regression": {
            k: lf_lr[k] for k in ["roc_auc", "pr_auc", "brier", "precision", "recall", "f1", "threshold"]
        },
        "xgboost_calibrated": {
            k: thresholds_on_test["cost_optimal_5_to_1_oof"][k]
            for k in ["roc_auc", "pr_auc", "brier", "precision", "recall", "f1", "threshold"]
        },
    }

    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    from explain import build_bundle

    build_bundle(calibrated_model=lf_calibrated, metrics=metrics_payload)
    print(f"\nSaved: {MODEL_PATH.name}, {THRESHOLD_PATH.name}, {METRICS_PATH.name}, artifacts/model_bundle.pkl")


if __name__ == "__main__":
    main()
