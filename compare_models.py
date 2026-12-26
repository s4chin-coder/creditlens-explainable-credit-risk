"""Phase 6 Model Comparison & Calibration Benchmark (strictly OOF selection).

Evaluates 5 leak-free candidates (+ LR+XGB reference blend) on the EXACT Phase 1
split and shared StratifiedKFold(n_splits=5, shuffle=True, random_state=42):
  1. Logistic Regression (scaled, balanced class_weight)
  2. Random Forest (regularized, balanced_subsample)
  3. XGBoost (frozen Phase 1 tuned params + scale_pos_weight)
  4. LightGBM (regularized defaults + scale_pos_weight)
  5. Simple 50/50 Blend: XGBoost + LightGBM (calibrated probabilities)
  *  Reference Blend: 50/50 Logistic Regression + XGBoost

Strict leak-free protocol:
  * Raw OOF probs are generated on X_train across the 5 folds.
  * Platt (sigmoid) and Isotonic calibrators are cross-fitted strictly on the
    OTHER 4 folds' raw OOF predictions before scoring the held-out fold.
  * Calibrator choice, blend weights (fixed 50/50), thresholds (5:1 cost and F1),
    and champion decision are made STRICTLY on OOF validation metrics.
  * Held-out X_test is evaluated ONCE at the end for unbiased reporting.

Run:  python compare_models.py
Saves strict JSON to metrics.json["model_comparison"] and writes:
  * assets/calibration_curve.png
  * assets/model_comparison_roc_pr.png
"""
from __future__ import annotations

import io
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from lightgbm import LGBMClassifier
from scipy.optimize import OptimizeWarning
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, _SigmoidCalibration, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from features import (
    CATEGORICAL_LEAK_FREE_FEATURES,
    NUMERIC_LEAK_FREE_FEATURES,
    RAW_LEAK_FREE_FEATURES,
    TARGET_COL,
    build_pipeline,
    clean_dataset,
)
from train import (
    COST_FN,
    COST_FP,
    FROZEN_XGB_PARAMS,
    SEED,
    find_cost_threshold,
    find_f1_threshold,
)

# Known harmless scipy 1.18.1 + sklearn 1.6.1 OptimizeWarning on `iprint` in LogReg.
warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "credit_risk_dataset.csv"
METRICS_PATH = ROOT / "metrics.json"
ASSETS_DIR = ROOT / "assets"

N_SPLITS = 5
TEST_SIZE = 0.2
SIGMOID_TIE_TOL = 0.001   # prefer sigmoid over isotonic if OOF Brier gap < 0.001
PR_AUC_GATE = 0.005       # simplicity gate: min OOF PR-AUC lift to replace XGB
COST_GATE_PCT = 0.02      # simplicity gate: min 2% OOF cost reduction to replace XGB
BRIER_GATE = 0.002        # meaningful OOF Brier improvement threshold


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-width-bin Expected Calibration Error (ECE)."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_arr)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p_arr[mask].mean()) - float(y_arr[mask].mean()))
    return float(ece)


def prob_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "log_loss": float(log_loss(y_true, p_clip)),
        "ece": expected_calibration_error(y_true, probs, n_bins=10),
        "mean_pred_prob": float(np.mean(probs)),
    }


def cls_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float) -> dict[str, Any]:
    pred = (probs >= thr).astype(int)
    y_arr = np.asarray(y_true)
    fp = int(np.sum((pred == 1) & (y_arr == 0)))
    fn = int(np.sum((pred == 0) & (y_arr == 1)))
    tp = int(np.sum((pred == 1) & (y_arr == 1)))
    tn = int(np.sum((pred == 0) & (y_arr == 0)))
    cost = float(COST_FN * fn + COST_FP * fp)
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y_arr, pred, zero_division=0)),
        "recall": float(recall_score(y_arr, pred, zero_division=0)),
        "f1": float(f1_score(y_arr, pred, zero_division=0)),
        "total_cost": cost,
        "cost_per_applicant": float(cost / len(y_arr)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def cross_fit_calibrators(
    oof_raw: np.ndarray, y_arr: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]
) -> dict[str, np.ndarray]:
    """Cross-fit sigmoid and isotonic calibrators strictly on the other 4 folds."""
    oof_sig = np.zeros_like(oof_raw, dtype=float)
    oof_iso = np.zeros_like(oof_raw, dtype=float)

    for tr_idx, va_idx in folds:
        sig = _SigmoidCalibration()
        sig.fit(oof_raw[tr_idx], y_arr[tr_idx])
        oof_sig[va_idx] = np.clip(sig.predict(oof_raw[va_idx]), 0.0, 1.0)

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(oof_raw[tr_idx], y_arr[tr_idx])
        oof_iso[va_idx] = np.clip(iso.predict(oof_raw[va_idx]), 0.0, 1.0)

    return {"uncalibrated": oof_raw, "sigmoid": oof_sig, "isotonic": oof_iso}


def choose_calibrator(cal_scores: dict[str, dict[str, float]]) -> tuple[str, str]:
    """Select calibrator strictly by lowest OOF Brier with simplicity preference for sigmoid."""
    b_uncal = cal_scores["uncalibrated"]["brier"]
    b_sig = cal_scores["sigmoid"]["brier"]
    b_iso = cal_scores["isotonic"]["brier"]

    best_name = min(("uncalibrated", "sigmoid", "isotonic"), key=lambda k: cal_scores[k]["brier"])
    if best_name == "isotonic" and (b_sig - b_iso) < SIGMOID_TIE_TOL:
        return "sigmoid", (
            f"Preferred sigmoid over isotonic: Brier gap {b_sig - b_iso:.5f} < {SIGMOID_TIE_TOL} "
            "(avoids step-function tail overfitting)."
        )
    if best_name == "uncalibrated":
        return "uncalibrated", f"Uncalibrated had lowest OOF Brier ({b_uncal:.5f})."
    return best_name, f"{best_name} achieved lowest OOF Brier ({cal_scores[best_name]['brier']:.5f})."


def serialized_size_mb(obj: Any) -> float:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return float(buf.tell() / (1024 * 1024))


def measure_latency_ms(model: Any, X_one: pd.DataFrame, runs: int = 50) -> float:
    _ = model.predict_proba(X_one)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model.predict_proba(X_one)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    # 1. Exact Phase 1 split + strict guard.
    raw_df = pd.read_csv(DATA_PATH)
    cleaned, _ = clean_dataset(raw_df)
    X = cleaned[RAW_LEAK_FREE_FEATURES]
    y = cleaned[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    y_tr = y_train.to_numpy()
    y_te = y_test.to_numpy()

    exp_split = metrics["data_summary"]["split"]
    assert len(X_train) == exp_split["train_rows"] and int(y_tr.sum()) == exp_split["train_positives"]
    assert len(X_test) == exp_split["test_rows"] and int(y_te.sum()) == exp_split["test_positives"]
    print(f"Split guard PASSED: X_train={len(X_train)} (pos={int(y_tr.sum())}), X_test={len(X_test)} (pos={int(y_te.sum())})")

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = list(cv.split(X_train, y_tr))
    neg, pos = np.bincount(y_tr)
    spw = float(neg / pos)

    # 2. Define 4 base model pipelines cleanly.
    base_specs = {
        "logistic_regression": (
            "Logistic Regression",
            build_pipeline(
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
                NUMERIC_LEAK_FREE_FEATURES,
                CATEGORICAL_LEAK_FREE_FEATURES,
                scale_numeric=True,
            ),
            "class_weight='balanced', max_iter=1000, scaled numerics",
        ),
        "random_forest": (
            "Random Forest",
            build_pipeline(
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    random_state=SEED,
                    n_jobs=-1,
                ),
                NUMERIC_LEAK_FREE_FEATURES,
                CATEGORICAL_LEAK_FREE_FEATURES,
                scale_numeric=False,
            ),
            "n_estimators=400, min_samples_leaf=3, class_weight='balanced_subsample'",
        ),
        "xgboost": (
            "XGBoost (Phase 1 frozen)",
            build_pipeline(
                XGBClassifier(scale_pos_weight=spw, **FROZEN_XGB_PARAMS),
                NUMERIC_LEAK_FREE_FEATURES,
                CATEGORICAL_LEAK_FREE_FEATURES,
                scale_numeric=False,
            ),
            f"frozen Phase 1 params + scale_pos_weight={spw:.4f}",
        ),
        "lightgbm": (
            "LightGBM",
            build_pipeline(
                LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=31,
                    min_child_samples=25,
                    subsample=0.85,
                    subsample_freq=1,
                    colsample_bytree=0.85,
                    reg_lambda=1.0,
                    scale_pos_weight=spw,
                    random_state=SEED,
                    n_jobs=-1,
                    verbose=-1,
                ),
                NUMERIC_LEAK_FREE_FEATURES,
                CATEGORICAL_LEAK_FREE_FEATURES,
                scale_numeric=False,
            ),
            f"n_estimators=400, lr=0.05, num_leaves=31, min_child_samples=25, scale_pos_weight={spw:.4f}",
        ),
    }

    results: dict[str, Any] = {}
    oof_cal_selected: dict[str, np.ndarray] = {}
    test_cal_selected: dict[str, np.ndarray] = {}
    xgb_uncal_test: np.ndarray | None = None
    X_one = X_test.iloc[[0]]

    for key, (display_name, pipe, params_desc) in base_specs.items():
        print(f"\n=== Training & auditing {display_name} ===")
        t0 = time.perf_counter()
        oof_raw = np.zeros(len(X_train), dtype=float)
        fold_test_raw = []
        for tr_idx, va_idx in folds:
            est = clone(pipe)
            est.fit(X_train.iloc[tr_idx], y_tr[tr_idx])
            oof_raw[va_idx] = est.predict_proba(X_train.iloc[va_idx])[:, 1]
            fold_test_raw.append(est.predict_proba(X_test)[:, 1])
        fit_time_s = float(time.perf_counter() - t0)

        # Cross-fit Platt & Isotonic strictly on the other 4 folds.
        oof_by_cal = cross_fit_calibrators(oof_raw, y_tr, folds)
        cal_scores = {cname: prob_metrics(y_tr, cprob) for cname, cprob in oof_by_cal.items()}
        chosen_cal, cal_reason = choose_calibrator(cal_scores)
        chosen_oof = oof_by_cal[chosen_cal]

        # Thresholds selected strictly on chosen calibrated OOF probabilities.
        oof_cost_thr, oof_cost_per_app = find_cost_threshold(y_tr, chosen_oof, COST_FN, COST_FP)
        oof_f1_thr = find_f1_threshold(y_tr, chosen_oof)

        # Final deployable object matching the exact cv splitter.
        if chosen_cal == "uncalibrated":
            final_model = clone(pipe).fit(X_train, y_train)
            test_prob_cal = final_model.predict_proba(X_test)[:, 1]
        else:
            final_model = CalibratedClassifierCV(clone(pipe), method=chosen_cal, cv=cv)
            final_model.fit(X_train, y_train)
            test_prob_cal = final_model.predict_proba(X_test)[:, 1]

        test_prob_uncal = np.mean(fold_test_raw, axis=0)
        if key == "xgboost":
            xgb_uncal_test = test_prob_uncal

        size_mb = serialized_size_mb(final_model)
        lat_ms = measure_latency_ms(final_model, X_one, runs=50)

        oof_cal_selected[key] = chosen_oof
        test_cal_selected[key] = test_prob_cal

        entry = {
            "display_name": display_name,
            "is_blend": False,
            "params_summary": params_desc,
            "fit_time_5fold_s": fit_time_s,
            "inference_latency_ms_median": lat_ms,
            "artifact_size_mb": size_mb,
            "oof_calibration": cal_scores,
            "selected_calibrator": chosen_cal,
            "calibrator_reason": cal_reason,
            "oof_selected_metrics": {
                **prob_metrics(y_tr, chosen_oof),
                "cost_5_to_1": cls_metrics(y_tr, chosen_oof, oof_cost_thr),
                "f1_opt": cls_metrics(y_tr, chosen_oof, oof_f1_thr),
            },
            "test_uncalibrated_metrics": prob_metrics(y_te, test_prob_uncal),
            "test_selected_metrics": {
                **prob_metrics(y_te, test_prob_cal),
                "cost_5_to_1": cls_metrics(y_te, test_prob_cal, oof_cost_thr),
                "f1_opt": cls_metrics(y_te, test_prob_cal, oof_f1_thr),
            },
        }
        results[key] = entry

        print(
            f"  Cal Brier (OOF): uncal={cal_scores['uncalibrated']['brier']:.4f} "
            f"sig={cal_scores['sigmoid']['brier']:.4f} iso={cal_scores['isotonic']['brier']:.4f} "
            f"-> selected={chosen_cal}"
        )
        print(
            f"  OOF : PR-AUC={entry['oof_selected_metrics']['pr_auc']:.4f} "
            f"ROC-AUC={entry['oof_selected_metrics']['roc_auc']:.4f} "
            f"Brier={entry['oof_selected_metrics']['brier']:.4f} "
            f"ECE={entry['oof_selected_metrics']['ece']:.4f} "
            f"cost/app={oof_cost_per_app:.4f} (thr={oof_cost_thr:.4f})"
        )
        tm = entry["test_selected_metrics"]
        print(
            f"  TEST: PR-AUC={tm['pr_auc']:.4f} ROC-AUC={tm['roc_auc']:.4f} "
            f"Brier={tm['brier']:.4f} ECE={tm['ece']:.4f} "
            f"F1@f1={tm['f1_opt']['f1']:.4f} cost/app@5:1={tm['cost_5_to_1']['cost_per_applicant']:.4f} "
            f"fit={fit_time_s:.1f}s lat={lat_ms:.2f}ms size={size_mb:.2f}MB"
        )

    # 3. Fixed-weight simple interpretable blends (no weight optimizer -> zero overfitting).
    blend_specs = [
        ("blend_xgb_lgbm", "Blend 50/50 (XGB + LGBM)", ("xgboost", "lightgbm"), (0.5, 0.5)),
        ("blend_lr_xgb", "Ref Blend 50/50 (LR + XGB)", ("logistic_regression", "xgboost"), (0.5, 0.5)),
    ]
    for key, display_name, members, weights in blend_specs:
        w0, w1 = weights
        m0, m1 = members
        oof_blend = w0 * oof_cal_selected[m0] + w1 * oof_cal_selected[m1]
        test_blend = w0 * test_cal_selected[m0] + w1 * test_cal_selected[m1]

        oof_cost_thr, _ = find_cost_threshold(y_tr, oof_blend, COST_FN, COST_FP)
        oof_f1_thr = find_f1_threshold(y_tr, oof_blend)

        entry = {
            "display_name": display_name,
            "is_blend": True,
            "members": list(members),
            "weights": list(weights),
            "params_summary": f"fixed {w0:.1f}*{m0} + {w1:.1f}*{m1} on calibrated probs",
            "fit_time_5fold_s": float(results[m0]["fit_time_5fold_s"] + results[m1]["fit_time_5fold_s"]),
            "inference_latency_ms_median": float(
                results[m0]["inference_latency_ms_median"] + results[m1]["inference_latency_ms_median"]
            ),
            "artifact_size_mb": float(results[m0]["artifact_size_mb"] + results[m1]["artifact_size_mb"]),
            "selected_calibrator": f"component ({results[m0]['selected_calibrator']} + {results[m1]['selected_calibrator']})",
            "oof_selected_metrics": {
                **prob_metrics(y_tr, oof_blend),
                "cost_5_to_1": cls_metrics(y_tr, oof_blend, oof_cost_thr),
                "f1_opt": cls_metrics(y_tr, oof_blend, oof_f1_thr),
            },
            "test_selected_metrics": {
                **prob_metrics(y_te, test_blend),
                "cost_5_to_1": cls_metrics(y_te, test_blend, oof_cost_thr),
                "f1_opt": cls_metrics(y_te, test_blend, oof_f1_thr),
            },
        }
        results[key] = entry
        test_cal_selected[key] = test_blend
        om = entry["oof_selected_metrics"]
        tm = entry["test_selected_metrics"]
        print(f"\n=== {display_name} ===")
        print(
            f"  OOF : PR-AUC={om['pr_auc']:.4f} ROC-AUC={om['roc_auc']:.4f} "
            f"Brier={om['brier']:.4f} ECE={om['ece']:.4f} cost/app={om['cost_5_to_1']['cost_per_applicant']:.4f} (thr={oof_cost_thr:.4f})"
        )
        print(
            f"  TEST: PR-AUC={tm['pr_auc']:.4f} ROC-AUC={tm['roc_auc']:.4f} "
            f"Brier={tm['brier']:.4f} ECE={tm['ece']:.4f} F1@f1={tm['f1_opt']['f1']:.4f} "
            f"cost/app@5:1={tm['cost_5_to_1']['cost_per_applicant']:.4f} size={entry['artifact_size_mb']:.2f}MB"
        )

    # 4. Champion selection STRICTLY on OOF metrics (NEVER X_test!).
    ranked = sorted(
        results.items(),
        key=lambda kv: kv[1]["oof_selected_metrics"]["pr_auc"],
        reverse=True,
    )
    top_key, top_entry = ranked[0]
    xgb_om = results["xgboost"]["oof_selected_metrics"]
    top_om = top_entry["oof_selected_metrics"]

    pr_lift = float(top_om["pr_auc"] - xgb_om["pr_auc"])
    cost_rel_drop = float(
        (xgb_om["cost_5_to_1"]["cost_per_applicant"] - top_om["cost_5_to_1"]["cost_per_applicant"])
        / xgb_om["cost_5_to_1"]["cost_per_applicant"]
    )
    brier_drop = float(xgb_om["brier"] - top_om["brier"])

    beats_gate = (
        top_key != "xgboost"
        and pr_lift >= -0.002
        and (pr_lift >= PR_AUC_GATE or cost_rel_drop >= COST_GATE_PCT or brier_drop >= BRIER_GATE)
    )
    if beats_gate:
        champion_key = top_key
        champion_changed = True
        rationale = (
            f"{top_entry['display_name']} replaced leak_free_xgb_v1 on OOF validation: "
            f"PR-AUC lift={pr_lift:+.4f}, cost reduction={cost_rel_drop*100:+.2f}%, "
            f"Brier drop={brier_drop:+.4f}."
        )
    else:
        champion_key = "xgboost"
        champion_changed = False
        if top_key == "xgboost":
            rationale = (
                "XGBoost (leak_free_xgb_v1, 5-fold Platt) remained #1 on OOF PR-AUC "
                f"({xgb_om['pr_auc']:.4f}) with clean TreeSHAP consistency and small serving footprint."
            )
        else:
            rationale = (
                f"Kept leak_free_xgb_v1 (XGBoost 5-fold Platt): top OOF challenger "
                f"{top_entry['display_name']} did not clear the simplicity gate "
                f"(PR-AUC lift={pr_lift:+.4f} vs >={PR_AUC_GATE}, "
                f"cost drop={cost_rel_drop*100:+.2f}% vs >={COST_GATE_PCT*100:.0f}%, "
                f"Brier drop={brier_drop:+.4f} vs >={BRIER_GATE})."
            )

    print(f"\nCHAMPION DECISION (strictly OOF): {champion_key} (changed={champion_changed})")
    print(f"  {rationale}")

    # 5. Generate plots on held-out X_test.
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plot_keys = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "blend_xgb_lgbm"]
    colors = {
        "logistic_regression": "#8b98a5",
        "random_forest": "#6ca6c1",
        "xgboost": "#c7a468",
        "lightgbm": "#5f9270",
        "blend_xgb_lgbm": "#d4736a",
    }

    # (a) Calibration reliability curve + probability histogram
    fig, (ax_cal, ax_hist) = plt.subplots(
        2, 1, figsize=(8.5, 7.2), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    ax_cal.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    if xgb_uncal_test is not None:
        pt_u, pp_u = calibration_curve(y_te, xgb_uncal_test, n_bins=10, strategy="uniform")
        ax_cal.plot(
            pp_u, pt_u, ":", color="#999999", marker="x", markersize=5,
            label=f"XGBoost uncalibrated (Brier={results['xgboost']['test_uncalibrated_metrics']['brier']:.4f})",
        )
    for k in plot_keys:
        probs_k = test_cal_selected[k]
        pt, pp = calibration_curve(y_te, probs_k, n_bins=10, strategy="uniform")
        lbl = f"{results[k]['display_name']} (Brier={results[k]['test_selected_metrics']['brier']:.4f})"
        ax_cal.plot(pp, pt, "-o", markersize=4.5, color=colors[k], linewidth=1.8, label=lbl)
    ax_cal.set_ylabel("Observed default rate")
    ax_cal.set_title("Reliability Diagram — Held-Out X_test (n=6,482, 10 equal-width bins)", fontsize=11.5)
    ax_cal.legend(fontsize=8.5, loc="upper left")
    ax_cal.grid(alpha=0.25)

    ax_hist.hist(
        test_cal_selected["xgboost"], bins=20, range=(0, 1),
        color="#c7a468", alpha=0.75, edgecolor="#554422",
    )
    ax_hist.set_xlabel("Mean predicted default probability")
    ax_hist.set_ylabel("Count (XGB)")
    ax_hist.grid(alpha=0.2)
    fig.tight_layout()
    cal_path = ASSETS_DIR / "calibration_curve.png"
    fig.savefig(cal_path, dpi=150)
    plt.close(fig)

    # (b) Side-by-side ROC & PR curves on X_test
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.5, 5.0))
    for k in plot_keys:
        probs_k = test_cal_selected[k]
        tm = results[k]["test_selected_metrics"]
        fpr, tpr, _ = roc_curve(y_te, probs_k)
        prec, rec, _ = precision_recall_curve(y_te, probs_k)
        ax_roc.plot(fpr, tpr, color=colors[k], linewidth=1.8, label=f"{results[k]['display_name']} ({tm['roc_auc']:.4f})")
        ax_pr.plot(rec, prec, color=colors[k], linewidth=1.8, label=f"{results[k]['display_name']} ({tm['pr_auc']:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=0.9, label="Chance (0.5000)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve (Held-Out X_test)")
    ax_roc.legend(fontsize=8, loc="lower right")
    ax_roc.grid(alpha=0.25)

    base_rate = float(y_te.mean())
    ax_pr.axhline(base_rate, color="k", linestyle="--", linewidth=0.9, label=f"Baseline ({base_rate:.4f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve (Held-Out X_test)")
    ax_pr.legend(fontsize=8, loc="lower left")
    ax_pr.grid(alpha=0.25)

    fig.tight_layout()
    roc_pr_path = ASSETS_DIR / "model_comparison_roc_pr.png"
    fig.savefig(roc_pr_path, dpi=150)
    plt.close(fig)

    # 6. Persist strict JSON into metrics.json["model_comparison"].
    metrics["model_comparison"] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "packages": {
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "python": sys.version,
        },
        "selection_protocol": {
            "selected_on": "OOF 5-fold StratifiedKFold(shuffle=True, random_state=42) on X_train ONLY",
            "test_used_only_for": "unbiased final reporting and plots",
            "primary_metric": "oof_pr_auc",
            "calibrator_rule": f"lowest OOF Brier; prefer sigmoid over isotonic if gap < {SIGMOID_TIE_TOL}",
            "simplicity_gate": {
                "min_pr_auc_lift": PR_AUC_GATE,
                "min_cost_reduction_pct": COST_GATE_PCT * 100,
                "min_brier_drop": BRIER_GATE,
            },
            "cost_assumption": {"cost_fn": COST_FN, "cost_fp": COST_FP, "label": "illustrative"},
        },
        "oof_ranking_by_pr_auc": [k for k, _ in ranked],
        "champion": {
            "key": champion_key,
            "display_name": results[champion_key]["display_name"],
            "selected_calibrator": results[champion_key]["selected_calibrator"],
            "replaced_existing_bundle": champion_changed,
            "rationale": rationale,
            "pr_auc_lift_vs_xgb": pr_lift,
            "cost_reduction_pct_vs_xgb": cost_rel_drop * 100.0,
            "brier_drop_vs_xgb": brier_drop,
        },
        "models": results,
        "plots": {
            "calibration_curve": str(cal_path.relative_to(ROOT)),
            "roc_pr_curve": str(roc_pr_path.relative_to(ROOT)),
        },
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved strict JSON to metrics.json['model_comparison'] and plots to assets/.")


if __name__ == "__main__":
    main()
