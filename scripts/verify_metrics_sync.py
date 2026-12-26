"""Verify that key metrics cited in README.md match metrics.json exactly.

Exit code 0 = all checks passed.
Non-zero exit code = prints exact mismatches found.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "metrics.json"
README_PATH = ROOT / "README.md"


def main() -> int:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")

    ds = metrics["data_summary"]
    clean = ds["cleaning_audit"]
    fa = metrics["fix_a_leakage_benchmark"]
    fb = metrics["fix_b_threshold_optimization"]
    full_xgb = fa["full_xgboost_calibrated"]
    lf_xgb = fa["leak_free_xgboost_calibrated"]
    lf_lr = fa["leak_free_logistic_regression"]
    full_lr = fa["full_logistic_regression"]
    th = fb["thresholds_on_test"]

    expected_tokens = [
        ("raw rows", f"{clean['raw_rows']:,}"),
        ("cleaned rows", f"{clean['cleaned_rows']:,}"),
        ("dropped rows", f"{clean['total_dropped']}"),
        ("default rate (%)", f"{clean['default_rate'] * 100:.2f}%"),
        ("full LR ROC-AUC", f"{full_lr['roc_auc']:.4f}"),
        ("full LR PR-AUC", f"{full_lr['pr_auc']:.4f}"),
        ("full LR F1", f"{full_lr['f1']:.4f}"),
        ("full XGB ROC-AUC", f"{full_xgb['roc_auc']:.4f}"),
        ("full XGB PR-AUC", f"{full_xgb['pr_auc']:.4f}"),
        ("full XGB F1", f"{full_xgb['f1']:.4f}"),
        ("full XGB Brier", f"{full_xgb['brier']:.4f}"),
        ("leak-free LR ROC-AUC", f"{lf_lr['roc_auc']:.4f}"),
        ("leak-free LR PR-AUC", f"{lf_lr['pr_auc']:.4f}"),
        ("leak-free LR F1", f"{lf_lr['f1']:.4f}"),
        ("leak-free XGB ROC-AUC", f"{lf_xgb['roc_auc']:.4f}"),
        ("leak-free XGB PR-AUC", f"{lf_xgb['pr_auc']:.4f}"),
        ("leak-free XGB F1", f"{lf_xgb['f1']:.4f}"),
        ("leak-free XGB Brier", f"{lf_xgb['brier']:.4f}"),
        ("Bayes threshold", f"{fb['theoretical_bayes_threshold']:.4f}"),
        ("OOF cost threshold 5:1", f"{fb['oof_empirical_cost_threshold']:.4f}"),
        ("OOF F1 threshold", f"{fb['oof_f1_threshold']:.4f}"),
        ("default 0.50 test cost", f"{th['default_0_50']['total_cost']:.1f}"),
        ("F1 test cost", f"{th['f1_optimal_oof']['total_cost']:.1f}"),
        ("cost 5:1 test cost", f"{th['cost_optimal_5_to_1_oof']['total_cost']:.1f}"),
        ("cost 5:1 test recall", f"{th['cost_optimal_5_to_1_oof']['recall']:.4f}"),
        ("cost 5:1 test precision", f"{th['cost_optimal_5_to_1_oof']['precision']:.4f}"),
    ]

    # Phase 4 fairness checks (when present in metrics.json)
    fair = metrics.get("fairness")
    if fair:
        cb = fair["strategies"]["cost_based"]
        age_ns = cb["age"]["disparity_non_sparse"]
        age_all = cb["age"]["disparity_all_groups"]
        inc_all = cb["income"]["disparity_all_groups"]
        f1_age_ns = fair["strategies"]["f1"]["age"]["disparity_non_sparse"]
        f1_inc_all = fair["strategies"]["f1"]["income"]["disparity_all_groups"]
        expected_tokens.extend([
            ("fairness test rows", f"{fair['test_rows']:,}"),
            ("fairness age non-sparse DP diff", f"{age_ns['demographic_parity_diff']:.4f}"),
            ("fairness age non-sparse approval DI", f"{age_ns['disparate_impact_approval_ratio']:.4f}"),
            ("fairness age non-sparse TPR gap", f"{age_ns['equal_opportunity_tpr_gap']:.4f}"),
            ("fairness age non-sparse FPR gap", f"{age_ns['equalized_odds_fpr_gap']:.4f}"),
            ("fairness age all-group approval DI", f"{age_all['disparate_impact_approval_ratio']:.4f}"),
            ("fairness age all-group TPR gap", f"{age_all['equal_opportunity_tpr_gap']:.4f}"),
            ("fairness income DP diff", f"{inc_all['demographic_parity_diff']:.4f}"),
            ("fairness income approval DI", f"{inc_all['disparate_impact_approval_ratio']:.4f}"),
            ("fairness income flagged DI", f"{inc_all['disparate_impact_flagged_ratio']:.4f}"),
            ("fairness income TPR gap", f"{inc_all['equal_opportunity_tpr_gap']:.4f}"),
            ("fairness income FPR gap", f"{inc_all['equalized_odds_fpr_gap']:.4f}"),
            ("fairness income max |cal gap|", f"{inc_all['max_abs_calibration_gap']:.4f}"),
            ("fairness f1 age non-sparse approval DI", f"{f1_age_ns['disparate_impact_approval_ratio']:.4f}"),
            ("fairness f1 income approval DI", f"{f1_inc_all['disparate_impact_approval_ratio']:.4f}"),
        ])

    # Phase 6 model comparison checks (when present in metrics.json)
    mc = metrics.get("model_comparison")
    if mc:
        ms = mc["models"]
        champ = mc["champion"]
        expected_tokens.extend([
            ("mc LR OOF PR-AUC", f"{ms['logistic_regression']['oof_selected_metrics']['pr_auc']:.4f}"),
            ("mc RF OOF PR-AUC", f"{ms['random_forest']['oof_selected_metrics']['pr_auc']:.4f}"),
            ("mc RF size MB", f"{ms['random_forest']['artifact_size_mb']:.2f} MB"),
            ("mc XGB OOF PR-AUC", f"{ms['xgboost']['oof_selected_metrics']['pr_auc']:.4f}"),
            ("mc XGB TEST PR-AUC", f"{ms['xgboost']['test_selected_metrics']['pr_auc']:.4f}"),
            ("mc XGB TEST Brier", f"{ms['xgboost']['test_selected_metrics']['brier']:.4f}"),
            ("mc LGBM OOF PR-AUC", f"{ms['lightgbm']['oof_selected_metrics']['pr_auc']:.4f}"),
            ("mc LGBM TEST PR-AUC", f"{ms['lightgbm']['test_selected_metrics']['pr_auc']:.4f}"),
            ("mc LGBM TEST Brier", f"{ms['lightgbm']['test_selected_metrics']['brier']:.4f}"),
            ("mc Blend OOF PR-AUC", f"{ms['blend_xgb_lgbm']['oof_selected_metrics']['pr_auc']:.4f}"),
            ("mc Blend TEST PR-AUC", f"{ms['blend_xgb_lgbm']['test_selected_metrics']['pr_auc']:.4f}"),
            ("mc RefBlend OOF PR-AUC", f"{ms['blend_lr_xgb']['oof_selected_metrics']['pr_auc']:.4f}"),
            ("mc champion PR-AUC lift", f"{champ['pr_auc_lift_vs_xgb']:+.4f}"),
        ])

    missing = []
    for label, token in expected_tokens:
        if token not in readme:
            missing.append((label, token))

    if missing:
        print("METRICS SYNC FAILED — missing or mismatched values in README.md:")
        for label, token in missing:
            print(f"  - {label}: expected exact string `{token}`")
        return 1

    print(f"METRICS SYNC OK — verified {len(expected_tokens)} exact values between metrics.json and README.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
