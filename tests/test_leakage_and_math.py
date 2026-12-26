"""Leakage guardrails, cost/Bayes threshold math, and metrics.json integrity tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from explain import BUNDLE_PATH
from features import LEAKAGE_FEATURES, RAW_LEAK_FREE_FEATURES, add_derived_features
from train import compute_metrics, find_cost_threshold

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "metrics.json"
SYNC_SCRIPT = ROOT / "scripts" / "verify_metrics_sync.py"
FORBIDDEN_LEAK_COLS = set(LEAKAGE_FEATURES) | {"loan_percent_income"}


def test_leak_free_feature_lists_exclude_leaked_and_raw_ratio_columns():
    assert FORBIDDEN_LEAK_COLS.isdisjoint(RAW_LEAK_FREE_FEATURES)
    assert len(RAW_LEAK_FREE_FEATURES) == 8


def test_bundle_metadata_excludes_leaked_columns():
    bundle = joblib.load(BUNDLE_PATH)
    assert FORBIDDEN_LEAK_COLS.isdisjoint(bundle["raw_features"])
    for fname in bundle["transformed_features"]:
        assert not fname.startswith("loan_grade_")
        assert "loan_int_rate" not in fname
        assert "loan_percent_income" not in fname
    assert bundle["feature_set"] == "leak_free_v1"
    assert bundle["model_version"] == "leak_free_xgb_v1"


def test_add_derived_features_computes_exact_ratio_and_drops_raw():
    df = pd.DataFrame(
        {
            "person_income": [60000.0, 54400.0],
            "loan_amnt": [10000.0, 35000.0],
            "loan_percent_income": [0.17, 0.55],
        }
    )
    out = add_derived_features(df)
    assert "loan_percent_income" not in out.columns
    assert np.isclose(out["loan_to_income"].iloc[0], 10000.0 / 60000.0)
    assert np.isclose(out["loan_to_income"].iloc[1], 35000.0 / 54400.0)


def test_bayes_and_cost_calculation_edge_cases():
    # Theoretical Bayes threshold t* = C_FP / (C_FP + C_FN)
    assert np.isclose(1.0 / (1.0 + 1.0), 0.5)
    assert np.isclose(1.0 / (1.0 + 5.0), 1.0 / 6.0)

    y_true = np.array([0, 0, 1, 1])
    # All correct at thr=0.5 -> zero cost
    perfect = compute_metrics(y_true, np.array([0.1, 0.2, 0.8, 0.9]), threshold=0.5, cost_fn=5.0, cost_fp=1.0)
    assert perfect["total_cost"] == 0.0

    # Single FN costs 5.0
    one_fn = compute_metrics(y_true, np.array([0.1, 0.2, 0.2, 0.9]), threshold=0.5, cost_fn=5.0, cost_fp=1.0)
    assert one_fn["confusion_matrix"]["fn"] == 1
    assert one_fn["total_cost"] == 5.0

    # Single FP costs 1.0
    one_fp = compute_metrics(y_true, np.array([0.1, 0.8, 0.8, 0.9]), threshold=0.5, cost_fn=5.0, cost_fp=1.0)
    assert one_fp["confusion_matrix"]["fp"] == 1
    assert one_fp["total_cost"] == 1.0

    # Well-calibrated synthetic probabilities recover ~1/6 for 5:1 cost
    rng = np.random.default_rng(42)
    probs = np.linspace(0.01, 0.99, 2000)
    y_syn = (rng.random(len(probs)) < probs).astype(int)
    t_opt, _ = find_cost_threshold(y_syn, probs, cost_fn=5.0, cost_fp=1.0)
    assert 0.12 <= t_opt <= 0.22


def test_metrics_json_is_strict_and_contains_required_phases():
    def reject_nan(tok: str):
        raise AssertionError(f"Non-strict JSON constant found: {tok}")

    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"), parse_constant=reject_nan)
    for section in (
        "fix_a_leakage_benchmark",
        "fix_b_threshold_optimization",
        "fairness",
        "model_comparison",
    ):
        assert section in data, f"Missing required section: {section}"


def test_readme_metrics_sync_script_passes():
    res = subprocess.run(
        [sys.executable, str(SYNC_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"verify_metrics_sync.py failed:\n{res.stdout}\n{res.stderr}"
