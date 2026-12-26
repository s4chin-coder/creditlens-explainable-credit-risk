"""Consistency tests verifying TreeSHAP matches the exact 5 deployed XGBoost folds."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from explain import BUNDLE_PATH, EnsembledTreeShapExplainer
from features import RAW_LEAK_FREE_FEATURES

SAMPLE_ROWS = [
    {
        "person_age": 30,
        "person_income": 60000.0,
        "person_home_ownership": "RENT",
        "person_emp_length": 5.0,
        "loan_intent": "PERSONAL",
        "loan_amnt": 10000.0,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 6,
    },
    {
        "person_age": 26,
        "person_income": 32000.0,
        "person_home_ownership": "RENT",
        "person_emp_length": None,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_amnt": 18000.0,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 4,
    },
    {
        "person_age": 42,
        "person_income": 120000.0,
        "person_home_ownership": "OWN",
        "person_emp_length": 12.0,
        "loan_intent": "VENTURE",
        "loan_amnt": 8000.0,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 14,
    },
]


def test_explainer_wraps_exact_deployed_fold_estimators():
    bundle = joblib.load(BUNDLE_PATH)
    model = bundle["model"]
    explainer = EnsembledTreeShapExplainer(model)

    assert explainer.n_folds == 5
    for k in range(explainer.n_folds):
        assert explainer.folds[k] is model.calibrated_classifiers_[k]
        assert (
            explainer.folds[k].estimator.named_steps["clf"]
            is model.calibrated_classifiers_[k].estimator.named_steps["clf"]
        )


def test_treeshap_matches_pred_contribs_and_additivity():
    bundle = joblib.load(BUNDLE_PATH)
    model = bundle["model"]
    explainer = EnsembledTreeShapExplainer(model)

    X_df = pd.DataFrame(SAMPLE_ROWS)[RAW_LEAK_FREE_FEATURES]
    batch = explainer.explain_batch(X_df)

    # Ensemble mean additivity in raw log-odds margin space
    mean_err = float(
        np.max(np.abs((batch["mean_base"] + batch["mean_shap"].sum(axis=1)) - batch["mean_margin"]))
    )
    assert mean_err < 1e-4

    # Per-fold equivalence vs native xgb.Booster.predict(pred_contribs=True)
    for k in range(explainer.n_folds):
        clf_k = explainer.folds[k].estimator.named_steps["clf"]
        dm = xgb.DMatrix(batch["fold_Xt"][k])
        contribs = clf_k.get_booster().predict(dm, pred_contribs=True)
        shap_err = float(np.max(np.abs(batch["fold_shap"][k] - contribs[:, :-1])))
        bias_err = float(np.max(np.abs(batch["fold_base"][k] - contribs[:, -1])))
        assert shap_err < 1e-5
        assert bias_err < 1e-5

    # Exact 2-step Platt link matches model.predict_proba()
    deployed_probs = model.predict_proba(X_df)[:, 1]
    assert float(np.max(np.abs(batch["mean_p_cal"] - deployed_probs))) < 1e-6


def test_explain_one_aggregated_additivity():
    bundle = joblib.load(BUNDLE_PATH)
    explainer = EnsembledTreeShapExplainer(bundle["model"])

    for row in SAMPLE_ROWS:
        exp = explainer.explain_one(row, top_k=8)
        assert exp["total_features"] == 9
        assert len(exp["feature_shap_map"]) == 9
        assert len(exp["top_reasons"]) == 8
        reconstructed = exp["base_value"] + exp["sum_top_reasons"] + exp["remaining_shap_sum"]
        assert abs(reconstructed - exp["explained_output"]) < 1e-4
