"""Shared feature definitions, data cleaning, and preprocessing helpers.

Used by training (train.py) and, starting in Phase 2, by serving (main.py) so
training and inference share identical feature engineering and validation rules.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET_COL = "loan_status"

# Removed from the production leak-free model because they are lender-assigned
# underwriting outputs / target proxies unavailable before credit scoring.
LEAKAGE_FEATURES = ["loan_grade", "loan_int_rate"]

# 8 raw application-time features kept for the leak-free production model.
# Note: cb_person_default_on_file is retained as a legitimate bureau history
# feature; in this Kaggle dataset grades A and B have 0 rows with value "Y"
# (documented synthetic quirk).
RAW_LEAK_FREE_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "cb_person_cred_hist_length",
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]

# Raw columns used in the Fix A leakage benchmark (adds only loan_grade and
# loan_int_rate; raw loan_percent_income is omitted from BOTH so Fix A isolates
# only underwriting leakage using the same derived loan_to_income ratio).
FULL_BENCHMARK_RAW_FEATURES = RAW_LEAK_FREE_FEATURES + LEAKAGE_FEATURES

# Derived inside the pipeline to eliminate train/serve skew and rounding drift.
DERIVED_FEATURES = ["loan_to_income"]

NUMERIC_LEAK_FREE_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "cb_person_cred_hist_length",
    "loan_to_income",
]
CATEGORICAL_LEAK_FREE_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]

NUMERIC_FULL_FEATURES = NUMERIC_LEAK_FREE_FEATURES + ["loan_int_rate"]
CATEGORICAL_FULL_FEATURES = CATEGORICAL_LEAK_FREE_FEATURES + ["loan_grade"]
FULL_BENCHMARK_FEATURES = NUMERIC_FULL_FEATURES + CATEGORICAL_FULL_FEATURES

# Validation bounds shared across cleaning and future API validation.
MIN_AGE = 18
MAX_AGE = 100
MAX_EMP_LENGTH = 60
MIN_WORK_AGE = 14


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw loan rows and return (cleaned_df, audit_report)."""
    raw_rows = int(len(df))
    audit: dict = {"raw_rows": raw_rows, "drops": {}, "after": {}}

    # Informational checks on raw data before dropping.
    raw_ratio = df["loan_amnt"] / df["person_income"]
    ratio_diff = (df["loan_percent_income"] - raw_ratio).abs() if "loan_percent_income" in df.columns else None

    # 1. Exact duplicate rows.
    cur = df.drop_duplicates().copy()
    audit["drops"]["exact_duplicates"] = int(raw_rows - len(cur))
    audit["after"]["exact_duplicates"] = int(len(cur))

    # 2. Impossible age.
    prev = len(cur)
    cur = cur[cur["person_age"].between(MIN_AGE, MAX_AGE)]
    audit["drops"]["invalid_age"] = int(prev - len(cur))
    audit["after"]["invalid_age"] = int(len(cur))

    # 3. Impossible employment length (KEEP NaN values; impute in pipeline).
    prev = len(cur)
    emp = cur["person_emp_length"]
    valid_emp = emp.isna() | (
        (emp >= 0) & (emp <= MAX_EMP_LENGTH) & (emp <= cur["person_age"] - MIN_WORK_AGE)
    )
    cur = cur[valid_emp]
    audit["drops"]["invalid_emp_length"] = int(prev - len(cur))
    audit["after"]["invalid_emp_length"] = int(len(cur))

    # 4. Non-positive income.
    prev = len(cur)
    cur = cur[cur["person_income"] > 0]
    audit["drops"]["non_positive_income"] = int(prev - len(cur))
    audit["after"]["non_positive_income"] = int(len(cur))

    # 5. Non-positive loan amount.
    prev = len(cur)
    cur = cur[cur["loan_amnt"] > 0]
    audit["drops"]["non_positive_loan_amnt"] = int(prev - len(cur))
    audit["after"]["non_positive_loan_amnt"] = int(len(cur))

    audit["cleaned_rows"] = int(len(cur))
    audit["total_dropped"] = int(raw_rows - len(cur))
    audit["default_count"] = int(cur[TARGET_COL].sum())
    audit["repaid_count"] = int((cur[TARGET_COL] == 0).sum())
    audit["default_rate"] = float(cur[TARGET_COL].mean())

    # Documented quirks kept (not dropped).
    emp_na = cur["person_emp_length"].isna()
    audit["notes"] = {
        "emp_length_missing_count": int(emp_na.sum()),
        "emp_length_missing_default_rate": float(cur.loc[emp_na, TARGET_COL].mean()) if emp_na.any() else None,
        "emp_length_present_default_rate": float(cur.loc[~emp_na, TARGET_COL].mean()) if (~emp_na).any() else None,
        "loan_int_rate_missing_count": int(cur["loan_int_rate"].isna().sum()) if "loan_int_rate" in cur.columns else 0,
        "cred_hist_gt_age_minus_18_kept": int((cur["cb_person_cred_hist_length"] > cur["person_age"] - 18).sum()),
        "cred_hist_gt_age_minus_14_kept": int((cur["cb_person_cred_hist_length"] > cur["person_age"] - 14).sum()),
        "grade_AB_default_on_file_Y": int(
            ((cur["loan_grade"].isin(["A", "B"])) & (cur["cb_person_default_on_file"] == "Y")).sum()
        )
        if "loan_grade" in cur.columns
        else None,
        "raw_loan_percent_income_diff_gt_001": int((ratio_diff > 0.01).sum()) if ratio_diff is not None else None,
        "raw_loan_percent_income_max_abs_diff": float(ratio_diff.max()) if ratio_diff is not None else None,
    }
    return cur.reset_index(drop=True), audit


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact loan_to_income inside the pipeline and drop raw loan_percent_income."""
    out = df.copy()
    out["loan_to_income"] = out["loan_amnt"] / out["person_income"]
    if "loan_percent_income" in out.columns:
        out = out.drop(columns=["loan_percent_income"])
    return out


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build ColumnTransformer with median imputation + missing indicator for numerics.

    Note: SimpleImputer(add_indicator=True) creates a binary flag column only for
    numeric columns that contain NaN during fit (here: person_emp_length, and
    loan_int_rate in the full benchmark).
    """
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_features),
            ("cat", Pipeline(cat_steps), categorical_features),
        ],
        verbose_feature_names_out=True,
    )


def build_pipeline(
    estimator: object,
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = False,
) -> Pipeline:
    """Full sklearn Pipeline: derived feature -> preprocessing -> estimator."""
    return Pipeline(
        steps=[
            ("derive", FunctionTransformer(add_derived_features, validate=False)),
            ("pre", build_preprocessor(numeric_features, categorical_features, scale_numeric=scale_numeric)),
            ("clf", estimator),
        ]
    )


def clean_feature_names(raw_names: list[str] | object) -> list[str]:
    """Strip ColumnTransformer prefixes for human-readable reporting."""
    return [str(name).split("__", 1)[-1] for name in raw_names]
