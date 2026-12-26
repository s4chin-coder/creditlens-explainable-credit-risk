<div align="center">

# CreditLens — Explainable Credit Risk Assessment

**Leak-free application-time default risk scoring with 5-fold Platt calibration, consistent TreeSHAP explanations, interactive What-If sensitivity, fairness auditing, and FastAPI serving.**

[![CreditLens CI](https://github.com/s4chin-coder/creditlens-explainable-credit-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/s4chin-coder/creditlens-explainable-credit-risk/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI 0.115.0](https://img.shields.io/badge/FastAPI-0.115.0-009688?logo=fastapi&logoColor=white)
![XGBoost 3.4.1](https://img.shields.io/badge/XGBoost-3.4.1-EB5B26)
![SHAP 0.54.1](https://img.shields.io/badge/SHAP-0.54.1-1D4ED8)
![pytest 9.2.0](https://img.shields.io/badge/pytest-9.2.0-0A9EDC?logo=pytest&logoColor=white)

[Highlights](#highlights) · [Architecture](#architecture) · [ML Results](#ml-results) · [API](#api-reference) · [Quick Start](#quick-start) · [Deployment](#deployment)

</div>

---

## At a Glance

| Dataset | Deployed Champion | Leak-Free Metrics (`X_test`) | Explainability | Tests | Status |
|---|---|---|---|---|---|
| `32,409` cleaned USD loans *(Kaggle Credit Risk Dataset)* | `leak_free_xgb_v1` *(5-fold Platt XGBoost)* | `ROC-AUC 0.9096` · `PR-AUC 0.8244` · `Cost/App 0.3445` *(5:1)* | 5-fold TreeSHAP *(`0.0` diff vs `pred_contribs=True`)* | `10` offline tests passing | Local & Docker ready · Render Blueprint included *(live deploy pending)* |

> **Exact deployed model:** 5-fold `CalibratedClassifierCV(method="sigmoid")` over `XGBClassifier` (`artifacts/model_bundle.pkl`). Logistic Regression is a **standalone baseline** — it is **not** ensembled with XGBoost.

---

## Highlights

Why this project goes beyond a typical Kaggle credit-risk tutorial:

- **Caught & quantified target leakage:** Removed lender-assigned `loan_grade` and `loan_int_rate` (unavailable at application time), dropping inflated XGBoost `PR-AUC` from `0.9104` to honest `0.8244` (`+0.0860` leakage gap isolated on identical splits and frozen hyperparameters).
- **Replaced symmetric F1 with cost-sensitive Bayes thresholding:** Optimizes an illustrative `5:1` (`COST_FN=5.0`, `COST_FP=1.0`) threshold strictly out-of-fold (`0.1660` vs theoretical Bayes `1/6 = 0.1667`), cutting held-out test cost from `2743.0` (`0.50`) to `2233.0`.
- **Fixed model–explanation mismatch:** Replaced tutorial plots from an unsaved model with `artifacts/model_bundle.pkl` and exact 5-fold averaged TreeSHAP verified bit-for-bit against native `xgb.Booster.predict(pred_contribs=True)` (`max abs err = 0.0`).
- **Built an interactive What-If workbench:** Plain HTML/CSS/JS UI with `300 ms` debounced `AbortController` requests, server-side derived `loan_to_income`, live policy-flip demos, and exact `feature_shap_map` delta badges.
- **Audited fairness across Age & Income:** Diagnostic-only audit reporting both approval-rate and flagged-rate Disparate Impact, `n < 50` low-sample guardrails, group calibration gaps, and the Chouldechova trade-off.
- **Selected champion strictly out-of-fold:** Benchmarked 5 model families plus blends on shared 5-fold CV (never `X_test`), weighing `OOF PR-AUC`, `Brier`, calibration smoothness, latency, and artifact size against Render's `512 MB` free-tier limit.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Reproducible Pipeline"]
        CSV["credit_risk_dataset.csv"] --> FEAT["features.py (Cleaning + Derived LTI)"]
        FEAT --> TRAIN["train.py (5-Fold Platt XGBoost)"]
        FEAT --> CMP["compare_models.py (5 Models + Calibration)"]
        FEAT --> FAIR["fairness.py (Age & Income Audit)"]
        TRAIN --> EXP["explain.py (Bundle + 5-Fold TreeSHAP)"]
    end

    subgraph Artifacts["Versioned Artifacts"]
        BUNDLE["artifacts/model_bundle.pkl"]
        METRICS["metrics.json"]
        PLOTS["assets/*.png & static/plots/*.png"]
    end

    subgraph Runtime["FastAPI Serving Runtime (main.py)"]
        API["FastAPI Lifespan Loader"] --> ROUTES["/predict · /api/overview · /api/fairness · /api/history · /health"]
        ROUTES --> DB["db.py (Built-in sqlite3, Zero PII)"]
        ROUTES --> UI["CreditLens Web UI (Plain HTML/CSS/JS)"]
    end

    EXP --> BUNDLE
    TRAIN --> METRICS
    CMP --> METRICS
    FAIR --> METRICS
    EXP --> PLOTS
    CMP --> PLOTS
    BUNDLE --> API
    METRICS --> API
    PLOTS --> UI
```

---

## Workbench Features

| Feature | What It Does |
|---|---|
| **Assessment & Live TreeSHAP** | Scores 8 leak-free application fields via `POST /predict`, renders an animated semicircular risk gauge with active threshold tick, and displays a centered-axis diverging bar chart in mean 5-fold raw log-odds space. |
| **5 Live Benchmark Scenarios** | One-click preview cases (`Prime Low-Risk`, `Borderline Policy Flip`, `Missing Employment Length`, `High LTI Cliff`, `High-Risk Prior Default`) scored live in preview mode (`is_what_if=true`) without cluttering History. |
| **What-If Simulator** | Live sliders and inputs backed by the exact `/predict` endpoint (`300 ms` debounce + `AbortController`), comparing Baseline vs Scenario probability, decision flips, server-computed LTI, and per-feature SHAP `Δ` deltas. |
| **Fairness Audit** | Dynamic Age & Income tables pulled from `GET /api/fairness` with `Cost-based 5:1` / `F1-optimal` toggle, dual DI KPIs, sparse-group badges (`n < 50`), and calibration-gap indicators. |
| **Model Insights** | Dynamic leakage removal card, threshold policy table, 5-model benchmark table, and zoomable plots (`calibration_curve.png`, `model_comparison_roc_pr.png`, `shap_summary.png`) served from `static/plots/`. |
| **Prediction History (`/history`)** | Zero-PII `sqlite3` audit log with KPI strip, filter dropdowns (`decision`, `strategy`, `source`), pagination, and expandable drawers containing saved inputs, metadata, and SHAP snapshot bars. |
| **Print Credit Memo** | `@media print` stylesheet turns any scored decision into a clean single-page credit memo while hiding navigation, form chrome, and secondary tabs. |

---

## ML Results

### Dataset, Cleaning & Data Quirks

Kaggle "Credit Risk Dataset" (`credit_risk_dataset.csv`, amounts in USD):

- **Raw → cleaned rows:** `32,581` → `32,409` (`172` dropped: `165` exact duplicates, `5` ages outside `18–100`, `2` employment lengths `> min(60, age - 14)`, `0` non-positive income, `0` non-positive loan amount)
- **Target (`loan_status`):** `7,088` defaults / `25,321` repaid (`21.87%` default rate)
- **Split:** `80/20` stratified (`train = 25,927` with `5,670` defaults; `test = 6,482` with `1,418` defaults; `seed = 42`)
- **Documented data quirks (kept transparently):**
  - **Missing `person_emp_length` (`887` cleaned rows):** imputed with `SimpleImputer(strategy="median", add_indicator=True)`. Missingness itself is predictive — **`31.68%` default rate** vs **`21.59%`** when reported.
  - **Raw `loan_percent_income` drift:** `388` raw rows differ from `loan_amnt / person_income` by `> 0.01` (max diff `0.0934`). Dropped and replaced inside the pipeline by exact `loan_to_income = loan_amnt / person_income`.
  - **`cb_person_default_on_file` synthetic quirk:** grades `A` and `B` have `0` rows with `"Y"` (`grade_AB_default_on_file_Y = 0`).
  - **`cb_person_cred_hist_length > person_age - 18`:** `773` cleaned rows (down from `781` raw: `-7` duplicates, `-1` invalid employment length); `0` exceed `person_age - 14`.

### Target Leakage Audit (Full vs Leak-Free, Held-Out `X_test`)

`loan_grade` and `loan_int_rate` are lender-assigned underwriting outputs unavailable before scoring (grade `G` defaults `98.44%` of the time; `6` of the full model's top `10` gain features were leaked grade/rate columns).

| Model | Feature Set | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 | Threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression *(baseline)* | Full (`grade` + `int_rate`) | `0.8746` | `0.7121` | `0.1378` | `0.5433` | `0.7828` | `0.6414` | `0.5000` |
| Logistic Regression *(baseline)* | **Leak-free** | `0.8122` | `0.6223` | `0.1711` | `0.4494` | `0.7045` | `0.5488` | `0.5000` |
| XGBoost 5-fold Platt | Full (`grade` + `int_rate`) | `0.9517` | `0.9104` | `0.0518` | `0.9655` | `0.7496` | `0.8440` | `0.6605` *(OOF F1)* |
| **XGBoost 5-fold Platt** | **Leak-free (deployed)** | **`0.9096`** | **`0.8244`** | **`0.0831`** | `0.7627` | `0.6685` | `0.7125` | `0.4273` *(OOF F1)* |

**Leakage inflation removed (Full − Leak-Free, XGB):** `ROC-AUC +0.0422`, `PR-AUC +0.0860`, `F1 +0.1315`, `Brier -0.0314`.

### Cost-Based Threshold Optimization (Leak-Free XGBoost)

> **Illustrative assumption:** `COST_FN = 5.0` (approving a defaulter) and `COST_FP = 1.0` (rejecting a good applicant). This is a configurable educational business assumption, **not** real lender LGD or P&L.

Thresholds are selected strictly on **out-of-fold (OOF) Platt-calibrated probabilities** from `X_train` (single shared `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` — zero test leakage):

- **Theoretical Bayes cutoff:** $t^* = \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{1}{6} = \mathbf{0.1667}$
- **Empirical OOF cost-optimal cutoff:** **`0.1660`** (gap `-0.0007`, confirming tight calibration)

| Strategy | Threshold | Precision | Recall | F1 | Total Cost | Cost / App | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---|
| Default `0.50` | `0.5000` | `0.8141` | `0.6425` | `0.7182` | `2743.0` | `0.4232` | `4856 / 208 / 507 / 911` |
| F1-optimal (OOF) | `0.4273` | `0.7627` | `0.6685` | `0.7125` | `2645.0` | `0.4081` | `4769 / 295 / 470 / 948` |
| **Cost-optimal 5:1 (OOF, default)** | **`0.1660`** | **`0.5462`** | **`0.8216`** | `0.6562` | **`2233.0`** | **`0.3445`** | `4096 / 968 / 253 / 1165` |
| Bayes theoretical `1/6` | `0.1667` | `0.5472` | `0.8216` | `0.6569` | `2229.0` | `0.3439` | `4100 / 964 / 253 / 1165` |

<details>
<summary><strong>Cost-Ratio Sensitivity Table (3:1, 5:1, 10:1 — OOF-chosen, X_test-evaluated)</strong></summary>

| Ratio (FN:FP) | Bayes $t^*$ | OOF Threshold | Precision | Recall | F1 | Total Cost | Cost / App |
|---|---:|---:|---:|---:|---:|---:|---:|
| `3:1` | `0.2500` | `0.2600` | `0.6384` | `0.7595` | `0.6937` | `1633.0` | `0.2519` |
| `5:1` | `0.1667` | `0.1660` | `0.5462` | `0.8216` | `0.6562` | `2233.0` | `0.3445` |
| `10:1` | `0.0909` | `0.0670` | `0.4013` | `0.9323` | `0.5611` | `2932.0` | `0.4523` |

</details>

### Model Comparison & Calibration (5 Families + Blends)

Five leak-free candidates (+ `50/50 LR + XGB` reference blend) were benchmarked on the exact Phase 1 split (`X_train=25,927`, `X_test=6,482`) and shared 5-fold CV. Calibrators, fixed `50/50` blend weights, thresholds, and the champion decision were chosen **strictly on OOF validation** — `X_test` was evaluated once for unbiased reporting.

- **Champion kept (`leak_free_xgb_v1`, 5-fold Platt XGBoost):** Top OOF challenger `Blend 50/50 (XGB + LGBM)` did not clear the pre-registered simplicity gate (`PR-AUC lift = +0.0044` vs `>= 0.005`, `cost drop = +1.19%` vs `>= 2%`, `Brier drop = +0.0006` vs `>= 0.002`) while nearly doubling artifact size (`16.03 MB`) and latency (`203.1 ms`).
- **Why keep Platt over Isotonic (strictly OOF):** Isotonic lowered OOF Brier (`0.0854 → 0.0833`) and ECE (`0.0281 → 0.0035`), but piecewise-constant plateaus reduced OOF `PR-AUC` (`0.8156 → 0.8119`) and slightly raised OOF `5:1` cost/app (Phase 1 Platt `0.3499` vs Isotonic `0.3507`). Platt preserves a smooth, strictly monotonic link compatible with our exact TreeSHAP contract.
- **Deployment trade-offs:** Random Forest (`487.50 MB`, `1087.0 ms`) would exhaust Render's `512 MB` RAM limit; `lightgbm==4.7.0` stays in `requirements-train.txt` (`5.5×` faster training at `5.5s` vs `30.3s`, but trailed XGBoost on OOF `PR-AUC`: `0.8112` vs `0.8119`); weak linear LR degrades the `50/50 LR + XGB` blend (`OOF PR-AUC 0.7845`, `ECE 0.0327`).

<details>
<summary><strong>Full OOF Calibration Table (Uncalibrated vs Platt vs Isotonic) &amp; 5-Model Benchmark</strong></summary>

#### OOF Calibration Comparison (`X_train`, cross-fitted on other 4 folds)

| Base Model | Uncal Brier / ECE | Platt Brier / ECE | Isotonic Brier / ECE | Selected (OOF Brier) |
|---|---:|---:|---:|---|
| Logistic Regression | `0.1724` / `0.1983` | `0.1255` / `0.0326` | `0.1232` / `0.0028` | `isotonic` |
| Random Forest | `0.0996` / `0.0741` | `0.0931` / `0.0195` | `0.0919` / `0.0027` | `isotonic` |
| XGBoost *(frozen Phase 1)* | `0.1022` / `0.1131` | `0.0854` / `0.0281` | `0.0833` / `0.0035` | `isotonic` *(kept Platt in prod — see above)* |
| LightGBM | `0.1032` / `0.1118` | `0.0859` / `0.0312` | `0.0833` / `0.0030` | `isotonic` |

#### Full Comparison — OOF Validation vs Held-Out `X_test`

| Model | OOF PR-AUC | OOF ROC-AUC | OOF Brier | OOF Cost/App | Test PR-AUC | Test ROC-AUC | Test Brier | Test F1 *(f1 thr)* | Test Cost/App *(5:1)* | Fit (5-fold) | Latency | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `0.6213` | `0.8081` | `0.1232` | `0.5069` | `0.6198` | `0.8120` | `0.1236` | `0.5668` | `0.5059` | `0.9s` | `42.5 ms` | `0.03 MB` |
| Random Forest | `0.7723` | `0.8675` | `0.0919` | `0.4152` | `0.7879` | `0.8811` | `0.0896` | `0.6927` | `0.3925` | `37.8s` | `1087.0 ms` | `487.50 MB` |
| XGBoost *(isotonic)* | `0.8119` | `0.9004` | `0.0833` | `0.3507` | `0.8242` | `0.9093` | `0.0810` | `0.7169` | `0.3456` | `30.3s` | `100.7 ms` | `9.43 MB` |
| LightGBM *(isotonic)* | `0.8112` | `0.8999` | `0.0833` | `0.3521` | `0.8286` | `0.9117` | `0.0801` | `0.7190` | `0.3275` | `5.5s` | `102.4 ms` | `6.60 MB` |
| Blend 50/50 (XGB+LGBM) | `0.8163` | `0.9022` | `0.0827` | `0.3465` | `0.8276` | `0.9112` | `0.0802` | `0.7213` | `0.3360` | `35.8s` | `203.1 ms` | `16.03 MB` |
| Ref Blend 50/50 (LR+XGB) | `0.7845` | `0.8838` | `0.0933` | `0.3849` | `0.7875` | `0.8886` | `0.0927` | `0.6874` | `0.3863` | `31.3s` | `143.2 ms` | `9.46 MB` |

</details>

| Reliability Diagram (`X_test`) | ROC & Precision-Recall Curves (`X_test`) |
|---|---|
| ![Reliability diagram — held-out X_test](assets/calibration_curve.png) | ![ROC and Precision-Recall curves — held-out X_test](assets/model_comparison_roc_pr.png) |

### Consistent 5-Fold TreeSHAP

`explain.py` wraps the **exact 5 deployed fold `XGBClassifier` pipelines** inside `artifacts/model_bundle.pkl` (verified by Python object identity). For each fold $k \in \{0,\dots,4\}$:

1. $f_k(x) = \text{base}_k + \sum_j \phi_{k,j}(x)$ *(raw XGBoost log-odds margin)*
2. $p_{\text{raw}, k} = \sigma(f_k(x))$ *(uncalibrated fold probability)*
3. $p_{\text{cal}, k} = \text{expit}(-(a_k \cdot p_{\text{raw}, k} + b_k)) = \frac{1}{1 + \exp(a_k \cdot p_{\text{raw}, k} + b_k)}$ *(Platt calibration)*
4. $p_{\text{deployed}} = \frac{1}{5}\sum_{k=0}^{4} p_{\text{cal}, k}$ *(exact `/predict` output)*

Because sigmoid and Platt scaling are nonlinear fold-specific mappings, `sigmoid(mean_margin)` differs from `p_deployed` (max discrepancy `0.2161` across `200` test rows). One-hot columns and `missingindicator_person_emp_length` are disjointly summed back to their parent feature with exact additivity.

- `shap.TreeExplainer` vs native `xgb.Booster.predict(pred_contribs=True)` max abs error: **`0.0`**
- Per-fold additivity max abs error: **`7.72e-06`**
- Ensemble mean additivity max abs error: **`1.86e-06`**
- 2-step Platt link vs `model.predict_proba()` max abs error: **`3.31e-08`**

| Global SHAP Summary *(mean 5-fold raw log-odds)* | Local SHAP Waterfall *(test row #5)* |
|---|---|
| ![Global SHAP summary (mean 5-fold raw log-odds margin)](assets/shap_summary.png) | ![Local SHAP waterfall (test row #5)](assets/shap_waterfall.png) |

### Fairness Audit (Age & Income, Diagnostic-Only)

Audit run via `fairness.py` (`pandas`/`numpy`/`scikit-learn` only) on held-out `X_test` (`6,482` rows, `1,418` defaults; split drift `0.00e+00`). Primary cutoff: `cost_based` (`0.1660`). Groups with `n < 50` (`60+`, `n=21`) are flagged `low_sample`.

- **Age (`cost_based`, non-sparse `n >= 50`):** `DP diff 0.1428` · `Approval DI 0.8191` *(≥ 0.80)* · `Flagged DI 0.5958` · `TPR gap 0.1177` · `FPR gap 0.1214` · `max |cal. gap| 0.0457` *(incl. sparse `60+`: `Approval DI 0.7841`, `TPR gap 0.2727`)*
- **Income (`cost_based`, all groups):** `DP diff 0.5525` · `Approval DI 0.3747` *(< 0.80)* · `Flagged DI 0.1740` · `TPR gap 0.3676` · `FPR gap 0.4061` · `max |cal. gap| 0.0172`
- **Secondary (`f1`, threshold `0.4273`):** Age non-sparse `Approval DI 0.9140`; Income `Approval DI 0.5841`.
- **Key caveats:** Audit-only (no mitigation applied). Historical labels may reflect past lending bias. Because income base default rates differ ~`4.5×` (`42.61%` vs `9.45%`), tight calibration (`0.0172`) trades off against equal error rates / demographic parity (Chouldechova impossibility trade-off). Legally, **age** is a regulated protected attribute in many jurisdictions, whereas **income** is an affordability underwriting factor (still audited for disparate impact).

<details>
<summary><strong>Full Per-Group Fairness Tables (Age &amp; Income at 0.1660)</strong></summary>

#### Age Groups (`cost_based`, threshold `0.1660`)

| Group | n | Base Def. | Flagged | Approval | TPR | FPR | Precision | Mean Pred | Cal. Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `18-24` | `2380` | `0.2277` | `0.3534` | `0.6466` | `0.8450` | `0.2084` | `0.5446` | `0.2393` | `+0.0116` |
| `25-29` | `2257` | `0.2242` | `0.3327` | `0.6673` | `0.8063` | `0.1959` | `0.5433` | `0.2193` | `-0.0049` |
| `30-39` | `1470` | `0.2007` | `0.3014` | `0.6986` | `0.8102` | `0.1736` | `0.5395` | `0.2044` | `+0.0037` |
| `40-49` | `297` | `0.1987` | `0.2626` | `0.7374` | `0.7966` | `0.1303` | `0.6026` | `0.1917` | `-0.0069` |
| `50-59` | `57` | `0.1930` | `0.2105` | `0.7895` | `0.7273` | `0.0870` | `0.6667` | `0.1473` | `-0.0457` |
| `60+` *(low n)* | `21` | `0.2381` | `0.3810` | `0.6190` | `1.0000` | `0.1875` | `0.6250` | `0.3192` | `+0.0811` |

#### Income Groups (`cost_based`, threshold `0.1660`)

| Group | n | Base Def. | Flagged | Approval | TPR | FPR | Precision | Mean Pred | Cal. Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `<$35k` | `1347` | `0.4261` | `0.6689` | `0.3311` | `0.9286` | `0.4761` | `0.5916` | `0.4434` | `+0.0172` |
| `$35k-$50k` | `1409` | `0.2101` | `0.3038` | `0.6962` | `0.8142` | `0.1680` | `0.5631` | `0.2153` | `+0.0052` |
| `$50k-$75k` | `1905` | `0.1858` | `0.2882` | `0.7118` | `0.7768` | `0.1767` | `0.5009` | `0.1876` | `+0.0018` |
| `$75k-$100k` | `953` | `0.1175` | `0.1616` | `0.8384` | `0.6250` | `0.0999` | `0.4545` | `0.1096` | `-0.0080` |
| `$100k+` | `868` | `0.0945` | `0.1164` | `0.8836` | `0.5610` | `0.0700` | `0.4554` | `0.0860` | `-0.0084` |

</details>

---

## API Reference

Request validation uses Pydantic `extra="forbid"`, so passing leaked features like `loan_grade` or `loan_int_rate` returns `HTTP 422`.

| Method & Route | Purpose |
|---|---|
| `GET /health` | Readiness probe (`status`, `model_loaded`, `db_ready`, `model_version`, `feature_set`) |
| `POST /predict` | Scores 8 leak-free fields + optional `threshold_strategy`, `is_what_if`, `save_scenario`; returns calibrated risk, decision, legacy keys, derived features, and live TreeSHAP |
| `GET /api/overview` | Read-only summary from `metrics.json` powering dynamic KPI chips & Model Insights |
| `GET /api/fairness` | Returns `metrics.json["fairness"]` (Age & Income diagnostics) |
| `GET /api/history` | Paginated zero-PII prediction history (`limit`, `offset`, `decision`, `strategy`, `source`) |
| `GET /api/history/{prediction_id}` | Full parsed record + saved `top_reasons` (`404` if missing) |
| `GET /` | CreditLens Risk Console UI |
| `GET /history` | Paginated Prediction History UI |
| `GET /docs` | Interactive OpenAPI / Swagger UI |

<details>
<summary><strong>Copy-Paste Request Examples (curl, PowerShell &amp; Trimmed Sample Response)</strong></summary>

#### Linux / macOS (`curl`)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "person_age": 30,
    "person_income": 60000,
    "person_home_ownership": "RENT",
    "person_emp_length": 5,
    "loan_intent": "PERSONAL",
    "loan_amnt": 10000,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 6,
    "threshold_strategy": "cost_based",
    "is_what_if": true
  }'
```

#### Windows PowerShell (`Invoke-RestMethod`)

```powershell
$body = @{
  person_age = 30
  person_income = 60000
  person_home_ownership = "RENT"
  person_emp_length = 5
  loan_intent = "PERSONAL"
  loan_amnt = 10000
  cb_person_default_on_file = "N"
  cb_person_cred_hist_length = 6
  threshold_strategy = "cost_based"
  is_what_if = $true
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

#### Real Trimmed Response (Prime Demo Case, `is_what_if: true`)

```json
{
  "probability": 0.0217,
  "decision": "approve",
  "risk_level": "Low Risk",
  "threshold_used": 0.166,
  "threshold_strategy": "cost_based",
  "model_version": "leak_free_xgb_v1",
  "feature_set": "leak_free_v1",
  "derived_features": {
    "loan_to_income": 0.1667,
    "emp_length_missing": false
  },
  "saved": false,
  "prediction_id": null,
  "explanation_space": "log-odds (mean 5-fold raw margin)",
  "base_value": 0.0347,
  "explained_output": -2.9659,
  "top_reasons_first_3": [
    {
      "feature": "Annual income",
      "raw_feature": "person_income",
      "value": 60000.0,
      "shap_value": -1.3943,
      "direction": "decreases_risk"
    },
    {
      "feature": "Loan-to-income ratio",
      "raw_feature": "loan_to_income",
      "value": 0.1667,
      "shap_value": -0.7331,
      "direction": "decreases_risk"
    },
    {
      "feature": "Prior default on file",
      "raw_feature": "cb_person_default_on_file",
      "value": "No (N)",
      "shap_value": -0.2989,
      "direction": "decreases_risk"
    }
  ]
}
```

*(Note: Actual API responses nest explanation fields under `"explanation": { "space", "base_value", "explained_output", "calibration_note", "top_reasons", "feature_shap_map", "total_features" }` and also preserve legacy keys `default_probability`, `default_prediction`, `threshold`, `Result`.)*

</details>

---

## Quick Start

### 1. Local Server

**Linux / macOS (bash):**
```bash
git clone https://github.com/s4chin-coder/creditlens-explainable-credit-risk.git
cd creditlens-explainable-credit-risk
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/s4chin-coder/creditlens-explainable-credit-risk.git
cd creditlens-explainable-credit-risk
python -m venv venv; .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000` (Risk Console), `http://127.0.0.1:8000/history` (History), or `http://127.0.0.1:8000/docs` (Swagger UI).

### 2. Testing & Metrics Sync

```bash
pip install -r requirements-dev.txt     # pinned pytest==9.2.0 and httpx==0.29.0
python -m pytest -v                     # 10 fast offline tests (isolated tmp_path DB)
python scripts/verify_metrics_sync.py   # verifies 54 exact values in README.md vs metrics.json
```

### 3. Local Docker

```bash
docker build -t creditlens-api:local .
docker run --rm -p 8000:8000 -e PORT=8000 creditlens-api:local
```

### 4. Offline ML Pipeline Reproduction

```bash
pip install -r requirements-train.txt   # adds matplotlib, seaborn, lightgbm==4.7.0
python train.py                         # Fix A leakage benchmark + Fix B cost threshold
python explain.py                       # unified model_bundle.pkl + TreeSHAP checks & plots
python fairness.py                      # Age & Income fairness audit -> metrics.json["fairness"]
python compare_models.py                # 5-model OOF calibration & benchmark plots
```

---

## Project Structure

```text
├── features.py                    # shared leak-free features, cleaning, sklearn preprocessor
├── train.py                       # canonical training (Fix A leakage + Fix B cost threshold)
├── explain.py                     # unified bundle builder + 5-fold TreeSHAP & checks
├── compare_models.py              # OOF calibration & 5-model benchmark script
├── fairness.py                    # diagnostic Age & Income fairness audit (zero new deps)
├── db.py                          # built-in sqlite3 prediction history store (zero PII)
├── main.py                        # FastAPI service (/health, /predict, /api/*, /history, UI)
├── artifacts/model_bundle.pkl     # versioned deployed model bundle (9.4 MB)
├── metrics.json                   # single source of truth for all reported metrics
├── scripts/verify_metrics_sync.py # verifies README.md matches metrics.json (54 exact values)
├── static/                        # plain HTML/CSS/JS CreditLens UI (+ static/plots/*.png)
├── assets/                        # SHAP, calibration, and ROC/PR diagnostic plots
├── tests/                         # leakage/math, SHAP consistency, and FastAPI integration tests
├── requirements.txt               # lean pinned serving deps (includes shap==0.54.1)
├── requirements-dev.txt           # adds pytest==9.2.0 and httpx==0.29.0
├── requirements-train.txt         # adds matplotlib, seaborn, lightgbm==4.7.0
├── pytest.ini                     # root pythonpath & testpaths config
├── Dockerfile / .dockerignore     # python:3.12-slim + libgomp1 non-root serving image
├── .github/workflows/ci.yml       # CreditLens CI (compileall, sync, pytest, docker build)
├── render.yaml                    # Render Docker free-tier Blueprint (creditlens-api)
├── credit_risk_dataset.csv        # Kaggle Credit Risk Dataset (~32k USD loans)
├── Credit_Risk.ipynb              # legacy exploratory reference (not canonical)
├── credit_risk_model.pkl          # legacy standalone model artifact (excluded from Docker)
└── best_threshold.pkl             # legacy standalone 5:1 threshold (excluded from Docker)
```

---

## Deployment

- **CI (`.github/workflows/ci.yml`):** Runs `compileall`, `scripts/verify_metrics_sync.py`, `pytest -v`, and a `docker build` smoke check (`creditlens-api:ci`, `push: false`) on pushes/PRs to `main`.
- **Render Blueprint (`render.yaml`):** Configured as `creditlens-api` (`runtime: docker`, `plan: free`, `healthCheckPath: /health`, `DB_PATH=/app/data/predictions.db`, `autoDeploy: true`). Cloud deployment is **pending** (no live URL yet).
- **Memory footprint:** Local Windows measurement after loading `main.py` + `artifacts/model_bundle.pkl` + 5-fold `EnsembledTreeShapExplainer` is `280.80 MB` RSS loaded and **`282.46 MB` peak working set** after 3 `/predict` calls (~`55%` of Render's `512 MB` free tier; `68.33 MB` Python-only `tracemalloc` heap during offline plotting). Linux container RSS may differ slightly; if memory ever gets tight, native `xgboost` `pred_contribs=True` is numerically identical (`max abs err = 0.0`) and can replace `shap` in serving.
- **SQLite persistence:** On Render's free tier, local disk is ephemeral — history resets on redeploy/restart unless backed by a persistent disk or external database (e.g., Postgres).
- **Disclaimer:** Educational portfolio project trained on a public Kaggle dataset (`~32k` USD loans). **Not suitable for real lending or financial advice.** Fairness analysis is diagnostic/audit-only with no algorithmic mitigation applied.

### Next Enhancements
- Deploy `render.yaml` on Render and link the verified live URL here.
- Add managed Postgres persistence (optional `DATABASE_URL` backend alongside default `sqlite3`).
- Add input/score drift monitoring (PSI) and periodic recalibration checks.
