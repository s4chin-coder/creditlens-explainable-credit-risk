# Credit Risk Assessment with Explainable ML (Leak-Free XGBoost + Live TreeSHAP)

Predicts the **calibrated probability** that a loan applicant will default using **application-time, leak-free features**, applies a **cost-sensitive decision threshold**, and serves **live, consistent TreeSHAP explanations** through a FastAPI service and web UI.

> **Deployed architecture (exact):** 5-fold `CalibratedClassifierCV(method="sigmoid")` over `XGBClassifier` (`artifacts/model_bundle.pkl`). Logistic Regression is evaluated solely as a **standalone baseline** — it is **not** ensembled with XGBoost.
>
> **Canonical pipeline:** [train.py](train.py) + [features.py](features.py) + [explain.py](explain.py). [Credit_Risk.ipynb](Credit_Risk.ipynb) is kept only as a legacy exploratory reference (it contains cleared outputs and historical tutorial leakage).

---

## Dataset & Cleaning Audit

Kaggle "Credit Risk Dataset" (`credit_risk_dataset.csv`, amounts in USD):

- **Raw rows:** `32,581` (`12` columns)
- **Cleaned rows:** `32,409` (`172` dropped: `165` exact duplicates, `5` impossible ages outside `18–100`, `2` impossible employment lengths `> min(60, age - 14)`, `0` non-positive income, `0` non-positive loan amount)
- **Target (`loan_status`):** `7,088` defaults / `25,321` repaid (`21.87%` default rate)
- **Split:** `80/20` stratified (`train = 25,927` with `5,670` defaults; `test = 6,482` with `1,418` defaults; `seed = 42`)

### Documented Data Quirks (Kept Transparently)
- **Missing `person_emp_length` (`887` cleaned rows):** kept and imputed with `SimpleImputer(strategy="median", add_indicator=True)`. Missingness carries strong signal — **`31.68%` default rate** vs **`21.59%`** when reported.
- **`cb_person_default_on_file` synthetic quirk:** kept as a legitimate bureau history feature; however, grades `A` and `B` contain `0` rows with value `"Y"` (`grade_AB_default_on_file_Y = 0`).
- **`cb_person_cred_hist_length > person_age - 18`:** `773` cleaned rows (down from `781` raw: `-7` duplicates, `-1` invalid employment length); `0` rows exceed `person_age - 14`.
- **Raw `loan_percent_income` drift:** `388` raw rows differ from `loan_amnt / person_income` by `> 0.01` (max diff `0.0934`). Dropped and replaced by exact `loan_to_income = loan_amnt / person_income` inside the sklearn `Pipeline`.

---

## Fix A — Leakage Benchmark (Hold-Out `X_test`, Same Split & Frozen XGB Hyperparameters)

`loan_grade` and `loan_int_rate` are lender-assigned underwriting outputs unavailable before scoring (grade `G` defaults `98.44%` of the time; `6` of the full model's top `10` gain features were leaked grade/rate columns). Removing them isolates true application-time performance:

| Model | Feature Set | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 | Threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (baseline) | Full (`grade` + `int_rate`) | `0.8746` | `0.7121` | `0.1378` | `0.5433` | `0.7828` | `0.6414` | `0.5000` |
| Logistic Regression (baseline) | **Leak-free** | `0.8122` | `0.6223` | `0.1711` | `0.4494` | `0.7045` | `0.5488` | `0.5000` |
| XGBoost 5-fold Platt | Full (`grade` + `int_rate`) | `0.9517` | `0.9104` | `0.0518` | `0.9655` | `0.7496` | `0.8440` | `0.6605` *(OOF F1)* |
| **XGBoost 5-fold Platt** | **Leak-free (deployed)** | **`0.9096`** | **`0.8244`** | **`0.0831`** | `0.7627` | `0.6685` | `0.7125` | `0.4273` *(OOF F1)* |

**Leakage inflation (Full − Leak-Free, XGB):** ROC-AUC `+0.0422`, PR-AUC `+0.0860`, F1 `+0.1315`, Brier `-0.0314`.

---

## Fix B — Cost-Sensitive Threshold Optimization (Leak-Free XGBoost)

> **Illustrative cost assumption:** `COST_FN = 5.0` (approving a defaulter) and `COST_FP = 1.0` (rejecting a good applicant). This is a configurable educational assumption, **not** real lender LGD / P&L.

Thresholds are selected strictly on **out-of-fold (OOF) Platt-calibrated probabilities** from `X_train` (single shared `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, cross-fitted calibrators — zero test leakage).

- **Theoretical Bayes threshold:** $t^* = \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{1}{6} = \mathbf{0.1667}$
- **Empirical OOF cost-optimal threshold:** **`0.1660`** (gap = `-0.0007`, confirming tight calibration)

### Threshold Comparison (`X_test`, 5:1 Cost)

| Strategy | Threshold | Precision | Recall | F1 | Total Cost | Cost / App | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---|
| Default `0.50` | `0.5000` | `0.8141` | `0.6425` | `0.7182` | `2743.0` | `0.4232` | `4856 / 208 / 507 / 911` |
| F1-optimal (OOF) | `0.4273` | `0.7627` | `0.6685` | `0.7125` | `2645.0` | `0.4081` | `4769 / 295 / 470 / 948` |
| **Cost-optimal 5:1 (OOF, default)** | **`0.1660`** | **`0.5462`** | **`0.8216`** | `0.6562` | **`2233.0`** | **`0.3445`** | `4096 / 968 / 253 / 1165` |
| Bayes theoretical `1/6` | `0.1667` | `0.5472` | `0.8216` | `0.6569` | `2229.0` | `0.3439` | `4100 / 964 / 253 / 1165` |

### Cost-Ratio Sensitivity (OOF-chosen, `X_test`-evaluated)

| Ratio (FN:FP) | Bayes $t^*$ | OOF Threshold | Precision | Recall | F1 | Total Cost | Cost / App |
|---|---:|---:|---:|---:|---:|---:|---:|
| `3:1` | `0.2500` | `0.2600` | `0.6384` | `0.7595` | `0.6937` | `1633.0` | `0.2519` |
| `5:1` | `0.1667` | `0.1660` | `0.5462` | `0.8216` | `0.6562` | `2233.0` | `0.3445` |
| `10:1` | `0.0909` | `0.0670` | `0.4013` | `0.9323` | `0.5611` | `2932.0` | `0.4523` |

---

## Fix C — Consistent Averaged TreeSHAP & Platt Link

`explain.py` wraps the **exact 5 deployed fold `XGBClassifier` pipelines** inside `artifacts/model_bundle.pkl` (verified by Python object identity). For each fold $k \in \{0,\dots,4\}$:

1. $f_k(x) = \text{base}_k + \sum_j \phi_{k,j}(x)$ *(exact raw XGBoost log-odds margin)*
2. $p_{\text{raw}, k} = \sigma(f_k(x))$ *(uncalibrated fold probability)*
3. $p_{\text{cal}, k} = \text{expit}(-(a_k \cdot p_{\text{raw}, k} + b_k)) = \frac{1}{1 + \exp(a_k \cdot p_{\text{raw}, k} + b_k)}$ *(Platt calibration)*
4. $p_{\text{deployed}} = \frac{1}{5}\sum_{k=0}^{4} p_{\text{cal}, k}$ *(exact `/predict` output)*

Because sigmoid and Platt scaling are nonlinear, `sigmoid(mean_margin)` does **not** equal `p_deployed` (max discrepancy measured at `0.2161` on `200` test rows). SHAP bars are reported honestly in **mean 5-fold raw log-odds margin space**, and one-hot columns plus `missingindicator_person_emp_length` are disjointly summed back to their parent attribute so every feature appears once with exact additivity.

Verified numerical checks (`200` test rows):
- `shap.TreeExplainer` vs native `xgb.Booster.predict(pred_contribs=True)` max abs error: **`0.0`**
- Per-fold additivity max abs error: **`7.72e-06`**
- Ensemble mean additivity max abs error: **`1.86e-06`**
- 2-step Platt link vs `model.predict_proba()` max abs error: **`3.31e-08`**

![Global SHAP summary (mean 5-fold raw log-odds margin)](assets/shap_summary.png)

![Local SHAP waterfall (test row #5)](assets/shap_waterfall.png)

---

## Phase 4 — Fairness Audit (Age & Income, Held-Out `X_test`)

Audit-only diagnostic (`fairness.py`) using `pandas`, `numpy`, and `scikit-learn` on the exact Phase 1 `X_test` split (`6,482` rows, `1,418` defaults; verified `ROC-AUC = 0.909564`, `PR-AUC = 0.824443`, drift `0.00e+00`). Primary threshold: **cost-based 5:1 (`0.1660`)**. Groups with `n < 50` (here: age `60+`, `n=21`) are flagged `low_sample`.

### Age Groups (`cost_based`, threshold `0.1660`)

| Group | n | Base Def. | Flagged | Approval | TPR | FPR | Precision | Mean Pred | Cal. Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `18-24` | `2380` | `0.2277` | `0.3534` | `0.6466` | `0.8450` | `0.2084` | `0.5446` | `0.2393` | `+0.0116` |
| `25-29` | `2257` | `0.2242` | `0.3327` | `0.6673` | `0.8063` | `0.1959` | `0.5433` | `0.2193` | `-0.0049` |
| `30-39` | `1470` | `0.2007` | `0.3014` | `0.6986` | `0.8102` | `0.1736` | `0.5395` | `0.2044` | `+0.0037` |
| `40-49` | `297` | `0.1987` | `0.2626` | `0.7374` | `0.7966` | `0.1303` | `0.6026` | `0.1917` | `-0.0069` |
| `50-59` | `57` | `0.1930` | `0.2105` | `0.7895` | `0.7273` | `0.0870` | `0.6667` | `0.1473` | `-0.0457` |
| `60+` *(low n)* | `21` | `0.2381` | `0.3810` | `0.6190` | `1.0000` | `0.1875` | `0.6250` | `0.3192` | `+0.0811` |

- **Disparity (non-sparse `n >= 50`):** DP diff `0.1428`, Approval DI `0.8191` *(≥ 0.80)*, Flagged DI `0.5958`, TPR gap `0.1177`, FPR gap `0.1214`, max `|cal. gap|` `0.0457`.
- **Disparity (all groups incl. `60+`):** DP diff `0.1704`, Approval DI `0.7841`, Flagged DI `0.5526`, TPR gap `0.2727`, FPR gap `0.1214`, max `|cal. gap|` `0.0811`.
- **Secondary (`f1`, threshold `0.4273`, non-sparse):** DP diff `0.0739`, Approval DI `0.9140`, TPR gap `0.1834`, FPR gap `0.0468`.

### Income Groups (`cost_based`, threshold `0.1660`)

| Group | n | Base Def. | Flagged | Approval | TPR | FPR | Precision | Mean Pred | Cal. Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `<$35k` | `1347` | `0.4261` | `0.6689` | `0.3311` | `0.9286` | `0.4761` | `0.5916` | `0.4434` | `+0.0172` |
| `$35k-$50k` | `1409` | `0.2101` | `0.3038` | `0.6962` | `0.8142` | `0.1680` | `0.5631` | `0.2153` | `+0.0052` |
| `$50k-$75k` | `1905` | `0.1858` | `0.2882` | `0.7118` | `0.7768` | `0.1767` | `0.5009` | `0.1876` | `+0.0018` |
| `$75k-$100k` | `953` | `0.1175` | `0.1616` | `0.8384` | `0.6250` | `0.0999` | `0.4545` | `0.1096` | `-0.0080` |
| `$100k+` | `868` | `0.0945` | `0.1164` | `0.8836` | `0.5610` | `0.0700` | `0.4554` | `0.0860` | `-0.0084` |

- **Disparity (all groups = non-sparse):** DP diff `0.5525`, Approval DI `0.3747` *(< 0.80)*, Flagged DI `0.1740`, TPR gap `0.3676`, FPR gap `0.4061`, max `|cal. gap|` `0.0172`.
- **Secondary (`f1`, threshold `0.4273`):** DP diff `0.3992`, Approval DI `0.5841`, TPR gap `0.5906`, FPR gap `0.1349`.

**Key caveats (audit-only):**
- Historical `loan_status` labels may reflect prior lending or macroeconomic bias; **no** mitigation/reweighing was applied.
- **Impossibility trade-off:** Group calibration is tight across income (`max |cal. gap| = 0.0172`), yet base default rates differ ~`4.5x` (`42.61%` vs `9.45%`), making simultaneous demographic parity, equalized odds, and calibration generally impossible.
- **Legal distinction:** Age is directly regulated under fair-lending laws in many jurisdictions, while income is a legitimate affordability underwriting factor (still audited here for disparate impact).

## Phase 5 — Prediction History (`db.py` + `/history`)

- **Zero-dependency persistence:** Built-in Python `sqlite3` (no SQLAlchemy/ORM). Short-lived connections per operation (`timeout=5.0`, `row_factory = sqlite3.Row`) ensure thread safety with FastAPI's sync threadpool.
- **Privacy:** Zero PII stored — only the 8 anonymized leak-free inputs, derived features, decision/policy metadata, model version, and a snapshot of `top_reasons` (so `/history` needs zero SHAP recomputation).
- **Save policy:** Real predictions (`is_what_if=false`) auto-save as `source='prediction'`. Exploratory What-If drags (`is_what_if=true, save_scenario=false`) are **not** saved; clicking **Save This Scenario** sends `is_what_if=true, save_scenario=true` (`source='what_if_scenario'`).
- **Configuration:** Override database path via `DB_PATH` env var (defaults to `data/predictions.db`, gitignored via `*.db`).
- **Endpoints & UI:**
  - `GET /history` — paginated History page with KPI summary, filters (`decision`, `strategy`, `source`), and click-to-expand detail + saved SHAP bar list.
  - `GET /api/history` — paginated JSON list (`limit`, `offset`, `decision`, `strategy`, `source`) + overall `summary`.
  - `GET /api/history/{id}` — full parsed record with saved `top_reasons` (`404` if missing).
- **Render ephemeral disk caveat:** On Render's free tier, the local filesystem resets on redeploy/restart — SQLite history persists across restarts locally and on persistent volumes, but requires a Render persistent disk or external database (e.g., Postgres) for durable cloud storage.

## Phase 6 — Model Comparison & Calibration (`compare_models.py`)

Five leak-free candidates (+ `50/50 LR + XGB` reference blend) were compared strictly on the **exact Phase 1 split** (`X_train=25,927`, `X_test=6,482`) and shared `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Calibrators (`Platt/sigmoid` vs `Isotonic`), fixed `50/50` blend weights, thresholds (`5:1` cost & F1), and the champion decision were selected **strictly on OOF validation** — `X_test` was evaluated once for unbiased reporting.

### OOF Calibration Comparison (`X_train`, cross-fitted on other 4 folds)

| Base Model | Uncal Brier / ECE | Platt Brier / ECE | Isotonic Brier / ECE | Selected (OOF Brier) |
|---|---:|---:|---:|---|
| Logistic Regression | `0.1724` / `0.1983` | `0.1255` / `0.0326` | `0.1232` / `0.0028` | `isotonic` |
| Random Forest | `0.0996` / `0.0741` | `0.0931` / `0.0195` | `0.0919` / `0.0027` | `isotonic` |
| XGBoost *(frozen Phase 1)* | `0.1022` / `0.1131` | `0.0854` / `0.0281` | `0.0833` / `0.0035` | `isotonic` *(see rationale)* |
| LightGBM | `0.1032` / `0.1118` | `0.0859` / `0.0312` | `0.0833` / `0.0030` | `isotonic` |

### Full Comparison — OOF Validation vs Held-Out `X_test`

| Model | OOF PR-AUC | OOF ROC-AUC | OOF Brier | OOF Cost/App | Test PR-AUC | Test ROC-AUC | Test Brier | Test F1 *(f1 thr)* | Test Cost/App *(5:1)* | Fit (5-fold) | Latency | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `0.6213` | `0.8081` | `0.1232` | `0.5069` | `0.6198` | `0.8120` | `0.1236` | `0.5668` | `0.5059` | `0.9s` | `42.5 ms` | `0.03 MB` |
| Random Forest | `0.7723` | `0.8675` | `0.0919` | `0.4152` | `0.7879` | `0.8811` | `0.0896` | `0.6927` | `0.3925` | `37.8s` | `1087.0 ms` | `487.50 MB` |
| XGBoost *(isotonic)* | `0.8119` | `0.9004` | `0.0833` | `0.3507` | `0.8242` | `0.9093` | `0.0810` | `0.7169` | `0.3456` | `30.3s` | `100.7 ms` | `9.43 MB` |
| LightGBM *(isotonic)* | `0.8112` | `0.8999` | `0.0833` | `0.3521` | `0.8286` | `0.9117` | `0.0801` | `0.7190` | `0.3275` | `5.5s` | `102.4 ms` | `6.60 MB` |
| Blend 50/50 (XGB+LGBM) | `0.8163` | `0.9022` | `0.0827` | `0.3465` | `0.8276` | `0.9112` | `0.0802` | `0.7213` | `0.3360` | `35.8s` | `203.1 ms` | `16.03 MB` |
| Ref Blend 50/50 (LR+XGB) | `0.7845` | `0.8838` | `0.0933` | `0.3849` | `0.7875` | `0.8886` | `0.0927` | `0.6874` | `0.3863` | `31.3s` | `143.2 ms` | `9.46 MB` |

**Champion decision (strictly OOF):** **Kept `leak_free_xgb_v1` (5-fold Platt XGBoost)** — `artifacts/model_bundle.pkl` remains unchanged:
- Top OOF challenger `Blend 50/50 (XGB + LGBM)` did **not** clear the pre-registered simplicity gate (`PR-AUC lift = +0.0044` vs `>= 0.005`, `cost drop = +1.19%` vs `>= 2%`, `Brier drop = +0.0006` vs `>= 0.002`) while nearly doubling artifact size (`16.03 MB`) and inference latency.
- **Why keep Platt over Isotonic on deployed XGBoost (strictly OOF)?** Isotonic lowered OOF Brier (`0.0854 → 0.0833`) and ECE (`0.0281 → 0.0035`), *but* introduced piecewise-constant plateaus that lowered OOF PR-AUC (`0.8156 → 0.8119`) and slightly raised OOF 5:1 cost/app (Phase 1 Platt `0.3499` vs Isotonic `0.3507`). Platt keeps a smooth, strictly monotonic link compatible with our exact Phase 2 TreeSHAP contract.
- **Why `lightgbm==4.7.0` is in `requirements-train.txt` (not serving `requirements.txt`):** LightGBM is `5.5×` faster to train (`5.5s` vs `30.3s`) and slightly edged XGBoost on `X_test`, but XGBoost remained ahead on OOF (`0.8119` vs `0.8112` PR-AUC) and stays deployed — keeping Render's serving image leaner.
- **Why Random Forest is unsuitable for Render free tier:** `487.50 MB` serialized artifact and `1.09s` single-row latency would exhaust the 512 MB RAM budget.
- **Why LR + XGB should NOT be blended:** Weak linear LR pulls OOF PR-AUC down (`0.8119 → 0.7845`) and inflates ECE nearly 10× (`0.0035 → 0.0327`).

![Reliability diagram — held-out X_test](assets/calibration_curve.png)

![ROC and Precision-Recall curves — held-out X_test](assets/model_comparison_roc_pr.png)

---

## Run Locally

```bash
git clone https://github.com/s4chin-coder/creditlens-explainable-credit-risk.git
cd creditlens-explainable-credit-risk
pip install -r requirements-dev.txt     # serving + pytest/httpx (use requirements-train.txt for retraining)
python -m pytest -v                     # 10 fast offline unit & integration tests (isolated tmp_path DB)
python scripts/verify_metrics_sync.py   # verify README.md matches metrics.json exactly
uvicorn main:app --reload               # open http://127.0.0.1:8000 (API docs at /docs, UI history at /history)
```

### Local Docker (Pending — Docker Not Installed Locally Yet)

```bash
docker build -t credit-risk-api:local .
docker run --rm -p 8000:8000 -e PORT=8000 credit-risk-api:local
```

### CI & Render Deployment Prep (Cloud Deploy Pending)
- `.github/workflows/ci.yml` runs `compileall`, `scripts/verify_metrics_sync.py`, `pytest -v`, and a `docker build` smoke check (`push: false`) on pushes/PRs to `main`.
- `render.yaml` uses `runtime: docker` (`plan: free`, `healthCheckPath: /health`, `DB_PATH=/app/data/predictions.db`) so Render runs the exact same `python:3.12-slim` + `libgomp1` image. Cloud deployment is **pending**.

### Example API Request (Leaked fields like `loan_grade` / `loan_int_rate` are rejected with HTTP 422)

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "person_age": 30,
  "person_income": 60000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_amnt": 10000,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6,
  "threshold_strategy": "cost_based"
}'
```

Response includes backward-compatible keys (`default_probability`, `default_prediction`, `threshold`, `Result`) plus `probability`, `decision`, `risk_level`, `threshold_used`, `cost_assumption`, `derived_features`, and `explanation.top_reasons` for the live diverging bar chart.

---

## Project Structure

```text
features.py                    shared leak-free features, cleaning, pipeline builder
train.py                       canonical reproducible training (Fix A & Fix B)
explain.py                     unified bundle builder + 5-fold TreeSHAP + consistency checks
compare_models.py              Phase 6 OOF model comparison & calibration benchmark
db.py                          zero-dependency SQLite prediction history store
fairness.py                    Phase 4 age & income fairness audit (zero new deps)
main.py                        FastAPI service (/health, /predict, /api/overview, /api/fairness, /api/history, /history, UI)
artifacts/model_bundle.pkl     versioned unified deployment bundle (9.4 MB)
credit_risk_model.pkl          standalone calibrated model artifact (legacy ref)
best_threshold.pkl             standalone 5:1 cost threshold (legacy ref)
metrics.json                   single source of truth for all reported metrics
scripts/verify_metrics_sync.py checks README.md matches metrics.json verbatim
static/                        plain HTML/CSS/JS workbench UI (incl. static/plots/ served in Docker)
assets/                        SHAP summary/waterfall, calibration & ROC/PR plots
requirements.txt               pinned serving dependencies (includes shap==0.54.1)
requirements-dev.txt           adds pinned pytest==9.2.0 and httpx==0.29.0
requirements-train.txt         adds offline plotting + lightgbm==4.7.0 benchmark deps
pytest.ini                     pytest root pythonpath & testpaths config
tests/                         leakage/math, SHAP consistency, and FastAPI integration tests
Dockerfile / .dockerignore     lean python:3.12-slim + libgomp1 non-root serving image
.github/workflows/ci.yml       GitHub Actions CI (compileall, sync, pytest, docker build)
render.yaml                    Render Docker free-tier blueprint (deployment pending)
Credit_Risk.ipynb              legacy exploratory notebook (not canonical)
```

---

## Deployment Note (Render Free Tier)
- `requirements.txt` pins `shap==0.54.1` so `main.py` serves live TreeSHAP without adding `matplotlib`/`seaborn`.
- **Measured memory (local Windows):** `280.80 MB` RSS loaded (`main.py` + `model_bundle.pkl` + 5-fold `EnsembledTreeShapExplainer`), **`282.46 MB` peak working set** after 3 `/predict` calls (~`55%` of Render's `512 MB` free tier; `68.33 MB` was Python-only `tracemalloc` heap during offline plotting). Bundle size on disk is `9.4 MB`. If container RSS ever gets tight, native `xgboost` `pred_contribs=True` is numerically identical (`max abs err = 0.0`) and can replace `shap` in serving.
- **SQLite persistence:** On Render's free tier, local disk is ephemeral — history resets on redeploy/restart unless a persistent disk or external database (e.g., Postgres) is attached.

---

## Limitations
Educational portfolio project trained on a public Kaggle dataset (`~32k` USD loans). Not suitable for real lending decisions. Fairness audit (Phase 4) is diagnostic/audit-only — no mitigation has been applied.
