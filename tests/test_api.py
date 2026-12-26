"""FastAPI integration tests covering /health, /predict, What-If, fairness, and SQLite history."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from main import app

BASE_PAYLOAD = {
    "person_age": 30,
    "person_income": 60000,
    "person_home_ownership": "RENT",
    "person_emp_length": 5,
    "loan_intent": "PERSONAL",
    "loan_amnt": 10000,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 6,
}


def test_api_end_to_end_isolated_db(tmp_path: Path, monkeypatch):
    test_db = tmp_path / "test_predictions.db"
    monkeypatch.setenv("DB_PATH", str(test_db))

    with TestClient(app) as client:
        # 1. Health & HTML routes
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["model_loaded"] is True
        assert h["db_ready"] is True
        assert h["model_version"] == "leak_free_xgb_v1"

        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "whatIfPanel" in r_root.text
        assert "fairnessPanel" in r_root.text

        r_hist_page = client.get("/history")
        assert r_hist_page.status_code == 200
        assert "histTableBody" in r_hist_page.text

        # 1b. Empty DB history check (avg_probability is None, no crash)
        r_empty = client.get("/api/history")
        assert r_empty.status_code == 200
        empty_json = r_empty.json()
        assert empty_json["total"] == 0
        assert empty_json["summary"]["avg_probability"] is None

        # 1c. Overview endpoint and served plot assets
        r_ov = client.get("/api/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert ov["model_version"] == "leak_free_xgb_v1"
        assert len(ov["model_comparison"]["models"]) == 6
        for plot_url in ov["plots"].values():
            rp = client.get(plot_url)
            assert rp.status_code == 200, f"Missing plot asset: {plot_url}"
            assert rp.headers.get("content-type", "").startswith("image/png")

        # 1d. Borderline Policy Flip demo case flips reject (cost_based) -> approve (f1)
        borderline = {
            "person_age": 25,
            "person_income": 40000,
            "person_home_ownership": "RENT",
            "person_emp_length": 1,
            "loan_intent": "DEBTCONSOLIDATION",
            "loan_amnt": 10000,
            "cb_person_default_on_file": "Y",
            "cb_person_cred_hist_length": 3,
            "is_what_if": True,
        }
        bc = client.post("/predict", json=dict(borderline, threshold_strategy="cost_based")).json()
        bf = client.post("/predict", json=dict(borderline, threshold_strategy="f1")).json()
        assert bc["decision"] == "reject" and bf["decision"] == "approve"
        assert bc["saved"] is False and bf["saved"] is False

        # 1e. Extreme valid edge cases
        edge_min = client.post(
            "/predict",
            json=dict(BASE_PAYLOAD, person_age=18, person_emp_length=0, cb_person_cred_hist_length=0, is_what_if=True),
        )
        assert edge_min.status_code == 200
        assert edge_min.json()["derived_features"]["emp_length_missing"] is False
        edge_lti = client.post(
            "/predict",
            json=dict(BASE_PAYLOAD, person_income=1, loan_amnt=500, is_what_if=True),
        )
        assert edge_lti.status_code == 200
        assert edge_lti.json()["derived_features"]["loan_to_income"] == 500.0
        assert client.get("/api/history/not-an-int").status_code == 422
        raw_nan = client.post(
            "/predict",
            content=(
                '{"person_age":30,"person_income":NaN,"person_home_ownership":"RENT",'
                '"person_emp_length":5,"loan_intent":"PERSONAL","loan_amnt":10000,'
                '"cb_person_default_on_file":"N","cb_person_cred_hist_length":6}'
            ),
            headers={"Content-Type": "application/json"},
        )
        assert raw_nan.status_code == 422

        # 2. Valid baseline prediction (auto-saved)
        r_pred = client.post("/predict", json=BASE_PAYLOAD)
        assert r_pred.status_code == 200
        p1 = r_pred.json()
        for key in ("default_probability", "default_prediction", "threshold", "Result"):
            assert key in p1
        assert p1["saved"] is True
        assert p1["prediction_id"] == 1
        assert p1["source"] == "prediction"
        assert p1["derived_features"] == {"loan_to_income": 0.1667, "emp_length_missing": False}
        assert len(p1["explanation"]["top_reasons"]) == 8
        assert len(p1["explanation"]["feature_shap_map"]) == 9

        # 3. Nullable person_emp_length works and flags missingness
        null_emp = dict(BASE_PAYLOAD, person_emp_length=None, is_what_if=True)
        r_null = client.post("/predict", json=null_emp)
        assert r_null.status_code == 200
        pn = r_null.json()
        assert pn["derived_features"]["emp_length_missing"] is True
        assert pn["saved"] is False
        assert pn["probability"] > p1["probability"]

        # 4. Invalid & leaked payloads rejected with HTTP 422
        assert client.post("/predict", json=dict(BASE_PAYLOAD, person_income=0)).status_code == 422
        assert (
            client.post("/predict", json=dict(BASE_PAYLOAD, person_age=20, person_emp_length=10)).status_code
            == 422
        )
        assert client.post("/predict", json=dict(BASE_PAYLOAD, loan_grade="C")).status_code == 422
        assert client.post("/predict", json=dict(BASE_PAYLOAD, loan_int_rate=11.5)).status_code == 422

        # 5. Exploratory What-If updates ratio/probability/SHAP without writing to SQLite
        wi_payload = dict(BASE_PAYLOAD, loan_amnt=25000, is_what_if=True)
        r_wi = client.post("/predict", json=wi_payload)
        assert r_wi.status_code == 200
        pw = r_wi.json()
        assert pw["is_what_if"] is True
        assert pw["saved"] is False
        assert pw["prediction_id"] is None
        assert pw["derived_features"]["loan_to_income"] == 0.4167
        assert pw["probability"] > p1["probability"]
        assert len(pw["explanation"]["feature_shap_map"]) == 9

        h_after_wi = client.get("/api/history").json()
        assert h_after_wi["summary"]["total_predictions"] == 1

        # 6. Explicit What-If scenario save
        save_wi = dict(BASE_PAYLOAD, loan_amnt=25000, threshold_strategy="f1", is_what_if=True, save_scenario=True)
        r_save = client.post("/predict", json=save_wi)
        assert r_save.status_code == 200
        ps = r_save.json()
        assert ps["saved"] is True
        assert ps["prediction_id"] == 2
        assert ps["source"] == "what_if_scenario"

        # 7. History filtering, pagination, detail, 404, invalid filter
        assert client.get("/api/history?decision=reject").json()["total"] == 1
        assert client.get("/api/history?strategy=f1").json()["total"] == 1
        assert client.get("/api/history?source=what_if_scenario").json()["total"] == 1
        paged = client.get("/api/history?limit=1&offset=1").json()
        assert len(paged["items"]) == 1
        assert paged["total"] == 2
        assert client.get("/api/history?decision=bogus").status_code == 422

        r_detail = client.get("/api/history/1")
        assert r_detail.status_code == 200
        assert len(r_detail.json()["top_reasons"]) == 8
        assert client.get("/api/history/99999").status_code == 404

        # 8. Fairness endpoint returns strict JSON (no NaN/Infinity)
        r_fair = client.get("/api/fairness")
        assert r_fair.status_code == 200

        def reject_nan(tok: str):
            raise AssertionError(f"Non-strict JSON constant: {tok}")

        fair_json = json.loads(r_fair.text, parse_constant=reject_nan)
        assert fair_json["test_rows"] == 6482
