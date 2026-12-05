"""API contract tests. They load the real saved models; no network, no raw data."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

PRESETS = json.loads((Path(__file__).resolve().parents[1] / "app" / "presets.json").read_text())
client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_score_contract_and_ordering():
    probs = {}
    for p in PRESETS[:3]:
        r = client.post("/score", json=p["inputs"])
        assert r.status_code == 200, r.text
        j = r.json()
        assert 0 <= j["probability_of_default"] <= 1 and 0 <= j["pytorch_probability"] <= 1
        assert j["band"] in {"lower risk", "refer to a person", "higher risk"}
        probs[p["name"]] = j["probability_of_default"]
    assert probs["A clear lower-risk account"] < probs["A borderline account"] < probs["A higher-risk account"]


def test_bands_match_presets():
    bands = [client.post("/score", json=p["inputs"]).json()["band"] for p in PRESETS[:3]]
    assert bands == ["lower risk", "refer to a person", "higher risk"]


def test_invalid_input_is_rejected_with_field_names():
    r = client.post("/score", json=PRESETS[3]["inputs"])
    assert r.status_code == 422
    fields = {d["loc"][-1] for d in r.json()["detail"]}
    assert {"AGE", "PAY_1"} <= fields


def test_missing_field_rejected():
    bad = dict(PRESETS[0]["inputs"])
    bad.pop("LIMIT_BAL")
    assert client.post("/score", json=bad).status_code == 422


def test_form_serves_with_presets():
    r = client.get("/")
    assert r.status_code == 200 and "Credit-default scorer" in r.text and "__PRESETS__" not in r.text


def test_rate_limit(monkeypatch):
    import app.main as m
    monkeypatch.setattr(m, "LIMIT_PER_HOUR", 2)
    m.hits.clear()
    ok = PRESETS[0]["inputs"]
    assert [client.post("/score", json=ok).status_code for _ in range(3)] == [200, 200, 429]
    m.hits.clear()
