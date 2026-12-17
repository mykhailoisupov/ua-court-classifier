import pytest
from conftest import ROOT

pytest.importorskip("fastapi", reason="needs the serve dependency group")
from fastapi.testclient import TestClient  # noqa: E402

from courtcls.monitoring import descriptors, logs  # noqa: E402

CLAIM = {"claim_text": "ОСОБА_1 звернувся до відділу державної виконавчої служби про те, що "
                       "державний виконавець не виконав судове рішення у справі 320/1234/21",
         "court_code": "0740"}


class BrokenModel:
    classes_ = ["40030"]

    def predict_proba(self, x):
        raise RuntimeError("model is broken")


@pytest.fixture
def api(monkeypatch, monitor_dir):
    """The module with an empty STATE, as before the loader thread has loaded anything."""
    monkeypatch.chdir(ROOT)     # the module reads prompts/categories.tsv when imported
    from courtcls.serving import category_api

    for name, value in {"model": None, "version": "", "run_id": "", "vocabulary": set(),
                        "rule_table": {}, "overall": [], "error": "loading"}.items():
        monkeypatch.setattr(category_api.STATE, name, value)
    return category_api


@pytest.fixture
def client(api):
    return TestClient(api.app)      # not entered as a context: the lifespan never runs


def load(api, model, **state) -> None:
    """What load_forever sets once the registry answers."""
    api.STATE.model, api.STATE.version, api.STATE.run_id, api.STATE.error = model, "7", "run1", ""
    for name, value in state.items():
        setattr(api.STATE, name, value)


def test_not_ready_until_the_model_is_loaded(api, client, fitted_model):
    assert client.get("/health/live").status_code == 200
    ready = client.get("/health/ready")
    assert ready.status_code == 503 and ready.json()["reason"] == "loading"
    assert client.post("/v1/suggest", json=CLAIM).status_code == 503
    assert logs.read("requests").empty

    load(api, fitted_model)
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready" and ready.json()["model_version"] == "7"
    assert client.get("/health/live").json() == {"status": "alive"}


def test_suggest_returns_top3_and_logs_the_request(api, client, fitted_model):
    load(api, fitted_model, vocabulary=descriptors.word_vocabulary(fitted_model))
    reply = client.post("/v1/suggest", json=CLAIM)
    assert reply.status_code == 200
    body = reply.json()
    assert body["model_version"] == "7" and body["fallback"] is False
    top3 = body["top3"]
    assert len(top3) == 3 and top3[0]["category_code"] == "40050"
    assert all(s["name"] == api.NAMES[s["category_code"]] for s in top3)
    probabilities = [s["probability"] for s in top3]
    assert probabilities == sorted(probabilities, reverse=True) and 0.25 < sum(probabilities) <= 1

    row = logs.read("requests").iloc[0]
    assert row.request_id == body["request_id"] and row.model_version == "7"
    assert row.prediction == "40050" and row.top3 == [s["category_code"] for s in top3]
    assert row.defendant_type == "enforcement" and row.court_region == "07"
    # The log holds the masked text the model saw, and the drift descriptors
    assert "[CASE]" in row.claim_text and "320/1234/21" not in row.claim_text
    assert row.claim_chars == len(row.claim_text) and 0 < row.oov_rate < 1
    assert row.confidence == pytest.approx(probabilities[0])


def test_suggest_keeps_the_callers_request_id(api, client, fitted_model):
    load(api, fitted_model)
    reply = client.post("/v1/suggest", json={**CLAIM, "request_id": "case-42"})
    assert reply.json()["request_id"] == "case-42"
    assert client.post("/v1/suggest", json={"claim_text": "без суду"}).status_code == 422


def test_feedback_records_the_label(api, client, fitted_model):
    load(api, fitted_model)
    request_id = client.post("/v1/suggest", json=CLAIM).json()["request_id"]
    reply = client.post("/v1/feedback", json={"request_id": request_id, "category_code": "40050"})
    assert reply.status_code == 200 and reply.json() == {"status": "recorded"}
    labelled = logs.labelled()
    assert labelled.request_id.tolist() == [request_id]
    assert labelled.category_code.tolist() == ["40050"]


def test_rule_baseline_answers_when_the_model_fails(api, client):
    load(api, BrokenModel(), rule_table={"enforcement": ["40050"]},
         overall=["40030", "40050", "40054"])
    reply = client.post("/v1/suggest", json=CLAIM)
    assert reply.status_code == 200
    body = reply.json()
    assert body["fallback"] is True
    # The party type's categories first, then the most frequent ones overall
    assert [s["category_code"] for s in body["top3"]] == ["40050", "40030", "40054"]
    assert all(s["probability"] is None and s["name"] != s["category_code"] for s in body["top3"])
    row = logs.read("requests").iloc[0]
    assert bool(row.fallback) and row.prediction == "40050"
    assert row[["claim_chars", "oov_rate", "confidence"]].isna().all()


def test_no_fallback_left_means_503_not_a_crash(api, client):
    load(api, BrokenModel(), rule_table={}, overall=[])
    reply = client.post("/v1/suggest", json=CLAIM)
    assert reply.status_code == 503 and "no rule baseline" in reply.json()["detail"]


def test_the_claim_is_masked_with_the_text_rules_of_the_loaded_model(api, monkeypatch):
    claim = api.Claim(claim_text="позов у справі № 640/12345/2021", court_code="2670")
    monkeypatch.setattr(api.STATE, "feature_version", "v1")
    assert api.features(claim).claim_text[0] == "позов у справі № 640/12345/2021"
    monkeypatch.setattr(api.STATE, "feature_version", "v2")
    assert api.features(claim).claim_text[0] == "позов у справі № [CASE]"
