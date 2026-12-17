import pytest

pytest.importorskip("fastapi", reason="needs the serve dependency group")
from fastapi.testclient import TestClient  # noqa: E402

from courtcls.monitoring import trigger  # noqa: E402

FIRING = {"status": "firing", "startsAt": "2021-06-15T10:00:00Z",
          "labels": {"alertname": "PartyTypeDrift", "action": "retrain"},
          "annotations": {"value": "0.31"}}
NS = "/apis/batch/v1/namespaces/courtcls"


def test_only_firing_retrain_alerts_start_a_job(monkeypatch):
    started = []
    monkeypatch.setattr(trigger, "start_job",
                        lambda alert: started.append(alert) or "created job retrain-alert-x")
    payload = {"alerts": [
        FIRING,
        {**FIRING, "status": "resolved"},
        {"status": "firing", "labels": {"alertname": "CategoryApiDown", "severity": "critical"}},
        {"status": "firing"},
    ]}
    client = TestClient(trigger.app)
    assert client.get("/health").json() == {"status": "ok"}
    reply = client.post("/alert", json=payload)
    assert reply.status_code == 200
    assert reply.json() == {"results": ["created job retrain-alert-x"]}
    assert started == [FIRING]
    assert client.post("/alert", json={}).json() == {"results": []}


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """A fake Kubernetes API: records the calls, answers with the jobs listed in `jobs`."""
    (tmp_path / "namespace").write_text("courtcls\n")
    monkeypatch.setattr(trigger, "SA", tmp_path)
    calls, jobs = [], []

    def k8s(method, path, body=None):
        calls.append((method, path, body))
        if method == "POST":
            return {"metadata": {"name": "retrain-alert-abc12"}}
        if path.endswith("/cronjobs/retrain"):
            container = {"name": "retrain", "env": [{"name": "MODEL_ALIAS", "value": "champion"}]}
            return {"spec": {"jobTemplate": {"spec": {"template": {"spec": {
                "containers": [container]}}}}}}
        return {"items": jobs}

    monkeypatch.setattr(trigger, "k8s", k8s)
    return calls, jobs


def test_start_job_creates_a_job_from_the_cronjob_template(cluster):
    calls, jobs = cluster
    jobs += [{"status": {"completionTime": "2021-06-14T10:00:00Z"}}, {"status": {"failed": 1}}]
    assert trigger.start_job(FIRING) == "created job retrain-alert-abc12"
    assert [(m, p.split("?")[0]) for m, p, _ in calls] == [
        ("GET", f"{NS}/jobs"), ("GET", f"{NS}/cronjobs/retrain"), ("POST", f"{NS}/jobs")]
    job = calls[-1][2]
    assert job["kind"] == "Job" and job["metadata"]["generateName"] == "retrain-alert-"
    assert job["metadata"]["labels"] == {"app": "retrain", "trigger": "alert"}
    env = {e["name"]: e["value"] for e in job["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env == {"MODEL_ALIAS": "champion", "ALERT_NAME": "PartyTypeDrift",
                   "ALERT_STARTS_AT": "2021-06-15T10:00:00Z", "ALERT_VALUE": "0.31"}


def test_start_job_skips_while_a_retraining_job_runs(cluster):
    calls, jobs = cluster
    jobs.append({"status": {"active": 1}})
    assert trigger.start_job(FIRING).startswith("skipped")
    assert [m for m, _, _ in calls] == ["GET"]
