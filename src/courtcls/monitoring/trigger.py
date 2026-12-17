"""retrain-trigger: receives Alertmanager's webhook and starts the retraining Job.

    uvicorn courtcls.monitoring.trigger:app --port 8080

For every firing alert labelled action="retrain" it creates a Job from the jobTemplate of the
suspended CronJob `retrain` (the same as `kubectl create job --from=cronjob/retrain`), with the
alert's name, start time and value as environment variables. At most one retraining Job runs at a
time. It talks to the Kubernetes API with its ServiceAccount token (Role: get cronjobs, list and
create jobs in this namespace only).
"""

import json
import ssl
import urllib.request
from pathlib import Path

from fastapi import FastAPI, Request

SA = Path("/var/run/secrets/kubernetes.io/serviceaccount")
API = "https://kubernetes.default.svc"

app = FastAPI(title="retrain-trigger")


def k8s(method: str, path: str, body: dict | None = None) -> dict:
    token = (SA / "token").read_text()
    context = ssl.create_default_context(cafile=str(SA / "ca.crt"))
    req = urllib.request.Request(f"{API}{path}", method=method,
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {token}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=context, timeout=10) as resp:
        return json.loads(resp.read())


def start_job(alert: dict) -> str:
    ns = (SA / "namespace").read_text().strip()
    running = k8s("GET", f"/apis/batch/v1/namespaces/{ns}/jobs?labelSelector=app%3Dretrain")
    if any(not j.get("status", {}).get("completionTime") and not j.get("status", {}).get("failed")
           for j in running.get("items", [])):
        return "skipped: a retraining job is already running"
    template = k8s("GET", f"/apis/batch/v1/namespaces/{ns}/cronjobs/retrain")["spec"]["jobTemplate"]
    spec = template["spec"]
    env = [{"name": "ALERT_NAME", "value": alert["labels"].get("alertname", "")},
           {"name": "ALERT_STARTS_AT", "value": alert.get("startsAt", "")},
           {"name": "ALERT_VALUE", "value": alert.get("annotations", {}).get("value", "")}]
    for container in spec["template"]["spec"]["containers"]:
        container["env"] = container.get("env", []) + env
    job = {"apiVersion": "batch/v1", "kind": "Job",
           "metadata": {"generateName": "retrain-alert-",
                        "labels": {"app": "retrain", "trigger": "alert"},
                        "annotations": {"courtcls/alertname": env[0]["value"],
                                        "courtcls/alert-starts-at": env[1]["value"]}},
           "spec": spec}
    created = k8s("POST", f"/apis/batch/v1/namespaces/{ns}/jobs", job)
    return f"created job {created['metadata']['name']}"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/alert")
async def alert(request: Request) -> dict:
    payload = await request.json()
    results = []
    for a in payload.get("alerts", []):
        if a.get("status") == "firing" and a.get("labels", {}).get("action") == "retrain":
            result = start_job(a)
            print(f"alert {a['labels'].get('alertname')} firing since {a.get('startsAt')}: "
                  f"{result}", flush=True)
            results.append(result)
    return {"results": results}
