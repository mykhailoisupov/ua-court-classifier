"""category-api: the top-3 categories of a new claim, from the registered model.

    uvicorn courtcls.serving.category_api:app --port 8000

The model is loaded from the registry by name and alias (models:/ua-court-classifier@champion),
never from a file inside the image: promoting a version means moving the alias and restarting
the Deployment. Loading runs in the background. Until it succeeds /health/ready answers 503, so
Kubernetes sends no traffic; a missing alias or an unreachable registry keeps the service not
ready and retries. /health/live only says that the process answers.

Every answered request goes to the request log (courtcls.monitoring.logs): the drift job's
current window. Prometheus scrapes /metrics.
"""

import os
import threading
import time
import uuid
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from mlflow.tracking import MlflowClient
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from courtcls.config import ServingConfig, TrainConfig
from courtcls.data import text
from courtcls.monitoring import descriptors, logs
from courtcls.training import model as model_lib

CFG = ServingConfig()
ALIAS = os.environ.get("MODEL_ALIAS", CFG.alias)
GIT_COMMIT = os.environ.get("GIT_COMMIT", "unknown")    # baked into the image at build time

REQUESTS = Counter("courtcls_requests_total", "Requests answered", ["endpoint", "status"])
LATENCY = Histogram("courtcls_request_latency_seconds", "Time to answer /v1/suggest",
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2.5, 5))
PREDICTIONS = Counter("courtcls_predictions_total", "Top-1 suggestions", ["category"])
FALLBACKS = Counter("courtcls_fallback_total", "Answers from the rule baseline")
MODEL_INFO = Gauge("courtcls_model_info", "The loaded model (value 1)",
                   ["model", "alias", "version", "image_commit"])
READY = Gauge("courtcls_model_loaded", "1 once the model is loaded and the service is ready")


class Loaded:
    """The model and what comes with its run, set once by the loader thread."""
    model = None
    version: str = ""
    run_id: str = ""
    feature_version: str = "v1"     # text rules the model was trained with (its run's tag)
    vocabulary: set[str] = set()
    rule_table: dict = {}
    overall: list[str] = []
    error: str = "loading"


STATE = Loaded()
NAMES = pd.read_csv(CFG.categories, sep="\t", dtype=str).set_index("code").name.to_dict()


def load_forever() -> None:
    """Load models:/<name>@<alias>; on failure stay not ready and retry."""
    while STATE.model is None:
        try:
            client = MlflowClient()
            mv = client.get_model_version_by_alias(CFG.model_name, ALIAS)
            model = mlflow.sklearn.load_model(f"models:/{CFG.model_name}@{ALIAS}")
            extra = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/classes_and_rule.json")
            STATE.vocabulary = descriptors.word_vocabulary(model)
            STATE.rule_table = extra["rule_table"]
            STATE.overall = extra["classes"][:3]
            STATE.feature_version = client.get_run(mv.run_id).data.tags.get("feature_version",
                                                                            "v1")
            STATE.version, STATE.run_id = str(mv.version), mv.run_id
            STATE.model, STATE.error = model, ""
            MODEL_INFO.labels(CFG.model_name, ALIAS, STATE.version, GIT_COMMIT).set(1)
            READY.set(1)
            print(f"loaded {CFG.model_name}@{ALIAS} = version {mv.version} (run {mv.run_id})",
                  flush=True)
        except Exception as e:  # noqa: BLE001 - any failure means "not ready yet"
            STATE.error = f"{type(e).__name__}: {e}"[:300]
            print(f"model not loaded, retrying in {CFG.load_retry_s:.0f}s: {STATE.error}",
                  flush=True)
            time.sleep(CFG.load_retry_s)


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=load_forever, daemon=True).start()
    yield


app = FastAPI(title="category-api", version=GIT_COMMIT, lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


@app.get("/health/live")
def live() -> dict:
    return {"status": "alive"}


@app.get("/health/ready")
def ready(response: Response) -> dict:
    if STATE.model is None:
        response.status_code = 503
        return {"status": "not ready", "reason": STATE.error, "alias": ALIAS}
    return {"status": "ready", "model": CFG.model_name, "alias": ALIAS,
            "model_version": STATE.version, "run_id": STATE.run_id,
            "feature_version": STATE.feature_version, "image_commit": GIT_COMMIT}


class Claim(BaseModel):
    claim_text: str = Field(description="the claim as filed (the part after 'встановив')")
    court_code: str = Field(description="code of the receiving court")
    request_id: str | None = None


class Label(BaseModel):
    request_id: str
    category_code: str = Field(description="the category the clerk finally chose")


def features(claim: Claim) -> pd.DataFrame:
    """The model's input columns, computed from the request as the pipeline computes them."""
    masked = text.mask(claim.claim_text, STATE.feature_version)
    return pd.DataFrame({"claim_text": [masked], "court_code": [str(claim.court_code)],
                         "defendant_type": [text.defendant_type(masked) if masked else "unknown"]})


def rule_top3(defendant_type: str) -> list[str]:
    table = STATE.rule_table.get(defendant_type, [])
    return (table + [c for c in STATE.overall if c not in table])[:3]


@app.post("/v1/suggest")
def suggest(claim: Claim) -> dict:
    if STATE.model is None:
        REQUESTS.labels("suggest", "503").inc()
        raise HTTPException(503, "model not loaded")
    start = time.perf_counter()
    request_id = claim.request_id or uuid.uuid4().hex
    x = features(claim)
    fallback = False
    try:
        described = descriptors.describe(STATE.model, x, STATE.vocabulary).iloc[0]
        proba = STATE.model.predict_proba(x[model_lib.input_columns(TrainConfig())])[0]
        order = proba.argsort()[::-1][:3]
        top3 = [(str(STATE.model.classes_[i]), float(proba[i])) for i in order]
    except Exception as e:  # noqa: BLE001 - the clerk still gets a suggestion
        print(f"model failed, rule baseline answers: {type(e).__name__}: {e}", flush=True)
        FALLBACKS.inc()
        fallback, described = True, None
        top3 = [(c, None) for c in rule_top3(x.defendant_type[0])]
        if not top3:    # no rule table either: nothing honest to suggest
            REQUESTS.labels("suggest", "503").inc()
            raise HTTPException(503, "model failed and no rule baseline is loaded") from e
    latency = time.perf_counter() - start
    LATENCY.observe(latency)
    REQUESTS.labels("suggest", "200").inc()
    PREDICTIONS.labels(top3[0][0]).inc()
    logs.append("requests", {
        "request_id": request_id, "model_version": STATE.version, "fallback": fallback,
        "claim_text": x.claim_text[0], "court_code": x.court_code[0],
        "defendant_type": x.defendant_type[0],
        "claim_chars": None if described is None else float(described.claim_chars),
        "oov_rate": None if described is None else float(described.oov_rate),
        "court_region": x.court_code[0][:2],
        "prediction": top3[0][0], "confidence": top3[0][1],
        "top3": [c for c, _ in top3], "latency_s": latency})
    return {"request_id": request_id, "model_version": STATE.version, "fallback": fallback,
            "top3": [{"category_code": c, "name": NAMES.get(c, c), "probability": p}
                     for c, p in top3]}


@app.post("/v1/feedback")
def feedback(label: Label) -> dict:
    """The clerk's final category for an earlier request: the label that arrives late."""
    logs.append("labels", {"request_id": label.request_id, "category_code": label.category_code})
    REQUESTS.labels("feedback", "200").inc()
    return {"status": "recorded"}
