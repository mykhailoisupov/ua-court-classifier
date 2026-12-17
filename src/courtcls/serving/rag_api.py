"""rag-api: answers a question about earlier rulings from the retrieved chunks.

    uvicorn courtcls.serving.rag_api:app --port 8001

A thin service: the embedding model runs here on the CPU, the chunks live in pgvector, and the
LLM is an OpenAI-compatible API called over HTTP, so no language model runs in the cluster. The
model, prompt files and top-k come from RagConfig in courtcls.config, exactly as in the
evaluation. /health/ready answers 503 until the embedding model is loaded, the index for these
settings exists and the API key is set.
"""

import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from courtcls.config import RagConfig
from courtcls.data import pipeline
from courtcls.llm.client import LLM, file_sha256, render, usage_metrics
from courtcls.llm.rag import Embedder, connect, index_info, index_key, retrieve

CFG = RagConfig()
GIT_COMMIT = os.environ.get("GIT_COMMIT", "unknown")
CITATION = re.compile(r"\[(\d{5,})\]")

REQUESTS = Counter("courtcls_rag_requests_total", "Questions answered", ["status"])
RETRIEVALS = Counter("courtcls_rag_retrievals_total", "Retrieval-only requests (/v1/retrieve)")
LATENCY = Histogram("courtcls_rag_latency_seconds", "Time to answer, by stage", ["stage"],
                    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20))
TOKENS = Counter("courtcls_rag_tokens_total", "LLM tokens", ["direction"])
COST = Counter("courtcls_rag_cost_usd_total", "LLM cost in USD, from the configured prices")
INFO = Gauge("courtcls_rag_info", "The loaded index (value 1)",
             ["index_key", "llm_model", "top_k", "image_commit"])
READY = Gauge("courtcls_rag_ready", "1 once the service is ready")


class Loaded:
    embedder = None
    llm = None
    key: str = ""
    error: str = "loading"


STATE = Loaded()


def load_forever() -> None:
    while STATE.llm is None:
        try:
            if not os.environ.get(CFG.llm.api_key_env):
                raise RuntimeError(f"{CFG.llm.api_key_env} is not set")
            key = index_key(CFG.retrieval, pipeline.data_version(Path.cwd()))
            con = connect()
            info = index_info(con, key)
            con.close()
            if info is None:
                raise RuntimeError(f"index {key} not built (scripts/k8s/up.sh builds it)")
            STATE.embedder = STATE.embedder or Embedder(CFG.retrieval)
            STATE.key, STATE.llm, STATE.error = key, LLM(CFG.llm), ""
            INFO.labels(key, CFG.llm.model, str(CFG.retrieval.top_k), GIT_COMMIT).set(1)
            READY.set(1)
            print(f"ready: index {key} ({info['chunks']} chunks), LLM {CFG.llm.model}", flush=True)
        except Exception as e:  # noqa: BLE001 - not ready yet; retry
            STATE.error = f"{type(e).__name__}: {e}"[:300]
            print(f"not ready, retrying in 15s: {STATE.error}", flush=True)
            time.sleep(15)


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=load_forever, daemon=True).start()
    yield


app = FastAPI(title="rag-api", version=GIT_COMMIT, lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


@app.get("/health/live")
def live() -> dict:
    return {"status": "alive"}


@app.get("/health/ready")
def ready(response: Response) -> dict:
    if STATE.llm is None:
        response.status_code = 503
        return {"status": "not ready", "reason": STATE.error}
    return {"status": "ready", "index_key": STATE.key, "llm_model": CFG.llm.model,
            "top_k": CFG.retrieval.top_k, "answer_prompt_sha256": file_sha256(CFG.answer_prompt),
            "image_commit": GIT_COMMIT}


class Question(BaseModel):
    question: str = Field(description="a question about earlier rulings, in Ukrainian")


class Query(BaseModel):
    query: str = Field(description="what to look for in earlier rulings, in Ukrainian")
    k: int = Field(CFG.retrieval.top_k, ge=1, le=10, description="how many chunks")
    max_chars: int = Field(1500, ge=100, le=CFG.retrieval.chunk_size,
                           description="each chunk is cut to this many characters")


def search(query: str, k: int) -> list[dict]:
    """The k chunks nearest to the query; the retrieval half of /v1/ask, without the LLM."""
    if STATE.llm is None:
        REQUESTS.labels("503").inc()
        raise HTTPException(503, "not ready")
    start = time.perf_counter()
    con = connect()
    try:
        chunks = retrieve(con, STATE.key, STATE.embedder.queries([query])[0], k)
    finally:
        con.close()
    LATENCY.labels("retrieval").observe(time.perf_counter() - start)
    return chunks


@app.post("/v1/retrieve")
def retrieve_chunks(q: Query) -> dict:
    """Top-k chunks of earlier rulings for a query: no LLM call, no cost (the agent's tool)."""
    start = time.perf_counter()
    chunks = search(q.query, q.k)
    RETRIEVALS.inc()
    return {"index_key": STATE.key, "latency_s": round(time.perf_counter() - start, 3),
            "chunks": [{"doc_id": c["doc_id"], "chunk_no": c["chunk_no"],
                        "distance": round(float(c["distance"]), 4),
                        "content": c["content"][:q.max_chars]} for c in chunks]}


@app.post("/v1/ask")
def ask(q: Question) -> dict:
    start = time.perf_counter()
    chunks = search(q.question, CFG.retrieval.top_k)
    prompt = render(CFG.answer_prompt, question=q.question, context="\n\n".join(
        f"[{c['doc_id']}] {c['content']}" for c in chunks))
    call = STATE.llm.chat(prompt, CFG.answer_max_tokens)
    if call.error:
        REQUESTS.labels("502").inc()
        raise HTTPException(502, f"LLM call failed: {call.error[:200]}")
    usage = usage_metrics([call], CFG.llm)
    LATENCY.labels("answer").observe(call.latency_s)
    LATENCY.labels("total").observe(time.perf_counter() - start)
    TOKENS.labels("in").inc(call.tokens_in)
    TOKENS.labels("out").inc(call.tokens_out)
    COST.inc(usage["cost_usd"])
    REQUESTS.labels("200").inc()
    return {"answer": call.text, "cited": sorted(set(CITATION.findall(call.text))),
            "retrieved": [{"doc_id": c["doc_id"], "chunk_no": c["chunk_no"],
                           "distance": round(float(c["distance"]), 4)} for c in chunks],
            "llm_model": CFG.llm.model, "tokens_in": call.tokens_in,
            "tokens_out": call.tokens_out, "cost_usd": usage["cost_usd"],
            "latency_s": round(time.perf_counter() - start, 3)}
