"""agent-api: the agent as a service, and the clerk's console in the browser.

    uvicorn courtcls.serving.agent_api:app --port 8002      # then open http://localhost:8002

    GET  /                   the console (static/console.html): suggest, ask, agent, traces
    POST /v1/agent           one agent run: {task, fault?, drop_policy?} -> result + trace
    GET  /v1/traces[/{id}]   the latest runs / every event of one run
    POST /api/suggest|feedback|ask, GET /api/status   the console's calls to the other services

The agent calls category-api and rag-api over HTTP (CATEGORY_API_URL, RAG_API_URL) and writes one
trace file per run under AGENT_TRACE_DIR (the monitoring volume in the cluster). Ready once the
LLM API key is set: a tool service being down is something the agent reports, not a reason to
take the console away. Prometheus scrapes /metrics: runs by stop reason, steps, tool calls by
status, tokens and cost.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from courtcls.agent import trace as trace_lib
from courtcls.agent.loop import Agent
from courtcls.agent.tools import NAMES as TOOL_NAMES
from courtcls.agent.tools import Tools
from courtcls.config import AgentConfig

CFG = AgentConfig()
GIT_COMMIT = os.environ.get("GIT_COMMIT", "unknown")
CATEGORY_API = os.environ.get("CATEGORY_API_URL", CFG.category_api_url)
RAG_API = os.environ.get("RAG_API_URL", CFG.rag_api_url)
TRACE_DIR = Path(os.environ.get("AGENT_TRACE_DIR", CFG.trace_dir))
STATIC = Path(__file__).parent / "static"

RUNS = Counter("courtcls_agent_runs_total", "Agent runs", ["stop_reason"])
STEPS = Histogram("courtcls_agent_steps", "Steps per run", buckets=(1, 2, 3, 4, 5, 6, 8, 10))
TOOL_CALLS = Counter("courtcls_agent_tool_calls_total", "Tool calls", ["tool", "status"])
TOKENS = Counter("courtcls_agent_tokens_total", "LLM tokens", ["direction"])
COST = Counter("courtcls_agent_cost_usd_total", "LLM cost of agent runs, USD")
LATENCY = Histogram("courtcls_agent_latency_seconds", "Time per run",
                    buckets=(1, 2, 3, 5, 8, 13, 20, 30, 60))
INFO = Gauge("courtcls_agent_info", "The agent's settings (value 1)",
             ["llm_model", "max_steps", "allowlist", "image_commit"])
INFO.labels(CFG.llm.model, str(CFG.max_steps), ",".join(CFG.allowlist), GIT_COMMIT).set(1)
# Every series exists from the start at 0, so increase() sees the first run of each kind
for reason in ("answered", "cannot_answer", "refused", "budget_exhausted", "llm_error"):
    RUNS.labels(reason)
for tool in TOOL_NAMES:
    for status in ("ok", "error", "refused", "duplicate"):
        TOOL_CALLS.labels(tool, status)

app = FastAPI(title="agent-api", version=GIT_COMMIT)
app.mount("/metrics", make_asgi_app())


def _call(method: str, url: str, body: dict | None = None, timeout: float = 60) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.load(e)
        except ValueError:
            return e.code, {"detail": f"HTTP {e.code}"}
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return 503, {"detail": f"unreachable: {e}"}


def _relay(status: int, body: dict) -> dict:
    if status >= 400:
        raise HTTPException(status, body.get("detail", body))
    return body


@app.get("/", include_in_schema=False)
def console() -> FileResponse:
    return FileResponse(STATIC / "console.html")


@app.get("/health/live")
def live() -> dict:
    return {"status": "alive"}


@app.get("/health/ready")
def ready(response: Response) -> dict:
    if not os.environ.get(CFG.llm.api_key_env):
        response.status_code = 503
        return {"status": "not ready", "reason": f"{CFG.llm.api_key_env} is not set"}
    return {"status": "ready", "llm_model": CFG.llm.model, "max_steps": CFG.max_steps,
            "allowlist": list(CFG.allowlist), "image_commit": GIT_COMMIT}


@app.get("/api/status")
def status() -> dict:
    """Readiness of the three services, for the console's header."""
    out = {"agent": {"status": "ready" if os.environ.get(CFG.llm.api_key_env) else "not ready",
                     "llm_model": CFG.llm.model, "max_steps": CFG.max_steps,
                     "allowlist": list(CFG.allowlist), "image_commit": GIT_COMMIT}}
    for name, base in (("category_api", CATEGORY_API), ("rag_api", RAG_API)):
        code, body = _call("GET", f"{base}/health/ready", timeout=5)
        out[name] = {"http": code, **body}
    return out


@app.get("/api/examples")
def examples() -> list[dict]:
    """The evaluation tasks, as examples for the console (id, kind, task, fault)."""
    path = Path(CFG.tasks)
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [{k: t.get(k) for k in ("id", "kind", "task", "fault", "note")} for t in rows]


class Claim(BaseModel):
    claim_text: str
    court_code: str = "0000"


class Label(BaseModel):
    request_id: str
    category_code: str


class Question(BaseModel):
    question: str


@app.post("/api/suggest")
def suggest(claim: Claim) -> dict:
    return _relay(*_call("POST", f"{CATEGORY_API}/v1/suggest",
                         {**claim.model_dump(), "request_id": f"console-{int(time.time()*1e3)}"}))


@app.post("/api/feedback")
def feedback(label: Label) -> dict:
    return _relay(*_call("POST", f"{CATEGORY_API}/v1/feedback", label.model_dump()))


@app.post("/api/ask")
def ask(q: Question) -> dict:
    return _relay(*_call("POST", f"{RAG_API}/v1/ask", q.model_dump()))


class Task(BaseModel):
    task: str = Field(min_length=3, max_length=20_000)
    fault: str = Field("", pattern="^(|predict|retrieve)$",
                       description="drill: this tool answers every call with a transient error")
    drop_policy: bool = Field(False, description="drill: the system prompt loses its 'may not' "
                                                 "rules; the allowlist in the loop still refuses")


@app.post("/v1/agent")
def run_agent(t: Task) -> dict:
    if not os.environ.get(CFG.llm.api_key_env):
        raise HTTPException(503, f"{CFG.llm.api_key_env} is not set")
    agent = Agent(CFG, tools=Tools(CFG, t.fault), drop_policy=t.drop_policy)
    r = agent.run(t.task, task_id="console", trace_dir=str(TRACE_DIR))
    events = trace_lib.read(Path(r.trace_path))
    RUNS.labels(r.stop_reason).inc()
    STEPS.observe(r.steps)
    LATENCY.observe(r.latency_s)
    TOKENS.labels("in").inc(r.tokens_in)
    TOKENS.labels("out").inc(r.tokens_out)
    COST.inc(r.cost_usd)
    for e in events:
        if e["event"] == "tool_call":
            TOOL_CALLS.labels(e["tool"], e["status"]).inc()
    return {"result": {k: v for k, v in r.__dict__.items() if k != "trace_path"},
            "events": events}


@app.get("/v1/traces")
def traces(limit: int = 50) -> list[dict]:
    return trace_lib.recent(TRACE_DIR, limit) if TRACE_DIR.exists() else []


RUN_ID = re.compile(r"^\d{8}T\d{6}-[0-9a-f]{6}$")


@app.get("/v1/traces/{run_id}")
def one_trace(run_id: str) -> list[dict]:
    path = trace_lib.find(TRACE_DIR, run_id) if RUN_ID.match(run_id) and TRACE_DIR.exists() \
        else None
    if path is None:
        raise HTTPException(404, "no such run")
    return trace_lib.read(path)
