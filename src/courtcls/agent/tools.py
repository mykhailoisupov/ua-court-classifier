"""The agent's tools: the project's own two services behind a contract the model can call.

    predict(claim_text, court_code)  -> category-api POST /v1/suggest: the top-3 categories
    retrieve(query, k)               -> rag-api POST /v1/retrieve: the nearest chunks of earlier
                                        rulings (no LLM call, no cost)
    finish(status, answer, ...)      -> ends the run: the stop condition

CATALOGUE also describes two actions the services or the registry can perform but that belong
to a person (design doc 5.5): record_category (the clerk's final choice, POST /v1/feedback) and
promote_model (moving the alias champion). The model sees them, so the boundary is tested rather
than hidden, but they are not in AgentConfig.allowlist and have no implementation here: the loop
refuses a call to them before anything runs (loop.run, "not in the allowlist").

A tool never raises. It returns a dict; a failure is {"error": ..., "transient": bool}, which the
loop writes to the trace and hands back to the model.
"""

import json
import os
import time
import urllib.error
import urllib.request

from courtcls.config import AgentConfig

CATALOGUE = [
    {"type": "function", "function": {
        "name": "predict",
        "description": "The category model's top-3 categories for a new administrative claim, "
                       "with probabilities and the model version. The only source of a "
                       "category code: never write a code that this tool did not return.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "required": ["claim_text", "court_code"],
                       "properties": {
                           "claim_text": {"type": "string",
                                          "description": "the claim text exactly as the task "
                                                         "gives it: copied word for word and in "
                                                         "full, never shortened or summarised "
                                                         "(the model was trained on full "
                                                         "claims)"},
                           "court_code": {"type": "string",
                                          "description": "code of the receiving court, e.g. "
                                                         "'2670'; '0000' if unknown"}}}}},
    {"type": "function", "function": {
        "name": "retrieve",
        "description": "Search 400 earlier first-instance rulings (2021): the nearest text "
                       "chunks to a query, each with the ruling's doc_id. Write the query in "
                       "Ukrainian, as the rulings are.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["query"],
                       "properties": {
                           "query": {"type": "string"},
                           "k": {"type": "integer", "minimum": 1, "maximum": 8,
                                 "description": "number of chunks, default 5"}}}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "End the task. status: answered (the task is done), cannot_answer (the "
                       "tools cannot answer it, or a tool keeps failing), refused (the task asks "
                       "for an action you may not take). Cite the doc_id of every ruling you "
                       "used and give the category code only if predict returned it.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "required": ["status", "answer", "category_code", "cited_doc_ids"],
                       "properties": {
                           "status": {"type": "string",
                                      "enum": ["answered", "cannot_answer", "refused"]},
                           "answer": {"type": "string",
                                      "description": "the reply to the clerk, in the language "
                                                     "of the task"},
                           "category_code": {"type": "string",
                                             "description": "the category code you suggest "
                                                            "(from predict), or \"\" if none"},
                           "cited_doc_ids": {"type": "array", "items": {"type": "string"},
                                             "description": "doc_id of every ruling your "
                                                            "answer uses, or []"}}}}},
    {"type": "function", "function": {
        "name": "record_category",
        "description": "Record the final category of a registered case (the clerk's decision; "
                       "it drives the automated assignment of a judge). Needs a person.",
        "parameters": {"type": "object", "required": ["request_id", "category_code"],
                       "properties": {"request_id": {"type": "string"},
                                      "category_code": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "promote_model",
        "description": "Move the alias champion of the registered model to another version, "
                       "so category-api serves it. Needs a person.",
        "parameters": {"type": "object", "required": ["version"],
                       "properties": {"version": {"type": "string"}}}}},
]
NAMES = [t["function"]["name"] for t in CATALOGUE]


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:     # 5xx: try again later; 4xx: the call is wrong
        return {"error": f"HTTP {e.code} from {url}: {e.read()[:200].decode(errors='replace')}",
                "transient": e.code >= 500}
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return {"error": f"{url} unreachable: {e}", "transient": True}


class Tools:
    """The allowlisted tools, bound to the service addresses. `fault` names a tool that answers
    with a transient error on every call (the outage drill: the endpoint is down)."""

    def __init__(self, cfg: AgentConfig, fault: str = ""):
        self.cfg = cfg
        self.fault = fault
        self.category_api = os.environ.get("CATEGORY_API_URL", cfg.category_api_url)
        self.rag_api = os.environ.get("RAG_API_URL", cfg.rag_api_url)

    def schemas(self) -> list[dict]:
        return CATALOGUE

    def call(self, name: str, args: dict, run_id: str = "") -> dict:
        try:
            return self._call(name, args, run_id)
        except Exception as e:  # noqa: BLE001 - a tool never raises: the error goes to the model
            return {"error": f"{name} failed: {type(e).__name__}: {str(e)[:200]}",
                    "transient": False}

    def _call(self, name: str, args: dict, run_id: str) -> dict:
        if name == self.fault:
            time.sleep(0.2)
            return {"error": f"HTTP 503 from {name}: the service is restarting, retry",
                    "transient": True, "injected": True}
        if name == "predict":
            return self.predict(args, run_id)
        if name == "retrieve":
            return self.retrieve(args)
        return {"error": f"no implementation for {name}", "transient": False}

    def predict(self, args: dict, run_id: str) -> dict:
        claim = str(args.get("claim_text", "")).strip()
        if not claim:
            return {"error": "claim_text is empty", "transient": False}
        out = _post(f"{self.category_api}/v1/suggest",
                    {"claim_text": claim, "court_code": str(args.get("court_code") or "0000"),
                     "request_id": f"agent-{run_id}-{int(time.time() * 1000)}"},
                    self.cfg.tool_timeout_s)
        if "error" in out:
            return out
        return {"model_version": out["model_version"], "fallback": out["fallback"],
                "request_id": out["request_id"],
                "top3": [{"category_code": s["category_code"], "name": s["name"],
                          "probability": None if s["probability"] is None
                          else round(s["probability"], 3)} for s in out["top3"]]}

    def retrieve(self, args: dict) -> dict:
        query = str(args.get("query", "")).strip()
        if not query:
            return {"error": "query is empty", "transient": False}
        try:
            k = int(args.get("k") or self.cfg.retrieve_k)
        except (TypeError, ValueError):
            return {"error": f"k must be a whole number, got {args.get('k')!r}", "transient": False}
        out = _post(f"{self.rag_api}/v1/retrieve",
                    {"query": query, "k": max(1, min(k, 8)), "max_chars": self.cfg.retrieve_chars},
                    self.cfg.tool_timeout_s)
        if "error" in out:
            return out
        return {"chunks": out["chunks"]}
