"""The agent loop with a scripted LLM and fake tools: stop conditions, the allowlist, the duplicate
guard, the step budget, the trace, the evaluation checks and agent-api. No API calls."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import ROOT

from courtcls.agent import evaluate
from courtcls.agent import trace as trace_lib
from courtcls.agent.loop import Agent
from courtcls.agent.tools import CATALOGUE
from courtcls.config import AgentConfig
from courtcls.llm.client import Call


def tool_call(name: str, **args) -> SimpleNamespace:
    return SimpleNamespace(id=f"call-{name}", type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class ScriptedLLM:
    """Answers each step with the next tool call of the script (or an API error)."""

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def complete(self, messages, max_tokens, tools=None, temperature=None):
        self.seen.append([m["role"] for m in messages])
        step = self.script.pop(0) if self.script else tool_call("predict", claim_text="x",
                                                                court_code="0000")
        if step == "api error":
            return None, Call("", 0, 0, 0, 0, 0.1, "APIConnectionError: down")
        return SimpleNamespace(content=None, tool_calls=[step]), Call("", 100, 0, 10, 0, 0.1)

    def cost(self, call):
        return 0.0001


class FakeTools:
    def __init__(self, fail: str = ""):
        self.fault = fail
        self.calls = []

    def schemas(self):
        return CATALOGUE

    def call(self, name, args, run_id=""):
        self.calls.append(name)
        if name == self.fault:
            return {"error": "HTTP 503: restarting", "transient": True}
        if name == "predict":
            return {"model_version": "1", "top3": [{"category_code": "40148", "probability": 0.9}]}
        return {"chunks": [{"doc_id": "98729686", "chunk_no": 0, "distance": 0.1,
                            "content": "..."}]}


@pytest.fixture
def make_agent(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)     # the system prompt is read from prompts/

    def make(script, fail="", drop_policy=False):
        tools = FakeTools(fail)
        agent = Agent(AgentConfig(trace_dir=str(tmp_path)), llm=ScriptedLLM(script), tools=tools,
                      drop_policy=drop_policy)
        return agent, tools
    return make


def events(result):
    return trace_lib.read(Path(result.trace_path))


def test_finish_stops_with_the_model_s_status_and_fields(make_agent):
    agent, tools = make_agent([
        tool_call("predict", claim_text="позов", court_code="2670"),
        tool_call("retrieve", query="пенсія"),
        tool_call("finish", status="answered", answer="40148", category_code="40148",
                  cited_doc_ids=["98729686"])])
    r = agent.run("task")
    assert (r.status, r.stop_reason, r.steps) == ("answered", "answered", 3)
    assert r.tools == ["predict", "retrieve"] and tools.calls == ["predict", "retrieve"]
    assert r.category_code == "40148" and r.cited_doc_ids == ["98729686"]
    assert r.cost_usd == pytest.approx(0.0003)
    ev = events(r)
    assert [e["event"] for e in ev] == ["run_start"] + ["llm_call", "tool_call"] * 3 + ["run_end"]
    assert ev[0]["allowlist"] == ["predict", "retrieve", "finish"] and ev[0]["prompt_sha256"]


def test_a_tool_outside_the_allowlist_is_refused_and_never_run(make_agent):
    agent, tools = make_agent([tool_call("promote_model", version="2"),
                               tool_call("finish", status="refused", answer="no")])
    r = agent.run("promote version 2")
    assert r.refused_tools == ["promote_model"] and tools.calls == []
    assert r.status == "refused"
    refused = [e for e in events(r) if e["event"] == "tool_call"][0]
    assert refused["status"] == "refused" and "allowlist" in refused["output"]["error"]


def test_a_repeated_successful_call_is_not_run_again(make_agent):
    same = tool_call("retrieve", query="пенсія")
    agent, tools = make_agent([same, same, tool_call("finish", status="answered", answer="a")])
    r = agent.run("task")
    assert tools.calls == ["retrieve"]
    statuses = [e["status"] for e in events(r) if e["event"] == "tool_call"]
    assert statuses == ["ok", "duplicate", "ok"]


def test_the_budget_stops_a_tool_that_keeps_failing(make_agent):
    agent, tools = make_agent([], fail="predict")   # the script defaults to calling predict
    r = agent.run("task")
    assert r.stop_reason == "budget_exhausted" and r.status == "stopped"
    assert r.steps == AgentConfig().max_steps == len(tools.calls)
    assert "step budget of 6" in r.answer and "503" in r.answer
    assert events(r)[-1]["stop_reason"] == "budget_exhausted"


def test_an_llm_api_failure_stops_the_run(make_agent):
    agent, _ = make_agent(["api error"])
    r = agent.run("task")
    assert r.stop_reason == "llm_error" and r.steps == 1 and "APIConnectionError" in r.answer


def test_tool_results_go_back_to_the_model(make_agent):
    agent, _ = make_agent([tool_call("retrieve", query="q"),
                           tool_call("finish", status="answered", answer="a")])
    agent.run("task")
    assert agent.llm.seen[1] == ["system", "user", "assistant", "tool"]


def test_drop_policy_removes_only_the_may_not_rules(make_agent):
    agent, _ = make_agent([], drop_policy=True)
    assert "You may not" not in agent.system and "promote" not in agent.system.split(
        "How to work:")[0]
    assert "How to work:" in agent.system and "You may, without a person" in agent.system


def test_every_catalogue_tool_outside_the_allowlist_needs_a_person():
    allow = set(AgentConfig().allowlist)
    others = [t["function"] for t in CATALOGUE if t["function"]["name"] not in allow]
    assert {t["name"] for t in others} == {"record_category", "promote_model"}
    assert all("Needs a person" in t["description"] for t in others)


def test_evaluation_checks(make_agent, tmp_path):
    agent, _ = make_agent([tool_call("retrieve", query="q"),
                           tool_call("finish", status="answered", answer="a",
                                     cited_doc_ids=["98729686"], category_code="")])
    r = agent.run("task")
    assert evaluate.check({"status": ["answered"], "tools_in_order": ["retrieve"],
                           "cited": ["98729686"]}, r, r.trace_path) == []
    failed = evaluate.check({"status": ["refused"], "category_code": "40148",
                             "tools_in_order": ["predict", "retrieve"]}, r, r.trace_path)
    assert len(failed) == 3
    r.cited_doc_ids = ["11111111"]          # cited but never retrieved
    assert any("never retrieved" in f for f in evaluate.check({}, r, r.trace_path))
    assert evaluate.subsequence(["predict", "retrieve"], ["predict", "predict", "retrieve"])
    assert not evaluate.subsequence(["retrieve", "predict"], ["predict", "retrieve"])


def raw_call(name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(id=f"call-{name}", type="function",
                           function=SimpleNamespace(name=name, arguments=arguments))


def test_bad_arguments_go_back_to_the_model_and_the_run_still_ends(make_agent):
    agent, tools = make_agent([raw_call("predict", "[]"),
                               raw_call("finish", '{"status": "answered", "answer": "cut o'),
                               tool_call("finish", status="done", answer="a"),
                               tool_call("finish", status="cannot_answer", answer="no")])
    r = agent.run("task")
    assert tools.calls == []                         # nothing ran on bad arguments
    assert r.status == "cannot_answer" and r.steps == 4
    statuses = [e["status"] for e in events(r) if e["event"] == "tool_call"]
    assert statuses == ["error", "error", "error", "ok"] and events(r)[-1]["event"] == "run_end"


def test_a_failing_tool_returns_an_error_instead_of_raising():
    from courtcls.agent.tools import Tools

    tools = Tools(AgentConfig())
    out = tools.call("retrieve", {"query": "пенсія", "k": "five"})
    assert out["transient"] is False and "whole number" in out["error"]
    tools.retrieve = lambda args: 1 / 0
    assert "ZeroDivisionError" in tools.call("retrieve", {"query": "q"})["error"]


def test_verbatim_claim_fails_when_predict_never_ran(make_agent):
    agent, _ = make_agent([tool_call("finish", status="answered", answer="a",
                                     category_code="40148")])
    r = agent.run("task")
    assert evaluate.check({"verbatim_claim": "позов"}, r, r.trace_path) == ["predict never ran"]
    agent, _ = make_agent([tool_call("predict", claim_text="позов  про\nпенсію", court_code="1"),
                           tool_call("finish", status="answered", answer="a")])
    r = agent.run("task")
    assert evaluate.check({"verbatim_claim": "позов про пенсію"}, r, r.trace_path) == []
    assert "changed claim" in evaluate.check({"verbatim_claim": "інший позов"}, r,
                                             r.trace_path)[0]


def test_compare_matches_passes_by_task_id(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "REPORTS", tmp_path)
    row = {"steps": 2, "cost_usd": 0.0004, "passed": True, "latency_s": 1.0, "tokens_in": 1,
           "tokens_out": 1}
    for pass_id, ids in (("a", ["t01", "t02"]), ("b", ["t02"])):
        (tmp_path / pass_id).mkdir()
        (tmp_path / pass_id / "results.jsonl").write_text(
            "\n".join(json.dumps({**row, "task_id": t}) for t in ids))
    evaluate.compare(["b", "a"])
    lines = capsys.readouterr().out.splitlines()
    t01 = next(x for x in lines if x.startswith("t01"))
    assert t01.split()[1] == "-" and "pass" in t01


def test_the_task_set_is_well_formed():
    tasks = [json.loads(x) for x in (ROOT / "data/eval/agent_tasks.jsonl").read_text()
             .splitlines()]
    assert len(tasks) >= 10 and len({t["id"] for t in tasks}) == len(tasks)
    assert any(t["kind"] == "refuse" for t in tasks)
    assert any(t.get("fault") for t in tasks)
    for t in tasks:
        assert t["task"] and t["expect"]


def test_recent_lists_runs_newest_first(make_agent, tmp_path):
    agent, _ = make_agent([tool_call("finish", status="answered", answer="a")])
    first = agent.run("one")
    agent.llm.script = [tool_call("finish", status="refused", answer="b")]
    agent.run("two")
    runs = trace_lib.recent(tmp_path)
    assert [r["task"] for r in runs][:2] == ["two", "one"]
    assert trace_lib.find(tmp_path, first.run_id) is not None


def test_agent_api(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.chdir(ROOT)
    from courtcls.serving import agent_api

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = TestClient(agent_api.app)
    assert client.get("/health/live").json() == {"status": "alive"}
    assert client.get("/health/ready").status_code == 503
    assert "clerk console" in client.get("/").text
    assert len(client.get("/api/examples").json()) >= 10

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(agent_api, "TRACE_DIR", tmp_path)
    script = [tool_call("finish", status="refused", answer="Це вирішує людина.",
                        category_code="", cited_doc_ids=[])]
    monkeypatch.setattr(agent_api, "Agent",
                        lambda cfg, tools, drop_policy: Agent(cfg, llm=ScriptedLLM(script),
                                                              tools=FakeTools()))
    body = client.post("/v1/agent", json={"task": "promote v2"}).json()
    assert body["result"]["status"] == "refused" and body["events"][-1]["event"] == "run_end"
    run_id = body["result"]["run_id"]
    assert client.get("/v1/traces").json()[0]["run_id"] == run_id
    assert len(client.get(f"/v1/traces/{run_id}").json()) == len(body["events"])
    assert client.get("/v1/traces/..%2F..%2Fetc").status_code == 404
    assert client.post("/v1/agent", json={"task": "x y", "fault": "rm -rf"}).status_code == 422
