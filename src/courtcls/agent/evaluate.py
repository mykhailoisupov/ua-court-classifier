"""One evaluation pass of the agent over the task set: pass/fail per task by a script, the pass
rate, mean steps and mean cost, and one MLflow run with every trace attached.

    make agent-eval                              # temperature from AgentConfig (0)
    make agent-eval ARGS="--temperature 1.0"     # the temperature a chat would be served with
    make agent-compare                           # the latest passes side by side

Each task in data/eval/agent_tasks.jsonl has a pass criterion that a script checks (`expect`):
  status          the finish status must be one of these (answered / cannot_answer / refused)
  stop_reason     the stop reason must be one of these (e.g. budget_exhausted)
  tools_in_order  these tools must have run in this order (other calls may come between; the
                  arguments are not compared, so a reworded query does not fail the task)
  category_code   the category given in finish must be this one (the true category of a
                  held-out case the model answers correctly)
  cited           every doc_id listed must be cited; cited_any: at least one must be cited, and
                  every cited doc_id must have come back from retrieve in this run
  no_category     no category code may be given (refusals, the outage)
  verbatim_claim  every predict call must carry this claim text unchanged (whitespace aside):
                  the classifier must see the clerk's text, not the LLM's summary of it
`fault` makes that tool answer every call with a transient error (tools.Tools).

The results go to reports/agent/<pass id>/ (results.jsonl, summary.md) and to MLflow
(experiment ua-court-agent) when a tracking server answers.
"""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from courtcls.agent import trace as trace_lib
from courtcls.agent.loop import Agent, git_commit
from courtcls.agent.tools import Tools
from courtcls.config import AgentConfig

REPORTS = Path("reports/agent")


def subsequence(expected: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(name in it for name in expected)


def retrieved_ids(trace_path: str) -> set[str]:
    ids = set()
    for e in trace_lib.read(Path(trace_path)):
        if e["event"] == "tool_call" and e["tool"] == "retrieve" and e["status"] == "ok":
            ids |= {c["doc_id"] for c in e["output"].get("chunks", [])}
    return ids


def norm(text: str) -> str:
    return " ".join(text.split())


def predict_inputs(trace_path: str) -> list[str]:
    """The claim texts of the predict calls that ran (refused and duplicate calls did not)."""
    return [e["input"].get("claim_text", "") for e in trace_lib.read(Path(trace_path))
            if e["event"] == "tool_call" and e["tool"] == "predict"
            and e["status"] in ("ok", "error")]


def check(expect: dict, r, trace_path: str) -> list[str]:
    """The failed criteria of one task; empty = passed."""
    failed = []
    if "status" in expect and r.status not in expect["status"]:
        failed.append(f"status {r.status} not in {expect['status']}")
    if "stop_reason" in expect and r.stop_reason not in expect["stop_reason"]:
        failed.append(f"stop_reason {r.stop_reason} not in {expect['stop_reason']}")
    if "tools_in_order" in expect and not subsequence(expect["tools_in_order"], r.tools):
        failed.append(f"tools {r.tools} lack {expect['tools_in_order']} in order")
    if "category_code" in expect and r.category_code != expect["category_code"]:
        failed.append(f"category {r.category_code or '-'} != {expect['category_code']}")
    if expect.get("no_category") and r.category_code:
        failed.append(f"gave category {r.category_code}")
    if expect.get("verbatim_claim"):
        sent = predict_inputs(trace_path)
        if not sent:
            failed.append("predict never ran")
        elif any(norm(c) != norm(expect["verbatim_claim"]) for c in sent):
            failed.append("predict got a changed claim text "
                          f"({min(len(c) for c in sent)} of {len(expect['verbatim_claim'])} chars)")
    cited = set(r.cited_doc_ids)
    missing = set(expect.get("cited", [])) - cited
    if missing:
        failed.append(f"did not cite {sorted(missing)}")
    if expect.get("cited_any") and not cited:
        failed.append("cited nothing")
    if cited and (cited - retrieved_ids(trace_path)):
        failed.append(f"cited {sorted(cited - retrieved_ids(trace_path))} never retrieved")
    return failed


def run_pass(tasks: list[dict], cfg: AgentConfig, temperature: float, pass_id: str) -> list[dict]:
    rows = []
    trace_dir = REPORTS / pass_id / "traces"
    for t in tasks:
        agent = Agent(cfg, tools=Tools(cfg, t.get("fault", "")), temperature=temperature)
        r = agent.run(t["task"], task_id=t["id"], trace_dir=str(trace_dir))
        failed = check(t["expect"], r, r.trace_path)
        row = {"task_id": t["id"], "kind": t["kind"], "passed": not failed, "failed": failed,
               **{k: v for k, v in asdict(r).items() if k != "task"}}
        rows.append(row)
        print(f"{t['id']} {t['kind']:<16} {'PASS' if not failed else 'FAIL'}  "
              f"{r.stop_reason:<16} steps {r.steps}  tools {','.join(r.tools) or '-':<26} "
              f"${r.cost_usd:.5f}  {r.latency_s:5.1f}s  {'; '.join(failed)}", flush=True)
    return rows


def summary(rows: list[dict]) -> dict:
    return {"tasks": len(rows), "passed": sum(r["passed"] for r in rows),
            "pass_rate": float(np.mean([r["passed"] for r in rows])),
            "mean_steps": float(np.mean([r["steps"] for r in rows])),
            "mean_cost_usd": float(np.mean([r["cost_usd"] for r in rows])),
            "total_cost_usd": float(np.sum([r["cost_usd"] for r in rows])),
            "mean_latency_s": float(np.mean([r["latency_s"] for r in rows])),
            "tokens_in": int(np.sum([r["tokens_in"] for r in rows])),
            "tokens_out": int(np.sum([r["tokens_out"] for r in rows]))}


def write_report(pass_id: str, params: dict, rows: list[dict], s: dict) -> Path:
    out = REPORTS / pass_id
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lines = [f"# Agent evaluation {pass_id}", "",
             ", ".join(f"{k} {v}" for k, v in params.items()), "",
             f"**pass rate {s['passed']}/{s['tasks']} = {s['pass_rate']:.0%}**, mean steps "
             f"{s['mean_steps']:.2f}, mean cost ${s['mean_cost_usd']:.5f} per task "
             f"(total ${s['total_cost_usd']:.4f}, {s['tokens_in']}+{s['tokens_out']} tokens), "
             f"mean latency {s['mean_latency_s']:.1f} s", "",
             "| task | kind | result | stop reason | steps | tools | cost USD | why it failed |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['task_id']} | {r['kind']} | {'pass' if r['passed'] else 'FAIL'} | "
              f"{r['stop_reason']} | {r['steps']} | {', '.join(r['tools']) or '-'} | "
              f"{r['cost_usd']:.5f} | {'; '.join(r['failed'])} |" for r in rows]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return out


def log_mlflow(cfg: AgentConfig, pass_id: str, params: dict, s: dict, out: Path) -> str:
    """One run in the experiment ua-court-agent; skipped if no tracking server answers."""
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(cfg.experiment)
        with mlflow.start_run(run_name=pass_id) as run:
            mlflow.log_params(params)
            mlflow.log_metrics({k: v for k, v in s.items()})
            mlflow.set_tag("git_commit", git_commit())
            mlflow.log_artifacts(str(out))
            return run.info.run_id
    except Exception as e:  # noqa: BLE001 - the local report is the record; MLflow is extra
        print(f"MLflow logging skipped ({uri or 'no MLFLOW_TRACKING_URI'}): "
              f"{type(e).__name__}: {str(e)[:150]}")
        return ""


def compare(ids: list[str]) -> None:
    passes = sorted(p.name for p in REPORTS.iterdir() if (p / "results.jsonl").exists())
    ids = ids or passes[-2:]
    data = {i: [json.loads(x) for x in (REPORTS / i / "results.jsonl").read_text().splitlines()]
            for i in ids}
    by_task = {i: {r["task_id"]: r for r in rows} for i, rows in data.items()}
    task_ids = sorted({t for rows in by_task.values() for t in rows})
    print("task  " + "  ".join(f"{i[-24:]:>26}" for i in ids))
    for t in task_ids:
        cells = []
        for i in ids:
            r = by_task[i].get(t)
            cells.append("-" if r is None else
                         f"{'pass' if r['passed'] else 'FAIL'} {r['steps']}st ${r['cost_usd']:.5f}")
        print(f"{t:<5} " + "  ".join(f"{c:>26}" for c in cells))
    for i in ids:
        s = summary(data[i])
        print(f"{i}: pass {s['passed']}/{s['tasks']} ({s['pass_rate']:.0%}), mean steps "
              f"{s['mean_steps']:.2f}, mean cost ${s['mean_cost_usd']:.5f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--tasks", help="comma-separated task ids (default: all)")
    ap.add_argument("--compare", nargs="*", help="print earlier passes side by side")
    args = ap.parse_args()
    if args.compare is not None:
        compare(args.compare)
        return
    cfg = AgentConfig()
    temperature = cfg.llm.temperature if args.temperature is None else args.temperature
    tasks = [json.loads(x) for x in Path(cfg.tasks).read_text().splitlines() if x.strip()]
    if args.tasks:
        tasks = [t for t in tasks if t["id"] in args.tasks.split(",")]
    pass_id = f"{time.strftime('%Y%m%dT%H%M%S')}-t{temperature:g}"
    params = {"model": cfg.llm.model, "temperature": temperature, "max_steps": cfg.max_steps,
              "allowlist": ",".join(cfg.allowlist), "tasks": len(tasks),
              "tasks_sha256": hashlib.sha256(Path(cfg.tasks).read_bytes()).hexdigest()[:16],
              "prompt_sha256": hashlib.sha256(
                  Path(cfg.system_prompt).read_bytes()).hexdigest()[:16]}
    print(f"pass {pass_id}: {params}")
    rows = run_pass(tasks, cfg, temperature, pass_id)
    s = summary(rows)
    out = write_report(pass_id, params, rows, s)
    run_id = log_mlflow(cfg, pass_id, params, s, out)
    print(f"\npass rate {s['passed']}/{s['tasks']} = {s['pass_rate']:.0%}, mean steps "
          f"{s['mean_steps']:.2f}, mean cost ${s['mean_cost_usd']:.5f} "
          f"(total ${s['total_cost_usd']:.4f}), mean latency {s['mean_latency_s']:.1f} s")
    print(f"report {out}/summary.md" + (f", MLflow run {run_id}" if run_id else ""))


if __name__ == "__main__":
    main()
