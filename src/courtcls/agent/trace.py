"""The trace of one agent run: JSON lines, one event per line, written as the run goes.

    <trace dir>/<YYYY-MM-DD>/<run_id>.jsonl

Events, in order: run_start (task, model, temperature, budget, allowlist, prompt hash, commit),
then per step an llm_call (tokens in/cached/out, cost, latency, the tool it asked for) and a
tool_call (tool, input, status ok|error|refused|duplicate, output, latency, cost), and run_end
(status, stop reason, answer, totals). A crashed run still leaves every event before the crash.
"""

import json
import time
from datetime import UTC, datetime
from pathlib import Path


class Trace:
    def __init__(self, root: Path, run_id: str):
        self.run_id = run_id
        self.path = root / datetime.now(UTC).strftime("%Y-%m-%d") / f"{run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields) -> None:
        record = {"run_id": self.run_id, "event": event, "ts": round(time.time(), 3), **fields}
        with self.path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def find(root: Path, run_id: str) -> Path | None:
    hits = sorted(root.glob(f"*/{run_id}.jsonl"))
    return hits[0] if hits else None


def recent(root: Path, limit: int = 50) -> list[dict]:
    """The run_end (or run_start, if the run never ended) of the latest runs, newest first."""
    files = sorted(root.glob("*/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for path in files[:limit]:
        events = read(path)
        if not events:
            continue
        start, end = events[0], events[-1]
        out.append({"run_id": start["run_id"], "task": start.get("task", ""),
                    "task_id": start.get("task_id", ""), "started": start["ts"],
                    "status": end.get("status", "running"),
                    "stop_reason": end.get("stop_reason", ""), "steps": end.get("steps"),
                    "cost_usd": end.get("cost_usd"), "latency_s": end.get("latency_s")})
    return out
