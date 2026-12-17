"""The request log and the label log: JSON lines, one file per day, under MONITOR_DIR.

category-api appends a line for every request it answers (requests/) and for every label the
clerk's final choice brings back (labels/). The drift job reads the request log as its current
window; retraining reads both. A request without a label yet is still a request: labels arrive
late, so quality is computed only over the requests that have one.
"""

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from courtcls.config import ServingConfig

_lock = threading.Lock()
# Codes stay text: read as numbers, "06" would become 6 and no longer match the reference
AGENT_PREFIX = "agent-"        # request ids of the agent's predict tool (courtcls.agent.tools)
TEXT_COLUMNS = {c: str for c in ("request_id", "category_code", "court_code", "court_region",
                                 "prediction", "model_version", "defendant_type")}


def monitor_dir() -> Path:
    return Path(os.environ.get("MONITOR_DIR", ServingConfig().monitor_dir))


def append(kind: str, record: dict) -> None:
    """Add one line to today's file of `kind` (requests or labels)."""
    now = datetime.now(UTC)
    folder = monitor_dir() / kind
    folder.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"ts": now.isoformat(), **record}, ensure_ascii=False)
    with _lock, open(folder / f"{now:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read(kind: str, since: datetime | None = None, until: datetime | None = None) -> pd.DataFrame:
    """Every line of `kind` with since < ts <= until, oldest first.

    Requests the agent sent (request_id `agent-…`) are left out: they include evaluation passes
    that repeat the same claims, so they are not the clerks' traffic the monitor watches.
    """
    folder = monitor_dir() / kind
    frames = []
    for file in sorted(folder.glob("*.jsonl")):
        day = datetime.strptime(file.stem, "%Y-%m-%d").replace(tzinfo=UTC)
        if since is not None and day.date() < since.date():
            continue
        frames.append(pd.read_json(file, lines=True, dtype=TEXT_COLUMNS))
    if not frames:
        return pd.DataFrame(columns=["ts"])
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df.ts, utc=True, format="ISO8601")
    if kind == "requests" and "request_id" in df:
        df = df[~df.request_id.fillna("").str.startswith(AGENT_PREFIX)]
    if since is not None:
        df = df[df.ts > since]
    if until is not None:
        df = df[df.ts <= until]
    return df.sort_values("ts", ignore_index=True)


def labelled(since: datetime | None = None) -> pd.DataFrame:
    """Requests joined with their latest label (column category_code); unlabelled ones dropped."""
    requests = read("requests", since)
    labels = read("labels", since)
    if requests.empty or labels.empty:
        return pd.DataFrame()
    last = labels.drop_duplicates("request_id", keep="last")[["request_id", "category_code"]]
    return requests.merge(last, on="request_id", how="inner")
