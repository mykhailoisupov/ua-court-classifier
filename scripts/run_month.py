"""Run ingest_monthly for one month and wait for the result.

    uv run python scripts/run_month.py 2021-06 [--source data/broken]

Uses `airflow backfill create` for the single logical date YYYY-MM-01, so the run gets the real data
interval [YYYY-MM-01, next month) from the DAG's CronDataIntervalTimetable. A second call for the
same month reprocesses that run (`--reprocess-behavior completed`): the idempotency check.
Exits non-zero if the run fails.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta

DAG = "ingest_monthly"


def airflow(*args: str) -> str:
    cmd = ["docker", "compose", "exec", "-T", "airflow", "airflow", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("month", help="YYYY-MM")
    ap.add_argument("--source", default="data/raw/sample")
    args = ap.parse_args()

    day = f"{args.month}-01"
    # Only used to recognise the run this call starts; the batch comes from the data interval.
    started = datetime.now(UTC) - timedelta(seconds=5)
    create = ["backfill", "create", "--dag-id", DAG, "--from-date", day, "--to-date", day,
              "--reprocess-behavior", "completed", "--max-active-runs", "1",
              "--dag-run-conf", json.dumps({"source_dir": args.source})]
    for _ in range(60):  # Airflow allows one backfill per DAG; the last one closes a bit later
        try:
            airflow(*create)
            break
        except subprocess.CalledProcessError as err:
            if "AlreadyRunningBackfill" not in err.stderr + err.stdout:
                sys.exit(err.stderr[-2000:])
            time.sleep(5)
    else:
        sys.exit("another backfill of this DAG is still running")
    print(f"backfill {DAG} for logical date {day} (source {args.source})", flush=True)

    while True:
        time.sleep(5)
        runs = json.loads(airflow("dags", "list-runs", DAG, "-o", "json"))
        mine = [r for r in runs if r["logical_date"].startswith(day) and r["start_date"]
                and datetime.fromisoformat(r["start_date"]) >= started]
        if mine and mine[0]["state"] in ("success", "failed"):
            break
    run = mine[0]
    print(f"{run['run_id']}: {run['state']}")
    if run["state"] != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
