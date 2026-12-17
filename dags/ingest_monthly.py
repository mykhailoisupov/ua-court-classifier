"""ingest_monthly: one month of first rulings -> clean layer -> quality gate -> feature table.

Batch = the run's data interval, never the clock. Airflow 3 cron schedules no longer create data
intervals, so the interval is declared explicitly with CronDataIntervalTimetable("@monthly"): the
run for logical date 2021-06-01 covers [2021-06-01, 2021-07-01). A run for one month is started with
`airflow backfill create` (scripts/run_month.py); a plain manual trigger would infer its interval
from the trigger time instead (README, "Batch and data interval").

Tasks: extract -> validate -> transform -> load -> quality_check -> build_features
"""

import os
import shutil
from pathlib import Path

import pandas as pd
import pendulum
from airflow.sdk import Param, dag, get_current_context, task
from airflow.timetables.interval import CronDataIntervalTimetable

from courtcls.config import FEATURE_VERSION, SAMPLE_DIR
from courtcls.data import pipeline, warehouse

PROJECT = Path(os.environ.get("PROJECT_DIR", "/opt/project"))
STAGING = Path(os.environ.get("STAGING_DIR", "/opt/airflow/staging"))


def _batch() -> tuple[str, Path, dict]:
    ctx = get_current_context()
    start, end = ctx["data_interval_start"], ctx["data_interval_end"]
    next_month = (start.year + start.month // 12, start.month % 12 + 1)
    if start.day != 1 or (end.year, end.month, end.day) != (*next_month, 1):
        raise ValueError(f"data interval {start}..{end} is not one calendar month")
    month = start.strftime("%Y-%m")
    stage = STAGING / f"{month}__{ctx['run_id'].replace(':', '_').replace('+', '_')}"
    stage.mkdir(parents=True, exist_ok=True)
    return month, stage, ctx["params"]


@dag(
    dag_id="ingest_monthly",
    schedule=CronDataIntervalTimetable("@monthly", timezone="UTC"),
    start_date=pendulum.datetime(2021, 1, 1, tz="UTC"),
    end_date=pendulum.datetime(2022, 3, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    params={
        "source_dir": Param(str(SAMPLE_DIR), type="string",
                            description="raw batch files, relative to the repository"),
        "feature_version": Param(FEATURE_VERSION, type="string"),
    },
    tags=["etl"],
)
def ingest_monthly():
    @task
    def extract() -> str:
        month, stage, params = _batch()
        raw = pipeline.extract(PROJECT / params["source_dir"], month)
        raw.to_parquet(stage / "raw.parquet", index=False)
        print(f"extract {month}: {len(raw)} rows from {params['source_dir']}")
        return str(stage)

    @task
    def validate(stage: str) -> str:
        month, _, params = _batch()
        source = PROJECT / params["source_dir"]
        tracked = source.resolve() == (PROJECT / SAMPLE_DIR).resolve()
        version = pipeline.data_version(PROJECT) if tracked else "unversioned"
        manifest = pipeline.dvc_manifest(PROJECT, version) if tracked else None
        raw = pd.read_parquet(Path(stage) / "raw.parquet")
        print(pipeline.validate(raw, month, pipeline.month_file(source, month), manifest))
        print(f"data_version {version}")
        return version

    @task
    def transform(stage: str, version: str) -> dict:
        month, _, params = _batch()
        raw = pd.read_parquet(Path(stage) / "raw.parquet")
        clean, stats = pipeline.transform(raw, month, version, params["feature_version"])
        clean.to_parquet(Path(stage) / "clean.parquet", index=False)
        print(f"transform {month}: {stats}")
        return stats

    @task
    def load(stage: str) -> int:
        month, _, _ = _batch()
        eng = warehouse.engine()
        warehouse.ensure_schema(eng)
        clean = pd.read_parquet(Path(stage) / "clean.parquet")
        n = warehouse.replace_batch(eng, "clean.cases", clean, month)
        print(f"load {month}: clean.cases now holds {n} rows for this batch")
        return n

    @task
    def quality_check() -> dict:
        month, _, _ = _batch()
        result = pipeline.quality_check(warehouse.read_batch(warehouse.engine(), month), month)
        print(f"quality_check {month}: passed {result}")
        return result

    @task
    def build_features(stage: str) -> int:
        month, _, params = _batch()
        eng = warehouse.engine()
        feats = pipeline.build_features(warehouse.read_batch(eng, month), params["feature_version"])
        n = warehouse.replace_batch(eng, "features.case_features", feats, month,
                                    params["feature_version"])
        print(f"build_features {month}: {n} rows, feature_version {params['feature_version']}")
        shutil.rmtree(stage, ignore_errors=True)
        return n

    stage = extract()
    version = validate(stage)
    stats = transform(stage, version)
    loaded = load(stage)
    stats >> loaded
    checked = quality_check()
    loaded >> checked
    feats = build_features(stage)
    checked >> feats


ingest_monthly()
