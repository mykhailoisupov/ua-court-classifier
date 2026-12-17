"""The monitoring job: the current window against the reference window, pushed to Prometheus.

    python -m courtcls.monitoring.drift        # the CronJob drift-monitor runs this

Current window: the requests category-api logged since the previous window (a window needs at
least MonitorConfig.min_rows requests; until then the requests wait for the next run). Reference
window: the training rows of the champion version, described by the same code at training time
(artifact monitoring/reference.parquet of its run). Evidently computes the population stability
index (PSI) of every column; a column with PSI above the threshold counts as drifted.

Every run pushes to the Pushgateway: the window size, the time of the newest request (so an
alert sees a request log that stopped growing, even when this job succeeds), and, for a full
window, the PSI of every column and the share of drifted columns. Quality metrics come from the
requests of the last day that already have a label. A full window is also one MLflow run in the
experiment ua-court-monitoring, with the Evidently HTML report.
"""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from prometheus_client import CollectorRegistry, Gauge, pushadd_to_gateway

from courtcls.config import MonitorConfig, ServingConfig
from courtcls.monitoring import logs
from courtcls.training import model as model_lib

PUSHGATEWAY = os.environ.get("PUSHGATEWAY_URL", "localhost:9091")
ALIAS = os.environ.get("MODEL_ALIAS", ServingConfig().alias)


def champion_run(serving: ServingConfig) -> tuple[str, str]:
    mv = MlflowClient().get_model_version_by_alias(serving.model_name, ALIAS)
    return str(mv.version), mv.run_id


def reference(run_id: str) -> pd.DataFrame:
    """The reference window of the champion's run, cached on the volume by run id."""
    cache = logs.monitor_dir() / "reference" / run_id
    path = cache / "reference.parquet"
    if not path.exists():
        path = Path(mlflow.artifacts.download_artifacts(
            f"runs:/{run_id}/monitoring/reference.parquet", dst_path=str(cache)))
    return pd.read_parquet(path)


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, cfg: MonitorConfig, html: Path):
    """PSI per column and the share of drifted columns, and the HTML report."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    columns = [*cfg.numerical, *cfg.categorical]
    definition = DataDefinition(numerical_columns=list(cfg.numerical),
                                categorical_columns=list(cfg.categorical))
    report = Report([DataDriftPreset(columns=columns, method=cfg.method,
                                     threshold=cfg.threshold)])
    result = report.run(Dataset.from_pandas(cur[columns], data_definition=definition),
                        Dataset.from_pandas(ref[columns], data_definition=definition))
    html.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(html))
    scores, share = {}, float("nan")
    for metric in result.dict()["metrics"]:
        kind = metric["config"]["type"]
        if kind.endswith("ValueDrift"):
            scores[metric["config"]["column"]] = float(metric["value"])
        elif kind.endswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
    return scores, share


def quality(classes: list[str], cfg: MonitorConfig, now: datetime) -> dict[str, float]:
    """Macro-F1, top-1 and top-3 accuracy over the labelled requests of the last N hours."""
    rows = logs.labelled(now - timedelta(hours=cfg.quality_hours))
    if rows.empty:
        return {"labelled_rows": 0.0}
    known = set(classes[:-1])
    y = rows.category_code.where(rows.category_code.isin(known), classes[-1])
    return {"labelled_rows": float(len(rows)),
            **model_lib.scores(y, rows.top3.tolist(), classes)}


def main() -> None:
    cfg, serving = MonitorConfig(), ServingConfig()
    now = datetime.now(UTC)
    state_file = logs.monitor_dir() / "drift_state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    since = datetime.fromisoformat(state["window_end"]) if "window_end" in state else None
    window = logs.read("requests", since=since, until=now)
    window = window.dropna(subset=["claim_chars"]) if len(window) else window  # fallback rows
    everything = logs.read("requests")

    registry, gauges = CollectorRegistry(), {}

    def gauge(name: str, doc: str, value: float, **labels: str) -> None:
        if name not in gauges:
            gauges[name] = Gauge(name, doc, list(labels), registry=registry)
        (gauges[name].labels(**labels) if labels else gauges[name]).set(value)

    gauge("courtcls_drift_job_last_run_timestamp_seconds", "When the drift job last ran",
          now.timestamp())
    if len(everything):
        gauge("courtcls_last_request_timestamp_seconds", "Time of the newest logged request",
              everything.ts.max().timestamp())

    version, run_id = champion_run(serving)
    classes = mlflow.artifacts.load_dict(f"runs:/{run_id}/classes_and_rule.json")["classes"]
    q = quality(classes, cfg, now)
    for name, value in q.items():
        gauge(f"courtcls_quality_{name}", f"{name} over labelled requests of the last day", value)

    print(f"window since {since}: {len(window)} requests (need {cfg.min_rows}); "
          f"champion version {version}; quality {q}", flush=True)
    if len(window) >= cfg.min_rows:
        start = window.ts.min()
        html = logs.monitor_dir() / "reports" / f"drift-{now:%Y%m%dT%H%M%S}.html"
        scores, share = drift_report(reference(run_id), window, cfg, html)
        for column, value in scores.items():
            gauge("courtcls_drift_score", "PSI of a column, current vs reference window", value,
                  column=column)
        gauge("courtcls_drifted_columns_share", "Share of columns with PSI above the threshold",
              share)
        gauge("courtcls_drift_threshold", "PSI threshold of MonitorConfig", cfg.threshold)
        gauge("courtcls_window_rows", "Requests in the last full window", len(window))
        gauge("courtcls_window_end_timestamp_seconds", "End of the last full window",
              now.timestamp())
        gauge("courtcls_window_mean_confidence", "Mean top-1 probability in the window",
              float(window.confidence.mean()))
        mlflow.set_experiment(cfg.experiment)
        with mlflow.start_run(run_name=f"window-{now:%Y%m%d-%H%M}"):
            mlflow.set_tags({"model_version": version, "reference_run_id": run_id,
                             "window_start": start.isoformat(), "window_end": now.isoformat(),
                             "image_commit": os.environ.get("GIT_COMMIT", "unknown")})
            mlflow.log_params({"method": cfg.method, "threshold": cfg.threshold,
                               "alert_column": cfg.alert_column, "rows": len(window)})
            mlflow.log_metrics({**{f"psi_{c}": v for c, v in scores.items()},
                                "drifted_columns_share": share,
                                "mean_confidence": float(window.confidence.mean()),
                                **{f"quality_{k}": v for k, v in q.items()}})
            mlflow.log_artifact(str(html), "report")
        state_file.write_text(json.dumps({"window_end": now.isoformat()}))
        flagged = {c: round(v, 3) for c, v in scores.items() if v > cfg.threshold}
        print(f"window {start:%H:%M:%S}-{now:%H:%M:%S}: {len(window)} rows, PSI "
              f"{ {c: round(v, 3) for c, v in scores.items()} }, drifted {flagged or 'none'}; "
              f"report {html}", flush=True)
    full = len(window) >= cfg.min_rows
    gauge("courtcls_window_pending_rows", "Requests waiting for the next full window",
          0 if full else len(window))
    pushadd_to_gateway(PUSHGATEWAY, job="drift_monitor", registry=registry)


if __name__ == "__main__":
    main()
