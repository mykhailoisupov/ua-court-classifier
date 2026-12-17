"""Retraining started by a drift alert: a candidate version, never a promotion.

    python -m courtcls.monitoring.retrain      # the Job the retrain-trigger creates runs this

New data: the requests of the last day that already have a label (the clerk's final category),
minus those whose claim text is in the champion's test set. They are split by time: the earlier
70% join the champion's training set (artifact monitoring/train.parquet), the latest 30% are
held out. The candidate and the champion are both scored on two sets:
  - the champion's test set: is the candidate no worse on the cases the champion was judged on?
  - the new held-out requests: is it better on what arrives now?
The candidate is registered with the alias `challenger`; moving `champion` to it stays a human
decision (design doc, 5.5).
"""

import hashlib
import os
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from courtcls.config import EXPERIMENT, MODEL_NAME, MonitorConfig, TrainConfig
from courtcls.monitoring import logs
from courtcls.training import model as model_lib
from courtcls.training.train import flatten

CHALLENGER = "challenger"
CHAMPION_ALIAS = os.environ.get("MODEL_ALIAS", "champion")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    cfg, mcfg = TrainConfig(), MonitorConfig()
    client = MlflowClient()
    champion = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    run = client.get_run(champion.run_id)
    with tempfile.TemporaryDirectory() as tmp:
        folder = mlflow.artifacts.download_artifacts(f"runs:/{champion.run_id}/monitoring",
                                                     dst_path=tmp)
        train = pd.read_parquet(f"{folder}/train.parquet")
        test = pd.read_parquet(f"{folder}/test.parquet")
    classes = mlflow.artifacts.load_dict(
        f"runs:/{champion.run_id}/classes_and_rule.json")["classes"]

    # The labelled requests of the last day, labelled like the training set.
    now = datetime.now(UTC)
    window = logs.labelled(now - timedelta(hours=mcfg.retrain_hours))
    if window.empty:
        raise SystemExit("no labelled requests in the retraining window: nothing to add")
    unseen = ~window.claim_text.map(sha).isin(set(test.claim_text.map(sha)))
    window = window[unseen]
    window = window.assign(y=window.category_code.where(window.category_code.isin(classes[:-1]),
                                                        classes[-1])).sort_values("ts")
    cut = int(len(window) * (1 - mcfg.new_holdout_share))
    new_train, new_test = window.iloc[:cut], window.iloc[cut:]
    x_cols = model_lib.input_columns(cfg)
    fit = pd.concat([train[[*x_cols, "y"]], new_train[[*x_cols, "y"]]], ignore_index=True)

    alert = {k: os.environ.get(f"ALERT_{k.upper()}", "") for k in ("name", "starts_at", "value")}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="retrain-on-alert") as new:
        mlflow.set_tags({"trigger": "alert", "alertname": alert["name"],
                         "alert_starts_at": alert["starts_at"],
                         "data_version": run.data.tags.get("data_version", "") + "+request-log",
                         "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
                         "parent_version": champion.version, "parent_run_id": champion.run_id})
        mlflow.log_params({**flatten(asdict(cfg)), "rows_train": len(train),
                           "rows_new_labelled": len(window), "rows_new_train": len(new_train),
                           "rows_new_test": len(new_test), "rows_fit": len(fit),
                           "window_hours": mcfg.retrain_hours})
        clf = model_lib.model_pipeline(cfg).fit(fit[x_cols], fit.y)
        champ = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
        metrics = {}
        for name, df in (("test", test), ("new", new_test)):
            for who, m in (("model", clf), ("champion", champ)):
                top3 = model_lib.top3(m, df, cfg)
                metrics.update({f"{who}_{name}_{k}": v
                                for k, v in model_lib.scores(df.y, top3, classes).items()})
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"classes": classes, "rule_table": mlflow.artifacts.load_dict(
            f"runs:/{champion.run_id}/classes_and_rule.json")["rule_table"]},
            "classes_and_rule.json")
        # The candidate keeps the champion's reference window and sets: it is judged on them
        with tempfile.TemporaryDirectory() as tmp:
            folder = mlflow.artifacts.download_artifacts(f"runs:/{champion.run_id}/monitoring",
                                                         dst_path=tmp)
            mlflow.log_artifacts(folder, "monitoring")
        info = mlflow.sklearn.log_model(clf, name="model", input_example=test[x_cols].head(2))
        mv = mlflow.register_model(info.model_uri, MODEL_NAME)
        for key in ("trigger", "alertname", "parent_version"):
            value = {"trigger": "alert", "alertname": alert["name"],
                     "parent_version": champion.version}[key]
            client.set_model_version_tag(MODEL_NAME, mv.version, key, value)
        client.set_registered_model_alias(MODEL_NAME, CHALLENGER, mv.version)
    print(f"candidate version {mv.version} (alias {CHALLENGER}) from run {new.info.run_id}; "
          f"trained on {len(train)} + {len(new_train)} new labelled rows", flush=True)
    for name, label in (("test", f"old test set ({len(test)})"),
                        ("new", f"new held-out requests ({len(new_test)})")):
        print(f"  {label}: macro-F1 candidate {metrics[f'model_{name}_macro_f1']:.4f} vs "
              f"champion {metrics[f'champion_{name}_macro_f1']:.4f}; top-1 "
              f"{metrics[f'model_{name}_top1_accuracy']:.4f} vs "
              f"{metrics[f'champion_{name}_top1_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
