"""One training run: load features -> split by time -> fit the rule and the model -> evaluate ->
log to MLflow with the two lineage tags (data_version, git_commit) -> optionally register.

    uv run python -m courtcls.training.train                  # features from the warehouse
    uv run python -m courtcls.training.train --source files   # rebuilt from data/raw/sample

The models are defined in courtcls.training.model, their parameters in courtcls.config.
`--source files` runs the pipeline functions in-process; `courtcls.training.reproduce` uses it in a
checkout of the registered commit.
"""

import argparse
import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from courtcls.config import CHAMPION, EXPERIMENT, MODEL_NAME, SAMPLE_DIR, TrainConfig
from courtcls.data import pipeline, warehouse
from courtcls.monitoring import descriptors
from courtcls.training import model

# What monitoring and retraining read back from a registered version's run (artifacts/monitoring)
DATASET_COLUMNS = ["doc_id", "event_date", "category_code", "y"]


def git_commit() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip())
    return commit, dirty


def features_from_files(repo: Path, data_dir: Path, feature_version: str) -> pd.DataFrame:
    """The feature table rebuilt from the DVC-tracked files with the pipeline's own functions."""
    version = pipeline.data_version(repo)
    manifest = pipeline.dvc_manifest(repo, version)
    parts = []
    for file in sorted(data_dir.glob("month=*.parquet")):
        month = file.stem.split("=", 1)[1]
        raw = pipeline.extract(data_dir, month)
        pipeline.validate(raw, month, file, manifest)
        clean, _ = pipeline.transform(raw, month, version, feature_version)
        pipeline.quality_check(clean, month)
        parts.append(pipeline.build_features(clean, feature_version))
    return pd.concat(parts).sort_values("doc_id", ignore_index=True)


def split(feats: pd.DataFrame, cfg: TrainConfig) -> dict[str, pd.DataFrame]:
    """Sets by event date; a set keeps only cases published before its end."""
    event = pd.to_datetime(feats.event_date)
    avail = pd.to_datetime(feats.available_date)
    out = {}
    for name, (start, end) in asdict(cfg.split).items():
        mask = (event >= start) & (event < end) & (avail < end)
        out[name] = feats[mask].reset_index(drop=True)
    return out


def add_labels(sets: dict[str, pd.DataFrame], cfg: TrainConfig) -> list[str]:
    """Column y: the category if it is among the n most frequent in train, else "other"."""
    top = sets["train"].category_code.value_counts().index[:cfg.labels.n_classes].tolist()
    for df in sets.values():
        df["y"] = df.category_code.where(df.category_code.isin(top), cfg.labels.other)
    return top + [cfg.labels.other]


def flatten(cfg: dict, prefix: str = "") -> dict[str, str]:
    """{"logreg": {"C": 5.0}} -> {"logreg.C": "5.0"}, for MLflow parameters."""
    out = {}
    for key, value in cfg.items():
        if isinstance(value, dict):
            out.update(flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = str(value)
    return out


def log_monitoring_data(clf, sets: dict[str, pd.DataFrame], x_cols: list[str]) -> None:
    """The reference window of the drift job (descriptors of the training rows, with the model's
    answers) and the three sets, which retraining on an alert starts from."""
    with tempfile.TemporaryDirectory() as tmp:
        descriptors.describe(clf, sets["train"][x_cols]).to_parquet(f"{tmp}/reference.parquet")
        for name, df in sets.items():
            df[[*DATASET_COLUMNS, *x_cols]].to_parquet(f"{tmp}/{name}.parquet")
        mlflow.log_artifacts(tmp, "monitoring")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["warehouse", "files"], default="warehouse")
    ap.add_argument("--data-dir", type=Path, default=SAMPLE_DIR)
    ap.add_argument("--register", action="store_true", help="register the model")
    ap.add_argument("--alias", default=CHAMPION,
                    help='alias the registered version gets ("" for none: promote it later)')
    ap.add_argument("--reproduces", default="", help="model version this run reproduces")
    ap.add_argument("--out", type=Path, help="write the run id and metrics as JSON")
    args = ap.parse_args()
    cfg = TrainConfig()

    # 1. Load the feature table (one feature_version, one data_version).
    if args.source == "warehouse":
        feats = warehouse.read_features(warehouse.engine(), cfg.feature_version)
    else:
        feats = features_from_files(Path.cwd(), args.data_dir, cfg.feature_version)
    if feats.empty:
        raise SystemExit(f"no features for version {cfg.feature_version}: run the DAG first")
    versions = feats.data_version.unique()
    if len(versions) != 1:
        raise SystemExit(f"features mix data versions {versions}: rerun the DAG for all months")
    data_version = versions[0]

    # 2. Split by time and label the classes.
    sets = split(feats, cfg)
    classes = add_labels(sets, cfg)
    x_cols = model.input_columns(cfg)

    commit, dirty = git_commit()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="rule-vs-logreg") as run:
        mlflow.set_tags({"data_version": data_version, "git_commit": commit,
                         "git_dirty": str(dirty).lower(), "feature_version": cfg.feature_version,
                         "feature_source": args.source, "reproduces": args.reproduces})
        mlflow.log_params({**flatten(asdict(cfg)), **{f"rows_{k}": len(v) for k, v in sets.items()},
                           "n_classes_total": len(classes)})
        mlflow.log_dict(asdict(cfg), "config.json")

        # 3. Fit the rule and the model on train.
        predict_rule, table = model.rule_baseline(sets["train"])
        clf = model.model_pipeline(cfg).fit(sets["train"][x_cols], sets["train"].y)

        # 4. Evaluate both on validation and test.
        metrics = {}
        for name in ("val", "test"):
            df = sets[name]
            for prefix, top3 in (("model", model.top3(clf, df, cfg)), ("rule", predict_rule(df))):
                metrics.update({f"{prefix}_{name}_{k}": v
                                for k, v in model.scores(df.y, top3, classes).items()})
        mlflow.log_metrics(metrics)

        # 5. Save the model with the run; optionally register it and point the champion alias at it.
        mlflow.log_dict({"classes": classes, "rule_table": table}, "classes_and_rule.json")
        log_monitoring_data(clf, sets, x_cols)
        info = mlflow.sklearn.log_model(clf, name="model",
                                        input_example=sets["test"][x_cols].head(2))
        result = {"run_id": run.info.run_id, "data_version": data_version, "git_commit": commit,
                  "metrics": metrics}
        if args.register:
            client = MlflowClient()
            mv = mlflow.register_model(info.model_uri, MODEL_NAME)
            for key, value in (("data_version", data_version), ("git_commit", commit),
                               ("run_id", run.info.run_id)):
                client.set_model_version_tag(MODEL_NAME, mv.version, key, value)
            if args.alias:
                client.set_registered_model_alias(MODEL_NAME, args.alias, mv.version)
            result["model_version"] = mv.version

    for k in sorted(metrics):
        print(f"{k:32s} {metrics[k]:.4f}")
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"}))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
    if dirty and args.register:
        print("WARNING: registered from a dirty working tree; git_commit does not cover it")


if __name__ == "__main__":
    main()
