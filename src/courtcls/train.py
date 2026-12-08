"""Train the rule baseline and the TF-IDF + logistic regression model on the time split,
log both to MLflow with the two lineage tags (data_version, git_commit), and register the model.

    uv run python -m courtcls.train                     # features from the warehouse
    uv run python -m courtcls.train --source files      # features rebuilt from data/raw/sample

The second form runs the pipeline functions in-process; `courtcls.reproduce` uses it in a
checkout of the registered commit.
"""

import argparse
import json
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from courtcls import pipeline, warehouse

EXPERIMENT = "ua-court-classifier"
MODEL_NAME = "ua-court-classifier"
OTHER = "other"
N_CLASSES = 20
SEED = 20261103
# Split by event time; each set holds only cases published by its cut-off.
SPLITS = {
    "train": ("2000-01-01", "2021-10-01"),
    "val": ("2021-10-01", "2022-01-01"),
    "test": ("2022-01-01", "2022-03-01"),
}
FEATURES = ["claim_text", "defendant_type", "court_code"]


def git_commit() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip())
    return commit, dirty


def features_from_files(repo: Path, data_dir: Path, feature_version: str) -> pd.DataFrame:
    version = pipeline.data_version(repo)
    manifest = pipeline.dvc_manifest(repo, version)
    parts = []
    for file in sorted(data_dir.glob("month=*.parquet")):
        month = file.stem.split("=", 1)[1]
        raw = pipeline.extract(data_dir, month)
        pipeline.validate(raw, month, file, manifest)
        clean, _ = pipeline.transform(raw, month, version)
        pipeline.quality_check(clean, month)
        parts.append(pipeline.build_features(clean, feature_version))
    return pd.concat(parts).sort_values("doc_id", ignore_index=True)


def split(feats: pd.DataFrame) -> dict[str, pd.DataFrame]:
    event = pd.to_datetime(feats.event_date)
    avail = pd.to_datetime(feats.available_date)
    out = {}
    for name, (start, end) in SPLITS.items():
        mask = (event >= start) & (event < end) & (avail < end)
        out[name] = feats[mask].reset_index(drop=True)
    return out


def rule_baseline(train: pd.DataFrame, classes: list[str]):
    """Defendant type -> its three most frequent categories in the training period."""
    overall = train.y.value_counts().index[:3].tolist()
    table = {t: g.y.value_counts().index[:3].tolist() for t, g in train.groupby("defendant_type")}

    def predict_top3(df: pd.DataFrame) -> list[list[str]]:
        return [(table.get(t, []) + [c for c in overall if c not in table.get(t, [])])[:3]
                for t in df.defendant_type]
    return predict_top3, table


def model_pipeline() -> Pipeline:
    vec = ColumnTransformer([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000,
                                  sublinear_tf=True), "claim_text"),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                  max_features=100_000, sublinear_tf=True), "claim_text"),
        ("cats", OneHotEncoder(handle_unknown="ignore"), ["defendant_type", "court_code"]),
    ])
    clf = LogisticRegression(C=5.0, class_weight="balanced", max_iter=3000, random_state=SEED)
    return Pipeline([("features", vec), ("clf", clf)])


def scores(y: pd.Series, top3: list[list[str]], classes: list[str]) -> dict[str, float]:
    top1 = [t[0] for t in top3]
    return {
        "macro_f1": float(f1_score(y, top1, labels=classes, average="macro", zero_division=0)),
        "top1_accuracy": float(np.mean([a == b for a, b in zip(y, top1, strict=True)])),
        "top3_accuracy": float(np.mean([a in t for a, t in zip(y, top3, strict=True)])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["warehouse", "files"], default="warehouse")
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/sample"))
    ap.add_argument("--feature-version", default=pipeline.FEATURE_VERSION)
    ap.add_argument("--register", action="store_true", help="register the model, alias champion")
    ap.add_argument("--reproduces", default="", help="model version this run reproduces")
    ap.add_argument("--out", type=Path, help="write the run id and metrics as JSON")
    args = ap.parse_args()

    if args.source == "warehouse":
        feats = warehouse.read_features(warehouse.engine(), args.feature_version)
    else:
        feats = features_from_files(Path.cwd(), args.data_dir, args.feature_version)
    if feats.empty:
        raise SystemExit(f"no features for version {args.feature_version}: run the DAG first")
    versions = feats.data_version.unique()
    if len(versions) != 1:
        raise SystemExit(f"features mix data versions {versions}: rerun the DAG for all months")
    data_version = versions[0]

    sets = split(feats)
    classes_top = sets["train"].category_code.value_counts().index[:N_CLASSES].tolist()
    classes = classes_top + [OTHER]
    for df in sets.values():
        df["y"] = df.category_code.where(df.category_code.isin(classes_top), OTHER)

    commit, dirty = git_commit()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="rule-vs-tfidf-lr") as run:
        mlflow.set_tags({"data_version": data_version, "git_commit": commit,
                         "git_dirty": str(dirty).lower(), "feature_version": args.feature_version,
                         "feature_source": args.source, "reproduces": args.reproduces})
        mlflow.log_params({
            "split_train": "event < 2021-10-01", "split_val": "2021-10..2021-12",
            "split_test": "2022-01..2022-02", "n_classes": len(classes), "seed": SEED,
            **{f"rows_{k}": len(v) for k, v in sets.items()},
            **{f"clf_{k}": v for k, v in model_pipeline().named_steps["clf"].get_params().items()
               if k in ("C", "class_weight", "max_iter")},
        })

        predict_rule, table = rule_baseline(sets["train"], classes)
        model = model_pipeline().fit(sets["train"][FEATURES], sets["train"].y)
        metrics = {}
        for name in ("val", "test"):
            df = sets[name]
            proba = model.predict_proba(df[FEATURES])
            top3 = [list(model.classes_[np.argsort(-p)[:3]]) for p in proba]
            metrics.update({f"model_{name}_{k}": v for k, v in scores(df.y, top3, classes).items()})
            metrics.update({f"rule_{name}_{k}": v
                            for k, v in scores(df.y, predict_rule(df), classes).items()})
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"classes": classes, "rule_table": table}, "classes_and_rule.json")
        info = mlflow.sklearn.log_model(model, name="model",
                                        input_example=sets["test"][FEATURES].head(2))

        result = {"run_id": run.info.run_id, "data_version": data_version, "git_commit": commit,
                  "metrics": metrics}
        if args.register:
            client = MlflowClient()
            mv = mlflow.register_model(info.model_uri, MODEL_NAME)
            for key, value in (("data_version", data_version), ("git_commit", commit),
                               ("run_id", run.info.run_id)):
                client.set_model_version_tag(MODEL_NAME, mv.version, key, value)
            client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
            result["model_version"] = mv.version

    for k in sorted(metrics):
        print(f"{k:32s} {metrics[k]:.4f}")
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"}))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    if dirty and args.register:
        print("WARNING: registered from a dirty working tree; git_commit does not cover it")


if __name__ == "__main__":
    main()
