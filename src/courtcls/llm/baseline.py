"""LLM baseline: the model's task done by an LLM, zero-shot. For each case of the test set the LLM
reads the claim and the list of the 21 classes and names its three most likely categories.

    uv run python -m courtcls.llm.baseline [--limit 50]

Same split, same labels and same metric function as courtcls.training.train, logged to the same
MLflow experiment under the same metric names (model_test_macro_f1, ...), so the two baselines
sit side by side. Parameters in config.LLMBaselineConfig; the prompt is prompts/classify.txt.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import mlflow
import pandas as pd

from courtcls.config import EXPERIMENT, LLMBaselineConfig, TrainConfig
from courtcls.data import warehouse
from courtcls.llm.client import LLM, file_sha256, parse_json, render, usage_metrics
from courtcls.training import model
from courtcls.training.train import add_labels, flatten, git_commit, split


def load_categories(path: str) -> dict[str, str]:
    table = pd.read_csv(path, sep="\t", dtype=str)
    return dict(zip(table.code, table.name, strict=True))


def parse_top3(text: str, classes: list[str]) -> tuple[list[str], bool]:
    """The three codes of a reply, unknown codes dropped and the rest padded with "other";
    valid is False when the reply held no usable code."""
    codes = parse_json(text).get("top3", [])
    codes = [str(c).strip() for c in codes if str(c).strip() in classes] if isinstance(
        codes, list) else []
    valid = bool(codes)
    codes = list(dict.fromkeys(codes))[:3]
    fill = [c for c in ["other", *classes] if c not in codes]
    return codes + fill[:3 - len(codes)], valid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=["val", "test"], default="test")
    ap.add_argument("--limit", type=int, default=0, help="only this many cases (a dry run)")
    ap.add_argument("--out", type=Path, help="write the run id and metrics as JSON")
    args = ap.parse_args()
    cfg, lcfg = TrainConfig(), LLMBaselineConfig()

    # 1. The same cases and labels as the trained model.
    feats = warehouse.read_features(warehouse.engine(), cfg.feature_version)
    versions = feats.data_version.unique()
    if len(versions) != 1:
        raise SystemExit(f"features mix data versions {versions}: rerun the DAG for all months")
    sets = split(feats, cfg)
    classes = add_labels(sets, cfg)
    categories = load_categories(lcfg.categories)
    if set(categories) != set(classes):
        raise SystemExit(f"{lcfg.categories} does not list the classes {sorted(classes)}")
    df = sets[args.set]
    if args.limit:
        df = df.sample(args.limit, random_state=cfg.seed).reset_index(drop=True)

    # 2. One prompt per case.
    listing = "\n".join(f"{code}: {name}" for code, name in categories.items())
    prompts = [render(lcfg.prompt, categories=listing, claim=claim[:lcfg.max_claim_chars])
               for claim in df.claim_text]

    commit, dirty = git_commit()
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"llm-zero-shot-{lcfg.llm.model}") as run:
        mlflow.set_tags({"data_version": versions[0], "git_commit": commit,
                         "git_dirty": str(dirty).lower(), "feature_version": cfg.feature_version,
                         "component": "llm_baseline"})
        mlflow.log_params({**flatten(asdict(lcfg)), "prompt_sha256": file_sha256(lcfg.prompt),
                           "categories_sha256": file_sha256(lcfg.categories),
                           "set": args.set, "rows": len(df), "n_classes_total": len(classes)})
        for path in (lcfg.prompt, lcfg.categories):
            mlflow.log_artifact(path, "prompts")

        # 3. Ask, parse, score with the same function as the trained model.
        calls = LLM(lcfg.llm).map(prompts, lcfg.max_tokens, json_mode=True)
        parsed = [parse_top3(c.text, classes) for c in calls]
        top3 = [p[0] for p in parsed]
        metrics = {f"model_{args.set}_{k}": v
                   for k, v in model.scores(df.y, top3, classes).items()}
        metrics["invalid_reply_rate"] = sum(not p[1] for p in parsed) / len(parsed)
        metrics.update(usage_metrics(calls, lcfg.llm))
        mlflow.log_metrics(metrics)

        preds = pd.DataFrame({"doc_id": df.doc_id, "y": df.y, "top3": [",".join(t) for t in top3],
                              "reply": [c.text for c in calls], "error": [c.error for c in calls],
                              "tokens_in": [c.tokens_in for c in calls],
                              "tokens_out": [c.tokens_out for c in calls],
                              "latency_s": [c.latency_s for c in calls]})
        mlflow.log_table(preds, "predictions.json")

    for k in sorted(metrics):
        print(f"{k:32s} {metrics[k]:.4f}")
    result = {"run_id": run.info.run_id, "git_commit": commit, "metrics": metrics}
    print(json.dumps({"run_id": run.info.run_id, "git_commit": commit}))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
