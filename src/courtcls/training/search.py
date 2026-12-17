"""Model search: candidate models on one split, chosen on validation, logged to MLflow.

    make search                            # every candidate: validation scores, latency, size
    make search ARGS="--only svm,cnb"      # some of them
    make search ARGS="--backtest"          # each candidate over several time windows
    make search ARGS="--final NAME"        # the chosen one, once, on the test set

Every candidate is a TrainConfig variant that courtcls.training.model builds, so the winner ships by
changing the config defaults and running `make train`, with the usual lineage and `make reproduce`.
The test set takes no part in choosing: it is scored once, for the final candidate. Differences
against the registered model come with a paired bootstrap interval, since validation has ~1,200
cases and a gap of 0.01 macro-F1 can be noise. `--backtest` asks the question deployment asks: a
model trained on everything before a quarter, scored on that quarter, for several quarters, since a
gain on one validation window need not hold as the caseload drifts.
"""

import argparse
import json
import os
import pickle
import time
import urllib.request
from dataclasses import asdict, replace
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from courtcls.config import SAMPLE_DIR, SEARCH_EXPERIMENT, BacktestConfig, TrainConfig
from courtcls.data import pipeline
from courtcls.training import model
from courtcls.training.train import add_labels, features_from_files, flatten, git_commit, split

E5_BASE = "intfloat/multilingual-e5-base"
REFERENCE = "logreg"        # the registered model's configuration
CANDIDATES: dict[str, dict] = {
    "logreg": {},
    "logreg_C1": {"logreg.C": 1.0},
    "logreg_C2": {"logreg.C": 2.0},
    "logreg_C10": {"logreg.C": 10.0},
    "logreg_C20": {"logreg.C": 20.0},
    "words_only": {"blocks": ("words", "cats")},
    "chars_only": {"blocks": ("chars", "cats")},
    "no_cats": {"blocks": ("words", "chars")},
    "svm": {"model": "svm"},
    "svm_C0.1": {"model": "svm", "svm.C": 0.1},
    "cnb": {"model": "cnb"},
    "e5_small": {"blocks": ("embed", "cats"), "logreg.C": 10.0},
    "e5_base": {"blocks": ("embed", "cats"), "embed.model": E5_BASE, "logreg.C": 10.0},
    "tfidf+e5_base": {"blocks": ("words", "chars", "cats", "embed"), "embed.model": E5_BASE},
    "vote_tfidf_e5_base": {"model": "vote", "embed.model": E5_BASE},
    # Round 2: round 1 found weaker regularisation better (C 20 > 10 > 5); how far, and with what
    "logreg_C50": {"logreg.C": 50.0},
    "logreg_C100": {"logreg.C": 100.0},
    "logreg_C200": {"logreg.C": 200.0},
    "logreg_C20_unweighted": {"logreg.C": 20.0, "logreg.class_weight": None},
    "logreg_C20_bigvocab": {"logreg.C": 20.0, "words.max_features": 100_000,
                            "chars.max_features": 200_000},
    "logreg_C20_words13": {"logreg.C": 20.0, "words.ngram_range": (1, 3),
                           "words.max_features": 100_000},
    "logreg_C20_chars26": {"logreg.C": 20.0, "chars.ngram_range": (2, 6),
                           "chars.max_features": 200_000},
}
REPORTS = Path("reports/search")


def variant(cfg, overrides: dict):
    """cfg with dotted overrides applied: {"logreg.C": 1.0, "model": "svm"}."""
    for key, value in overrides.items():
        head, _, rest = key.partition(".")
        current = getattr(cfg, head)
        cfg = replace(cfg, **{head: variant(current, {rest: value}) if rest else value})
    return cfg


def load_features(cfg: TrainConfig, data_dir: Path) -> pd.DataFrame:
    """The feature table from the DVC-tracked files, cached per data and feature version."""
    version = pipeline.data_version(Path.cwd()).removesuffix(".dir")
    cache = Path("data/interim") / f"features-{version[:12]}-{cfg.feature_version}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    feats = features_from_files(Path.cwd(), data_dir, cfg.feature_version)
    cache.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(cache)
    return feats


def embedders(clf) -> list:
    from courtcls.training.embeddings import SentenceEmbedder

    return [v for v in clf.get_params(deep=True).values() if isinstance(v, SentenceEmbedder)]


def latency_ms(clf, rows: pd.DataFrame, text_col: str) -> tuple[float, float]:
    """One request at a time, as category-api answers; embedders run on the CPU as in serving and
    see each text for the first time (a trailing space defeats their cache)."""
    for e in embedders(clf):
        e.device, e._st = "cpu", None
    times = []
    for i in range(len(rows)):
        row = rows.iloc[[i]].copy()
        row[text_col] = row[text_col] + " "
        start = time.perf_counter()
        clf.predict_proba(row)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def evaluate(name: str, cfg: TrainConfig, sets: dict, classes: list[str],
             on_test: bool = False) -> dict:
    x_cols = model.input_columns(cfg)
    clf = model.model_pipeline(cfg)
    start = time.perf_counter()
    clf.fit(sets["train"][x_cols], sets["train"].y)
    fit_s = time.perf_counter() - start
    out = {"name": name, "fit_s": fit_s}
    for split_name in ("val", "test") if on_test else ("val",):
        df = sets[split_name]
        top3 = model.top3(clf, df, cfg)
        out.update({f"{split_name}_{k}": v for k, v in model.scores(df.y, top3, classes).items()})
        out[f"{split_name}_top1"] = [t[0] for t in top3]
    p50, p95 = latency_ms(clf, sets["val"][x_cols].head(40), cfg.features.text)
    out.update(latency_p50_ms=p50, latency_p95_ms=p95, size_mb=len(pickle.dumps(clf)) / 1e6)
    return out


def bootstrap_diff(y: np.ndarray, a: list, b: list, classes: list[str], n: int = 1000,
                   seed: int = 20261103) -> tuple[float, float, float]:
    """Paired bootstrap of macro-F1(a) - macro-F1(b): 95% interval and P(diff > 0)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f1_score(y[i], a[i], labels=classes, average="macro", zero_division=0)
                     - f1_score(y[i], b[i], labels=classes, average="macro", zero_division=0))
    diffs = np.asarray(diffs)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(
        (diffs > 0).mean())


def fold_sets(feats: pd.DataFrame, cfg: TrainConfig, start: str, end: str) -> dict:
    """train = cases filed and published before `start`; val = filed in [start, end), published
    before `end` (the rule of train.split)."""
    event, avail = pd.to_datetime(feats.event_date), pd.to_datetime(feats.available_date)
    return {"train": feats[(event < start) & (avail < start)].reset_index(drop=True),
            "val": feats[(event >= start) & (event < end) & (avail < end)].reset_index(drop=True)}


def backtest_one(name: str, cfg: TrainConfig, feats: pd.DataFrame, window: tuple[str, str]) -> dict:
    sets = fold_sets(feats, cfg, *window)
    classes = add_labels(sets, cfg)
    x_cols = model.input_columns(cfg)
    clf = model.model_pipeline(cfg).fit(sets["train"][x_cols], sets["train"].y)
    top3 = model.top3(clf, sets["val"], cfg)
    return {"name": name, "window": window[0][:7], "train_rows": len(sets["train"]),
            "val_rows": len(sets["val"]), **model.scores(sets["val"].y, top3, classes)}


def backtest_board(rows: list[dict]) -> tuple[str, list[dict]]:
    df = pd.DataFrame(rows)
    windows = sorted(df.window.unique())
    wide = df.pivot(index="name", columns="window", values="macro_f1")
    ref = wide.loc[REFERENCE] if REFERENCE in wide.index else None
    summary = []
    for name, r in wide.iterrows():
        g = df[df.name == name]
        summary.append({"name": name, "mean_macro_f1": float(r.mean()),
                        "mean_top3": float(g.top3_accuracy.mean()),
                        "wins": "–" if ref is None or name == REFERENCE else
                        f"{int((r > ref).sum())}/{len(windows)}",
                        **{w: float(r[w]) for w in windows}})
    summary.sort(key=lambda x: -x["mean_macro_f1"])
    head = ("| Candidate | mean macro-F1 | " + " | ".join(f"from {w}" for w in windows)
            + " | windows beating the registered | mean top-3 |")
    lines = [head, "|" + "---|" * (len(windows) + 4)]
    for x in summary:
        lines.append(f"| `{x['name']}` | {x['mean_macro_f1']:.3f} | "
                     + " | ".join(f"{x[w]:.3f}" for w in windows)
                     + f" | {x['wins'] if x['name'] != REFERENCE else 'reference'} | "
                     f"{x['mean_top3']:.3f} |")
    sizes = df[df.name == df.name.iloc[0]][["window", "train_rows", "val_rows"]]
    note = "\n\nRows per window: " + ", ".join(
        f"{r.window}: train {r.train_rows}, scored {r.val_rows}" for r in sizes.itertuples())
    return "\n".join(lines) + note, summary


def warm_embeddings(cfgs: list[TrainConfig], sets: dict) -> None:
    """Encode every text once per embedding model, in this process (one model on the GPU at a
    time), so the parallel fits only read the cache."""
    seen = set()
    for cfg in cfgs:
        if "embed" not in cfg.blocks and cfg.model != "vote":
            continue
        key = (cfg.embed.model, cfg.embed.max_tokens, cfg.embed.prefix)
        if key in seen:
            continue
        seen.add(key)
        texts = pd.concat([df[cfg.features.text] for df in sets.values()])
        print(f"embedding {len(texts)} claims with {cfg.embed.model} ...", flush=True)
        model.embedder(cfg).transform(texts.to_frame())


def leaderboard(rows: list[dict], y_val: np.ndarray, classes: list[str]) -> str:
    ref = next((r for r in rows if r["name"] == REFERENCE), None)
    lines = ["| Candidate | val macro-F1 | vs registered (95% CI), P(better) | val top-1 | "
             "val top-3 | fit s | latency p50 / p95 ms | size MB |",
             "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["val_macro_f1"]):
        if ref is None or r is ref:
            vs = "reference" if r is ref else "–"
        else:
            lo, hi, p = bootstrap_diff(y_val, r["val_top1"], ref["val_top1"], classes)
            r.update(diff_lo=lo, diff_hi=hi, p_better=p)
            vs = f"{r['val_macro_f1'] - ref['val_macro_f1']:+.3f} ({lo:+.3f} … {hi:+.3f}), {p:.2f}"
        lines.append(f"| `{r['name']}` | {r['val_macro_f1']:.3f} | {vs} | "
                     f"{r['val_top1_accuracy']:.3f} | {r['val_top3_accuracy']:.3f} | "
                     f"{r['fit_s']:.0f} | {r['latency_p50_ms']:.0f} / {r['latency_p95_ms']:.0f} | "
                     f"{r['size_mb']:.1f} |")
    return "\n".join(lines)


def log_mlflow(search_id: str, rows: list[dict], cfgs: dict, board: str, meta: dict) -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    try:
        urllib.request.urlopen(f"{uri}/health", timeout=3)
    except Exception:  # noqa: BLE001
        print(f"MLflow logging skipped: no tracking server answers at {uri or '(unset)'}")
        return
    try:
        mlflow.set_experiment(SEARCH_EXPERIMENT)
        with mlflow.start_run(run_name=search_id):
            mlflow.set_tags(meta)
            mlflow.log_text(board, "leaderboard.md")
            for r in rows:
                with mlflow.start_run(run_name=r["name"], nested=True):
                    mlflow.set_tags({**meta, "candidate": r["name"]})
                    mlflow.log_params(flatten(asdict(cfgs[r["name"]])))
                    mlflow.log_metrics({k: v for k, v in r.items()
                                        if isinstance(v, float | int) and k != "name"})
    except Exception as e:  # noqa: BLE001 - the local report is the record; MLflow is extra
        print(f"MLflow logging skipped: {type(e).__name__}: {str(e)[:150]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="comma-separated candidate names (default: all)")
    ap.add_argument("--final", help="score this candidate once on the test set")
    ap.add_argument("--backtest", action="store_true",
                    help="score each candidate over the windows of BacktestConfig")
    ap.add_argument("--data-dir", type=Path, default=SAMPLE_DIR)
    ap.add_argument("--jobs", type=int, default=6, help="candidates fitted in parallel")
    args = ap.parse_args()

    base = TrainConfig()
    names = [args.final] if args.final else (args.only.split(",") if args.only else
                                             list(CANDIDATES))
    unknown = [n for n in names if n not in CANDIDATES]
    if unknown:
        raise SystemExit(f"unknown candidates {unknown}; known: {list(CANDIDATES)}")
    cfgs = {n: variant(base, CANDIDATES[n]) for n in names}
    feats = load_features(base, args.data_dir)
    sets = split(feats, base)
    classes = add_labels(sets, base)
    warm_embeddings(list(cfgs.values()), sets)

    if args.backtest:
        windows = BacktestConfig().windows
        search_id = time.strftime("%Y%m%dT%H%M%S") + "-backtest"
        print(f"backtest {search_id}: {len(names)} candidates x {len(windows)} windows", flush=True)
        rows = Parallel(n_jobs=args.jobs, verbose=5)(
            delayed(backtest_one)(n, cfgs[n], feats, w) for n in names for w in windows)
        board, summary = backtest_board(rows)
        out = REPORTS / search_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "backtest.md").write_text(board + "\n")
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        commit, dirty = git_commit()
        meta = {"search_id": search_id, "git_commit": commit, "git_dirty": str(dirty).lower(),
                "feature_version": base.feature_version, "kind": "backtest",
                "data_version": pipeline.data_version(Path.cwd())}
        log_mlflow(search_id, [{"name": x["name"], **{k: v for k, v in x.items()
                                                       if isinstance(v, float)}}
                               for x in summary], cfgs, board, meta)
        print(board)
        print(f"\nreport {out}/backtest.md")
        return
    search_id = time.strftime("%Y%m%dT%H%M%S") + ("-final" if args.final else "")
    print(f"search {search_id}: {len(names)} candidates, train {len(sets['train'])}, "
          f"val {len(sets['val'])}, test {len(sets['test'])} rows", flush=True)
    rows = Parallel(n_jobs=min(args.jobs, len(names)), verbose=5)(
        delayed(evaluate)(n, cfgs[n], sets, classes, bool(args.final)) for n in names)

    y_val = sets["val"].y.to_numpy()
    board = leaderboard(rows, y_val, classes)
    out = REPORTS / search_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "leaderboard.md").write_text(board + "\n")
    with (out / "results.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.endswith("_top1")}) + "\n")
    commit, dirty = git_commit()
    meta = {"search_id": search_id, "git_commit": commit, "git_dirty": str(dirty).lower(),
            "feature_version": base.feature_version,
            "data_version": pipeline.data_version(Path.cwd())}
    log_mlflow(search_id, rows, cfgs, board, meta)
    print(board)
    if args.final:
        r = rows[0]
        print(f"\nfinal {r['name']} on test: macro-F1 {r['test_macro_f1']:.4f}, top-1 "
              f"{r['test_top1_accuracy']:.4f}, top-3 {r['test_top3_accuracy']:.4f}")
    print(f"\nreport {out}/leaderboard.md")


if __name__ == "__main__":
    main()
