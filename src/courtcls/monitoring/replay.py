"""The replay client: sends held-out cases to category-api, optionally with a shift injected.

    make replay ARGS="--rows 500 --labels"                          # unchanged cases first
    make replay ARGS="--rows 500 --start 500 --shift mix --labels"  # then the shifted batch

The cases come from the held-out periods (validation and test, Oct 2021 - Feb 2022) of the
DVC-tracked sample, built by the pipeline's own functions, shuffled with a fixed seed; --start
picks a slice so the two batches share no case. Every request goes through POST /v1/suggest, so
the service logs it and the drift job sees it. With --labels the clerk's final category is sent
back after each answer (POST /v1/feedback), as the labels that arrive later would be.

Two shifts:
  --shift mix       a change in the world: --fraction of the batch (default 50%) are claims
                    against social-protection offices and military units (MIX_TYPES), about 20%
                    in training; the rest are other held-out cases. The claims themselves are
                    real and unchanged, only the mix moves, as the caseload did after February
                    2022. Labels for these cases teach the model something: worth retraining.
  --shift truncate  a broken input: in --fraction of the cases (default 30%) the claim text is
                    cut to its first --keep-chars characters (default 300), as an upstream
                    extractor that stops at the first paragraph would. Fix the source, do not
                    retrain.
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from courtcls.config import SAMPLE_DIR, TrainConfig
from courtcls.data import pipeline, text
from courtcls.training.train import split

CACHE = Path("data/interim/heldout.parquet")
MIX_TYPES = ("social_protection", "military")
DEFAULT_FRACTION = {"none": 0.0, "mix": 0.5, "truncate": 0.3}


def heldout(data_dir: Path = SAMPLE_DIR) -> pd.DataFrame:
    """Validation and test cases, with the columns the service needs, the true category and the
    party type (computed as the service computes it)."""
    if CACHE.exists():
        return with_party(pd.read_parquet(CACHE))
    cfg = TrainConfig()
    version = pipeline.data_version(Path.cwd())
    first = cfg.split.val[0][:7]
    parts = []
    for file in sorted(data_dir.glob("month=*.parquet")):
        month = file.stem.split("=", 1)[1]
        if month < first:
            continue
        clean, _ = pipeline.transform(pipeline.extract(data_dir, month), month, version,
                                      cfg.feature_version)
        parts.append(pipeline.build_features(clean, cfg.feature_version))
    sets = split(pd.concat(parts, ignore_index=True), cfg)
    out = pd.concat([sets["val"], sets["test"]], ignore_index=True)
    out = out[["doc_id", "event_date", "court_code", "claim_text", "category_code"]]
    out = out[out.claim_text.str.len() > 0].reset_index(drop=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(CACHE)
    return with_party(out)


def with_party(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(party=[text.defendant_type(text.mask(c)) for c in df.claim_text])


def draw(pool: pd.DataFrame, start: int, rows: int, kind: str, fraction: float) -> pd.DataFrame:
    """The batch: the next `rows` cases of the shuffled pool; for `mix`, a `fraction` of them
    from MIX_TYPES and the rest from the other types, both taken in pool order from `start`."""
    if kind != "mix":
        return pool.iloc[start:start + rows].assign(shifted=False)
    rest = pool.iloc[start:]
    picked = rest.party.isin(MIX_TYPES)
    n_mix = round(rows * fraction)
    if picked.sum() < n_mix:
        raise SystemExit(f"only {picked.sum()} {MIX_TYPES} cases after --start {start}")
    return pd.concat([rest[picked].head(n_mix).assign(shifted=True),
                      rest[~picked].head(rows - n_mix).assign(shifted=False)]).sample(
        frac=1.0, random_state=start)


def shift(df: pd.DataFrame, kind: str, fraction: float, keep: int, seed: int) -> pd.DataFrame:
    df = df.copy()
    if kind == "truncate":
        df["shifted"] = False
        rows = np.random.default_rng(seed).random(len(df)) < fraction
        df.loc[rows, "claim_text"] = df.loc[rows, "claim_text"].str[:keep]
        df.loc[rows, "shifted"] = True
    return df


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--rows", type=int, default=300)
    ap.add_argument("--start", type=int, default=0, help="first case of the shuffled pool")
    ap.add_argument("--shift", choices=["none", "mix", "truncate"], default="none")
    ap.add_argument("--fraction", type=float, help="share of cases shifted (default: per shift)")
    ap.add_argument("--keep-chars", type=int, default=300)
    ap.add_argument("--labels", action="store_true", help="send the true category back")
    ap.add_argument("--seed", type=int, default=TrainConfig().seed)
    args = ap.parse_args()

    fraction = DEFAULT_FRACTION[args.shift] if args.fraction is None else args.fraction
    pool = heldout().sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    batch = draw(pool, args.start, args.rows, args.shift, fraction)
    batch = shift(batch, args.shift, fraction, args.keep_chars, args.seed + args.start)
    hits, start = 0, time.perf_counter()
    for row in batch.itertuples():
        answer = post(f"{args.url}/v1/suggest", {"claim_text": row.claim_text,
                                                 "court_code": str(row.court_code)})
        if args.labels:
            post(f"{args.url}/v1/feedback", {"request_id": answer["request_id"],
                                             "category_code": str(row.category_code)})
        hits += answer["top3"][0]["category_code"] == row.category_code
    took = time.perf_counter() - start
    mix = batch.party.isin(MIX_TYPES).mean()
    print(f"sent {len(batch)} cases from pool row {args.start}, shift={args.shift}: "
          f"{int(batch.shifted.sum())} shifted ({batch.shifted.mean():.0%}); "
          f"{'/'.join(MIX_TYPES)} share {mix:.0%}; labels sent: {args.labels}; "
          f"top-1 raw-category hits {hits}/{len(batch)}; {took:.1f}s, "
          f"model version {answer['model_version']}")


if __name__ == "__main__":
    main()
