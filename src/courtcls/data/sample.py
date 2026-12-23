"""Draw the training sample from the court register and write the raw layer.

    uv run python -m courtcls.data.sample --per-month 500
    uv run python -m courtcls.data.sample --per-month 2000 --keep data/raw/sample


Reads data/interim/first_docs.parquet (one row per case, from analysis/case_stats.py), draws a
fixed-seed random sample of first rulings per month of the ruling date, downloads their RTF texts
from the register's file server (cached in data/raw/rulings/), and writes one Parquet file per month
to data/raw/sample/: the register's metadata columns, the RTF bytes as published and their sha256.
data/raw/sample/ is the dataset tracked by DVC.

With --keep, the rulings already in that folder stay exactly as they are (same rows, same bytes),
marked base_sample=True, and the month is topped up to --per-month with a further draw from the
rulings not yet in it. So a larger sample contains the smaller one, and anything defined on the
smaller one (the retrieval corpus and its evaluation questions) can still be found in it.
"""

import argparse
import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HEADERS = {"User-Agent": "ua-court-classifier/0.1"}
COLUMNS = ["doc_id", "cause_num", "court_code", "category_code", "adjudication_date", "date_publ",
           "doc_url"]
OUT_COLUMNS = COLUMNS + ["rtf", "rtf_sha256", "base_sample"]


def fetch(url: str, dest: Path, delay: float) -> bool:
    """Download url to dest unless it is cached; False when the server refuses."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    request = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as resp:
                data = resp.read()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(dest)
            time.sleep(delay)  # be polite to the court's file server
            return True
        except OSError as err:
            if attempt == 2:
                print(f"  skip {dest.stem}: {err}", flush=True)
            time.sleep(2 * (attempt + 1))
    return False


def draw(first_docs: Path, start: str, end: str, per_month, seed: int,
         exclude: frozenset = frozenset()) -> pd.DataFrame:
    """per_month: one number, or {month: number} when topping up months of different sizes."""
    first = pd.read_parquet(first_docs)
    cand = first[(first.judgment_code == "5") & first.doc_url.notna() & (first.status == "1")]
    cand = cand.assign(month=cand.adjudication_date.dt.to_period("M").astype(str))
    cand = cand[(cand.month >= start) & (cand.month <= end) & ~cand.doc_id.isin(exclude)]
    cand = cand.sort_values("doc_id")
    # Draw more than needed: a few files are missing on the server and are replaced by the spares.
    need = per_month if isinstance(per_month, dict) else dict.fromkeys(cand.month.unique(),
                                                                        per_month)
    drawn = pd.concat(g.sample(n=int(need[m] * 1.05), random_state=seed)
                      for m, g in cand.groupby("month") if need.get(m, 0) > 0)
    return drawn.assign(draw_order=range(len(drawn)))  # the random order, used to pick spares


def kept(folder: Path) -> dict[str, pd.DataFrame]:
    """The rulings already sampled, per month, as they are on disk."""
    out = {}
    for file in sorted(folder.glob("month=*.parquet")):
        rows = pd.read_parquet(file)
        out[file.stem.split("=")[1]] = rows.assign(base_sample=rows.get("base_sample", True))
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first-docs", type=Path, default=Path("data/interim/first_docs.parquet"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/rulings"))
    parser.add_argument("--out", type=Path, default=Path("data/raw/sample"))
    parser.add_argument("--start", default="2021-01")
    parser.add_argument("--end", default="2022-02")
    parser.add_argument("--per-month", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0.3, help="seconds between downloads")
    parser.add_argument("--keep", type=Path,
                        help="keep the rulings of this folder, top up the rest")
    args = parser.parse_args()

    base = kept(args.keep) if args.keep else {}
    have = frozenset().union(*(set(b.doc_id) for b in base.values())) if base else frozenset()
    need = {m: args.per_month - len(base.get(m, ())) for m in
            pd.period_range(args.start, args.end, freq="M").astype(str)}
    sample = draw(args.first_docs, args.start, args.end, need, args.seed, have)
    args.cache.mkdir(parents=True, exist_ok=True)
    paths = [args.cache / f"{d}.rtf" for d in sample.doc_id]
    print(f"{len(sample)} candidates over {sample.month.nunique()} months", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        pairs = zip(sample.doc_url, paths, strict=True)
        ok = list(pool.map(lambda p: fetch(*p, args.delay), pairs))
    sample = sample[ok]

    args.out.mkdir(parents=True, exist_ok=True)
    for month, rows in sample.groupby("month"):
        rows = rows.sort_values("draw_order").head(need[month]).copy()
        rows["rtf"] = [(args.cache / f"{d}.rtf").read_bytes() for d in rows.doc_id]
        rows["rtf_sha256"] = [hashlib.sha256(b).hexdigest() for b in rows.rtf]
        rows["base_sample"] = not args.keep
        if month in base:
            rows = pd.concat([base[month][OUT_COLUMNS], rows[OUT_COLUMNS]])
        rows = rows.sort_values("doc_id")[OUT_COLUMNS]
        out = args.out / f"month={month}.parquet"
        rows.to_parquet(out, index=False, compression="zstd")
        print(f"{out}: {len(rows)} rulings, {int(rows.base_sample.sum())} kept", flush=True)


if __name__ == "__main__":
    main()
