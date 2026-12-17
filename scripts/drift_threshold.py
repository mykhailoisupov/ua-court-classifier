"""How the drift metric behaves before choosing its threshold (README, "Drift").

    MLFLOW_TRACKING_URI=... uv run --group monitor python scripts/drift_threshold.py

Draws windows of held-out cases (validation + test periods): without a shift, with the replay's
party-mix shift (half the window from MIX_TYPES) and with its truncation shift. Describes them
with the champion model exactly as category-api does and prints the PSI of every column against
the reference window: the false-alarm and detection rate of each candidate threshold.
"""

import argparse
import tempfile

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from courtcls.config import CHAMPION, MODEL_NAME, MonitorConfig
from courtcls.data import text
from courtcls.monitoring import descriptors
from courtcls.monitoring.drift import drift_report
from courtcls.monitoring.replay import MIX_TYPES, heldout, shift


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--windows", type=int, default=50)
    ap.add_argument("--rows", type=int, default=500)
    args = ap.parse_args()
    cfg = MonitorConfig()
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    vocab = descriptors.word_vocabulary(model)
    with tempfile.TemporaryDirectory() as tmp:
        ref = pd.read_parquet(mlflow.artifacts.download_artifacts(
            f"runs:/{mv.run_id}/monitoring/reference.parquet", dst_path=tmp))
    pool = heldout()
    rng = np.random.default_rng(0)
    out = []
    mixed, others = pool[pool.party.isin(MIX_TYPES)], pool[~pool.party.isin(MIX_TYPES)]
    half = args.rows // 2
    for i in range(args.windows):
        rows = pool.iloc[rng.choice(len(pool), args.rows, replace=False)]
        mix = pd.concat([mixed.iloc[rng.choice(len(mixed), half, replace=False)],
                         others.iloc[rng.choice(len(others), args.rows - half, replace=False)]])
        for kind, base in (("none", rows), ("mix", mix), ("truncate", rows)):
            batch = shift(base, kind, 0.3, 300, i)
            x = pd.DataFrame({"claim_text": batch.claim_text.map(text.mask),
                              "court_code": batch.court_code.astype(str)})
            x["defendant_type"] = [text.defendant_type(c) if c else "unknown"
                                   for c in x.claim_text]
            cur = descriptors.describe(model, x, vocab)
            scores, share = drift_report(ref, cur, cfg, __import__("pathlib").Path(tmp) / "r.html")
            out.append({"shift": kind, **scores, "share": share})
    df = pd.DataFrame(out)
    pd.set_option("display.width", 160)
    print(f"{args.windows} windows of {args.rows} held-out cases; PSI quantiles per column")
    print(df.groupby("shift").quantile([0.5, 0.95, 0.99]).round(3).to_string())
    for column, kind in ((cfg.alert_column, "mix"), ("claim_chars", "truncate")):
        for t in (0.1, 0.15, 0.2, 0.25, 0.3):
            rate = df.groupby("shift")[column].apply(lambda s, t=t: (s > t).mean())
            print(f"threshold {t}: {column} PSI above it in {rate['none']:.0%} of unshifted "
                  f"and {rate[kind]:.0%} of '{kind}' windows")


if __name__ == "__main__":
    main()
