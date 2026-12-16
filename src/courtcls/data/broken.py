"""Write a deliberately broken copy of one batch, to show that the quality gate refuses it.

    make bad-batch            # writes data/broken/month=2021-06.parquet

40% of the rulings are cut to their first 2,000 bytes (as if downloads were interrupted). The RTF
hashes are recomputed, so `validate` accepts the file; the cut texts lose their claim section, and
`quality_check` fails on the empty claim_text rate (40% > 2%).
"""

import argparse
import hashlib
from pathlib import Path

from courtcls.data import pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--month", default="2021-06")
    ap.add_argument("--source", type=Path, default=Path("data/raw/sample"))
    ap.add_argument("--out", type=Path, default=Path("data/broken"))
    ap.add_argument("--share", type=float, default=0.4)
    args = ap.parse_args()

    raw = pipeline.extract(args.source, args.month)
    cut = raw.sample(frac=args.share, random_state=0).index
    raw.loc[cut, "rtf"] = raw.loc[cut, "rtf"].map(lambda b: b[:2000])
    raw["rtf_sha256"] = raw.rtf.map(lambda b: hashlib.sha256(b).hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    out = pipeline.month_file(args.out, args.month)
    raw.to_parquet(out, index=False)
    print(f"{out}: {len(cut)} of {len(raw)} rulings truncated to 2,000 bytes")


if __name__ == "__main__":
    main()
