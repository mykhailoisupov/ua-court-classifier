"""What the larger sample buys: the registered configuration trained on the base sample (500
rulings a month, what versions 1-3 saw) and on the whole sample, scored on the same cases.

    uv run python scripts/data_size.py > docs/evidence/data-size.txt

"base test" = the test cases of the base sample (the 784 that versions 1-3 were scored on);
"full test" = every test case of the larger sample. Each model has its own 21 classes (the 20 most
frequent categories of its training set + "other"); the script prints whether they differ.
"""

from pathlib import Path

from joblib import Parallel, delayed

from courtcls.config import SAMPLE_DIR, TrainConfig
from courtcls.data import pipeline
from courtcls.training import model, search
from courtcls.training.train import add_labels, split

CFG = TrainConfig()


def run(name: str, sets: dict, base: set) -> tuple[str, list[str], dict]:
    sets = {k: v.copy() for k, v in sets.items()}
    if name == "base sample":
        sets["train"] = sets["train"][sets["train"].doc_id.isin(base)]
    sets["base test"] = sets["test"][sets["test"].doc_id.isin(base)]
    sets["base val"] = sets["val"][sets["val"].doc_id.isin(base)]
    classes = add_labels(sets, CFG)
    x = model.input_columns(CFG)
    clf = model.model_pipeline(CFG).fit(sets["train"][x], sets["train"].y)
    out = {"train rows": len(sets["train"])}
    for part in ("base val", "val", "base test", "test"):
        out[part] = model.scores(sets[part].y, model.top3(clf, sets[part], CFG), classes)
    return name, classes, out


if __name__ == "__main__":
    feats = search.load_features(CFG, Path(SAMPLE_DIR))
    base = pipeline.base_sample_ids(Path(SAMPLE_DIR))
    sets = split(feats, CFG)
    names = ("base sample", "full sample")
    results = Parallel(n_jobs=2)(delayed(run)(n, sets, base) for n in names)
    print(f"data version {feats.data_version.iloc[0]}, text rules {CFG.feature_version}")
    print("sizes: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items())
          + f"; base test {sets['test'].doc_id.isin(base).sum()}")
    print("\ntrained on      train rows  scored on   macro-F1  top-1  top-3")
    for name, _, out in results:
        for part in ("base val", "val", "base test", "test"):
            s = out[part]
            print(f"{name:14s}  {out['train rows']:10d}  {part:10s}  {s['macro_f1']:8.3f}  "
                  f"{s['top1_accuracy']:.3f}  {s['top3_accuracy']:.3f}")
    a, b = (set(c) for _, c, _ in results)
    print(f"\nclasses: {len(a & b)} shared; only base {sorted(a - b)}; only full {sorted(b - a)}")
