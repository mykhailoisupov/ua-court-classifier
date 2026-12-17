"""Learning curve of the registered model's configuration: validation scores when it is trained on
25/50/75/100% of the training set (two random draws each). Tells whether more data would help.

    uv run python scripts/learning_curve.py > docs/evidence/model-search/learning-curve.txt
"""

from pathlib import Path

from joblib import Parallel, delayed

from courtcls.config import SAMPLE_DIR, TrainConfig
from courtcls.training import model, search
from courtcls.training.train import add_labels, split

CFG = TrainConfig()
SETS = split(search.load_features(CFG, Path(SAMPLE_DIR)), CFG)
CLASSES = add_labels(SETS, CFG)
X = model.input_columns(CFG)


def run(frac: float, seed: int) -> tuple:
    train = SETS["train"].sample(frac=frac, random_state=seed) if frac < 1 else SETS["train"]
    clf = model.model_pipeline(CFG).fit(train[X], train.y)
    return frac, seed, len(train), model.scores(SETS["val"].y, model.top3(clf, SETS["val"], CFG),
                                                CLASSES)


if __name__ == "__main__":
    jobs = [(f, s) for f in (0.25, 0.5, 0.75) for s in (1, 2)] + [(1.0, 0)]
    print("share  draw  train rows  val macro-F1  top-1  top-3")
    for frac, seed, n, sc in sorted(Parallel(n_jobs=len(jobs))(delayed(run)(*j) for j in jobs)):
        print(f"{frac:5.2f}  {seed:4d}  {n:10d}  {sc['macro_f1']:12.3f}  "
              f"{sc['top1_accuracy']:.3f}  {sc['top3_accuracy']:.3f}")
