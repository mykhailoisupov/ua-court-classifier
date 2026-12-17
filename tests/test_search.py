"""The model search: config variants, every kind of candidate, the bootstrap. No embeddings model
is downloaded: the embedding block is replaced by a small TF-IDF stand-in."""

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from courtcls.config import TrainConfig
from courtcls.training import model, search


def test_variant_overrides_nested_fields_and_leaves_the_base_alone():
    base = TrainConfig()
    cfg = search.variant(base, {"logreg.C": 1.0, "model": "svm", "embed.model": "m"})
    assert (cfg.logreg.C, cfg.model, cfg.embed.model) == (1.0, "svm", "m")
    assert (base.logreg.C, base.model) == (5.0, "logreg")
    assert cfg.logreg.class_weight == base.logreg.class_weight


def test_the_default_config_is_the_registered_model():
    cfg = TrainConfig()
    pipe = model.model_pipeline(cfg)
    assert [name for name, _, _ in pipe.named_steps["features"].transformers] == [
        "words", "chars", "cats"]
    assert type(pipe.named_steps["clf"]).__name__ == "LogisticRegression"


@pytest.fixture
def fake_embedder(monkeypatch):
    monkeypatch.setattr(model, "embedder", lambda cfg: make_pipeline(
        FunctionTransformer(lambda x: x.iloc[:, 0]), TfidfVectorizer()))


@pytest.mark.parametrize("name", [n for n in search.CANDIDATES])
def test_every_candidate_fits_and_ranks_the_right_class_first(name, tiny_train, fake_embedder):
    cfg = search.variant(TrainConfig(), search.CANDIDATES[name])
    cols = model.input_columns(cfg)
    clf = model.model_pipeline(cfg).fit(tiny_train[cols], tiny_train.y)
    top3 = model.top3(clf, tiny_train, cfg)
    assert np.mean([t[0] == y for t, y in zip(top3, tiny_train.y, strict=True)]) >= 0.9


def test_unknown_models_and_blocks_are_refused():
    with pytest.raises(ValueError, match="unknown model"):
        model.model_pipeline(search.variant(TrainConfig(), {"model": "forest"}))
    with pytest.raises(ValueError, match="unknown feature blocks"):
        model.model_pipeline(search.variant(TrainConfig(), {"blocks": ("words", "pixels")}))


def test_bootstrap_difference():
    y = np.array(["a", "b"] * 100)
    same = list(y)
    worse = ["a"] * 200
    lo, hi, p = search.bootstrap_diff(y, same, same, ["a", "b"], n=200)
    assert lo == hi == 0.0 and p == 0.0
    lo, hi, p = search.bootstrap_diff(y, same, worse, ["a", "b"], n=200)
    assert lo > 0.3 and p == 1.0
