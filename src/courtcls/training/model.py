"""The models and their metrics: a rule baseline and the classifier over the claim text.

All settings come from TrainConfig in courtcls.config.
"""

from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

from courtcls.config import TrainConfig


def input_columns(cfg: TrainConfig) -> list[str]:
    return [cfg.features.text, *cfg.features.categorical]


def rule_baseline(train: pd.DataFrame):
    """Party type -> its three most frequent categories in the training set.

    Returns a function that predicts the top 3 for a dataframe, and the lookup table itself.
    A party type unseen in training falls back to the three most frequent categories overall.
    """
    overall = train.y.value_counts().index[:3].tolist()
    table = {t: g.y.value_counts().index[:3].tolist() for t, g in train.groupby("defendant_type")}

    def predict_top3(df: pd.DataFrame) -> list[list[str]]:
        return [(table.get(t, []) + [c for c in overall if c not in table.get(t, [])])[:3]
                for t in df.defendant_type]
    return predict_top3, table


def feature_blocks(cfg: TrainConfig) -> ColumnTransformer:
    """The input blocks of cfg.blocks, side by side."""
    text = cfg.features.text
    blocks = {
        "words": lambda: TfidfVectorizer(**asdict(cfg.words)),
        "chars": lambda: TfidfVectorizer(**asdict(cfg.chars)),
        "cats": lambda: OneHotEncoder(handle_unknown="ignore"),
        "embed": lambda: embedder(cfg),
    }
    unknown = set(cfg.blocks) - set(blocks)
    if unknown:
        raise ValueError(f"unknown feature blocks {sorted(unknown)}")
    return ColumnTransformer([(name, blocks[name](),
                               list(cfg.features.categorical) if name == "cats" else
                               ([text] if name == "embed" else text))
                              for name in cfg.blocks])


def embedder(cfg: TrainConfig):
    from courtcls.training.embeddings import SentenceEmbedder  # rag dependency group

    return SentenceEmbedder(model=cfg.embed.model, prefix=cfg.embed.prefix,
                            max_tokens=cfg.embed.max_tokens)


def model_pipeline(cfg: TrainConfig):
    """cfg.blocks -> cfg.model. The default: TF-IDF on words and characters + one-hot party type
    and court -> logistic regression."""
    if cfg.model == "vote":
        tfidf = replace(cfg, model="logreg", blocks=tuple(b for b in cfg.blocks if b != "embed"))
        embed = replace(cfg, model="logreg", blocks=("embed", "cats"))
        members = [("tfidf", model_pipeline(tfidf)), ("embed", model_pipeline(embed))]
        return VotingClassifier(members, voting="soft")
    if cfg.model == "logreg":
        clf = LogisticRegression(**asdict(cfg.logreg), random_state=cfg.seed)
    elif cfg.model == "svm":
        svm = LinearSVC(C=cfg.svm.C, class_weight=cfg.svm.class_weight, random_state=cfg.seed)
        clf = CalibratedClassifierCV(svm, cv=cfg.svm.calibration_folds, method="sigmoid")
    elif cfg.model == "cnb":
        clf = ComplementNB(alpha=cfg.nb.alpha)
    else:
        raise ValueError(f"unknown model {cfg.model!r}")
    return Pipeline([("features", feature_blocks(cfg)), ("clf", clf)])


def top3(model: Pipeline, df: pd.DataFrame, cfg: TrainConfig) -> list[list[str]]:
    """The three most probable classes for each row."""
    proba = model.predict_proba(df[input_columns(cfg)])
    return [list(model.classes_[np.argsort(-p)[:3]]) for p in proba]


def scores(y: pd.Series, top3: list[list[str]], classes: list[str]) -> dict[str, float]:
    """macro-F1 of the top-1 guess over all classes, top-1 and top-3 accuracy."""
    top1 = [t[0] for t in top3]
    return {
        "macro_f1": float(f1_score(y, top1, labels=classes, average="macro", zero_division=0)),
        "top1_accuracy": float(np.mean([a == b for a, b in zip(y, top1, strict=True)])),
        "top3_accuracy": float(np.mean([a in t for a, t in zip(y, top3, strict=True)])),
    }
