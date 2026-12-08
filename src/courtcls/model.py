"""The two models and their metrics: a rule baseline and logistic regression over the claim text.

All settings come from TrainConfig in courtcls.config.
"""

from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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


def model_pipeline(cfg: TrainConfig) -> Pipeline:
    """TF-IDF on words and characters + one-hot party type and court -> logistic regression."""
    text = cfg.features.text
    vec = ColumnTransformer([
        ("words", TfidfVectorizer(**asdict(cfg.words)), text),
        ("chars", TfidfVectorizer(**asdict(cfg.chars)), text),
        ("cats", OneHotEncoder(handle_unknown="ignore"), list(cfg.features.categorical)),
    ])
    clf = LogisticRegression(**asdict(cfg.logreg), random_state=cfg.seed)
    return Pipeline([("features", vec), ("clf", clf)])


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
