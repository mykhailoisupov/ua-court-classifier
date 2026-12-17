"""What the drift job compares: a few descriptors of each request and the model's answer.

The same function describes the training rows (the reference window, logged with every training
run) and each request the service answers (written to the request log), so both windows are
computed by one piece of code.
"""

import re

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

TOKEN = re.compile(r"(?u)\b\w\w+\b")    # TfidfVectorizer's default token pattern


def word_vocabulary(model: Pipeline) -> set[str]:
    """The single words the model's word TF-IDF knows (its vocabulary also holds word pairs)."""
    words = model.named_steps["features"].named_transformers_["words"]
    return {term for term in words.vocabulary_ if " " not in term}


def oov_rate(claim: str, vocabulary: set[str]) -> float:
    """Share of the claim's words that the model never saw in training; 1.0 for an empty claim."""
    tokens = TOKEN.findall(claim.lower())
    return float(np.mean([t not in vocabulary for t in tokens])) if tokens else 1.0


def describe(model: Pipeline, x: pd.DataFrame, vocabulary: set[str] | None = None) -> pd.DataFrame:
    """One row per request: claim length, unknown-word share, party type, court region, and the
    model's top-1 category with its probability."""
    vocabulary = vocabulary if vocabulary is not None else word_vocabulary(model)
    proba = model.predict_proba(x)
    return pd.DataFrame({
        "claim_chars": x.claim_text.str.len().astype(float).to_numpy(),
        "oov_rate": [oov_rate(c, vocabulary) for c in x.claim_text],
        "defendant_type": x.defendant_type.to_numpy(),
        "court_region": x.court_code.astype(str).str[:2].to_numpy(),   # first two digits: region
        "prediction": model.classes_[proba.argmax(axis=1)],
        "confidence": proba.max(axis=1),
    })
