"""Sentence embeddings of the claim text as a scikit-learn transformer (model search only).

Needs the rag dependency group (sentence-transformers). Embeddings are cached on disk by model and
text hash, so the candidates of one search and later searches reuse them. The encoder is loaded
lazily and left out of the pickle: a saved pipeline holds only the scikit-learn part.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CACHE = Path("data/interim/embeddings")


def text_key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """claim text -> normalised embedding of its first `max_tokens` tokens."""

    def __init__(self, model: str = "intfloat/multilingual-e5-small", prefix: str = "query: ",
                 max_tokens: int = 512, device: str = "", batch_size: int = 16):
        self.model = model
        self.prefix = prefix
        self.max_tokens = max_tokens
        self.device = device
        self.batch_size = batch_size

    def fit(self, x, y=None):
        return self

    def _encoder(self):
        if getattr(self, "_st", None) is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
            self._st = SentenceTransformer(self.model, device=device)
            self._st.max_seq_length = self.max_tokens
        return self._st

    def _cache_file(self) -> Path:
        name = self.model.replace("/", "--")
        return CACHE / f"{name}-{self.max_tokens}-{text_key(self.prefix)[:8]}.parquet"

    def transform(self, x) -> np.ndarray:
        texts = list(x.iloc[:, 0] if isinstance(x, pd.DataFrame) else x)
        keys = [text_key(t) for t in texts]
        file = self._cache_file()
        cached = pd.read_parquet(file) if file.exists() else pd.DataFrame(columns=["key", "vec"])
        known = dict(zip(cached.key, cached.vec, strict=True))
        missing = sorted({k: t for k, t in zip(keys, texts, strict=True) if k not in known}.items())
        if missing:
            vecs = self._encoder().encode([self.prefix + t for _, t in missing],
                                          batch_size=self.batch_size, normalize_embeddings=True,
                                          show_progress_bar=len(missing) > 200)
            new = {k: v.astype(np.float32) for (k, _), v in zip(missing, vecs, strict=True)}
            known.update(new)
            if len(missing) > 50:   # single requests are timed, not cached
                file.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"key": list(known), "vec": list(known.values())}).to_parquet(file)
        return np.vstack([np.asarray(known[k], dtype=np.float32) for k in keys])

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_st", None)
        return state
