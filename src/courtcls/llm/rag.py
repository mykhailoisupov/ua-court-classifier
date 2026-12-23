"""Retrieval over past rulings. Ingestion: corpus -> chunks -> embeddings -> pgvector index.
Query path: question -> embedding -> the top-k nearest chunks.

    make index                              # = uv run --group rag python -m courtcls.llm.rag
    make index ARGS="--chunk-size 400"      # one setting changed, for the sweep
    ... python -m courtcls.llm.rag --source files   # features rebuilt from data/raw/sample (the
                                                    # cluster's database has no feature table)

The corpus is the full text of training-period rulings (masked like the features), sampled with
the seed from the DVC-tracked files. Every setting is in config.RetrievalConfig. An index is
stored under a key hashed from those settings and the data version, so indexes built with
different settings live side by side and an evaluation can check that its index exists.
"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from courtcls.config import SAMPLE_DIR, RetrievalConfig, TrainConfig
from courtcls.data import pipeline, text, warehouse
from courtcls.training.train import features_from_files, split

DDL = """
CREATE SCHEMA IF NOT EXISTS rag;
CREATE TABLE IF NOT EXISTS rag.indexes (
    index_key     text PRIMARY KEY,
    params        jsonb NOT NULL,
    data_version  text NOT NULL,
    docs          integer NOT NULL,
    chunks        integer NOT NULL,
    built_at      timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS rag.chunks (
    index_key     text NOT NULL REFERENCES rag.indexes ON DELETE CASCADE,
    chunk_id      text NOT NULL,
    doc_id        text NOT NULL,
    chunk_no      integer NOT NULL,
    content       text NOT NULL,
    embedding     vector NOT NULL,
    PRIMARY KEY (index_key, chunk_id)
);
"""


def add_overrides(ap: argparse.ArgumentParser) -> None:
    """Command-line flags that change one retrieval setting (the sweep)."""
    ap.add_argument("--chunk-size", type=int)
    ap.add_argument("--overlap", type=int)
    ap.add_argument("--embedding-model")
    ap.add_argument("--top-k", type=int)


def apply_overrides(cfg: RetrievalConfig, args: argparse.Namespace) -> RetrievalConfig:
    for name in ("chunk_size", "overlap", "embedding_model", "top_k"):
        if getattr(args, name, None) is not None:
            setattr(cfg, name, getattr(args, name))
    return cfg


def index_key(cfg: RetrievalConfig, data_version: str) -> str:
    """Hash of everything that changes the stored chunks; top_k only changes the query."""
    params = {k: v for k, v in asdict(cfg).items() if k != "top_k"}
    if params["feature_version"] == "v1":   # v1 indexes were built before the field existed
        del params["feature_version"]
    blob = json.dumps({**params, "data_version": data_version}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def corpus(cfg: RetrievalConfig, data_dir: Path = SAMPLE_DIR,
           source: str = "warehouse") -> tuple[pd.DataFrame, str]:
    """(doc_id, text) of the sampled training-period rulings, and the data version."""
    train_cfg = TrainConfig()
    feats = (warehouse.read_features(warehouse.engine(), cfg.feature_version)
             if source == "warehouse" else pd.DataFrame())
    if feats.empty:     # files asked for, or the warehouse holds only newer feature versions
        if source == "warehouse":
            print(f"no {cfg.feature_version} features in the warehouse: built from {data_dir}")
        feats = features_from_files(Path.cwd(), data_dir, cfg.feature_version)
    versions = feats.data_version.unique()
    if len(versions) != 1:
        raise SystemExit(f"features mix data versions {versions}: rerun the DAG for all months")
    if versions[0] != pipeline.data_version(Path.cwd()):
        raise SystemExit("the warehouse holds another data version than data/raw/sample.dvc")
    train_ids = split(feats, train_cfg)["train"].doc_id
    # Only rulings of the base sample (the first 500 a month): a larger sample contains it, so the
    # corpus, and the evaluation questions written from it, stay the same 400 rulings.
    train_ids = train_ids[train_ids.isin(pipeline.base_sample_ids(data_dir))]
    ids = set(train_ids.sample(cfg.corpus_docs, random_state=cfg.seed))
    parts = []
    for file in sorted(data_dir.glob("month=*.parquet")):
        raw = pd.read_parquet(file, columns=["doc_id", "rtf"])
        parts.append(raw[raw.doc_id.isin(ids)])
    docs = pd.concat(parts).sort_values("doc_id", ignore_index=True)
    docs["text"] = [text.mask(text.rtf_to_text(rtf), cfg.feature_version) for rtf in docs.rtf]
    return docs[["doc_id", "text"]], versions[0]


def chunk(body: str, size: int, overlap: int) -> list[str]:
    """Pieces of about `size` characters, cut at a space, each repeating the last `overlap`
    characters of the one before."""
    out, start = [], 0
    while start < len(body):
        end = min(start + size, len(body))
        if end < len(body):
            space = body.rfind(" ", start + size // 2, end)
            end = space if space > start else end
        out.append(body[start:end].strip())
        if end >= len(body):
            break
        start = max(end - overlap, start + 1)
    return [c for c in out if c]


class Embedder:
    def __init__(self, cfg: RetrievalConfig):
        from sentence_transformers import SentenceTransformer  # the rag dependency group

        self.cfg = cfg
        self.model = SentenceTransformer(cfg.embedding_model, device="cpu")

    def passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.cfg.passage_prefix + t for t in texts], batch_size=32,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 500)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.cfg.query_prefix + t for t in texts],
                                 normalize_embeddings=True)


def connect():
    """A psycopg2 connection to the warehouse that reads and writes vectors."""
    from pgvector.psycopg2 import register_vector  # rag group; chunk() and the keys need none

    con = warehouse.engine().raw_connection()
    with con.cursor() as cur:
        cur.execute(DDL)
    con.commit()
    register_vector(con.driver_connection)
    return con


def index_info(con, key: str) -> dict | None:
    with con.cursor() as cur:
        cur.execute("SELECT docs, chunks, data_version, built_at FROM rag.indexes "
                    "WHERE index_key = %s", (key,))
        row = cur.fetchone()
    return dict(zip(["docs", "chunks", "data_version", "built_at"], row, strict=True)) if row \
        else None


def build(cfg: RetrievalConfig, source: str = "warehouse") -> dict:
    """Rebuild one index: delete it and insert it again in one transaction (idempotent)."""
    from psycopg2.extras import execute_values

    docs, data_version = corpus(cfg, source=source)
    rows = [(doc_id, n, piece) for doc_id, body in zip(docs.doc_id, docs.text, strict=True)
            for n, piece in enumerate(chunk(body, cfg.chunk_size, cfg.overlap))]
    vectors = Embedder(cfg).passages([r[2] for r in rows])
    key = index_key(cfg, data_version)
    con = connect()
    with con.cursor() as cur:
        cur.execute("DELETE FROM rag.indexes WHERE index_key = %s", (key,))
        cur.execute("INSERT INTO rag.indexes (index_key, params, data_version, docs, chunks) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (key, json.dumps(asdict(cfg)), data_version, len(docs), len(rows)))
        execute_values(cur, "INSERT INTO rag.chunks (index_key, chunk_id, doc_id, chunk_no, "
                       "content, embedding) VALUES %s",
                       [(key, f"{d}:{n}", d, n, c, v)
                        for (d, n, c), v in zip(rows, vectors, strict=True)], page_size=500)
    con.commit()
    con.close()
    return {"index_key": key, "data_version": data_version, "docs": len(docs),
            "chunks": len(rows)}


def retrieve(con, key: str, vector: np.ndarray, k: int) -> list[dict]:
    """The k nearest chunks by cosine distance, nearest first (exact search)."""
    with con.cursor() as cur:
        cur.execute("SELECT doc_id, chunk_no, content, embedding <=> %s AS distance "
                    "FROM rag.chunks WHERE index_key = %s ORDER BY distance LIMIT %s",
                    (vector, key, k))
        cols = [c.name for c in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_overrides(ap)
    ap.add_argument("--source", choices=["warehouse", "files"], default="warehouse")
    args = ap.parse_args()
    cfg = apply_overrides(RetrievalConfig(), args)
    result = build(cfg, args.source)
    print(f"index {result['index_key']} (chunk_size={cfg.chunk_size}, overlap={cfg.overlap}, "
          f"{cfg.embedding_model}, data {result['data_version']})")
    print(f"documents: {result['docs']}  chunks: {result['chunks']}")


if __name__ == "__main__":
    main()
