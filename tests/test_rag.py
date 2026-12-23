import re

import pytest

from courtcls.config import RetrievalConfig
from courtcls.llm import rag  # noqa: E402 - imports without the rag group (pgvector is lazy)

BODY = " ".join(f"слово{i}" for i in range(400))


def test_chunk_cuts_at_spaces_with_overlap():
    size, overlap = 200, 30
    chunks = rag.chunk(BODY, size, overlap)
    assert len(chunks) > 10 and all(0 < len(c) <= size for c in chunks)
    # Every chunk ends on a whole word and starts with the tail of the one before
    assert all(re.search(r"слово\d+$", c) and c in BODY for c in chunks)
    for before, after in zip(chunks, chunks[1:], strict=False):
        assert after.startswith(before[-overlap:].strip())
    # Nothing is lost: every word of the body is in some chunk
    assert set(BODY.split()) <= {w for c in chunks for w in c.split()}
    assert chunks[0].startswith("слово0 ") and chunks[-1].endswith("слово399")


def test_chunk_edge_cases():
    assert rag.chunk("", 100, 10) == []
    assert rag.chunk("короткий текст", 100, 10) == ["короткий текст"]
    # No space to cut at: a hard cut; an overlap larger than the chunk still moves forward
    assert rag.chunk("а" * 25, 10, 0) == ["а" * 10, "а" * 10, "а" * 5]
    assert len(rag.chunk("а" * 25, 10, 50)) < 30


def test_index_key_depends_on_what_changes_the_chunks():
    base = rag.index_key(RetrievalConfig(), "v1.dir")
    assert re.fullmatch(r"[0-9a-f]{12}", base)
    assert rag.index_key(RetrievalConfig(), "v1.dir") == base
    assert rag.index_key(RetrievalConfig(top_k=9), "v1.dir") == base    # only changes the query
    others = {rag.index_key(RetrievalConfig(chunk_size=400), "v1.dir"),
              rag.index_key(RetrievalConfig(overlap=0), "v1.dir"),
              rag.index_key(RetrievalConfig(embedding_model="other"), "v1.dir"),
              rag.index_key(RetrievalConfig(), "v2.dir")}
    assert len(others) == 4 and base not in others


def test_v1_index_keys_did_not_change_when_the_feature_version_field_came():
    # The key the stored index of the real sample was built under (README, Rebuilding the index)
    real = "10f33f94dde1a55299d4382cc4e420ce.dir"
    v1 = RetrievalConfig(feature_version="v1")
    assert rag.index_key(v1, real) == "af78c5af3118"
    assert rag.index_key(RetrievalConfig(feature_version="v2"), real) != "af78c5af3118"


def test_rag_api_is_not_ready_before_loading():
    pytest.importorskip("fastapi", reason="needs the serve dependency group")
    from fastapi.testclient import TestClient

    from courtcls.serving import rag_api

    client = TestClient(rag_api.app)    # not entered: the loader thread never starts
    assert client.get("/health/live").status_code == 200
    ready = client.get("/health/ready")
    assert ready.status_code == 503 and ready.json()["status"] == "not ready"


def test_rag_api_retrieve_returns_cut_chunks_without_an_llm_call(monkeypatch):
    pytest.importorskip("fastapi", reason="needs the serve dependency group")
    from fastapi.testclient import TestClient

    from courtcls.serving import rag_api

    client = TestClient(rag_api.app)
    assert client.post("/v1/retrieve", json={"query": "пенсія"}).status_code == 503

    class Embedder:
        def queries(self, texts):
            return [[0.0] * 3 for _ in texts]

    class Con:
        def close(self):
            pass

    chunks = [{"doc_id": "98729686", "chunk_no": n, "content": "x" * 3000, "distance": 0.1 + n}
              for n in range(2)]
    monkeypatch.setattr(rag_api.STATE, "llm", object())      # ready; never called here
    monkeypatch.setattr(rag_api.STATE, "embedder", Embedder())
    monkeypatch.setattr(rag_api.STATE, "key", "k1")
    monkeypatch.setattr(rag_api, "connect", lambda: Con())
    monkeypatch.setattr(rag_api, "retrieve", lambda con, key, vec, k: chunks[:k])
    body = client.post("/v1/retrieve", json={"query": "пенсія", "k": 2, "max_chars": 200}).json()
    assert [c["chunk_no"] for c in body["chunks"]] == [0, 1]
    assert all(len(c["content"]) == 200 for c in body["chunks"]) and body["index_key"] == "k1"
    assert client.post("/v1/retrieve", json={"query": "q", "k": 99}).status_code == 422
