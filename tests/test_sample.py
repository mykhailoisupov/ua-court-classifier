"""A larger sample keeps the smaller one: the sampler's top-up draw, and the corpus filter."""

import pandas as pd

from courtcls.data import pipeline, sample


def first_docs(tmp_path):
    rows = [{"doc_id": f"{m}{i:03d}", "judgment_code": "5", "status": "1", "doc_url": "u",
             "adjudication_date": pd.Timestamp(f"2021-{m}-15")} for m in ("01", "02")
            for i in range(200)]
    path = tmp_path / "first_docs.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


def test_top_up_draws_only_new_rulings_and_the_number_asked_per_month(tmp_path):
    path = first_docs(tmp_path)
    have = frozenset(f"01{i:03d}" for i in range(50))
    drawn = sample.draw(path, "2021-01", "2021-02", {"2021-01": 20, "2021-02": 40}, 1, have)
    assert not set(drawn.doc_id) & have
    assert drawn.groupby("month").size().to_dict() == {"2021-01": 21, "2021-02": 42}  # +5% spares
    again = sample.draw(path, "2021-01", "2021-02", {"2021-01": 20, "2021-02": 40}, 1, have)
    assert list(again.doc_id) == list(drawn.doc_id)


def test_corpus_draws_from_the_base_sample_only(tmp_path):
    pd.DataFrame({"doc_id": ["a", "b", "c"], "base_sample": [True, False, True]}).to_parquet(
        tmp_path / "month=2021-01.parquet")
    pd.DataFrame({"doc_id": ["d"]}).to_parquet(tmp_path / "month=2021-02.parquet")  # no flag
    assert pipeline.base_sample_ids(tmp_path) == {"a", "c", "d"}
