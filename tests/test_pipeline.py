import hashlib
from datetime import date

import pandas as pd
import pytest
from conftest import RULING, to_rtf

from courtcls.config import QUALITY
from courtcls.data import pipeline

MONTH = "2021-06"


def raw_batch() -> pd.DataFrame:
    """Three rulings: a normal one, one without a category, one published before its ruling."""
    rtf = to_rtf(RULING)
    rows = [
        {"doc_id": 3, "category_code": "112030200", "date_publ": "2021-06-20"},
        {"doc_id": 1, "category_code": None, "date_publ": "2021-06-21"},
        {"doc_id": 2, "category_code": "112030200", "date_publ": "2021-06-10"},
    ]
    common = {"cause_num": "320/1234/21", "court_code": 3270, "adjudication_date": "2021-06-15",
              "doc_url": "http://example.test/doc.rtf", "rtf": rtf,
              "rtf_sha256": hashlib.sha256(rtf).hexdigest()}
    return pd.DataFrame([{**common, **r} for r in rows])


def clean_batch(n: int = QUALITY.min_rows) -> pd.DataFrame:
    """A clean layer of n rows that passes the quality gate."""
    return pd.DataFrame({"claim_text": ["позов до пенсійного фонду про перерахунок пенсії"] * n,
                         "ruling_date": [date(2021, 6, 15)] * n,
                         "category_code": ["112030200"] * n})


def test_validate_accepts_a_sound_batch(tmp_path):
    raw = raw_batch()
    file = tmp_path / "month=2021-06.parquet"
    file.write_bytes(b"parquet bytes")
    manifest = {file.name: hashlib.md5(b"parquet bytes").hexdigest()}
    assert pipeline.validate(raw, MONTH, file, manifest) == {"rows": 3, "month": MONTH}
    assert pipeline.validate(raw, MONTH, file, None)["rows"] == 3   # no manifest: file not read


def test_validate_rejects_broken_batches(tmp_path):
    raw = raw_batch()
    file = tmp_path / "month=2021-06.parquet"
    file.write_bytes(b"changed after dvc add")
    with pytest.raises(pipeline.QualityError, match="columns missing .*rtf_sha256"):
        pipeline.validate(raw.drop(columns="rtf_sha256"), MONTH, file, None)
    with pytest.raises(pipeline.QualityError, match="1 duplicate doc_id"):
        pipeline.validate(raw.assign(doc_id=[1, 1, 2]), MONTH, file, None)
    with pytest.raises(pipeline.QualityError, match="3 RTF files do not match"):
        pipeline.validate(raw.assign(rtf=raw.rtf + b" "), MONTH, file, None)
    with pytest.raises(pipeline.QualityError, match="DVC manifest"):
        pipeline.validate(raw, MONTH, file, {file.name: "0" * 32})
    with pytest.raises(pipeline.QualityError, match="DVC manifest None"):
        pipeline.validate(raw, MONTH, file, {})


def test_transform_builds_clean_rows():
    clean, stats = pipeline.transform(raw_batch(), MONTH, "abc.dir")
    assert stats == {"rows": 2, "dropped_unlabeled": 1, "filing_date_found": 2,
                     "publication_before_ruling_clamped": 1}
    assert clean.doc_id.tolist() == ["2", "3"]              # sorted, text, unlabelled row gone
    row = clean.iloc[0]
    assert row.court_code == "3270" and row.category_code == "112030200"
    assert row.ruling_date == date(2021, 6, 15)
    assert row.filing_date == row.event_date == date(2021, 6, 1)
    assert row.available_date == date(2021, 6, 15)          # clamped from 2021-06-10
    assert clean.iloc[1].available_date == date(2021, 6, 20)
    assert row.defendant_type == "pension_fund"
    assert row.batch_month == MONTH and row.data_version == "abc.dir"
    # The label and the case number are masked out of the model's input
    assert "[CATEGORY]" in row.claim_text and "112030200" not in row.claim_text
    assert "[CASE]" in row.claim_text and row.text_len == len(row.claim_text)


def test_transform_without_a_claim_section():
    raw = raw_batch().iloc[[0]].assign(rtf=to_rtf("Ухвала без описової частини"))
    clean, stats = pipeline.transform(raw, MONTH, "abc.dir")
    row = clean.iloc[0]
    assert row.claim_text == "" and row.defendant_type == "unknown"
    assert row.filing_date is None and row.event_date == row.ruling_date
    assert stats["filing_date_found"] == 0


def test_quality_check_passes_a_good_batch():
    assert pipeline.quality_check(clean_batch(), MONTH) == {"rows": QUALITY.min_rows,
                                                            "empty_claim_rate": 0.0}


@pytest.mark.parametrize(("change", "message"), [
    (lambda df: df.head(QUALITY.min_rows - 1), "row count 99 < 100"),
    (lambda df: df.assign(claim_text=[""] * 3 + list(df.claim_text[3:])), "empty claim_text rate"),
    (lambda df: df.assign(claim_text="категорія справи 112030200"), "label leakage"),
    (lambda df: df.assign(ruling_date=date(2021, 7, 1)), "100 rows outside batch 2021-06"),
    (lambda df: df.assign(category_code="11203020О"), "category_code missing or not numeric"),
    (lambda df: df.assign(category_code=None), "category_code missing or not numeric"),
])
def test_quality_check_fails_a_bad_batch(change, message):
    with pytest.raises(pipeline.QualityError, match=message):
        pipeline.quality_check(change(clean_batch()), MONTH)


def test_quality_check_reports_every_failure_at_once():
    bad = clean_batch(5).assign(ruling_date=date(2021, 7, 1))
    with pytest.raises(pipeline.QualityError) as error:
        pipeline.quality_check(bad, MONTH)
    assert "row count 5 < 100" in str(error.value) and "5 rows outside batch" in str(error.value)


def test_build_features_keeps_the_columns_known_at_registration():
    clean, _ = pipeline.transform(raw_batch(), MONTH, "abc.dir")
    feats = pipeline.build_features(clean, "v9")
    assert len(feats) == 2 and (feats.feature_version == "v9").all()
    assert {"ruling_date", "filing_date", "rtf_sha256", "cause_num"}.isdisjoint(feats.columns)


def test_data_version_reads_the_dvc_pointer(tmp_path):
    pointer = tmp_path / "data/raw/sample.dvc"
    pointer.parent.mkdir(parents=True)
    pointer.write_text("outs:\n- md5: 10f33f94abc.dir\n  size: 1\n  path: sample\n")
    assert pipeline.data_version(tmp_path) == "10f33f94abc.dir"
    pointer.write_text("outs:\n- path: sample\n")
    with pytest.raises(ValueError, match="no md5"):
        pipeline.data_version(tmp_path)
