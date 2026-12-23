"""The steps of the monthly ETL as plain functions: extract, validate, transform, quality_check,
build_features. The Airflow DAG (dags/ingest_monthly.py) calls them one per task and adds the
database load; `courtcls.training.train --source files` calls them in-process for a reproduction
run.

A batch is one month of first-ruling dates (`batch_month`, e.g. "2021-06"), taken from the DAG
run's data interval, never from the clock.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from courtcls.config import DVC_FILE, FEATURE_VERSION, QUALITY
from courtcls.data import text

RAW_COLUMNS = {"doc_id", "cause_num", "court_code", "category_code", "adjudication_date",
               "date_publ", "doc_url", "rtf", "rtf_sha256"}


class QualityError(ValueError):
    """A batch that must not reach the clean layer or the feature table."""


def month_file(source_dir: Path, month: str) -> Path:
    return source_dir / f"month={month}.parquet"


def data_version(repo: Path) -> str:
    """The DVC hash of the sampled raw data, as committed in data/raw/sample.dvc."""
    for line in (repo / DVC_FILE).read_text().splitlines():
        line = line.strip().removeprefix("- ")
        if line.startswith("md5:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no md5 in {DVC_FILE}")


def dvc_manifest(repo: Path, version: str) -> dict[str, str]:
    """relpath -> md5 of every file in the DVC-tracked directory, from the local DVC cache."""
    digest = version.removesuffix(".dir")
    path = repo / ".dvc/cache/files/md5" / digest[:2] / f"{digest[2:]}.dir"
    if not path.exists():
        raise QualityError(f"DVC manifest {path} missing: run `make data` (dvc pull) first")
    return {entry["relpath"]: entry["md5"] for entry in json.loads(path.read_text())}


def extract(source_dir: Path, month: str) -> pd.DataFrame:
    path = month_file(source_dir, month)
    if not path.exists():
        raise QualityError(f"no raw file for batch {month}: {path}")
    return pd.read_parquet(path)


def validate(raw: pd.DataFrame, month: str, file: Path, manifest: dict[str, str] | None) -> dict:
    """Schema and integrity of the raw batch, before any transformation."""
    missing = RAW_COLUMNS - set(raw.columns)
    if missing:
        raise QualityError(f"schema: columns missing {sorted(missing)}")
    if raw.doc_id.duplicated().any():
        raise QualityError(f"{raw.doc_id.duplicated().sum()} duplicate doc_id")
    pairs = zip(raw.rtf, raw.rtf_sha256, strict=True)
    bad_hash = sum(hashlib.sha256(b).hexdigest() != h for b, h in pairs)
    if bad_hash:
        raise QualityError(f"{bad_hash} RTF files do not match their sha256")
    if manifest is not None:
        expected = manifest.get(file.name)
        actual = hashlib.md5(file.read_bytes()).hexdigest()
        if expected != actual:
            raise QualityError(f"{file.name} md5 {actual} != DVC manifest {expected}")
    return {"rows": len(raw), "month": month}


def base_sample_ids(data_dir: Path) -> set:
    """doc_ids of the base sample; a sample without the base_sample column is all base."""
    ids = set()
    for file in sorted(data_dir.glob("month=*.parquet")):
        has_flag = "base_sample" in pq.read_schema(file).names
        raw = pd.read_parquet(file, columns=["doc_id"] + (["base_sample"] if has_flag else []))
        ids |= set(raw[raw.base_sample].doc_id if has_flag else raw.doc_id)
    return ids


def transform(raw: pd.DataFrame, month: str, version: str,
              feature_version: str = FEATURE_VERSION) -> tuple[pd.DataFrame, dict]:
    """Raw rulings -> clean rows: masked claim section, dates, defendant type, computed with the
    text rules of `feature_version` (see courtcls.data.text)."""
    rows = []
    for r in raw.itertuples():
        full = text.rtf_to_text(r.rtf)
        ruled = pd.Timestamp(r.adjudication_date).date()
        filed = text.filing_date(full, ruled, feature_version)
        claim = text.mask(text.claim_section(full, feature_version), feature_version)
        rows.append({
            "doc_id": str(r.doc_id),
            "cause_num": r.cause_num,
            "court_code": str(r.court_code),
            "category_code": None if pd.isna(r.category_code) else str(r.category_code),
            "ruling_date": ruled,
            "filing_date": filed,
            # Event time ≈ filing: the stated filing date, else the first ruling's date
            "event_date": filed or ruled,
            "available_date": pd.Timestamp(r.date_publ).date(),
            "claim_text": claim,
            "text_len": len(claim),
            "defendant_type": text.defendant_type(claim) if claim else "unknown",
            "batch_month": month,
            "data_version": version,
            "rtf_sha256": r.rtf_sha256,
        })
    clean = pd.DataFrame(rows).sort_values("doc_id", ignore_index=True)
    # Cleaning rule: a ruling without a category code in the register has no label; drop it.
    unlabeled = clean.category_code.isna()
    clean = clean[~unlabeled].reset_index(drop=True)
    # Cleaning rule: a publication date before the ruling is impossible; clamp it to the ruling.
    early = clean.available_date < clean.ruling_date
    clean.loc[early, "available_date"] = clean.loc[early, "ruling_date"]
    stats = {"rows": len(clean), "dropped_unlabeled": int(unlabeled.sum()),
             "filing_date_found": int(clean.filing_date.notna().sum()),
             "publication_before_ruling_clamped": int(early.sum())}
    return clean, stats


def quality_check(clean: pd.DataFrame, month: str) -> dict:
    """The quality gate between the clean layer and the feature table. Raises on a bad batch."""
    failures = []
    if len(clean) < QUALITY.min_rows:
        failures.append(f"row count {len(clean)} < {QUALITY.min_rows}")
    empty = (clean.claim_text.str.len() == 0).mean() if len(clean) else 1.0
    if empty > QUALITY.max_empty_claim_rate:
        failures.append(f"empty claim_text rate {empty:.1%} > {QUALITY.max_empty_claim_rate:.0%}")
    leaked = clean.claim_text.str.contains(text.CATEGORY_LEAK).sum()
    if leaked:
        failures.append(f"category code left in {leaked} claim texts (label leakage)")
    outside = (pd.to_datetime(clean.ruling_date).dt.strftime("%Y-%m") != month).sum()
    if outside:
        failures.append(f"{outside} rows outside batch {month} (stale or wrong source file?)")
    if clean.category_code.isna().any() or not clean.category_code.str.fullmatch(r"\d+").all():
        failures.append("category_code missing or not numeric")
    if failures:
        raise QualityError(f"quality gate failed for {month}: " + "; ".join(failures))
    return {"rows": len(clean), "empty_claim_rate": round(float(empty), 4)}


def build_features(clean: pd.DataFrame, feature_version: str = FEATURE_VERSION) -> pd.DataFrame:
    """One row per case. Every column is available at registration."""
    cols = ["doc_id", "batch_month", "event_date", "available_date", "court_code",
            "defendant_type", "claim_text", "text_len", "category_code", "data_version"]
    return clean[cols].assign(feature_version=feature_version)
