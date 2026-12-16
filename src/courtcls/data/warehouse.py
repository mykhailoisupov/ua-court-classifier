"""PostgreSQL warehouse: the clean layer (clean.cases) and the feature table
(features.case_features).

Loads are idempotent: inside one transaction, the rows of the batch are deleted and inserted again,
so a second run of the same month leaves exactly the same rows.
"""

import os

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

DDL = """
CREATE SCHEMA IF NOT EXISTS clean;
CREATE SCHEMA IF NOT EXISTS features;
CREATE TABLE IF NOT EXISTS clean.cases (
    doc_id          text PRIMARY KEY,
    cause_num       text NOT NULL,
    court_code      text NOT NULL,
    category_code   text NOT NULL,
    ruling_date     date NOT NULL,
    filing_date     date,
    event_date      date NOT NULL,
    available_date  date NOT NULL,
    claim_text      text NOT NULL,
    text_len        integer NOT NULL,
    defendant_type  text NOT NULL,
    batch_month     text NOT NULL,
    data_version    text NOT NULL,
    rtf_sha256      text NOT NULL
);
CREATE INDEX IF NOT EXISTS cases_batch ON clean.cases (batch_month);
CREATE TABLE IF NOT EXISTS features.case_features (
    doc_id          text NOT NULL,
    feature_version text NOT NULL,
    batch_month     text NOT NULL,
    event_date      date NOT NULL,
    available_date  date NOT NULL,
    court_code      text NOT NULL,
    defendant_type  text NOT NULL,
    claim_text      text NOT NULL,
    text_len        integer NOT NULL,
    category_code   text NOT NULL,
    data_version    text NOT NULL,
    PRIMARY KEY (doc_id, feature_version)
);
"""


def engine(url: str | None = None) -> Engine:
    return create_engine(url or os.environ["WAREHOUSE_URL"])


def ensure_schema(eng: Engine) -> None:
    with eng.begin() as con:
        con.execute(text(DDL))


def replace_batch(eng: Engine, table: str, df: pd.DataFrame, month: str,
                  feature_version: str | None = None) -> int:
    """Delete-then-insert the batch in one transaction; returns the row count of the batch after."""
    where = "batch_month = :m" + (" AND feature_version = :v" if feature_version else "")
    args = {"m": month, "v": feature_version}
    with eng.begin() as con:
        con.execute(text(f"DELETE FROM {table} WHERE {where}"), args)
        schema, name = table.split(".")
        df.to_sql(name, con, schema=schema, if_exists="append", index=False, method="multi",
                  chunksize=500)
        return con.execute(text(f"SELECT count(*) FROM {table} WHERE {where}"), args).scalar_one()


def read_batch(eng: Engine, month: str) -> pd.DataFrame:
    return pd.read_sql(text("SELECT * FROM clean.cases WHERE batch_month = :m ORDER BY doc_id"),
                       eng, params={"m": month})


def read_features(eng: Engine, feature_version: str) -> pd.DataFrame:
    return pd.read_sql(
        text("SELECT * FROM features.case_features WHERE feature_version = :v ORDER BY doc_id"),
        eng, params={"v": feature_version})
