"""Fixtures shared by the tests: a tiny synthetic dataset, a model fitted on it, a ruling as the
register stores it (RTF in cp1251) and a throwaway monitoring directory. Nothing here reads the
real data or talks to a service."""

from pathlib import Path

import pandas as pd
import pytest

from courtcls.config import TrainConfig
from courtcls.training import model as model_lib

ROOT = Path(__file__).resolve().parents[1]

# category code (all four are in prompts/categories.tsv) -> party type, court, claim wording
TOPICS = {
    "40030": ("local_council", "0640", "звернення громадянина до міської ради залишено без "
                                       "відповіді у встановлений строк"),
    "40050": ("enforcement", "0740", "державний виконавець не виконав судове рішення та не "
                                     "відкрив виконавче провадження"),
    "40054": ("military", "0840", "військова частина не нарахувала грошове забезпечення за "
                                  "час проходження служби"),
    "40056": ("police", "0940", "наказ про звільнення зі служби в поліції є протиправним та "
                                "підлягає скасуванню"),
}

RULING = (
    "УХВАЛА про відкриття провадження в адміністративній справі 15 червня 2021 року м. Київ "
    "Київський окружний адміністративний суд у складі: Суддя Петренко П.П., розглянувши "
    "матеріали позовної заяви та додані до неї документи, "
    "ВСТАНОВИВ: До суду 01.06.2021 надійшла позовна заява ОСОБА_1 до Головного управління "
    "Пенсійного фонду України в Київській області про визнання дій протиправними. Справа "
    "320/1234/21, категорія справи 112030200. "
    "УХВАЛИВ: Відкрити провадження у справі."
)


def to_rtf(plain: str) -> bytes:
    """Plain text as a minimal RTF file in the register's encoding (cp1251 hex escapes)."""
    body = "".join(c if c.isascii() else f"\\'{c.encode('cp1251').hex()}" for c in plain)
    return ("{\\rtf1\\ansi\\ansicpg1251 " + body + "\\par}").encode("ascii")


@pytest.fixture(scope="session")
def train_cfg() -> TrainConfig:
    return TrainConfig()


@pytest.fixture(scope="session")
def tiny_train() -> pd.DataFrame:
    """Four well-separated classes, eight claims each."""
    rows = []
    for code, (party, court, wording) in TOPICS.items():
        for i in range(8):
            rows.append({"claim_text": f"Позивач {i} просить суд визнати, що {wording}",
                         "defendant_type": party, "court_code": court, "y": code})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def fitted_model(tiny_train, train_cfg):
    cols = model_lib.input_columns(train_cfg)
    return model_lib.model_pipeline(train_cfg).fit(tiny_train[cols], tiny_train.y)


@pytest.fixture
def monitor_dir(tmp_path, monkeypatch) -> Path:
    """The request and label logs go to a temporary directory."""
    monkeypatch.setenv("MONITOR_DIR", str(tmp_path / "monitoring-data"))
    return tmp_path / "monitoring-data"
