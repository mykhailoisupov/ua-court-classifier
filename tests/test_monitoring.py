import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from courtcls.config import MonitorConfig
from courtcls.monitoring import descriptors, logs, replay


def test_oov_rate():
    vocabulary = {"позов", "суд"}
    assert descriptors.oov_rate("Позов до суду", vocabulary) == pytest.approx(2 / 3)
    assert descriptors.oov_rate("позов, СУД!", vocabulary) == 0.0
    assert descriptors.oov_rate("", vocabulary) == 1.0
    assert descriptors.oov_rate("я і 7", vocabulary) == 1.0     # one-character tokens do not count


def test_describe_one_row_per_request(fitted_model, tiny_train):
    vocabulary = descriptors.word_vocabulary(fitted_model)
    assert "виконавець" in vocabulary and not any(" " in term for term in vocabulary)
    x = tiny_train.drop(columns="y").iloc[[0, 8, 16]]
    out = descriptors.describe(fitted_model, x)
    assert out.claim_chars.tolist() == [float(len(c)) for c in x.claim_text]
    assert out.court_region.tolist() == ["06", "07", "08"]
    assert out.prediction.tolist() == ["40030", "40050", "40054"]
    assert out.defendant_type.tolist() == x.defendant_type.tolist()
    assert out.oov_rate.max() == 0.0 and out.confidence.between(0.25, 1).all()
    unknown = x.assign(claim_text="зовсім інші невідомі слова")
    assert descriptors.describe(fitted_model, unknown, vocabulary).oov_rate.tolist() == [1.0] * 3


def test_logs_round_trip_keeps_codes_as_text(monitor_dir):
    assert logs.read("requests").empty
    logs.append("requests", {"request_id": "000123", "court_code": "0640", "court_region": "06",
                             "prediction": "40030", "claim_text": "позов «до» ради",
                             "top3": ["40030", "40050", "40054"], "confidence": 0.9})
    logs.append("requests", {"request_id": "abc", "court_code": "2040", "court_region": "20",
                             "prediction": "40050", "claim_text": "", "top3": [],
                             "confidence": None})
    files = list((monitor_dir / "requests").glob("*.jsonl"))
    assert len(files) == 1 and "позов «до» ради" in files[0].read_text(encoding="utf-8")
    df = logs.read("requests")
    assert df.request_id.tolist() == ["000123", "abc"]
    assert df.court_code.tolist() == ["0640", "2040"] and df.court_region.tolist() == ["06", "20"]
    assert df.top3[0] == ["40030", "40050", "40054"]
    assert df.ts.is_monotonic_increasing and str(df.ts.dt.tz) == "UTC"


def test_logs_read_window(monitor_dir):
    folder = monitor_dir / "requests"
    folder.mkdir(parents=True)
    for day, hours in [("2021-06-01", (9, 23)), ("2021-06-02", (1, 12))]:
        lines = [json.dumps({"ts": f"{day}T{h:02d}:00:00+00:00", "request_id": f"{day}-{h}"})
                 for h in hours]
        (folder / f"{day}.jsonl").write_text("\n".join(lines) + "\n")
    since = datetime(2021, 6, 1, 23, tzinfo=UTC)
    until = datetime(2021, 6, 2, 12, tzinfo=UTC)
    assert len(logs.read("requests")) == 4
    # since is exclusive, until inclusive: consecutive windows share no request
    assert logs.read("requests", since, until).request_id.tolist() == ["2021-06-02-1",
                                                                      "2021-06-02-12"]
    assert logs.read("requests", until=since).request_id.tolist() == ["2021-06-01-9",
                                                                      "2021-06-01-23"]
    assert logs.read("requests", since=until).empty


def test_labelled_joins_the_latest_label(monitor_dir):
    assert logs.labelled().empty
    for request_id in ("r1", "r2", "r3"):
        logs.append("requests", {"request_id": request_id, "prediction": "40030"})
    assert logs.labelled().empty                # requests without labels yet
    logs.append("labels", {"request_id": "r1", "category_code": "40050"})
    logs.append("labels", {"request_id": "r1", "category_code": "06"})     # the clerk changed it
    logs.append("labels", {"request_id": "r3", "category_code": "40030"})
    logs.append("labels", {"request_id": "unknown", "category_code": "40030"})
    rows = logs.labelled().set_index("request_id")
    assert rows.category_code.to_dict() == {"r1": "06", "r3": "40030"}


def test_drift_quality_over_labelled_requests(monitor_dir):
    pytest.importorskip("prometheus_client", reason="needs the serve dependency group")
    from courtcls.monitoring import drift

    classes = ["40030", "40050", "other"]
    now = datetime.now(UTC) + timedelta(minutes=1)
    assert drift.quality(classes, MonitorConfig(), now) == {"labelled_rows": 0.0}
    answers = {"r1": (["40030", "40050", "other"], "40030"),    # top-1 hit
               "r2": (["40030", "40050", "other"], "40050"),    # top-3 hit
               "r3": (["40030", "40050", "other"], "99999")}    # a rare category counts as other
    for request_id, (top3, label) in answers.items():
        logs.append("requests", {"request_id": request_id, "top3": top3})
        logs.append("labels", {"request_id": request_id, "category_code": label})
    q = drift.quality(classes, MonitorConfig(), now)
    assert q["labelled_rows"] == 3.0 and q["top3_accuracy"] == 1.0
    assert q["top1_accuracy"] == pytest.approx(1 / 3)
    assert q["macro_f1"] == pytest.approx(0.5 / 3)      # F1 = 0.5 for 40030, 0 for the other two


@pytest.fixture
def pool() -> pd.DataFrame:
    """40 held-out cases; every fourth one is against a social-protection office or the army."""
    party = ["social_protection", "tax", "other", "pension_fund", "military", "tax", "other",
             "police"] * 5
    return pd.DataFrame({"doc_id": range(40), "party": party,
                         "claim_text": [f"позов номер {i} " + "текст " * 100 for i in range(40)]})


def test_draw_without_shift_is_the_next_slice(pool):
    batch = replay.draw(pool, start=10, rows=5, kind="none", fraction=0.0)
    assert batch.doc_id.tolist() == [10, 11, 12, 13, 14] and not batch.shifted.any()
    assert replay.draw(pool, 10, 5, "truncate", 0.3).doc_id.tolist() == [10, 11, 12, 13, 14]


def test_draw_mix_moves_the_party_mix(pool):
    batch = replay.draw(pool, start=8, rows=10, kind="mix", fraction=0.6)
    assert len(batch) == 10 and batch.doc_id.is_unique and batch.doc_id.min() >= 8
    assert batch.party.isin(replay.MIX_TYPES).sum() == 6
    assert (batch.shifted == batch.party.isin(replay.MIX_TYPES)).all()
    assert batch.doc_id.tolist() != sorted(batch.doc_id)        # shuffled, not two blocks
    assert batch.equals(replay.draw(pool, 8, 10, "mix", 0.6))   # and reproducible
    with pytest.raises(SystemExit, match="only 2"):
        replay.draw(pool, start=32, rows=10, kind="mix", fraction=0.5)


def test_shift_truncates_a_share_of_the_claims(pool):
    batch = replay.draw(pool, 0, 40, "truncate", 0.3)
    out = replay.shift(batch, "truncate", fraction=0.3, keep=20, seed=1)
    cut = out.claim_text.str.len() <= 20
    assert 0 < cut.sum() < 40 and (out.shifted == cut).all()
    assert (out.claim_text[~cut] == batch.claim_text[~cut]).all()
    assert all(full.startswith(short) for full, short in
               zip(batch.claim_text, out.claim_text, strict=True))
    assert batch.claim_text.str.len().min() > 20                # the input frame is not changed
    assert out.equals(replay.shift(batch, "truncate", 0.3, 20, seed=1))
    assert replay.shift(batch, "none", 0.0, 20, seed=1).equals(batch)


def test_with_party_uses_the_service_rule():
    df = pd.DataFrame({"claim_text": ["ОСОБА_1 до військової частини А0000 про стягнення",
                                      "ОСОБА_1 до ОСОБА_2 про стягнення"]})
    assert replay.with_party(df).party.tolist() == ["military", "other"]


def test_the_agent_s_requests_are_not_monitored(monitor_dir):
    for request_id in ("console-1", "agent-20261217T233608-abc123-1", "r1"):
        logs.append("requests", {"request_id": request_id, "court_code": "0640"})
    assert logs.read("requests").request_id.tolist() == ["console-1", "r1"]
    logs.append("labels", {"request_id": "agent-x", "category_code": "40050"})
    assert len(logs.read("labels")) == 1           # only requests are filtered
