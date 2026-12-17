import pandas as pd
import pytest

from courtcls.training import model as model_lib


def test_rule_baseline_ranks_categories_per_party_type():
    train = pd.DataFrame({
        "defendant_type": ["tax"] * 4 + ["police"] * 3 + ["other"] * 6,
        "y": ["A", "A", "A", "B", "C", "C", "B", "D", "D", "D", "D", "D", "A"],
    })
    predict_top3, table = model_lib.rule_baseline(train)
    assert table["tax"] == ["A", "B"] and table["police"] == ["C", "B"]
    request = pd.DataFrame({"defendant_type": ["tax", "police", "never_seen"]})
    # Fewer than three categories for a type: filled from the overall top 3 (D, A, then B/C)
    tax, police, unseen = predict_top3(request)
    assert tax == ["A", "B", "D"]
    assert police == ["C", "B", "D"]
    assert unseen[:2] == ["D", "A"] and len(unseen) == 3


def test_scores():
    y = pd.Series(["A", "B", "C", "A"])
    top3 = [["A", "B", "C"], ["A", "B", "C"], ["A", "B", "D"], ["B", "C", "A"]]
    result = model_lib.scores(y, top3, classes=["A", "B", "C"])
    assert result["top1_accuracy"] == 0.25
    assert result["top3_accuracy"] == 0.75
    # top-1 guesses A, A, A, B: F1(A) = 0.4 (precision 1/3, recall 1/2), F1(B) = F1(C) = 0
    assert result["macro_f1"] == pytest.approx(0.4 / 3)


def test_model_pipeline_fits_and_ranks(tiny_train, fitted_model, train_cfg):
    top3 = model_lib.top3(fitted_model, tiny_train, train_cfg)
    assert all(len(set(t)) == 3 for t in top3)
    result = model_lib.scores(tiny_train.y, top3, sorted(tiny_train.y.unique()))
    assert result == {"macro_f1": 1.0, "top1_accuracy": 1.0, "top3_accuracy": 1.0}


def test_model_handles_unseen_court_and_party(fitted_model, train_cfg):
    new = pd.DataFrame({"claim_text": ["державний виконавець не виконав судове рішення"],
                        "defendant_type": ["never_seen"], "court_code": ["9999"]})
    assert model_lib.top3(fitted_model, new, train_cfg)[0][0] == "40050"
