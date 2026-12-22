"""Tests for recon.scorer helpers and the pipeline's model stage, using a fake scorer (no model download)."""

import numpy as np
import pandas as pd
import pytest

from recon.candidates import find_candidates
from recon.normalize import normalize_bank, normalize_ledger
from recon.pipeline import apply_model
from recon.rules import RuleConfig, apply_rules
from recon.scorer import PairScorer, choose_threshold, score_band


class FakeScorer:
    """Scores pairs from a lookup on the ledger counterparty word; stands in for the real model."""

    high, low = 0.9, 0.4

    def __init__(self, scores_by_word: dict[str, float]):
        self.scores_by_word = scores_by_word
        self.calls = 0

    def score(self, pairs):
        self.calls += 1
        out = []
        for _, ledger_text in pairs:
            out.append(max([v for k, v in self.scores_by_word.items() if k in ledger_text], default=0.0))
        return np.array(out)


def tables(bank_rows, ledger_rows):
    bank = normalize_bank(pd.DataFrame([{"txn_id": t, "date": d, "amount": a, "direction": "credit",
                                         "currency": "INR", "description": desc, "reference": None}
                                        for t, d, a, desc in bank_rows]))
    ledger = normalize_ledger(pd.DataFrame([{"entry_id": e, "date": d, "amount": a, "direction": "credit",
                                             "currency": "INR", "counterparty": cp, "description": "",
                                             "invoice_no": None} for e, d, a, cp in ledger_rows]))
    cands = find_candidates(bank, ledger)
    return apply_rules(bank, ledger, cands, RuleConfig(amount_date_days=0, fuzzy_days=0)), bank, ledger, cands


# ----------------------------------------------------------------- scorer helpers
def test_choose_threshold_reaches_target():
    scores = np.linspace(1, 0, 100)
    labels = np.array([1] * 50 + [0] + [1] * 9 + [0] * 40)   # one mistake at rank 51
    t, p = choose_threshold(scores, labels, target=0.99, min_matches=10)
    assert p >= 0.99
    assert t == pytest.approx(scores[49])                     # stops just before the first mistake


def test_choose_threshold_when_target_unreachable():
    t, p = choose_threshold([0.9, 0.8, 0.7], [0, 1, 1], target=0.99, min_matches=2)
    assert (t, p) == (0.8, 0.5)


def test_score_band():
    assert score_band(0.95, 0.9) == "auto"
    assert score_band(0.5, 0.9) == "unsure"
    assert score_band(0.2, 0.9) == "review"


def test_pair_scorer_needs_a_trained_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        PairScorer(tmp_path)


# ----------------------------------------------------------------- model stage
def test_model_auto_matches_highest_score():
    # two same-amount, same-day records and no usable name -> rules send it to review
    rules, bank, ledger, cands = tables(
        [("B1", "2026-03-04", 5000.0, "NEFT/CASH DEPOSIT")],
        [("L1", "2026-03-04", 5000.0, "Sharma Trading"), ("L2", "2026-03-04", 5000.0, "Verma Foods")])
    assert rules.set_index("txn_id").at["B1", "status"] == "review"
    out = apply_model(rules, bank, ledger, cands, FakeScorer({"sharma": 0.97, "verma": 0.95})).set_index("txn_id")
    assert out.at["B1", "status"] == "auto" and out.at["B1", "method"] == "model"
    assert out.at["B1", "entry_ids"] == ["L1"]


def test_model_uses_each_ledger_record_once():
    rules, bank, ledger, cands = tables(
        [("B1", "2026-03-04", 5000.0, "CASH DEPOSIT"), ("B2", "2026-03-04", 5000.0, "CASH DEPOSIT BRANCH")],
        [("L1", "2026-03-04", 5000.0, "Gupta Sharma"), ("L2", "2026-03-04", 5000.0, "Rao Mehta")])
    out = apply_model(rules, bank, ledger, cands, FakeScorer({"sharma": 0.99, "rao": 0.2})).set_index("txn_id")
    autos = out[out["method"] == "model"]
    assert len(autos) == 1 and autos["entry_ids"].iloc[0] == ["L1"]


def test_unsure_and_review_bands():
    rules, bank, ledger, cands = tables(
        [("B1", "2026-03-04", 700.0, "ACME"), ("B2", "2026-03-04", 900.0, "ZETA")],
        [("L1", "2026-03-04", 700.0, "Omega Steel"), ("L2", "2026-03-04", 700.0, "Omega Pipes"),
         ("L3", "2026-03-04", 900.0, "Delta Foods"), ("L4", "2026-03-04", 900.0, "Delta Agro")])
    scorer = FakeScorer({"steel": 0.6, "pipes": 0.5, "foods": 0.1, "agro": 0.05})
    out = apply_model(rules, bank, ledger, cands, scorer).set_index("txn_id")
    assert out.at["B1", "status"] == "unsure" and out.at["B1", "entry_ids"] == ["L1"]
    assert out.at["B2", "status"] == "review" and out.at["B2", "entry_ids"] == []


def test_double_check_vetoes_low_scoring_rule_match():
    rules, bank, ledger, cands = tables([("B1", "2026-03-04", 1200.0, "IMPS/SHARMA AND SONS")],
                                        [("L1", "2026-03-04", 1200.0, "Sharma and Sons")])
    assert rules.set_index("txn_id").at["B1", "method"] == "amount_date"
    kept = apply_model(rules, bank, ledger, cands, FakeScorer({"sharma": 0.95})).set_index("txn_id")
    assert kept.at["B1", "method"] == "amount_date"            # without double-check the rule stands
    vetoed = apply_model(rules, bank, ledger, cands, FakeScorer({"sharma": 0.5}), double_check=True)
    row = vetoed.set_index("txn_id").loc["B1"]
    assert row["status"] == "unsure"                           # back in play, but not auto


class HintCheckingScorer(FakeScorer):
    """Fake v2 scorer: records the first text it receives."""

    input_format = "hints"

    def score(self, pairs):
        self.seen = [b for b, _ in pairs]
        return super().score(pairs)


def test_model_stage_sends_hints_to_v2_models():
    rules, bank, ledger, cands = tables(
        [("B1", "2026-03-04", 5000.0, "NEFT/CASH DEPOSIT")],
        [("L1", "2026-03-04", 5000.0, "Sharma Trading"), ("L2", "2026-03-04", 5000.0, "Verma Foods")])
    scorer = HintCheckingScorer({"sharma": 0.97})
    apply_model(rules, bank, ledger, cands, scorer)
    assert all(t.startswith("amount diff 0.00% (same) | days apart 0 | name similarity") for t in scorer.seen)
    assert all(" || amount 5000.00 inr" in t for t in scorer.seen)
