"""Tests for the LLM data builder, answer parsing and the pipeline's LLM stage (fake judge, no model)."""

import json

import pandas as pd
import pytest

from recon.llm import LLMJudge, build_messages, parse_answer
from recon.llm_data import (
    EXCEPTION_RULES, SYSTEM_PROMPT, compute_hints, make_example, select_pairs, target_answer, user_message,
)
from recon.pipeline import apply_llm

BANK = {"txn_id": "B1", "date": "2026-03-04", "amount": 1002.6, "currency": "INR", "direction": "credit",
        "clean_text": "acme trading", "refs": ["981"], "pair_text": "x"}
LEDGER = {"entry_id": "L1", "date": "2026-03-01", "amount": 1000.0, "currency": "INR", "direction": "credit",
          "counterparty": "Acme Trading Pvt Ltd", "name": "acme trading private limited",
          "clean_text": "acme trading private limited sales invoice", "refs": ["981"], "pair_text": "y"}


def test_compute_hints():
    h = compute_hints(BANK, LEDGER)
    assert round(h["amount_diff_pct"], 2) == 0.26 and h["days_apart"] == 3 and h["name_similarity"] == 100


def test_user_message_has_key_value_lines():
    msg = user_message(BANK, LEDGER, compute_hints(BANK, LEDGER))
    for line in ["Bank line:", "amount: 1002.60", "references: 981", "Ledger record:",
                 "counterparty: acme trading private limited", "amount difference: 0.26%", "days apart: 3"]:
        assert line in msg


@pytest.mark.parametrize("exc, decision", [("AMOUNT_MISMATCH", "NO_MATCH"), ("DUPLICATE", "REVIEW"),
                                           ("PARTIAL_MATCH", "REVIEW"), ("BENEFICIARY_MISMATCH", "NO_MATCH")])
def test_exception_mapping(exc, decision):
    hints = {"amount_diff_pct": 3.2, "days_apart": 0, "name_similarity": 100}
    ans = target_answer(0, "exception", exc, hints)
    assert ans["decision"] == decision and ans["reason"].endswith(".")


def test_targets_for_synthetic_cases():
    hints = {"amount_diff_pct": 2.0, "days_apart": 1, "name_similarity": 100}
    assert "TDS" in target_answer(1, "deduction", None, hints)["reason"]
    assert target_answer(0, "hard_negative", None, {**hints, "name_similarity": 40})["decision"] == "NO_MATCH"
    assert target_answer(1, "normal", None, {**hints, "amount_diff_pct": 0.1})["decision"] == "MATCH"


def test_make_example_is_a_chat_with_json_answer():
    ex = make_example("p1", "train", "synthetic", "normal", BANK, LEDGER, 1, None)
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"] and ex["messages"][0]["content"] == SYSTEM_PROMPT
    assert json.loads(ex["messages"][2]["content"])["decision"] == "MATCH"


def test_select_pairs_keeps_unsure_and_exceptions():
    pairs = pd.DataFrame({"kind": ["positive", "positive", "positive", "exception"], "pair_id": list("abcd")})
    scores = pd.Series([0.2, 0.5, 0.999, 0.1])
    assert list(select_pairs(pairs, scores, 0.4, 0.99)["pair_id"]) == ["b", "d"]


def test_all_exception_types_have_rules():
    assert {"AMOUNT_MISMATCH", "DUPLICATE", "FIELD_CORRUPTION", "PARTIAL_MATCH"} <= set(EXCEPTION_RULES)


# ----------------------------------------------------------------- parsing
@pytest.mark.parametrize("text, decision, valid", [
    ('{"decision": "MATCH", "reason": "same"}', "MATCH", True),
    ('<think>\n</think>\n{"decision": "NO_MATCH", "reason": "differs"}', "NO_MATCH", True),
    ('{"decision": "MAYBE", "reason": "?"}', "REVIEW", False),
    ("not json at all", "REVIEW", False),
    ('{"decision": "MATCH", "reason": ', "REVIEW", False),
])
def test_parse_answer(text, decision, valid):
    out = parse_answer(text)
    assert out["decision"] == decision and out["valid"] is valid


def test_build_messages_adds_name():
    ledger = {k: v for k, v in LEDGER.items() if k != "name"}
    msgs = build_messages(BANK, ledger)
    assert "counterparty: acme trading private limited" in msgs[1]["content"]


def test_judge_needs_an_adapter(tmp_path):
    with pytest.raises(FileNotFoundError):
        LLMJudge(tmp_path)


# ----------------------------------------------------------------- pipeline stage
class FakeJudge:
    def __init__(self, answers):
        self.answers = answers

    def decide(self, bank_row, ledger_row):
        return {"decision": self.answers[bank_row["txn_id"]], "reason": "test", "valid": True}


def test_apply_llm_only_touches_unsure_lines():
    matches = pd.DataFrame([
        {"txn_id": "B1", "entry_ids": ["L1"], "score": 0.95, "method": "none", "reason": "", "status": "unsure", "candidate_ids": ["L1"]},
        {"txn_id": "B2", "entry_ids": ["L2"], "score": 0.60, "method": "none", "reason": "", "status": "unsure", "candidate_ids": ["L2"]},
        {"txn_id": "B3", "entry_ids": ["L3"], "score": 0.95, "method": "amount_date", "reason": "", "status": "auto", "candidate_ids": []},
    ])
    bank = pd.DataFrame([{**BANK, "txn_id": t} for t in ("B1", "B2", "B3")])
    ledger = pd.DataFrame([{**LEDGER, "entry_id": e} for e in ("L1", "L2", "L3")])
    out = apply_llm(matches, bank, ledger, FakeJudge({"B1": "MATCH", "B2": "NO_MATCH", "B3": "NO_MATCH"}))
    out = out.set_index("txn_id")
    assert out.at["B1", "status"] == "auto" and out.at["B1", "method"] == "llm"
    assert out.at["B2", "status"] == "review" and out.at["B2", "entry_ids"] == []
    assert out.at["B3", "method"] == "amount_date"            # rule matches are never sent to the LLM
