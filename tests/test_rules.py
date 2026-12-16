"""Tests for candidates, rules, evaluation and the pipeline helpers (synthetic data only)."""

import pandas as pd
import pytest

from recon.candidates import currencies_compatible, directions_compatible, find_candidates
from recon.evaluate import evaluate, prf
from recon.normalize import normalize_bank, normalize_ledger
from recon.rules import RuleConfig, apply_rules, name_score


def make_bank(rows):
    """Build a cleaned bank table from (txn_id, date, amount, description, reference) tuples."""
    df = pd.DataFrame([{"txn_id": t, "date": d, "amount": a, "direction": "debit", "currency": "INR",
                        "description": desc, "reference": ref} for t, d, a, desc, ref in rows])
    return normalize_bank(df)


def make_ledger(rows):
    """Build a cleaned ledger table from (entry_id, date, amount, counterparty, invoice_no) tuples."""
    df = pd.DataFrame([{"entry_id": e, "date": d, "amount": a, "direction": "debit", "currency": "INR",
                        "counterparty": cp, "description": "", "invoice_no": inv} for e, d, a, cp, inv in rows])
    return normalize_ledger(df)


def run(bank, ledger, config=RuleConfig()):
    cands = find_candidates(bank, ledger, amount_tol=config.amount_tol, date_window=7)
    return apply_rules(bank, ledger, cands, config).set_index("txn_id")


# ----------------------------------------------------------------- candidates
def test_candidates_exact_and_near():
    bank = make_bank([("B1", "2026-03-04", 1000.0, "ACME", None)])
    ledger = make_ledger([
        ("L1", "2026-03-05", 1000.5, "Acme", None),    # within 1.00 -> exact
        ("L2", "2026-03-05", 1015.0, "Acme", None),    # within 2% -> near
        ("L3", "2026-03-05", 1100.0, "Acme", None),    # 10% off -> not a candidate
        ("L4", "2026-03-20", 1000.0, "Acme", None),    # 16 days away -> not a candidate
    ])
    c = find_candidates(bank, ledger).set_index("entry_id")
    assert set(c.index) == {"L1", "L2"}
    assert c.at["L1", "exact_amount"] and not c.at["L1", "near_amount"]
    assert c.at["L2", "near_amount"] and not c.at["L2", "exact_amount"]


def test_candidates_bucket_edge():
    bank = make_bank([("B1", "2026-03-04", 99.9, "X", None)])
    ledger = make_ledger([("L1", "2026-03-04", 100.4, "X", None)])
    assert list(find_candidates(bank, ledger)["entry_id"]) == ["L1"]


def test_candidates_respect_direction_and_currency():
    bank = make_bank([("B1", "2026-03-04", 500.0, "X", None)])
    ledger = make_ledger([("L1", "2026-03-04", 500.0, "X", None), ("L2", "2026-03-04", 500.0, "X", None)])
    ledger.loc[0, "direction"] = "credit"
    ledger.loc[1, "currency"] = "USD"
    assert find_candidates(bank, ledger).empty


def test_compatibility_helpers():
    assert directions_compatible("unknown", "credit") and directions_compatible("debit", "debit")
    assert not directions_compatible("debit", "credit")
    assert currencies_compatible("INR", "inr") and currencies_compatible(None, "USD")
    assert not currencies_compatible("INR", "USD")


# ----------------------------------------------------------------- rules
def test_rule_exact_ref():
    bank = make_bank([("B1", "2026-03-04", 45000.0, "NEFT/AXIS1234/ACME TRDG PVT/INV 0981", None)])
    ledger = make_ledger([("L1", "2026-03-09", 45000.0, "Someone Else", "981"),
                          ("L2", "2026-03-04", 45000.0, "Acme Trading Pvt Ltd", "777")])
    m = run(bank, ledger)
    assert m.at["B1", "method"] == "exact_ref" and m.at["B1", "entry_ids"] == ["L1"]


def test_rule_amount_date():
    bank = make_bank([("B1", "2026-03-04", 1200.0, "IMPS/412345678901/SHARMA AND SONS", None)])
    ledger = make_ledger([("L1", "2026-03-06", 1200.0, "Sharma and Sons Co", None)])
    m = run(bank, ledger)
    assert m.at["B1", "method"] == "amount_date" and m.at["B1", "status"] == "auto"


def test_amount_date_different_name_goes_to_review():
    bank = make_bank([("B1", "2026-03-04", 1200.0, "NEFT/PEAKVIEW HOLDINGS", None)])
    ledger = make_ledger([("L1", "2026-03-04", 1200.0, "Acme Corporation", None)])
    assert run(bank, ledger).at["B1", "status"] == "review"


def test_amount_date_without_name_check():
    bank = make_bank([("B1", "2026-03-04", 1200.0, "NEFT/PEAKVIEW HOLDINGS", None)])
    ledger = make_ledger([("L1", "2026-03-04", 1200.0, "Acme Corporation", None)])
    m = run(bank, ledger, RuleConfig(amount_date_name_check=False))
    assert m.at["B1", "method"] == "amount_date"


def test_two_same_amount_records_do_not_auto_match():
    bank = make_bank([("B1", "2026-03-04", 5000.0, "UPI/9876543210@okaxis/RAJ KUMAR", None)])
    ledger = make_ledger([("L1", "2026-03-04", 5000.0, "Raj Kumar", None),
                          ("L2", "2026-03-05", 5000.0, "Raj Kumar", None)])
    m = run(bank, ledger)
    assert m.at["B1", "status"] == "review"
    assert sorted(m.at["B1", "candidate_ids"]) == ["L1", "L2"]


def test_rule_amount_fuzzy_name():
    # two same-amount records within 3 days block rule b; only one has a similar name
    bank = make_bank([("B1", "2026-03-04", 7500.0, "NEFT/ACME TRDG PVT LTD", None)])
    ledger = make_ledger([("L1", "2026-03-05", 7500.0, "Acme Trading Private Limited", None),
                          ("L2", "2026-03-04", 7500.0, "Zeta Foods", None)])
    m = run(bank, ledger)
    assert m.at["B1", "method"] == "amount_fuzzy_name" and m.at["B1", "entry_ids"] == ["L1"]


def test_fuzzy_name_below_threshold_goes_to_review():
    bank = make_bank([("B1", "2026-03-04", 7500.0, "NEFT/ACME TRDG", None)])
    ledger = make_ledger([("L1", "2026-03-05", 7500.0, "Zeta Foods", None),
                          ("L2", "2026-03-04", 7500.0, "Omega Steel", None)])
    assert run(bank, ledger).at["B1", "status"] == "review"


def test_rule_group_sum_one_to_many():
    bank = make_bank([("B1", "2026-03-20", 30000.0, "RTGS/KRISHNA ENGG WORKS", None)])
    ledger = make_ledger([("L1", "2026-03-01", 10000.0, "Krishna Engineering Works", None),
                          ("L2", "2026-03-10", 20000.0, "Krishna Engineering Works", None),
                          ("L3", "2026-03-12", 4000.0, "Krishna Engineering Works", None),
                          ("L4", "2026-03-12", 20000.0, "Other Party", None)])
    m = run(bank, ledger)
    assert m.at["B1", "method"] == "group_sum" and m.at["B1", "entry_ids"] == ["L1", "L2"]


def test_group_sum_ambiguous_goes_to_review():
    bank = make_bank([("B1", "2026-03-20", 30000.0, "KRISHNA ENGG WORKS", None)])
    ledger = make_ledger([("L1", "2026-03-01", 10000.0, "Krishna Engineering Works", None),
                          ("L2", "2026-03-10", 20000.0, "Krishna Engineering Works", None),
                          ("L3", "2026-03-11", 10000.0, "Krishna Engineering Works", None),
                          ("L4", "2026-03-12", 20000.0, "Krishna Engineering Works", None)])
    assert run(bank, ledger).at["B1", "status"] == "review"


def test_each_ledger_record_used_once():
    bank = make_bank([("B1", "2026-03-04", 900.0, "INV 11 ACME", None),
                      ("B2", "2026-03-04", 900.0, "ACME", None)])
    ledger = make_ledger([("L1", "2026-03-04", 900.0, "Acme", "11")])
    m = run(bank, ledger)
    assert m.at["B1", "entry_ids"] == ["L1"]
    assert m.at["B2", "status"] == "review"


def test_no_candidates_reason():
    bank = make_bank([("B1", "2026-03-04", 123.0, "X", None)])
    ledger = make_ledger([("L1", "2026-03-04", 999.0, "Y", None)])
    m = run(bank, ledger)
    assert m.at["B1", "reason"] == "no candidates" and m.at["B1", "score"] == 0.0


def test_name_score():
    assert name_score("acme trading private limited", "acme trading private") == 100
    assert name_score("", "acme") == 0


# ----------------------------------------------------------------- evaluate
def test_prf():
    assert prf(8, 2, 2) == pytest.approx({"precision": 0.8, "recall": 0.8, "f1": 0.8})
    assert prf(0, 0, 0)["precision"] == 0.0


def test_evaluate_counts():
    matches = pd.DataFrame([
        {"txn_id": "B1", "entry_ids": ["L1"], "score": 1, "method": "amount_date", "reason": "", "status": "auto", "candidate_ids": []},
        {"txn_id": "B2", "entry_ids": ["L9"], "score": 1, "method": "amount_date", "reason": "", "status": "auto", "candidate_ids": []},
        {"txn_id": "B3", "entry_ids": [], "score": 0, "method": "none", "reason": "no candidates", "status": "review", "candidate_ids": []},
    ])
    gold = pd.DataFrame([
        {"txn_id": "B1", "entry_id": "L1", "label": 1, "exception_type": None},
        {"txn_id": "B2", "entry_id": "L2", "label": 0, "exception_type": "AMOUNT_MISMATCH"},
        {"txn_id": "B3", "entry_id": "L3", "label": 1, "exception_type": None},
    ])
    o = evaluate(matches, gold)["overall"]
    assert (o["tp"], o["fp"], o["fn"]) == (1, 1, 1)
    assert o["precision"] == 0.5 and o["recall"] == 0.5
    assert o["auto_rate"] == pytest.approx(2 / 3) and o["no_candidates"] == 1
