"""Tests for run_files, decisions, result tables and downloads (recon.review)."""

import io

import pandas as pd
import pytest

from recon import review as rv
from recon.demo import make_demo_month
from recon.mapping import apply_mapping, guess_mapping


@pytest.fixture(scope="module")
def demo():
    """The demo month mapped to our schema, and the true pairs."""
    bank_raw, ledger_raw, gold = make_demo_month()
    bank = apply_mapping(bank_raw.astype(str).replace("nan", ""), guess_mapping(list(bank_raw.columns), "bank"),
                         "bank")
    ledger = apply_mapping(ledger_raw, guess_mapping(list(ledger_raw.columns), "ledger"), "ledger")
    ref_to_id = dict(zip(bank["reference"], bank["txn_id"]))
    truth = {(ref_to_id[r], v) for r, v in zip(gold["txn_ref"], gold["voucher_no"])}
    return bank, ledger, truth


@pytest.fixture(scope="module")
def result(demo):
    bank, ledger, _ = demo
    return rv.run_files(bank, ledger, "test-run")          # rules only: fast and needs no model


def test_run_id_depends_on_contents():
    assert rv.make_run_id(b"a", b"b") == rv.make_run_id(b"a", b"b") != rv.make_run_id(b"a", b"c")


def test_run_files_rules_only_is_precise(result, demo):
    _, _, truth = demo
    auto = result.matches[result.matches["status"] == "auto"]
    pairs = {(t, e) for t, ids in zip(auto["txn_id"], auto["entry_ids"]) for e in ids}
    assert len(pairs) > 150 and len(pairs & truth) / len(pairs) >= 0.99
    assert result.layers == ["rules"]


def test_progress_is_reported(demo):
    bank, ledger, _ = demo
    seen = []
    rv.run_files(bank.head(20), ledger.head(20), "p", progress=lambda f, m: seen.append(f))
    assert seen[-1] == 1.0 and seen == sorted(seen)


def test_top_candidates_at_most_five_and_free(result):
    assert result.top.groupby("txn_id").size().max() <= 5
    used = {e for ids in result.matches.loc[result.matches["status"] == "auto", "entry_ids"] for e in ids}
    assert not set(result.top["entry_id"]) & used


def test_heuristic_score_prefers_same_name(result):
    b = result.bank.iloc[0].copy()
    l_same = pd.Series({"counterparty": "ACME TRADERS", "clean_text": "acme traders", "amount": 100.0,
                        "date": b["date"]})
    l_other = l_same.copy()
    l_other["counterparty"], l_other["clean_text"] = "ZETA PHARMA", "zeta pharma"
    b["clean_text"], b["amount"] = "neft acme traders", 100.0
    assert rv.heuristic_score(b, l_same) > rv.heuristic_score(b, l_other)


def test_sections_cover_every_line(result):
    tables, summary = rv.build_sections(result, {})
    assert sum(len(tables[n]) for n in rv.SECTIONS[:3]) == summary["bank_lines"] == 300
    assert summary["unmatched_ledger"] == len(tables["Unmatched ledger records"])
    assert {"bank_description", "ledger_party", "score", "method", "reason"} <= set(tables["Auto-matched"].columns)


def test_decisions_saved_with_timestamp(tmp_path):
    path = tmp_path / "d.parquet"
    rv.record_decision("r1", "B1", "accept", ["L1"], "L1", path)
    rv.record_decision("r1", "B1", "reject", [], "L1", path)
    rv.record_decision("r2", "B9", "pick", ["L7"], "L3", path)
    table = pd.read_parquet(path)
    assert len(table) == 3 and table["timestamp"].str.contains("T").all()
    assert rv.load_decisions("r1", path)["B1"]["action"] == "reject"     # the latest decision wins
    assert rv.load_decisions("r2", path)["B9"]["entry_ids"] == ["L7"]
    with pytest.raises(ValueError):
        rv.record_decision("r1", "B1", "maybe", path=path)


def test_decisions_move_lines_between_sections(result, tmp_path):
    tables, before = rv.build_sections(result, {})
    review = tables["Needs review"]
    first, second = review.iloc[0], review.iloc[1]
    decisions = {first.txn_id: {"action": "accept", "entry_ids": [first.suggested_ledger_id]},
                 second.txn_id: {"action": "reject", "entry_ids": []}}
    tables, after = rv.build_sections(result, decisions)
    assert after["needs_review"] == before["needs_review"] - 2
    assert after["unmatched_bank"] == before["unmatched_bank"] + 1
    assert after["reviewed"] == 1 and after["auto_matched"] == before["auto_matched"]
    row = tables["Auto-matched"].set_index("txn_id").loc[first.txn_id]
    assert row["method"] == "reviewer" and row["ledger_id"] == first.suggested_ledger_id


def test_candidate_table_skips_taken(result):
    txn = result.top["txn_id"].iloc[0]
    full = rv.candidate_table(result, txn, set())
    fewer = rv.candidate_table(result, txn, {full["entry_id"].iloc[0]})
    assert len(fewer) == len(full) - 1 and {"party", "amount", "score"} <= set(full.columns)


def test_downloads(result):
    tables, summary = rv.build_sections(result, {})
    sheets = pd.read_excel(io.BytesIO(rv.to_excel_bytes(tables, summary)), sheet_name=None)
    assert list(sheets) == ["Summary"] + rv.SECTIONS
    csv = pd.read_csv(io.BytesIO(rv.to_csv_bytes(tables)))
    assert len(csv) == sum(len(t) for t in tables.values()) and csv.columns[0] == "section"
