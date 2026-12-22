"""Tests for recon.pairs (synthetic data only, no internet)."""

import random

import pandas as pd
import pytest

from recon.normalize import normalize_bank, normalize_ledger, parse_amount
from recon.pairs import (
    assign_splits, drop_duplicates_and_conflicts, export_to_check, from_samyx, from_synthetic,
    hard_negatives, indian_amount, make_synthetic, read_checked, samyx_fields_to_text, split_of_group,
)


@pytest.fixture(scope="module")
def synthetic():
    return make_synthetic(n=400, seed=1)


def test_indian_amount():
    assert indian_amount(100000) == "1,00,000.00"
    assert indian_amount(1234567.5) == "12,34,567.50"
    assert indian_amount(999.0) == "999.00"
    assert parse_amount(indian_amount(2550000.25)) == (2550000.25, None)


def test_samyx_fields_to_text():
    text = samyx_fields_to_text(["<LOT_NUM>:batch_no:BAT7437", "<TXT>:settle_dt:2025-02-01"])
    assert text == "batch no BAT7437 | settle dt 2025-02-01"


def test_from_samyx_drops_similarity(tmp_path, capsys):
    raw = pd.DataFrame({
        "left_fields": [["<TXT>:a:1"], ["<TXT>:a:2"], ["<TXT>:a:3"]],
        "right_fields": [["<TXT>:b:1"], ["<TXT>:b:9"], ["<TXT>:b:3"]],
        "record_label": ["exact_match", "non_match", "similarity"],
        "schema_category": ["x", "x", "x"], "cell_labels": [["e"], ["n"], ["s"]],
    })
    path = tmp_path / "samyx.parquet"
    raw.to_parquet(path)
    pairs = from_samyx(path)
    assert list(pairs["label"]) == [1, 0]
    assert "dropped 1" in capsys.readouterr().out


def test_synthetic_schema(synthetic):
    bank, ledger, links = synthetic
    for col in ["txn_id", "date", "amount", "direction", "description", "reference"]:
        assert col in bank.columns
    for col in ["entry_id", "date", "amount", "direction", "counterparty", "description", "invoice_no"]:
        assert col in ledger.columns
    assert links["label"].eq(1).all()
    assert set(links["txn_id"]) <= set(bank["txn_id"])


def test_synthetic_bank_lines_are_messy(synthetic):
    bank, _, _ = synthetic
    texts = bank["description"]
    assert texts.str.contains(r"^(?:NEFT|UPI|IMPS|RTGS|ACH)").mean() > 0.6
    assert (texts == texts.str.upper()).mean() > 0.6


def test_synthetic_case_mix(synthetic):
    bank, _, links = synthetic
    per_case = links.drop_duplicates("case_id")["kind"].value_counts(normalize=True)
    assert 0.05 < per_case.get("split", 0) < 0.2
    assert 0.01 < per_case.get("multi3", 0) < 0.12
    bank_only = set(bank["txn_id"]) - set(links["txn_id"])
    assert 0.02 < len(bank_only) / len(bank) < 0.12


def test_split_and_multi_links(synthetic):
    _, _, links = synthetic
    split = links[links["kind"] == "split"]
    assert (split.groupby("entry_id")["txn_id"].nunique() == 2).all()     # 2 bank lines, 1 invoice
    multi = links[links["kind"] == "multi3"]
    assert (multi.groupby("txn_id")["entry_id"].nunique() == 3).all()      # 1 deposit, 3 invoices


def test_deduction_amounts_are_smaller(synthetic):
    bank, ledger, links = synthetic
    d = links[links["kind"] == "deduction"]
    b_amt = normalize_bank(bank).set_index("txn_id")["amount"]
    l_amt = ledger.set_index("entry_id")["amount"]
    assert all(b_amt[t] < l_amt[e] for t, e in zip(d["txn_id"], d["entry_id"]))


def test_date_shift_is_0_to_5_days(synthetic):
    bank, ledger, links = synthetic
    normal = links[links["kind"] == "normal"]
    b = normalize_bank(bank).set_index("txn_id")["date"]
    l = normalize_ledger(ledger).set_index("entry_id")["date"]
    days = [(b[t] - l[e]).days for t, e in zip(normal["txn_id"], normal["entry_id"])]
    assert min(days) >= 0 and max(days) <= 5


def test_hard_negatives_exclude_true_partners(synthetic):
    bank_raw, ledger_raw, links = synthetic
    bank, ledger = normalize_bank(bank_raw), normalize_ledger(ledger_raw)
    negs = hard_negatives(bank, ledger, links, random.Random(0))
    true_pairs = set(zip(links["txn_id"], links["entry_id"]))
    assert not set(zip(negs["txn_id"], negs["entry_id"])) & true_pairs
    per_line = negs.groupby("txn_id").size()
    assert per_line.max() <= 15 and per_line.median() >= 3


def test_from_synthetic_positive_share():
    pairs = from_synthetic(n=300, seed=3)
    assert 1 / 6 <= pairs["label"].mean() <= 1 / 3
    assert set(pairs["kind"]) >= {"normal", "hard_negative"}


def test_drop_duplicates_and_conflicts():
    df = pd.DataFrame({"pair_id": ["a", "b", "c", "d"], "group_id": ["g"] * 4, "source": ["s"] * 4,
                       "kind": ["k"] * 4, "bank_text": ["x", "x", "y", "y"],
                       "ledger_text": ["1", "1", "2", "2"], "label": [1, 1, 1, 0]})
    out = drop_duplicates_and_conflicts(df)
    assert list(out["pair_id"]) == ["a"]           # x/1 kept once; y/2 has both labels -> dropped


def test_assign_splits_groups_stay_together():
    pairs = pd.DataFrame({
        "group_id": [f"syn-{i // 3}" for i in range(3000)] + ["B-eval-1", "B-eval-1", "B-train-7", "B-train-8"],
        "source": ["synthetic"] * 3000 + ["recon_eval"] * 4,
    })
    pairs["split"] = assign_splits(pairs)
    assert pairs.groupby("group_id")["split"].nunique().max() == 1
    assert (pairs.loc[pairs["group_id"] == "B-eval-1", "split"] == "test").all()
    assert set(pairs.loc[pairs["group_id"].str.startswith("B-train"), "split"]) <= {"train", "val"}
    share = pairs[pairs["source"] == "synthetic"].drop_duplicates("group_id")["split"].value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.70, abs=0.05)


def test_split_is_stable():
    assert split_of_group("syn-case-00001", "synthetic") == split_of_group("syn-case-00001", "synthetic")


def test_no_ledger_text_shared_across_splits():
    pairs = from_synthetic(n=300, seed=5)
    pairs["split"] = assign_splits(pairs)
    neg = pairs[pairs["label"] == 0]
    pos = pairs[pairs["label"] == 1]
    home = dict(zip(pos["ledger_text"], pos["split"]))
    assert all(home.get(t, s) == s for t, s in zip(neg["ledger_text"], neg["split"]))


def test_export_and_read_check(tmp_path):
    pairs = pd.DataFrame({"pair_id": [f"p{i}" for i in range(10)], "source": ["synthetic"] * 10,
                          "bank_text": ["b"] * 10, "ledger_text": ["l"] * 10, "label": [1, 0] * 5})
    path = export_to_check(pairs, tmp_path / "to_check.csv", n=10)
    df = pd.read_csv(path)
    assert list(df.columns) == ["pair_id", "bank_text", "ledger_text", "generated_label", "my_label"]
    df["my_label"] = df["generated_label"].astype("object")
    df.loc[0, "my_label"] = 1 - df.loc[0, "generated_label"]
    df.loc[1, "my_label"] = None                          # unchecked rows are ignored
    df.to_csv(path, index=False)
    result = read_checked(path)
    assert result["checked"] == 9 and result["agree"] == 8
    assert len(result["disagreements"]) == 1


# ----------------------------------------------------------------- hints (v2)
from recon.pairs import hinted_bank_text, pair_hints  # noqa: E402


def test_pair_hints_values():
    bank = {"amount": 1002.6, "date": "2026-03-04", "clean_text": "acme trading", "pair_text": "B"}
    ledger = {"amount": 1000.0, "date": "2026-03-01", "clean_text": "acme trading private limited"}
    assert pair_hints(bank, ledger) == "amount diff 0.26% (very close) | days apart 3 | name similarity 100"


@pytest.mark.parametrize("a, b, word", [(500.0, 500.0, "same"), (100.0, 101.5, "close"), (100.0, 150.0, "different")])
def test_pair_hints_amount_words(a, b, word):
    hint = pair_hints({"amount": a, "date": None, "clean_text": "x"}, {"amount": b, "date": None, "clean_text": "y"})
    assert f"({word})" in hint and "days apart unknown" in hint


def test_hinted_bank_text_format():
    bank = {"amount": 10.0, "date": "2026-01-01", "clean_text": "a", "pair_text": "amount 10.00 inr | ..."}
    ledger = {"amount": 10.0, "date": "2026-01-01", "clean_text": "a"}
    assert hinted_bank_text(bank, ledger).endswith(" || amount 10.00 inr | ...")
