"""Tests for reading uploads and mapping columns (recon.mapping)."""

import io

import pandas as pd
import pytest

from recon import mapping as mp


def _csv(text: str) -> bytes:
    return text.encode("utf-8")


BANK_CSV = _csv("Txn Date,Narration,Ref,Withdrawal Amt,Deposit Amt\n"
                "03/11/2026,NEFT/ACME LTD/INV 12,007,,\"1,200.50\"\n"
                "04/11/2026,SMS CHARGES,008,17.70,\n"
                "Total,,,17.70,1200.50\n")


def test_read_csv_keeps_text():
    df = mp.read_table(BANK_CSV, "bank.csv")
    assert df.loc[0, "Ref"] == "007"                     # leading zeros kept


def test_read_excel_roundtrip():
    buffer = io.BytesIO()
    pd.DataFrame({"Date": [pd.Timestamp("2026-11-03")], "Amount": [-50.0]}).to_excel(buffer, index=False)
    df = mp.read_table(buffer.getvalue(), "ledger.XLSX")
    assert list(df.columns) == ["Date", "Amount"] and len(df) == 1


def test_read_rejects_other_types():
    with pytest.raises(ValueError):
        mp.read_table(b"x", "notes.pdf")


def test_guess_mapping_bank_in_out():
    m = mp.guess_mapping(["Txn Date", "Narration", "Ref", "Withdrawal Amt", "Deposit Amt"], "bank")
    assert m["date"] == "Txn Date" and m["description"] == "Narration" and m["reference"] == "Ref"
    assert m["amount_mode"] == "in_out" and m["money_in"] == "Deposit Amt"


def test_guess_mapping_ledger_signed():
    m = mp.guess_mapping(["Voucher No", "Date", "Party", "Particulars", "Invoice No", "Amount"], "ledger")
    assert m["amount_mode"] == "signed" and m["amount"] == "Amount" and m["counterparty"] == "Party"
    assert m["id"] == "Voucher No" and m["invoice_no"] == "Invoice No"


def test_check_mapping_finds_problems():
    problems = mp.check_mapping({"date": None, "amount_mode": "signed", "amount": "Nope"}, ["A"], "bank")
    assert any("date" in p for p in problems) and any("Nope" in p for p in problems)


def test_apply_mapping_bank():
    df = mp.read_table(BANK_CSV, "bank.csv")
    out = mp.apply_mapping(df, mp.guess_mapping(list(df.columns), "bank"), "bank")
    assert len(out) == 2                                  # the "Total" row has no date and is dropped
    assert out.loc[0, "date"] == "2026-11-03" and out.loc[0, "amount"] == 1200.5
    assert list(out["direction"]) == ["credit", "debit"]
    assert list(out["txn_id"]) == ["B00001", "B00002"]


def test_apply_mapping_signed_and_month_first():
    df = pd.DataFrame({"D": ["11/03/2026", "11/04/2026"], "Amt": ["-500", "(20.00)"], "Who": ["A", "B"]})
    m = {"date": "D", "date_format": "MM/DD/YYYY", "amount_mode": "signed", "amount": "Amt",
         "positive_is_in": True, "counterparty": "Who"}
    out = mp.apply_mapping(df, m, "ledger")
    assert list(out["date"]) == ["2026-11-03", "2026-11-04"]
    assert list(out["amount"]) == [500.0, 20.0] and set(out["direction"]) == {"debit"}


def test_positive_is_out_flips_direction():
    df = pd.DataFrame({"D": ["2026-11-03"], "Amt": [100.0]})
    m = {"date": "D", "date_format": "YYYY-MM-DD", "amount_mode": "signed", "amount": "Amt",
         "positive_is_in": False}
    assert mp.apply_mapping(df, m, "ledger").loc[0, "direction"] == "debit"


def test_duplicate_ids_made_unique():
    df = pd.DataFrame({"D": ["2026-11-03", "2026-11-04"], "Amt": [1.0, 2.0], "Id": ["X", "X"]})
    m = {"date": "D", "date_format": "YYYY-MM-DD", "amount_mode": "signed", "amount": "Amt", "id": "Id"}
    assert mp.apply_mapping(df, m, "ledger")["entry_id"].is_unique


def test_bad_amount_raises():
    df = pd.DataFrame({"D": ["2026-11-03"], "Amt": ["abc"]})
    m = {"date": "D", "date_format": "YYYY-MM-DD", "amount_mode": "signed", "amount": "Amt"}
    with pytest.raises(ValueError):
        mp.apply_mapping(df, m, "ledger")


def test_profiles_save_and_find(tmp_path):
    path = tmp_path / "maps.json"
    assert mp.load_profiles(path) == {"bank": {}, "ledger": {}}
    mp.save_profile("HDFC", "bank", {"date": "Txn Date"}, ["Txn Date", "Narration"], path)
    assert mp.find_profile(["Narration", "Txn Date"], "bank", path) == "HDFC"
    assert mp.find_profile(["Narration"], "bank", path) is None
    assert mp.find_profile(["Txn Date", "Narration"], "ledger", path) is None
