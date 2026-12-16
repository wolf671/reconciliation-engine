"""Tests for recon.normalize: dates, amounts, text cleaning, references and the table functions."""

import datetime as dt

import pandas as pd
import pytest

from recon.normalize import (
    ABBREVIATIONS, clean_text, extract_refs, normalize_bank, normalize_ledger,
    parse_amount, parse_date, to_pair_text,
)

D = dt.date


# ----------------------------------------------------------------- parse_date
@pytest.mark.parametrize("text, expected", [
    ("2026-03-04", D(2026, 3, 4)),
    ("2026/03/04", D(2026, 3, 4)),
    ("2026-03-04 00:00:00", D(2026, 3, 4)),
    ("04/03/2026", D(2026, 3, 4)),          # day first (India)
    ("04-03-26", D(2026, 3, 4)),            # 2-digit year
    ("4.3.2026", D(2026, 3, 4)),
    ("04 Mar 2026", D(2026, 3, 4)),
    ("4-mar-26", D(2026, 3, 4)),
    ("31 December 2025", D(2025, 12, 31)),
])
def test_parse_date_formats(text, expected):
    assert parse_date(text) == expected


def test_parse_date_month_first_when_asked():
    assert parse_date("04/03/2026", dayfirst=False) == D(2026, 4, 3)


@pytest.mark.parametrize("bad", ["2026-13-01", "31/02/2026", "13/25/2026", "hello", "", None, float("nan")])
def test_parse_date_invalid_returns_none(bad):
    assert parse_date(bad) is None


def test_parse_date_accepts_date_objects():
    assert parse_date(dt.datetime(2026, 3, 4, 10, 30)) == D(2026, 3, 4)
    assert parse_date(pd.Timestamp("2026-03-04")) == D(2026, 3, 4)


# ----------------------------------------------------------------- parse_amount
@pytest.mark.parametrize("text, expected", [
    ("1,00,000.00", (100000.0, None)),      # Indian grouping
    ("100,000.00", (100000.0, None)),       # Western grouping
    ("-45000", (45000.0, "debit")),
    ("45000 Dr", (45000.0, "debit")),
    ("45000 Cr", (45000.0, "credit")),
    ("45,000.50 DR.", (45000.5, "debit")),
    ("(15,250.50)", (15250.5, "debit")),
    ("2,345.67-", (2345.67, "debit")),
    ("₹ 2,35,000", (235000.0, None)),
    ("Rs. 500", (500.0, None)),
    (-12.5, (12.5, "debit")),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize("bad", ["abc", "12.3.4", "", None])
def test_parse_amount_invalid(bad):
    assert parse_amount(bad) == (None, None)


# ----------------------------------------------------------------- clean_text
@pytest.mark.parametrize("raw, expected", [
    ("NEFT/AXIS1234/ACME TRDG PVT/INV 0981", "acme trading private"),
    ("UPI/9876543210@okaxis/RAJ KUMAR", "raj kumar"),
    ("RTGS-HDFCR52026030412345678-SHREE BALAJI INTL LTD", "shree balaji international limited"),
    ("IMPS/412345678901/Sharma & Sons Co./inv0981", "sharma sons company"),
    ("CHQ NO 004512 KRISHNA ENGG WORKS PVT. LTD.", "krishna engineering works private limited"),
    ("TRF TO M/S. NEW INDIA MFG CO.", "new india manufacturing company"),
    ("UPI/CR/603412345678/PRIYA S/okicici/Payment for invoice no 77", "priya s"),
    ("MT202 NORDWIND LOGISTICS GMBH", "nordwind logistics gmbh"),
    ("  Acme   Trading,,,  Ltd!! ", "acme trading limited"),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_empty_values():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_abbreviations_are_editable(monkeypatch):
    monkeypatch.setitem(ABBREVIATIONS, "bros", "brothers")
    assert clean_text("Gupta Bros") == "gupta brothers"


# ----------------------------------------------------------------- extract_refs
@pytest.mark.parametrize("raw, expected", [
    ("INV-981", ["981"]),
    ("INV 0981", ["981"]),
    ("inv0981", ["981"]),
    ("Invoice No: 00077", ["77"]),
    ("NEFT/AXIS1234/ACME TRDG PVT/INV 0981", ["981"]),
    ("RTGS-HDFCR52026030412345678-SHREE", ["HDFCR52026030412345678"]),
    ("UTR SBINN52026030498765", ["SBINN52026030498765"]),
    ("IMPS/412345678901/X/inv 5 inv-5", ["5", "412345678901"]),
    ("UPI/9876543210@okaxis/RAJ KUMAR", []),       # 10-digit phone is not a reference
    ("NEFT SBIN0001234 ACME", []),                  # IFSC code is not a reference
    ("CP-INS-000001", []),                          # recon-eval pair ids are left out (decision b)
    (None, []),
])
def test_extract_refs(raw, expected):
    assert extract_refs(raw) == expected


# ----------------------------------------------------------------- to_pair_text
def test_to_pair_text_full_row():
    row = {"amount": 45000.0, "currency": "INR", "direction": "debit", "date": D(2026, 3, 4),
           "clean_text": "acme trading private limited", "refs": ["981"]}
    assert to_pair_text(row) == "amount 45000.00 inr | debit | 2026-03-04 | acme trading private limited | refs 981"


def test_to_pair_text_missing_values():
    row = {"amount": None, "currency": None, "direction": None, "date": None, "clean_text": "", "refs": []}
    assert to_pair_text(row) == "amount unknown | unknown | no date |  | refs none"


# ----------------------------------------------------------------- table functions
@pytest.fixture
def bank_df():
    return pd.DataFrame([{
        "txn_id": "B1", "date": "04/03/2026", "amount": "45000 Dr", "direction": "unknown",
        "currency": "INR", "description": "NEFT/AXIS1234/ACME TRDG PVT/INV 0981", "reference": "SBINN52026030498765",
    }, {
        "txn_id": "B2", "date": "2026-03-05", "amount": 1200.0, "direction": "credit",
        "currency": "INR", "description": "UPI/9876543210@okaxis/RAJ KUMAR", "reference": None,
    }])


@pytest.fixture
def ledger_df():
    return pd.DataFrame([{
        "entry_id": "L1", "date": "2026-03-04", "amount": 45000.0, "direction": "debit", "currency": "INR",
        "counterparty": "Acme Trading Pvt Ltd", "description": "Payment INV-0981", "invoice_no": "0981",
    }])


def test_normalize_bank(bank_df, tmp_path):
    out_path = tmp_path / "bank_clean.parquet"
    out = normalize_bank(bank_df, out_path)
    first, second = out.iloc[0], out.iloc[1]
    assert first["amount"] == 45000.0 and first["direction"] == "debit"
    assert first["date"] == D(2026, 3, 4)
    assert first["clean_text"] == "acme trading private"
    assert list(first["refs"]) == ["981", "SBINN52026030498765"]
    assert second["direction"] == "credit"          # kept from the table when the amount has no sign
    assert out_path.exists() and len(pd.read_parquet(out_path)) == 2


def test_normalize_ledger(ledger_df, tmp_path):
    out = normalize_ledger(ledger_df, tmp_path / "ledger_clean.parquet")
    row = out.iloc[0]
    assert row["clean_text"] == "acme trading private limited"
    assert list(row["refs"]) == ["981"]
    assert row["pair_text"] == "amount 45000.00 inr | debit | 2026-03-04 | acme trading private limited | refs 981"


def test_bank_and_ledger_refs_line_up(bank_df, ledger_df):
    bank = normalize_bank(bank_df)
    ledger = normalize_ledger(ledger_df)
    assert set(bank.iloc[0]["refs"]) & set(ledger.iloc[0]["refs"]) == {"981"}
