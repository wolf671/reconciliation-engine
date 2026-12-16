"""Tests for the recon-eval converter in recon.io. They use a tiny hand-made sample, so no internet is needed."""

import datetime as dt

import pandas as pd
import pytest

from recon.io import (
    build_interim, convert_recon_eval, parse_amount, parse_date, summarize,
)


def _row(task_id: str, statement: dict | None, verdict: str = "MATCH", exc: str | None = None) -> dict:
    """Build one fake recon-eval row shaped like the real dataset."""
    return {
        "task_id": task_id,
        "seed": 1,
        "difficulty": 0.5,
        "ledger": {
            "message_type": "MT103", "ref": f"OUR-PAY-{task_id}", "amount": "1250.00", "ccy": "EUR",
            "value_date": dt.datetime(2026, 3, 4), "counterparty": "DEUTDEFFXXX",
            "beneficiary": "ACME GMBH", "fx_rate": None, "booked_at": dt.datetime(2026, 3, 3, 10, 0),
        },
        "statement": statement,
        "expected": {"verdict": verdict, "exception_type": exc, "severity": None,
                     "explanation": "", "resolution": ""},
    }


def _statement(amount: str = "1250.00", date: str = "2026-03-04") -> dict:
    """Build one fake statement dict."""
    return {"message_type": "MT940", "ref": "CP-PAY-1", "amount": amount, "ccy": "EUR",
            "value_date": date, "counterparty": "DEUTDEFFXXX", "beneficiary": "ACME GMBH", "fx_rate": None}


@pytest.fixture
def sample_raw() -> pd.DataFrame:
    """Four rows: a match, an amount mismatch, a broken date and a missing statement."""
    return pd.DataFrame([
        _row("t1", _statement()),
        _row("t2", _statement(amount="-99.5"), verdict="EXCEPTION", exc="AMOUNT_MISMATCH"),
        _row("t3", _statement(date="2026-13-01"), verdict="EXCEPTION", exc="VALUE_DATE_MISMATCH"),
        _row("t4", None, verdict="EXCEPTION", exc="MISSING_MESSAGE"),
    ])


def test_parse_amount_is_positive_float():
    assert parse_amount("1,250.50") == 1250.50
    assert parse_amount("-99.5") == 99.5
    assert parse_amount("abc") is None
    assert parse_amount(None) is None


def test_parse_date_accepts_only_safe_formats():
    assert parse_date("2026-03-04") == "2026-03-04"
    assert parse_date("2026/03/04") == "2026-03-04"
    assert parse_date(dt.datetime(2026, 3, 4, 9, 30)) == "2026-03-04"
    assert parse_date("2026-13-01") is None   # month 13 does not exist
    assert parse_date("07-08-2026") is None   # ambiguous: not guessed
    assert parse_date(None) is None


def test_dates_parse(sample_raw):
    bank, ledger, _ = convert_recon_eval(sample_raw, "eval")
    for dates in (bank["date"].dropna(), ledger["date"]):
        parsed = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
        assert parsed.notna().all()
    assert ledger["date"].notna().all()
    assert bank.loc[bank.txn_id == "B-eval-t3", "date"].isna().all()  # broken date left empty


def test_amounts_positive(sample_raw):
    bank, ledger, _ = convert_recon_eval(sample_raw, "eval")
    assert (bank["amount"] > 0).all()
    assert (ledger["amount"] > 0).all()


def test_no_missing_ids(sample_raw):
    bank, ledger, gold = convert_recon_eval(sample_raw, "eval")
    assert bank["txn_id"].notna().all() and bank["txn_id"].is_unique
    assert ledger["entry_id"].notna().all() and ledger["entry_id"].is_unique
    assert gold[["txn_id", "entry_id"]].notna().all().all()
    assert set(gold["txn_id"]) <= set(bank["txn_id"])
    assert set(gold["entry_id"]) <= set(ledger["entry_id"])


def test_missing_statement_and_labels(sample_raw):
    bank, ledger, gold = convert_recon_eval(sample_raw, "eval")
    assert len(ledger) == 4 and len(bank) == 3 and len(gold) == 3
    assert gold.set_index("txn_id")["label"].to_dict() == {"B-eval-t1": 1, "B-eval-t2": 0, "B-eval-t3": 0}


def test_ids_include_split(sample_raw):
    bank, _, _ = convert_recon_eval(sample_raw, "train")
    assert bank["txn_id"].iloc[0] == "B-train-t1"


def test_build_and_summarize(tmp_path, sample_raw):
    raw_dir = tmp_path / "raw"
    (raw_dir / "recon_eval").mkdir(parents=True)
    sample_raw.to_parquet(raw_dir / "recon_eval" / "eval.parquet")
    build_interim(raw_dir, tmp_path / "interim")
    text = summarize(tmp_path / "interim")
    for name in ("bank_lines", "ledger", "gold_matches"):
        assert f"=== {name}" in text
    assert "MATCH = 1, not MATCH = 2" in text
