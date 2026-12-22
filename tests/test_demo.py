"""Tests for the Phase 7 demo month (recon.demo)."""

from recon.demo import make_demo_month, write_demo


def test_demo_month_sizes_and_columns():
    bank, ledger, gold = make_demo_month()
    assert len(bank) == 300 and len(ledger) == 320
    assert list(bank.columns) == ["Txn Date", "Narration", "Chq/Ref No", "Withdrawal Amt", "Deposit Amt",
                                  "Closing Balance"]
    assert {"Voucher No", "Date", "Party", "Amount"} <= set(ledger.columns)
    assert set(gold["txn_ref"]) <= set(bank["Chq/Ref No"])
    assert set(gold["voucher_no"]) <= set(ledger["Voucher No"])


def test_demo_is_repeatable():
    a, _, _ = make_demo_month(seed=3)
    b, _, _ = make_demo_month(seed=3)
    assert a.equals(b)


def test_each_bank_line_has_one_amount_side():
    bank, _, _ = make_demo_month()
    both = (bank["Withdrawal Amt"] != "") & (bank["Deposit Amt"] != "")
    neither = (bank["Withdrawal Amt"] == "") & (bank["Deposit Amt"] == "")
    assert not both.any() and not neither.any()


def test_write_demo(tmp_path):
    paths = write_demo(tmp_path)
    assert paths["bank"].suffix == ".csv" and paths["ledger"].suffix == ".xlsx"
    assert all(p.exists() for p in paths.values())
