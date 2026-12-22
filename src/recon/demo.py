"""Phase 7: a synthetic month of bank and ledger data for trying the review app.

The files look like real exports, not like our clean schema, so the app's
column-mapping step has something to do:

- ``bank_statement.csv``: Txn Date (DD/MM/YYYY), Narration, Chq/Ref No,
  Withdrawal Amt, Deposit Amt, Closing Balance (like an Indian bank's CSV)
- ``ledger.xlsx``: Voucher No, Date (an Excel date), Party, Particulars,
  Invoice No, Amount (signed: + money received, - money paid)
- ``demo_gold.csv``: the true links (txn id, voucher no), only for checking results

The month has 300 bank lines and 320 ledger records:

- 200 easy one-to-one matches (same amount, 0-2 days apart, invoice usually visible)
- 50 hard one-to-one matches (bank fee taken off, 2-5 days apart, invoice often dropped)
- 5 deposits that each pay 2 or 3 invoices (12 ledger records)
- 45 bank-only lines (charges, interest, unknown receipts)
- 58 ledger-only records (unpaid invoices, uncleared cheques), 25 of them decoys
  with the same amount as a hard case but another party

Run:  python -m recon.demo        (writes data/interim/demo/)
"""

from __future__ import annotations

import argparse
import datetime as dt
import random
from pathlib import Path

import pandas as pd

from recon.pairs import _BANK_ONLY_INDIAN, _BANKS, _UPI_HANDLES, _make_counterparties, indian_amount

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = PROJECT_ROOT / "data" / "interim" / "demo"

#: How many of each case the demo month has (see the module docstring).
DEMO_MIX = {"easy": 200, "hard": 50, "group": 5, "bank_only": 45, "ledger_only": 33, "decoy": 25}


def _month_day(rng: random.Random, year: int, month: int, last_day: int = 28) -> dt.date:
    """A random day of the month (1 to ``last_day``)."""
    return dt.date(year, month, rng.randint(1, last_day))


def _amount(rng: random.Random) -> float:
    """An invoice amount between about 1,000 and 5 lakh rupees."""
    value = 10 ** rng.uniform(3.0, 5.7)
    return float(round(value, -2)) if rng.random() < 0.3 else round(value, 2)


def bank_narration(rng: random.Random, party: str, amount: float, invoice: str = "") -> str:
    """A bank-style narration: rail, a long code, the party name cut short, maybe the invoice."""
    short = party.upper()[: rng.randint(10, 20)].strip()
    code = "".join(rng.choice("0123456789") for _ in range(12))
    rails = ["NEFT", "IMPS"] + (["UPI"] if amount <= 100000 else []) + (["RTGS"] if amount >= 200000 else [])
    rail = rng.choice(rails)
    inv = ""
    if invoice:
        number = invoice.split("-")[1]
        inv = rng.choice(["INV ", "INV-", "INV/", "INV NO "]) + number
    if rail == "UPI":
        parts = ["UPI", code, short, f"{code[:10]}@{rng.choice(_UPI_HANDLES)}", inv]
    elif rail == "NEFT":
        parts = ["NEFT", f"{rng.choice(_BANKS)}N{code[:11]}", short, inv]
    else:
        parts = [rail, code, short, inv]
    return "/".join(p for p in parts if p)


def make_demo_month(seed: int = 7, year: int = 2026, month: int = 11
                    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build (bank statement, ledger, gold links) for one synthetic month.

    Same seed -> same files. Bank amounts sit in separate Withdrawal/Deposit
    columns; ledger amounts are signed. Gold links have columns ``txn_ref`` (the
    bank line's Chq/Ref No) and ``voucher_no``.
    """
    rng = random.Random(seed)
    parties = _make_counterparties(rng, 120)
    bank: list[dict] = []
    ledger: list[dict] = []
    gold: list[dict] = []
    invoice_numbers = iter(rng.sample(range(1000, 99999), 1000))

    def add_ledger(date: dt.date, party: str, amount: float, money_in: bool) -> tuple[str, str]:
        voucher = f"V{len(ledger) + 1:04d}"
        invoice = f"INV-{next(invoice_numbers)}"
        ledger.append({"Voucher No": voucher, "Date": pd.Timestamp(date), "Party": party,
                       "Particulars": rng.choice(["Sales invoice", "Service invoice"]) if money_in
                       else rng.choice(["Purchase bill", "Vendor bill", "Rent", "Freight"]),
                       "Invoice No": invoice, "Amount": round(amount if money_in else -amount, 2)})
        return voucher, invoice

    def add_bank(date: dt.date, narration: str, amount: float, money_in: bool) -> str:
        ref = f"{rng.randint(10**11, 10**12 - 1)}"
        bank.append({"Txn Date": date, "Narration": narration, "Chq/Ref No": ref,
                     "Withdrawal Amt": "" if money_in else indian_amount(amount),
                     "Deposit Amt": indian_amount(amount) if money_in else ""})
        return ref

    hard_amounts: list[tuple[float, bool, dt.date]] = []
    for kind, count in [("easy", DEMO_MIX["easy"]), ("hard", DEMO_MIX["hard"])]:
        for _ in range(count):
            party, amount, money_in = rng.choice(parties), _amount(rng), rng.random() < 0.6
            l_date = _month_day(rng, year, month, 25)
            voucher, invoice = add_ledger(l_date, party, amount, money_in)
            if kind == "easy":
                b_date, b_amount = l_date + dt.timedelta(days=rng.randint(0, 2)), amount
                text = bank_narration(rng, party, b_amount, invoice if rng.random() < 0.9 else "")
            else:
                fee = rng.choice([5.9, 11.8, 17.7, 23.6, 29.5, 59.0])     # bank fee incl. GST
                b_date, b_amount = l_date + dt.timedelta(days=rng.randint(2, 5)), round(amount - fee, 2)
                text = bank_narration(rng, party, b_amount, invoice if rng.random() < 0.3 else "")
                hard_amounts.append((amount, money_in, l_date))
            ref = add_bank(b_date, text, b_amount, money_in)
            gold.append({"txn_ref": ref, "voucher_no": voucher, "kind": kind})

    for i in range(DEMO_MIX["group"]):                                # one deposit, 2-3 invoices
        party = rng.choice(parties)
        size = 2 if i < 3 else 3
        l_date = _month_day(rng, year, month, 25)
        parts = [_amount(rng) / 4 for _ in range(size)]
        vouchers = [add_ledger(l_date - dt.timedelta(days=rng.randint(0, 3)), party, round(a, 2), True)[0]
                    for a in parts]
        total = round(sum(round(a, 2) for a in parts), 2)
        ref = add_bank(l_date + dt.timedelta(days=1), bank_narration(rng, party, total), total, True)
        gold.extend({"txn_ref": ref, "voucher_no": v, "kind": "group"} for v in vouchers)

    for _ in range(DEMO_MIX["bank_only"]):                            # bank charges, interest, unknown
        date = _month_day(rng, year, month, 30)
        r = rng.random()
        if r < 0.6:
            add_bank(date, rng.choice(_BANK_ONLY_INDIAN), round(rng.choice([17.7, 59.0, 118.0, 236.0, 590.0]), 2),
                     money_in=False)
        elif r < 0.8:
            add_bank(date, "INT.PD:" + date.strftime("%d-%m-%Y"), round(rng.uniform(50, 3000), 2), money_in=True)
        else:
            party = rng.choice(parties)
            add_bank(date, bank_narration(rng, party, 1000.0), _amount(rng), money_in=True)

    for _ in range(DEMO_MIX["ledger_only"]):                          # unpaid invoices, uncleared cheques
        add_ledger(_month_day(rng, year, month, 30), rng.choice(parties), _amount(rng), rng.random() < 0.6)
    for amount, money_in, l_date in rng.sample(hard_amounts, DEMO_MIX["decoy"]):   # same amount, other party
        add_ledger(l_date + dt.timedelta(days=rng.randint(-2, 2)), rng.choice(parties), amount, money_in)

    rng.shuffle(bank)
    bank.sort(key=lambda r: r["Txn Date"])                            # statements are in date order
    balance = 500000.0
    for row in bank:
        out = float(row["Withdrawal Amt"].replace(",", "") or 0)
        inn = float(row["Deposit Amt"].replace(",", "") or 0)
        balance += inn - out
        row["Closing Balance"] = indian_amount(balance)
        row["Txn Date"] = row["Txn Date"].strftime("%d/%m/%Y")
    ledger_df = pd.DataFrame(ledger).sample(frac=1, random_state=seed).sort_values("Date", kind="stable")
    return pd.DataFrame(bank), ledger_df.reset_index(drop=True), pd.DataFrame(gold)


def write_demo(out_dir: Path = DEMO_DIR, seed: int = 7) -> dict[str, Path]:
    """Write the demo files (bank CSV, ledger Excel, gold CSV) and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bank, ledger, gold = make_demo_month(seed=seed)
    paths = {"bank": out_dir / "bank_statement.csv", "ledger": out_dir / "ledger.xlsx",
             "gold": out_dir / "demo_gold.csv"}
    bank.to_csv(paths["bank"], index=False)
    ledger.to_excel(paths["ledger"], index=False)
    gold.to_csv(paths["gold"], index=False)
    return paths


def main(argv: list[str] | None = None) -> None:
    """Command line: write the demo month and print what it contains."""
    parser = argparse.ArgumentParser(description="Write a synthetic month for the review app.")
    parser.add_argument("--out", type=Path, default=DEMO_DIR)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    paths = write_demo(args.out, args.seed)
    bank = pd.read_csv(paths["bank"], dtype=str)
    ledger = pd.read_excel(paths["ledger"])
    print(f"bank lines: {len(bank)}   ledger records: {len(ledger)}")
    for name, path in paths.items():
        print(f"  {name:7s} {path}")
    print(bank.head(3).to_string(index=False))
    print(ledger.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
