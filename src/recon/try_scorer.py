"""Try the pair scorer by hand: type a bank line and a ledger record, get a score.

The pair scorer is not a chat model. It reads two texts (a bank line and a ledger
record) and gives one number from 0 to 1: how sure it is that they are the same
transaction. This script lets you type both sides and see that number.

Run:  python -m recon.try_scorer
"""

from __future__ import annotations

import pandas as pd

from recon.mapping import apply_mapping
from recon.normalize import normalize_bank, normalize_ledger
from recon.pairs import hinted_bank_text
from recon.scorer import PairScorer

EXAMPLES = [
    ("03/11/2026", "12,400.00", "NEFT/HDFCN52011/KAVERI MOTORS/INV 19856",
     "02/11/2026", "12400", "Kaveri Motors Pvt Ltd", "INV-19856"),
    ("03/11/2026", "12,388.20", "IMPS/438409015360/KAVERI MOTORS",
     "31/10/2026", "12400", "Kaveri Motors Pvt Ltd", "INV-19856"),
    ("03/11/2026", "12,400.00", "NEFT/HDFCN52011/KAVERI MOTORS/INV 19856",
     "02/11/2026", "12400", "Shree Agro Traders", "INV-55120"),
]


def make_pair(b_date: str, b_amount: str, b_text: str, l_date: str, l_amount: str, l_party: str,
              l_invoice: str) -> tuple[pd.Series, pd.Series]:
    """Clean one bank line and one ledger record the same way the app does."""
    bank = pd.DataFrame([{"Date": b_date, "Amount": b_amount, "Narration": b_text}])
    ledger = pd.DataFrame([{"Date": l_date, "Amount": l_amount, "Party": l_party, "Invoice": l_invoice or None}])
    common = {"date": "Date", "date_format": "DD/MM/YYYY", "amount_mode": "signed", "amount": "Amount",
              "positive_is_in": True}
    b = normalize_bank(apply_mapping(bank, {**common, "description": "Narration"}, "bank"))
    l = normalize_ledger(apply_mapping(ledger, {**common, "counterparty": "Party", "invoice_no": "Invoice"},
                                       "ledger"))
    return b.iloc[0], l.iloc[0]


def score_pair(scorer: PairScorer, bank_row: pd.Series, ledger_row: pd.Series) -> float:
    """The model's score for one pair (0 = different, 1 = same transaction)."""
    first = hinted_bank_text(bank_row, ledger_row) if scorer.input_format == "hints" else bank_row["pair_text"]
    return float(scorer.score([(first, ledger_row["pair_text"])])[0])


def verdict(score: float, scorer: PairScorer) -> str:
    """What the app would do with this score."""
    if score >= scorer.high:
        return "AUTO-MATCH (the app would match these by itself)"
    if score >= scorer.low:
        return "UNSURE (the app would ask you to review)"
    return "NOT A MATCH (too low; the app would not suggest it)"


def main() -> None:
    """Show three examples, then let you type your own pairs."""
    print("Loading the pair scorer...")
    scorer = PairScorer()
    print(f"Auto-match needs a score of at least {scorer.high:.3f}.\n")
    for example in EXAMPLES:
        b, l = make_pair(*example)
        s = score_pair(scorer, b, l)
        print(f"BANK:   {example[0]}  {example[1]:>10}  {example[2]}")
        print(f"LEDGER: {example[3]}  {example[4]:>10}  {example[5]}  {example[6]}")
        print(f"SCORE:  {s:.3f}  ->  {verdict(s, scorer)}\n")
    print("Now type your own pair (press Enter on an empty bank description to stop).")
    while True:
        b_text = input("\nBank description: ").strip()
        if not b_text:
            break
        b_amount = input("Bank amount (e.g. 12,400.00): ").strip()
        b_date = input("Bank date (DD/MM/YYYY): ").strip()
        l_party = input("Ledger party name: ").strip()
        l_amount = input("Ledger amount: ").strip()
        l_date = input("Ledger date (DD/MM/YYYY): ").strip()
        l_invoice = input("Ledger invoice no (optional): ").strip()
        try:
            b, l = make_pair(b_date, b_amount, b_text, l_date, l_amount, l_party, l_invoice)
        except (ValueError, IndexError) as err:
            print(f"Could not read that: {err}. Check the date and amount and try again.")
            continue
        s = score_pair(scorer, b, l)
        print(f"SCORE: {s:.3f}  ->  {verdict(s, scorer)}")


if __name__ == "__main__":
    main()
