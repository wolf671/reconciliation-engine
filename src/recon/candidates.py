"""Generate candidate (bank line, ledger record) pairs that could be a match.

A candidate has a compatible direction and currency, a date within the window and an
amount within ``amount_tol`` (an "exact" candidate) or within ``near_pct`` (a "near" one).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

CANDIDATE_COLUMNS = [
    "txn_id", "entry_id", "amount_diff", "date_diff", "exact_amount", "near_amount",
]


def directions_compatible(a: object, b: object) -> bool:
    """True if two directions can belong to the same match; ``unknown`` or empty fits anything."""
    unknown = {None, "", "unknown"}
    a = None if pd.isna(a) else a
    b = None if pd.isna(b) else b
    return a in unknown or b in unknown or a == b


def currencies_compatible(a: object, b: object) -> bool:
    """True if two currencies are equal, or one of them is missing."""
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return True
    return str(a).upper() == str(b).upper()


def _bucket_merge(bank: pd.DataFrame, ledger: pd.DataFrame, bank_key: pd.Series, ledger_key: pd.Series) -> pd.DataFrame:
    """Merge rows whose integer bucket keys are equal or neighbours (key -1, 0, +1)."""
    left = pd.DataFrame({"txn_id": bank["txn_id"].to_numpy(), "_key": bank_key.to_numpy()})
    right = pd.DataFrame({"entry_id": ledger["entry_id"].to_numpy(), "_key": ledger_key.to_numpy()})
    parts = []
    for shift in (-1, 0, 1):
        shifted = right.assign(_key=right["_key"] + shift)
        parts.append(left.merge(shifted, on="_key")[["txn_id", "entry_id"]])
    return pd.concat(parts, ignore_index=True).drop_duplicates()


def find_candidates(
    bank: pd.DataFrame,
    ledger: pd.DataFrame,
    amount_tol: float = 1.00,
    date_window: int = 7,
    near_pct: float = 0.02,
) -> pd.DataFrame:
    """Return candidate pairs for every bank line.

    Two fast merges find the pairs: one on amount rounded to ``amount_tol`` buckets
    (for exact candidates) and one on log-amount buckets (for candidates within
    ``near_pct``). Then direction, currency and date are filtered.

    A missing date on either side keeps the pair with ``date_diff`` = NaN, so
    date-based rules cannot use it but the model still can.

    Columns: txn_id, entry_id, amount_diff, date_diff (days), exact_amount, near_amount.
    """
    bank = bank[bank["amount"].notna() & (bank["amount"] > 0)]
    ledger = ledger[ledger["amount"].notna() & (ledger["amount"] > 0)]
    if bank.empty or ledger.empty:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)

    step = max(amount_tol, 0.01)
    exact = _bucket_merge(bank, ledger, np.floor(bank["amount"] / step).astype("int64"),
                          np.floor(ledger["amount"] / step).astype("int64"))
    log_step = math.log1p(near_pct)
    near = _bucket_merge(bank, ledger, np.floor(np.log(bank["amount"]) / log_step).astype("int64"),
                         np.floor(np.log(ledger["amount"]) / log_step).astype("int64"))
    pairs = pd.concat([exact, near], ignore_index=True).drop_duplicates()

    cols_b = ["txn_id", "amount", "date", "direction", "currency"]
    cols_l = ["entry_id", "amount", "date", "direction", "currency"]
    pairs = pairs.merge(bank[cols_b], on="txn_id").merge(ledger[cols_l], on="entry_id", suffixes=("_b", "_l"))

    pairs["amount_diff"] = (pairs["amount_b"] - pairs["amount_l"]).abs().round(2)
    dates_b = pd.to_datetime(pairs["date_b"], errors="coerce")
    dates_l = pd.to_datetime(pairs["date_l"], errors="coerce")
    pairs["date_diff"] = (dates_b - dates_l).dt.days.abs()
    pairs["exact_amount"] = pairs["amount_diff"] <= amount_tol + 1e-9
    pairs["near_amount"] = ~pairs["exact_amount"] & (
        pairs["amount_diff"] <= near_pct * pairs[["amount_b", "amount_l"]].max(axis=1) + 1e-9
    )

    keep = (pairs["exact_amount"] | pairs["near_amount"])
    keep &= pairs["date_diff"].isna() | (pairs["date_diff"] <= date_window)
    keep &= np.array([directions_compatible(a, b) for a, b in zip(pairs["direction_b"], pairs["direction_l"])], dtype=bool)
    keep &= np.array([currencies_compatible(a, b) for a, b in zip(pairs["currency_b"], pairs["currency_l"])], dtype=bool)
    out = pairs.loc[keep, CANDIDATE_COLUMNS]
    return out.sort_values(["txn_id", "amount_diff", "date_diff"]).reset_index(drop=True)
