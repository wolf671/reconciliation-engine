"""Phase 7: read an uploaded bank or ledger file and map its columns to our schema.

Every bank and accounting tool names its columns differently. A *mapping* says
which of your columns is the date, the amount and so on. Mappings are saved as
*profiles* in ``config/column_maps.json`` (one per bank or ledger layout), so you
map a layout once; next time the app finds the profile whose columns match the file.

Amounts can be one signed column, or two columns "money in" and "money out".
For both files, money in becomes direction ``credit`` and money out ``debit``.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pandas as pd

from recon.normalize import parse_amount, parse_date

PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: Where profiles are saved. Set RECON_CONFIG_DIR to use another folder (the tests do).
CONFIG_PATH = Path(os.environ.get("RECON_CONFIG_DIR", PROJECT_ROOT / "config")) / "column_maps.json"

#: The fields you map for each kind of file. Required fields must be set (amount: see AMOUNT_MODES).
FIELDS = {
    "bank": {"required": ["date", "description"], "optional": ["id", "reference"]},
    "ledger": {"required": ["date"], "optional": ["id", "counterparty", "description", "invoice_no"]},
}
AMOUNT_MODES = ["signed", "in_out"]          # one +/- column, or separate money in / money out columns
DATE_FORMATS = ["DD/MM/YYYY", "MM/DD/YYYY", "YYYY-MM-DD"]


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file into a table.

    CSV cells are read as text so references keep their leading zeros.
    Excel cells keep their types (dates stay dates).
    """
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        df = pd.read_excel(io.BytesIO(data), dtype=object)
    elif name.endswith((".csv", ".txt")):
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    else:
        raise ValueError(f"Cannot read {filename}: please upload a .csv or .xlsx file.")
    df.columns = [str(c).strip() for c in df.columns]
    return df.dropna(how="all").reset_index(drop=True)


def guess_mapping(columns: list[str], kind: str) -> dict:
    """Suggest a mapping from column names (a starting point you can change in the app)."""
    lower = {c: c.lower() for c in columns}

    def find(*words: str) -> str | None:
        for word in words:
            for col, low in lower.items():
                if word in low:
                    return col
        return None

    mapping = {"date": find("date"), "date_format": "DD/MM/YYYY",
               "id": find("voucher", "txn id", "id"),
               "money_in": find("deposit", "credit", "cr amt", "receipt"),
               "money_out": find("withdrawal", "debit", "dr amt", "payment")}
    mapping["amount"] = find("amount", "amt")
    if kind == "bank":
        mapping.update(description=find("narration", "description", "particulars", "details"),
                       reference=find("ref", "chq", "utr"))
        if mapping["id"] == mapping["reference"]:
            mapping["id"] = None
    else:
        mapping.update(counterparty=find("party", "counterparty", "name", "customer", "vendor"),
                       description=find("particulars", "description", "narration", "memo"),
                       invoice_no=find("invoice", "bill no", "inv"))
    mapping["amount_mode"] = "in_out" if mapping["money_in"] and mapping["money_out"] else "signed"
    mapping["positive_is_in"] = True
    return mapping


def check_mapping(mapping: dict, columns: list[str], kind: str) -> list[str]:
    """Return a list of problems (empty if the mapping can be used)."""
    problems = []
    for field in FIELDS[kind]["required"]:
        if not mapping.get(field):
            problems.append(f"Pick a column for {field}.")
    if mapping.get("amount_mode") == "in_out":
        if not (mapping.get("money_in") and mapping.get("money_out")):
            problems.append("Pick both a money-in and a money-out column.")
    elif not mapping.get("amount"):
        problems.append("Pick the amount column.")
    for key, value in mapping.items():
        if key in {"date_format", "amount_mode", "positive_is_in"} or not value:
            continue
        if value not in columns:
            problems.append(f"Column '{value}' (for {key}) is not in the file.")
    return problems


def _number(value: object) -> float:
    """A cell as a number (blank -> 0). Accepts 1,23,456.50, (500), 500 Dr and so on."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    negative = text.startswith("(") and text.endswith(")") or text.startswith("-")
    amount, direction = parse_amount(text.strip("()-"))
    if amount is None:
        raise ValueError(f"Cannot read the amount {value!r}.")
    return -amount if negative or direction == "debit" else amount


def _amount_and_direction(row: pd.Series, mapping: dict) -> tuple[float, str]:
    """Positive amount and credit/debit for one row, following the amount mode."""
    if mapping["amount_mode"] == "in_out":
        money_in, money_out = _number(row[mapping["money_in"]]), _number(row[mapping["money_out"]])
        return (abs(money_in), "credit") if abs(money_in) >= abs(money_out) else (abs(money_out), "debit")
    value = _number(row[mapping["amount"]])
    is_in = value >= 0 if mapping.get("positive_is_in", True) else value < 0
    return abs(value), "credit" if is_in else "debit"


def _date(value: object, date_format: str) -> str | None:
    """A cell as an ISO date string, using the chosen format for text dates."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return None
    parsed = parse_date(value, dayfirst=(date_format != "MM/DD/YYYY"))
    return parsed.isoformat() if parsed else None


def _text(df: pd.DataFrame, column: str | None) -> list[str | None]:
    """A column as text (None where empty), or all None if the column is not mapped."""
    if not column:
        return [None] * len(df)
    return [None if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "" else str(v).strip()
            for v in df[column]]


def apply_mapping(df: pd.DataFrame, mapping: dict, kind: str) -> pd.DataFrame:
    """Turn an uploaded table into our raw bank or ledger schema.

    Bank: txn_id, date, amount, direction, currency, description, reference.
    Ledger: entry_id, date, amount, direction, currency, counterparty, description, invoice_no.
    Rows without a date or an amount are dropped (totals, blank lines).
    """
    problems = check_mapping(mapping, list(df.columns), kind)
    if problems:
        raise ValueError(" ".join(problems))
    parsed = [_amount_and_direction(row, mapping) for _, row in df.iterrows()]
    id_col, prefix = ("txn_id", "B") if kind == "bank" else ("entry_id", "L")
    ids = _text(df, mapping.get("id"))
    out = pd.DataFrame({
        id_col: [i or f"{prefix}{n + 1:05d}" for n, i in enumerate(ids)],
        "date": [_date(v, mapping["date_format"]) for v in df[mapping["date"]]],
        "amount": [round(a, 2) for a, _ in parsed],
        "direction": [d for _, d in parsed],
        "currency": "INR",
    })
    if kind == "bank":
        out["description"] = _text(df, mapping["description"])
        out["reference"] = _text(df, mapping.get("reference"))
    else:
        out["counterparty"] = _text(df, mapping.get("counterparty"))
        out["description"] = _text(df, mapping.get("description"))
        out["invoice_no"] = _text(df, mapping.get("invoice_no"))
    keep = out["date"].notna() & (out["amount"] > 0)
    out = out[keep].reset_index(drop=True)
    if out[id_col].duplicated().any():                     # ids must be unique for matching
        out[id_col] = [f"{i}#{n}" for n, i in enumerate(out[id_col])]
    return out


# --------------------------------------------------------------------------- saved profiles

def load_profiles(path: Path | None = None) -> dict:
    """All saved profiles: {"bank": {name: mapping}, "ledger": {name: mapping}}."""
    path = path or CONFIG_PATH
    if not path.exists():
        return {"bank": {}, "ledger": {}}
    data = json.loads(path.read_text())
    return {"bank": data.get("bank", {}), "ledger": data.get("ledger", {})}


def save_profile(name: str, kind: str, mapping: dict, columns: list[str], path: Path | None = None) -> None:
    """Save (or replace) a profile. The file's column names are stored so it can be found again."""
    path = path or CONFIG_PATH
    profiles = load_profiles(path)
    profiles[kind][name] = {**mapping, "columns": list(columns)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profiles, indent=2, sort_keys=True))


def find_profile(columns: list[str], kind: str, path: Path | None = None) -> str | None:
    """Name of a saved profile made for a file with exactly these columns, if any."""
    for name, mapping in load_profiles(path)[kind].items():
        if sorted(mapping.get("columns", [])) == sorted(columns):
            return name
    return None
