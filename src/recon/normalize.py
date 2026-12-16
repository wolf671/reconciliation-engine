"""Clean and normalise bank lines and ledger records.

Run from the project root:
    python -m recon.normalize            # build data/processed/*_clean.parquet
    python -m recon.normalize --examples # print 10 messy before/after examples
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# --------------------------------------------------------------------------- editable word lists

#: Short forms expanded by clean_text. Edit freely: key = short form, value = full word.
ABBREVIATIONS: dict[str, str] = {
    "pvt": "private",
    "ltd": "limited",
    "trdg": "trading",
    "intl": "international",
    "co": "company",
    "corp": "corporation",
    "mfg": "manufacturing",
    "inds": "industries",
    "svcs": "services",
    "engg": "engineering",
}

#: Payment-rail and banking words removed by clean_text.
RAIL_WORDS: set[str] = {
    "neft", "rtgs", "imps", "upi", "ach", "chq", "cheque", "ref", "utr", "txn", "camt", "pacs",
    "cr", "dr", "no", "trf", "pos", "ppd", "id",
    # common UPI handle suffixes that appear as separate words
    "okaxis", "okicici", "oksbi", "okhdfcbank", "ybl", "ibl", "axl", "paytm", "apl",
}

#: Filler words that carry no name information, removed by clean_text. Edit freely.
NOISE_WORDS: set[str] = {"payment", "for", "to", "by", "from", "transfer", "towards"}

# --------------------------------------------------------------------------- dates

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}

_YEAR_FIRST = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$")
_NUMERIC_DAY_MONTH = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2}|\d{4})$")
_DAY_MONTH_NAME = re.compile(r"^(\d{1,2})[\s\-]+([a-z]{3,9})[\s\-,]+(\d{2}|\d{4})$")


def _safe_date(year: int, month: int, day: int) -> dt.date | None:
    """Build a date, or return None if it does not exist (e.g. month 13)."""
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def _full_year(year_text: str) -> int:
    """Turn a 2-digit year like '26' into 2026; leave 4-digit years as they are."""
    year = int(year_text)
    return 2000 + year if len(year_text) == 2 else year


def parse_date(value: object, dayfirst: bool = True) -> dt.date | None:
    """Parse a date written in common bank formats and return a ``datetime.date``.

    Handles ``2026-03-04``, ``04/03/2026``, ``04-03-26`` and ``04 Mar 2026``.
    Numeric dates like ``04/03/2026`` are read day-first (Indian style) unless
    ``dayfirst=False``. Impossible dates return None instead of being guessed.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.date()
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    text = str(value).strip().lower()
    if match := _YEAR_FIRST.match(text):
        year, month, day = (int(g) for g in match.groups())
        return _safe_date(year, month, day)
    if match := _NUMERIC_DAY_MONTH.match(text):
        first, second, year = match.groups()
        day, month = (first, second) if dayfirst else (second, first)
        return _safe_date(_full_year(year), int(month), int(day))
    if match := _DAY_MONTH_NAME.match(text):
        day, month_name, year = match.groups()
        month = _MONTHS.get(month_name[:3])
        return _safe_date(_full_year(year), month, int(day)) if month else None
    return None


# --------------------------------------------------------------------------- amounts

_DR_CR = re.compile(r"\b(dr|cr)\.?$|^(dr|cr)\.?\b")
_CURRENCY_MARKS = re.compile(r"₹|\binr\b|\brs\.?")
_PLAIN_NUMBER = re.compile(r"^\d+(?:\.\d+)?$")


def parse_amount(value: object) -> tuple[float | None, str | None]:
    """Parse an amount and return ``(positive float, direction)``.

    Direction is ``"debit"`` for a minus sign, brackets or ``Dr``; ``"credit"`` for
    ``Cr``; and None when the text gives no hint. Any comma grouping works, so
    ``"1,00,000.00"`` (Indian) and ``"100,000.00"`` both give 100000.0.
    Returns ``(None, None)`` if the text is not a number.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None, None
    if isinstance(value, (int, float)):
        return abs(float(value)), ("debit" if value < 0 else None)
    text = str(value).strip().lower()
    direction = None
    if match := _DR_CR.search(text):
        direction = "debit" if (match.group(1) or match.group(2)) == "dr" else "credit"
        text = _DR_CR.sub("", text).strip()
    text = _CURRENCY_MARKS.sub("", text).replace(",", "").replace(" ", "")
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative, text = True, text[1:-1]
    if text.startswith("-") or text.endswith("-"):
        negative, text = True, text.strip("-")
    text = text.lstrip("+")
    if not _PLAIN_NUMBER.match(text):
        return None, None
    if negative and direction is None:
        direction = "debit"
    return float(text), direction


# --------------------------------------------------------------------------- text and references

_UPI_HANDLE = re.compile(r"[\w.\-]+@[a-z]+")
_MS = re.compile(r"\bm/s\.?")
_INVOICE = re.compile(r"\binv(?:oice)?(?:\s*no)?[\s\-#:/.]*0*(\d+)\b", re.IGNORECASE)
_SWIFT_TYPE = re.compile(r"\b(?:mt\d{3}|camt\.?\d{3}|pacs\.?\d{3})\b")
_NOT_WORD = re.compile(r"[^a-z0-9]+")
_LONG_DIGITS = re.compile(r"\d{6,}")
_HAS_LETTER_AND_DIGIT = re.compile(r"(?=.*[a-z])(?=.*\d)")
_UTR = re.compile(r"\b(?:[A-Z]{4}[A-Z0-9]\d{11,17}|\d{12})\b")


def clean_text(text: object) -> str:
    """Lower-case a description and keep only the meaningful name words.

    Removes punctuation, payment-rail words (``RAIL_WORDS``), filler words
    (``NOISE_WORDS``), ``M/S``, UPI handles,
    invoice numbers, SWIFT message types, runs of 6+ digits and codes that mix
    letters and digits (like ``AXIS1234``), then expands short forms from
    ``ABBREVIATIONS``. Example: ``"NEFT/AXIS1234/ACME TRDG PVT/INV 0981"`` ->
    ``"acme trading private"``.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    lowered = str(text).lower()
    for pattern in (_UPI_HANDLE, _INVOICE, _SWIFT_TYPE, _MS):
        lowered = pattern.sub(" ", lowered)
    words = []
    for word in _NOT_WORD.sub(" ", lowered).split():
        if word in RAIL_WORDS or word in NOISE_WORDS or _LONG_DIGITS.search(word) or _HAS_LETTER_AND_DIGIT.match(word):
            continue
        words.append(ABBREVIATIONS.get(word, word))
    return " ".join(words)


def extract_refs(text: object) -> list[str]:
    """Pull invoice numbers and UTR-like codes out of a text, in order, without duplicates.

    ``INV-981``, ``INV 0981`` and ``inv0981`` all give ``"981"`` (leading zeros dropped).
    UTR-like codes are 4 letters + 12-18 more characters (NEFT/RTGS) or 12 digits
    (IMPS/UPI), returned in upper case.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []
    raw = str(text)
    refs = [m.group(1) for m in _INVOICE.finditer(raw)]
    refs += _UTR.findall(raw.upper())
    return list(dict.fromkeys(refs))


def to_pair_text(row: dict | pd.Series) -> str:
    """Build the one-line text the pair model will read for a bank line or ledger record.

    Example: ``"amount 45000.00 inr | debit | 2026-03-04 | acme trading private limited | refs 981"``.
    """
    amount = row.get("amount")
    currency = row.get("currency")
    amount_part = "amount unknown" if amount is None or pd.isna(amount) else f"amount {amount:.2f}"
    if isinstance(currency, str) and currency:
        amount_part += f" {currency.lower()}"
    date = row.get("date")
    date_part = "no date" if date is None or pd.isna(date) else str(date)
    direction = row.get("direction") or "unknown"
    refs = list(row.get("refs") if row.get("refs") is not None else [])
    refs_part = "refs " + (" ".join(refs) if refs else "none")
    return " | ".join([amount_part, direction, date_part, row.get("clean_text") or "", refs_part])


# --------------------------------------------------------------------------- table level

def _amount_and_direction(amount: object, old_direction: object) -> tuple[float | None, str]:
    """Parse an amount and keep the table's direction when the amount gives no hint."""
    value, direction = parse_amount(amount)
    if direction is None:
        direction = old_direction if isinstance(old_direction, str) and old_direction else "unknown"
    return value, direction


def _ledger_refs(invoice_no: object, description: object) -> list[str]:
    """References for a ledger row: a bare number in invoice_no counts as an invoice number."""
    invoice = "" if invoice_no is None or pd.isna(invoice_no) else str(invoice_no).strip()
    if invoice.isdigit():
        invoice = f"INV {invoice}"
    return extract_refs(f"{invoice} {description or ''}")


def normalize_bank(df: pd.DataFrame, out_path: Path | None = None) -> pd.DataFrame:
    """Clean a bank_lines table and optionally save it as Parquet.

    Adds ``clean_text``, ``refs`` and ``pair_text``; rewrites ``date`` (as a date),
    ``amount`` (positive) and ``direction``.
    """
    out = df.copy()
    parsed = [_amount_and_direction(a, d) for a, d in zip(out["amount"], out["direction"])]
    out["amount"] = [p[0] for p in parsed]
    out["direction"] = [p[1] for p in parsed]
    out["date"] = [parse_date(d) for d in out["date"]]
    out["clean_text"] = [clean_text(t) for t in out["description"]]
    out["refs"] = [extract_refs(f"{d or ''} {r or ''}") for d, r in zip(out["description"], out["reference"])]
    out["pair_text"] = [to_pair_text(row) for _, row in out.iterrows()]
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
    return out


def normalize_ledger(df: pd.DataFrame, out_path: Path | None = None) -> pd.DataFrame:
    """Clean a ledger table and optionally save it as Parquet.

    ``clean_text`` comes from counterparty + description; ``refs`` from invoice_no + description.
    """
    out = df.copy()
    parsed = [_amount_and_direction(a, d) for a, d in zip(out["amount"], out["direction"])]
    out["amount"] = [p[0] for p in parsed]
    out["direction"] = [p[1] for p in parsed]
    out["date"] = [parse_date(d) for d in out["date"]]
    out["clean_text"] = [clean_text(f"{c or ''} {d or ''}") for c, d in zip(out["counterparty"], out["description"])]
    out["refs"] = [_ledger_refs(i, d) for i, d in zip(out["invoice_no"], out["description"])]
    out["pair_text"] = [to_pair_text(row) for _, row in out.iterrows()]
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
    return out


def build_processed(interim_dir: Path = INTERIM_DIR, processed_dir: Path = PROCESSED_DIR) -> dict[str, Path]:
    """Read the interim tables, normalise both, and write ``bank_clean`` / ``ledger_clean`` Parquet files."""
    paths = {"bank_clean": processed_dir / "bank_clean.parquet", "ledger_clean": processed_dir / "ledger_clean.parquet"}
    normalize_bank(pd.read_parquet(interim_dir / "bank_lines.parquet"), paths["bank_clean"])
    normalize_ledger(pd.read_parquet(interim_dir / "ledger.parquet"), paths["ledger_clean"])
    return paths


# --------------------------------------------------------------------------- examples

#: Synthetic messy bank lines used for the by-eye check (no real data).
MESSY_EXAMPLES: list[tuple[str, str, str]] = [
    ("NEFT/AXIS1234/ACME TRDG PVT/INV 0981", "1,00,000.00 Dr", "04/03/2026"),
    ("UPI/9876543210@okaxis/RAJ KUMAR", "-450.00", "04-03-26"),
    ("RTGS-HDFCR52026030412345678-SHREE BALAJI INTL LTD", "12,50,000.00", "04 Mar 2026"),
    ("IMPS/412345678901/Sharma & Sons Co./inv0981", "45000 Cr", "2026-03-04"),
    ("CHQ NO 004512 KRISHNA ENGG WORKS PVT. LTD.", "₹ 2,35,000", "31/12/2025"),
    ("NEFT CR-SBIN0001234-GLOBAL TECH SVCS PVT LTD-INV-2231", "75,000.00 CR", "01-04-26"),
    ("ACH D- TATA CAPITAL LTD-000000123456789", "(15,250.50)", "15 Jan 2026"),
    ("UPI/CR/603412345678/PRIYA S/okicici/Payment for invoice no 77", "1500", "05/03/2026"),
    ("TRF TO M/S. NEW INDIA MFG CO. REF: UTR SBINN52026030498765", "3,00,000.00 Dr.", "2026/03/06"),
    ("POS 4567XXXXXXXX1234 BIG BAZAAR MUMBAI", "2,345.67-", "07 Mar 26"),
]


def before_after_examples(examples: list[tuple[str, str, str]] = MESSY_EXAMPLES) -> str:
    """Return a readable before/after listing for messy example lines."""
    blocks = []
    for i, (description, amount, date) in enumerate(examples, start=1):
        value, direction = parse_amount(amount)
        row = {"amount": value, "currency": "INR", "direction": direction, "date": parse_date(date),
               "clean_text": clean_text(description), "refs": extract_refs(description)}
        blocks.append(
            f"{i:>2}. BEFORE  {description!r} | {amount!r} | {date!r}\n"
            f"    AFTER   {to_pair_text(row)}"
        )
    return "\n".join(blocks)


def main(argv: list[str] | None = None) -> None:
    """Command line: build processed tables, or print the before/after examples."""
    parser = argparse.ArgumentParser(description="Normalise bank and ledger tables.")
    parser.add_argument("--examples", action="store_true", help="print 10 before/after examples")
    args = parser.parse_args(argv)
    if args.examples:
        print(before_after_examples())
        return
    for name, path in build_processed().items():
        rows = len(pd.read_parquet(path))
        print(f"wrote {name}: {rows:,} rows -> {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
