"""Download public datasets, convert recon-eval to the common schema, and print summaries.

Run from the project root:
    python -m recon.io --download   # fetch the 3 Hugging Face datasets into data/raw/
    python -m recon.io --convert    # build data/interim/ tables from recon-eval
    python -m recon.io --summary    # print row counts, columns and samples
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

DATASETS: dict[str, str] = {
    "recon_eval": "caiotheodoro/recon-eval",
    "samyx_structured_1k": "bluecopa/samyx-structured-1k",
    "us_bank_txn_categories": "DoDataThings/us-bank-transaction-categories",
}

BANK_COLUMNS = ["txn_id", "date", "amount", "direction", "currency", "description", "reference"]
LEDGER_COLUMNS = [
    "entry_id", "date", "amount", "direction", "currency",
    "counterparty", "description", "invoice_no",
]
GOLD_COLUMNS = ["txn_id", "entry_id", "label", "exception_type", "split"]


# --------------------------------------------------------------------------- download

def download_dataset(hf_name: str, local_name: str, raw_dir: Path = RAW_DIR) -> list[Path]:
    """Download every split of a Hugging Face dataset and save each as Parquet.

    Files are written to ``raw_dir/<local_name>/<split>.parquet`` and never edited later.
    A Hugging Face token is optional; if needed it is read from the HF_TOKEN
    environment variable by the datasets library, never from a file.

    Returns the list of written file paths.
    """
    from datasets import load_dataset  # imported here so tests don't need network

    out_dir = raw_dir / local_name
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dict = load_dataset(hf_name)
    written: list[Path] = []
    for split, split_ds in dataset_dict.items():
        path = out_dir / f"{split}.parquet"
        split_ds.to_parquet(str(path))
        written.append(path)
        print(f"saved {hf_name} [{split}] {len(split_ds):,} rows -> {path.relative_to(PROJECT_ROOT)}")
    return written


def download_all(raw_dir: Path = RAW_DIR) -> None:
    """Download all datasets listed in ``DATASETS`` into ``raw_dir``."""
    for local_name, hf_name in DATASETS.items():
        download_dataset(hf_name, local_name, raw_dir)


# --------------------------------------------------------------------------- field cleaning

def parse_amount(value: object) -> float | None:
    """Turn an amount like ``"139225.84"`` into a positive float.

    Returns None when the value is missing or is not a number.
    """
    if value is None:
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except ValueError:
        return None
    if number != number:  # NaN check
        return None
    return abs(number)


_SAFE_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S")


def parse_date(value: object) -> str | None:
    """Return a date as ``YYYY-MM-DD`` text, or None if it is missing or unsafe to read.

    Only year-first formats are accepted. Day/month-first text like ``07-08-2026``
    is ambiguous (July 8 or August 7?), so it is left empty instead of guessed.
    """
    if value is None:
        return None
    if isinstance(value, pd.Timestamp) or hasattr(value, "strftime"):
        if pd.isna(value):
            return None
        return value.strftime("%Y-%m-%d")
    text = str(value).strip()
    for fmt in _SAFE_DATE_FORMATS:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        if not pd.isna(parsed):
            return parsed.strftime("%Y-%m-%d")
    return None


def _join_text(*parts: object) -> str:
    """Join the non-empty parts with single spaces."""
    return " ".join(str(p).strip() for p in parts if p is not None and str(p).strip())


# --------------------------------------------------------------------------- converter

def statement_to_bank_line(statement: dict, txn_id: str) -> dict:
    """Map one recon-eval ``statement`` dict to a bank line in the common schema."""
    return {
        "txn_id": txn_id,
        "date": parse_date(statement.get("value_date")),
        "amount": parse_amount(statement.get("amount")),
        "direction": "unknown",  # recon-eval has no debit/credit field
        "currency": statement.get("ccy"),
        "description": _join_text(
            statement.get("message_type"), statement.get("beneficiary"), statement.get("counterparty")
        ),
        "reference": statement.get("ref"),
    }


def ledger_to_record(ledger: dict, entry_id: str) -> dict:
    """Map one recon-eval ``ledger`` dict to a ledger record in the common schema."""
    return {
        "entry_id": entry_id,
        "date": parse_date(ledger.get("value_date")),
        "amount": parse_amount(ledger.get("amount")),
        "direction": "unknown",
        "currency": ledger.get("ccy"),
        "counterparty": ledger.get("beneficiary"),
        "description": _join_text(ledger.get("message_type"), ledger.get("counterparty")),
        "invoice_no": ledger.get("ref"),
    }


def convert_recon_eval(raw: pd.DataFrame, split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert one raw recon-eval split into (bank_lines, ledger, gold_matches).

    Ids include the split name because the same task_id appears in train and eval.
    A row whose statement is missing produces a ledger record but no bank line
    and no gold pair.
    """
    bank_rows, ledger_rows, gold_rows = [], [], []
    for row in raw.itertuples(index=False):
        txn_id = f"B-{split}-{row.task_id}"
        entry_id = f"L-{split}-{row.task_id}"
        ledger_rows.append(ledger_to_record(row.ledger, entry_id))
        if row.statement is None:
            continue
        bank_rows.append(statement_to_bank_line(row.statement, txn_id))
        expected = row.expected or {}
        gold_rows.append({
            "txn_id": txn_id,
            "entry_id": entry_id,
            "label": int(expected.get("verdict") == "MATCH"),
            "exception_type": expected.get("exception_type"),
            "split": split,
        })
    return (
        pd.DataFrame(bank_rows, columns=BANK_COLUMNS),
        pd.DataFrame(ledger_rows, columns=LEDGER_COLUMNS),
        pd.DataFrame(gold_rows, columns=GOLD_COLUMNS),
    )


def build_interim(raw_dir: Path = RAW_DIR, interim_dir: Path = INTERIM_DIR) -> dict[str, Path]:
    """Convert all recon-eval splits and write the three Parquet tables to ``interim_dir``."""
    parts: dict[str, list[pd.DataFrame]] = {"bank_lines": [], "ledger": [], "gold_matches": []}
    for path in sorted((raw_dir / "recon_eval").glob("*.parquet")):
        bank, ledger, gold = convert_recon_eval(pd.read_parquet(path), split=path.stem)
        parts["bank_lines"].append(bank)
        parts["ledger"].append(ledger)
        parts["gold_matches"].append(gold)
    if not parts["ledger"]:
        raise FileNotFoundError(f"No recon-eval files in {raw_dir / 'recon_eval'}. Run --download first.")
    interim_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, frames in parts.items():
        out = interim_dir / f"{name}.parquet"
        pd.concat(frames, ignore_index=True).to_parquet(out, index=False)
        written[name] = out
    return written


# --------------------------------------------------------------------------- summary

def summarize(interim_dir: Path = INTERIM_DIR, n_samples: int = 3) -> str:
    """Return a text summary of the interim tables: counts, columns, samples, label balance."""
    lines: list[str] = []
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 40):
        for name in ("bank_lines", "ledger", "gold_matches"):
            path = interim_dir / f"{name}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing. Run `python -m recon.io --convert` first.")
            df = pd.read_parquet(path)
            lines.append(f"=== {name}: {len(df):,} rows")
            lines.append(f"columns: {', '.join(df.columns)}")
            lines.append(df.head(n_samples).to_string(index=False))
            lines.append("")
        gold = pd.read_parquet(interim_dir / "gold_matches.parquet")
        n_match = int(gold["label"].sum())
        lines.append(f"gold pairs: MATCH = {n_match:,}, not MATCH = {len(gold) - n_match:,}")
        by_split = gold.groupby("split")["label"].agg(match="sum", total="count")
        lines.append(by_split.to_string())
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``python -m recon.io [--download] [--convert] [--summary]``."""
    parser = argparse.ArgumentParser(description="Download, convert and summarise datasets.")
    parser.add_argument("--download", action="store_true", help="download raw datasets")
    parser.add_argument("--convert", action="store_true", help="build data/interim tables")
    parser.add_argument("--summary", action="store_true", help="print a summary of the tables")
    args = parser.parse_args(argv)
    if not (args.download or args.convert or args.summary):
        parser.print_help()
        return
    if args.download:
        download_all()
    if args.convert:
        for name, path in build_interim().items():
            print(f"wrote {name} -> {path.relative_to(PROJECT_ROOT)}")
    if args.summary:
        print(summarize())


if __name__ == "__main__":
    main()
