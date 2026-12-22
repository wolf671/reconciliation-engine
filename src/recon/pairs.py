"""Build labelled (bank_text, ledger_text, label) pairs for training the pair scorer.

Sources:
    recon_eval  - recon-eval gold pairs (MATCH = 1, every exception = 0) + hard negatives
    samyx       - bluecopa/samyx-structured-1k (exact_match = 1, non_match = 0, similarity dropped)
    synthetic   - generated Indian-style transactions with messy bank lines + hard negatives

Run from the project root:
    python -m recon.pairs --build          # writes data/processed/pairs_{train,val,test}.parquet
    python -m recon.pairs --export-check   # writes data/interim/to_check.csv (200 synthetic pairs)
    python -m recon.pairs --read-check     # reports how often you agree with the generated labels
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import random
import re
from pathlib import Path

import pandas as pd

from recon.candidates import find_candidates
from recon.normalize import normalize_bank, normalize_ledger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PAIR_COLUMNS = ["pair_id", "group_id", "source", "kind", "bank_text", "ledger_text", "label"]


def _pairs_frame(rows: list[dict]) -> pd.DataFrame:
    """Make a pairs DataFrame with the standard columns."""
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def _amount_word(diff_pct: float, diff_abs: float) -> str:
    """A plain word for how close two amounts are."""
    if diff_abs <= 0.01:
        return "same"
    if diff_pct <= 0.5:
        return "very close"
    if diff_pct <= 2.0:
        return "close"
    return "different"


def pair_hints(bank_row: dict | pd.Series, ledger_row: dict | pd.Series) -> str:
    """Numbers the model cannot reliably compute from text, written as text.

    Example: ``"amount diff 0.26% (very close) | days apart 0 | name similarity 100"``.
    """
    from rapidfuzz import fuzz

    a, b = bank_row.get("amount"), ledger_row.get("amount")
    if a is None or b is None or pd.isna(a) or pd.isna(b) or max(a, b) <= 0:
        amount_part = "amount diff unknown"
    else:
        diff_abs = abs(a - b)
        diff_pct = 100 * diff_abs / max(a, b)
        amount_part = f"amount diff {diff_pct:.2f}% ({_amount_word(diff_pct, diff_abs)})"
    d1, d2 = pd.to_datetime(bank_row.get("date"), errors="coerce"), pd.to_datetime(ledger_row.get("date"), errors="coerce")
    days_part = "days apart unknown" if pd.isna(d1) or pd.isna(d2) else f"days apart {abs((d1 - d2).days)}"
    n1, n2 = bank_row.get("clean_text") or "", ledger_row.get("clean_text") or ""
    name = int(round(fuzz.token_set_ratio(n1, n2))) if n1 and n2 else 0
    return f"{amount_part} | {days_part} | name similarity {name}"


def hinted_bank_text(bank_row: dict | pd.Series, ledger_row: dict | pd.Series) -> str:
    """The first text the model reads: hints, then ``||``, then the bank line's pair_text."""
    return f"{pair_hints(bank_row, ledger_row)} || {bank_row['pair_text']}"


def hard_negatives(bank: pd.DataFrame, ledger: pd.DataFrame, positives: pd.DataFrame,
                   rng: random.Random, k_min: int = 3, k_max: int = 5,
                   fallback: bool = True, bank_split: dict[str, str] | None = None,
                   ledger_split: dict[str, str] | None = None) -> pd.DataFrame:
    """Pick ``k_min``-``k_max`` wrong ledger records per positive pair from the candidate generator.

    A bank line with 3 true partners gets 3x as many negatives; a line with none
    (bank-only) still gets ``k_min``-``k_max``.

    First uses Phase 3 candidates (amount within 1.00 or 2%, dates within 7 days).
    If ``fallback`` is True and fewer than wanted are found, a wider search
    (within 10%, 15 days) fills the gap. True partners are never used.
    If ``bank_split`` and ``ledger_split`` are given, a negative must come from a ledger
    record in the same split as the bank line, so no ledger text leaks across splits.
    Returns rows (txn_id, entry_id) for the negatives.
    """
    true_pairs = set(zip(positives["txn_id"], positives["entry_id"]))

    def grouped(cands: pd.DataFrame) -> dict[str, list[str]]:
        if bank_split is not None and ledger_split is not None:
            same = [bank_split.get(t) == ledger_split.get(e) for t, e in zip(cands["txn_id"], cands["entry_id"])]
            cands = cands[same]
        return cands.groupby("txn_id")["entry_id"].apply(list).to_dict()

    by_line = grouped(find_candidates(bank, ledger, amount_tol=1.0, date_window=7, near_pct=0.02))
    wide = grouped(find_candidates(bank, ledger, amount_tol=1.0, date_window=15, near_pct=0.10)) if fallback else {}
    n_pos = positives.groupby("txn_id").size().to_dict()
    rows = []
    for txn_id in bank["txn_id"]:
        want = rng.randint(k_min, k_max) * max(1, n_pos.get(txn_id, 0))
        picked = [e for e in by_line.get(txn_id, []) if (txn_id, e) not in true_pairs]
        rng.shuffle(picked)
        picked = picked[:want]
        if len(picked) < want and fallback:
            extra = [e for e in wide.get(txn_id, []) if (txn_id, e) not in true_pairs and e not in picked]
            rng.shuffle(extra)
            picked += extra[: want - len(picked)]
        rows += [{"txn_id": txn_id, "entry_id": e} for e in picked]
    return pd.DataFrame(rows, columns=["txn_id", "entry_id"])


def _linked_pairs(bank: pd.DataFrame, ledger: pd.DataFrame, links: pd.DataFrame, source: str,
                  group_of: dict[str, str]) -> list[dict]:
    """Turn (txn_id, entry_id, label, kind) links into pair rows.

    The bank side is ``hints || pair_text`` (see ``hinted_bank_text``); the ledger side is its pair_text.
    """
    b_rows = bank.set_index("txn_id", drop=False)
    l_rows = ledger.set_index("entry_id", drop=False)
    return [{"pair_id": f"{source}:{r.txn_id}:{r.entry_id}", "group_id": group_of[r.txn_id], "source": source,
             "kind": r.kind, "bank_text": hinted_bank_text(b_rows.loc[r.txn_id], l_rows.loc[r.entry_id]),
             "ledger_text": l_rows.at[r.entry_id, "pair_text"], "label": int(r.label)}
            for r in links.itertuples()]


# --------------------------------------------------------------------------- recon-eval

def from_recon_eval(interim_dir: Path = INTERIM_DIR, seed: int = 42) -> pd.DataFrame:
    """Pairs from recon-eval: gold MATCH = 1, every exception = 0, plus hard negatives.

    Hard negatives come from candidates inside the same recon-eval split only (0-5 per
    line, no forced fill). ``group_id`` is the bank line id, which carries the split name.
    """
    rng = random.Random(seed)
    bank = normalize_bank(pd.read_parquet(interim_dir / "bank_lines.parquet"))
    ledger = normalize_ledger(pd.read_parquet(interim_dir / "ledger.parquet"))
    gold = pd.read_parquet(interim_dir / "gold_matches.parquet")
    frames = []
    for split in sorted(gold["split"].unique()):
        g = gold[gold["split"] == split]
        b = bank[bank["txn_id"].str.startswith(f"B-{split}-")]
        led = ledger[ledger["entry_id"].str.startswith(f"L-{split}-")]
        links = g.assign(kind=["positive" if x == 1 else "exception" for x in g["label"]])[
            ["txn_id", "entry_id", "label", "kind"]]
        bank_split = {t: split_of_group(t, "recon_eval") for t in b["txn_id"]}
        ledger_split = {e: split_of_group("B-" + e[2:], "recon_eval") for e in led["entry_id"]}
        negs = hard_negatives(b, led, g, rng, k_min=0, k_max=5, fallback=False,
                              bank_split=bank_split, ledger_split=ledger_split)
        negs = negs.assign(label=0, kind="hard_negative")
        all_links = pd.concat([links, negs], ignore_index=True)
        frames.append(_pairs_frame(_linked_pairs(b, led, all_links, "recon_eval", {t: t for t in b["txn_id"]})))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- samyx

_SAMYX_FIELD = re.compile(r"^<[^>]*>:([^:]+):(.*)$")


def samyx_fields_to_text(fields: list[str]) -> str:
    """Turn ``['<TXT>:settle_dt:2025-02-01', ...]`` into ``'settle dt 2025-02-01 | ...'``."""
    parts = []
    for field in fields:
        match = _SAMYX_FIELD.match(str(field))
        name, value = (match.group(1), match.group(2)) if match else ("", str(field))
        parts.append(f"{name.replace('_', ' ')} {value}".strip())
    return " | ".join(parts)


def from_samyx(raw_path: Path = RAW_DIR / "samyx_structured_1k" / "train.parquet",
               verbose: bool = True) -> pd.DataFrame:
    """Pairs from Samyx: exact_match = 1, non_match = 0; "similarity" rows are dropped."""
    raw = pd.read_parquet(raw_path)
    keep = raw[raw["record_label"].isin(["exact_match", "non_match"])]
    if verbose:
        print(f"samyx: kept {len(keep):,} rows, dropped {len(raw) - len(keep):,} 'similarity' rows")
    rows = []
    for i, r in keep.iterrows():
        label = int(r["record_label"] == "exact_match")
        rows.append({"pair_id": f"samyx:{i}", "group_id": f"samyx-{i}", "source": "samyx",
                     "kind": "positive" if label else "negative",
                     "bank_text": samyx_fields_to_text(list(r["left_fields"])),
                     "ledger_text": samyx_fields_to_text(list(r["right_fields"])), "label": label})
    return _pairs_frame(rows)


# --------------------------------------------------------------------------- synthetic

_PREFIXES = ["Shree", "Sri", "Om", "Balaji", "Krishna", "Ganesh", "Laxmi", "Sai", "Bharat", "Hindustan",
             "Global", "Apex", "Sunrise", "Royal", "National", "Metro", "Prime", "Unique", "Star", "Classic",
             "Vijay", "Mahalaxmi", "Annapurna", "Kaveri", "Narmada", "Everest", "Tirupati", "Siddhi"]
_CORES = ["Traders", "Enterprises", "Textiles", "Steel", "Pharma", "Agro", "Logistics", "Electricals",
          "Builders", "Chemicals", "Foods", "Plastics", "Motors", "Infotech", "Exports", "Packaging",
          "Trading", "Engineering Works", "Industries", "Services", "Manufacturing", "Distributors"]
_SUFFIXES = ["Pvt Ltd", "Private Limited", "LLP", "& Co", "Ltd", "Limited", ""]
_FIRST = ["Raj", "Priya", "Amit", "Sunita", "Rahul", "Anjali", "Vikram", "Neha", "Suresh", "Kavita",
          "Arjun", "Pooja", "Manoj", "Deepa", "Ravi", "Meena", "Sanjay", "Lakshmi", "Karthik", "Divya"]
_LAST = ["Kumar", "Sharma", "Patel", "Iyer", "Reddy", "Gupta", "Singh", "Nair", "Joshi", "Mehta",
         "Rao", "Das", "Verma", "Pillai", "Shah", "Agarwal", "Menon", "Chopra", "Bose", "Kulkarni"]
_BANKS = ["HDFC", "ICIC", "SBIN", "UTIB", "KKBK", "PUNB", "BARB", "CNRB", "YESB", "IDIB"]
_UPI_HANDLES = ["okaxis", "okicici", "oksbi", "okhdfcbank", "ybl", "paytm", "ibl"]
_BANK_ONLY_INDIAN = ["SMS CHARGES", "NEFT CHG", "INT.PD", "CASH HANDLING CHGS", "GST ON CHARGES",
                     "DEBIT CARD ANNUAL FEE", "MIN BAL CHARGES", "INTEREST CREDIT", "CHQ BOOK CHARGES",
                     "IMPS CHG INCL GST"]
_BANK_ONLY_FALLBACK = ["FOREIGN TRANSACTION FEE", "INTEREST PAYMENT", "MONTHLY SERVICE FEE",
                       "OVERDRAFT FEE", "WIRE TRANSFER FEE", "INTEREST EARNED"]


def indian_amount(value: float) -> str:
    """Format a number with Indian digit grouping: 1234567.5 -> '12,34,567.50'."""
    whole, frac = f"{value:.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = ",".join([head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1])
        whole = f"{head},{tail}"
    return f"{whole}.{frac}"


def _make_counterparties(rng: random.Random, n: int) -> list[str]:
    """A pool of Indian company and person names (about 70% companies)."""
    names: set[str] = set()
    while len(names) < n:
        if rng.random() < 0.7:
            name = f"{rng.choice(_PREFIXES)} {rng.choice(_CORES)} {rng.choice(_SUFFIXES)}".strip()
        else:
            name = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
        names.add(name)
    return sorted(names)


def _random_amount(rng: random.Random) -> float:
    """An INR amount between about 500 and 50 lakh, sometimes a round number."""
    value = 10 ** rng.uniform(2.7, 6.7)
    return float(round(value, -2)) if rng.random() < 0.3 else round(value, 2)


def _random_date(rng: random.Random) -> dt.date:
    """A date in 2025-2026."""
    return dt.date(2025, 1, 1) + dt.timedelta(days=rng.randint(0, 729))


def _bank_invoice(rng: random.Random, invoice: str) -> str:
    """How a bank line shows the invoice: 70% readable, 30% dropped or mangled."""
    number = invoice.split("-")[1]
    r = rng.random()
    if r < 0.15:
        return ""                                        # dropped
    if r < 0.30:
        digits = list(number)
        i = rng.randrange(len(digits))
        digits[i] = str((int(digits[i]) + rng.randint(1, 9)) % 10)
        return rng.choice(["INV ", "IN", "INVC"]) + "".join(digits)  # mangled
    return rng.choice(["INV ", "INV-", "inv", "INV/", "INV NO "]) + rng.choice([number, number.zfill(5)])


def _messy_bank_description(rng: random.Random, name: str, amount: float, invoice: str,
                            us_style: list[str]) -> str:
    """A messy bank description: rail prefix, codes, upper-case name cut to 10-20 chars."""
    short = name.upper()[: rng.randint(10, 20)].strip()
    inv = _bank_invoice(rng, invoice)
    digits12 = "".join(rng.choice("0123456789") for _ in range(12))
    bank = rng.choice(_BANKS)
    rails = ["NEFT", "IMPS"] + (["UPI"] if amount <= 100000 else []) + (["RTGS"] if amount >= 200000 else [])
    rail = rng.choice(rails)
    if rng.random() < 0.08 and us_style:                 # US-style ACH description
        return f"ACH CR {short} PPD ID: {digits12[:9]} {inv}".strip()
    if rail == "NEFT":
        parts = ["NEFT", f"{bank}N{digits12[:11]}", short, inv]
    elif rail == "RTGS":
        parts = ["RTGS", f"{bank}R{digits12}{digits12[:5]}", short, inv]
    elif rail == "UPI":
        parts = ["UPI", digits12, short, f"{digits12[:10]}@{rng.choice(_UPI_HANDLES)}", inv]
    else:
        parts = ["IMPS", digits12, short, inv]
    return "/".join(p for p in parts if p)


def _bank_amount_text(rng: random.Random, amount: float, direction: str) -> str:
    """The bank amount as text in a random Indian style (with Dr/Cr sometimes)."""
    text = indian_amount(amount) if rng.random() < 0.7 else f"{amount:.2f}"
    if rng.random() < 0.4:
        text += " Cr" if direction == "credit" else " Dr"
    return text


def make_synthetic(n: int = 3000, seed: int = 42, us_descriptions: list[str] | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate ``n`` synthetic cases as (bank lines, ledger records, links).

    Case mix: 10% split payment (2 bank lines, 1 invoice), 5% three invoices in one
    deposit, 5% deduction (bank fee or TDS), 5% bank-only line (charges, interest),
    the rest one-to-one. Decoy ledger records (same amount with another party, or the
    same party with a near amount) are added so hard negatives exist.

    ``links`` has columns txn_id, entry_id, label (always 1), kind, case_id.
    Tables use the common schema (raw messy values; run normalize_* to clean).
    """
    rng = random.Random(seed)
    us_style = [d.upper() for d in (us_descriptions or _BANK_ONLY_FALLBACK)]
    parties = _make_counterparties(rng, max(50, n // 10))
    bank_rows, ledger_rows, links = [], [], []
    inv_counter = iter(rng.sample(range(100, 999999), n * 10 + 100))

    def add_ledger(case_id: str, name: str, amount: float, date: dt.date, direction: str) -> tuple[str, str]:
        entry_id = f"SL-{len(ledger_rows):06d}"
        invoice = f"INV-{next(inv_counter)}"
        ledger_rows.append({"entry_id": entry_id, "date": date.isoformat(), "amount": round(amount, 2),
                            "direction": direction, "currency": "INR", "counterparty": name,
                            "description": rng.choice(["Sales invoice", "Service invoice", "Receipt"]
                                                      if direction == "credit" else
                                                      ["Purchase bill", "Vendor bill", "Expense voucher"]),
                            "invoice_no": invoice, "case_id": case_id})
        return entry_id, invoice

    def add_bank(case_id: str, description: str, amount: float, date: dt.date, direction: str) -> str:
        txn_id = f"SB-{len(bank_rows):06d}"
        bank_rows.append({"txn_id": txn_id, "date": date.strftime(rng.choice(["%d/%m/%Y", "%Y-%m-%d", "%d %b %Y"])),
                          "amount": _bank_amount_text(rng, amount, direction), "direction": direction,
                          "currency": "INR", "description": description, "reference": None,
                          "case_id": case_id})
        return txn_id

    def shift(date: dt.date, lo: int = 0, hi: int = 5) -> dt.date:
        return date + dt.timedelta(days=rng.randint(lo, hi))

    for i in range(n):
        case_id = f"case-{i:05d}"
        r = rng.random()
        kind = ("split" if r < 0.10 else "multi3" if r < 0.15 else "deduction" if r < 0.20
                else "bank_only" if r < 0.25 else "normal")
        direction = "credit" if rng.random() < 0.7 else "debit"
        name, amount, date = rng.choice(parties), _random_amount(rng), _random_date(rng)

        if kind == "bank_only":
            desc = rng.choice(_BANK_ONLY_INDIAN + us_style)
            small = round(rng.uniform(10, 5000), 2)
            add_bank(case_id, desc, small, date, rng.choice(["credit", "debit"]))
            continue
        if kind == "multi3":
            entries = [add_ledger(case_id, name, a, date - dt.timedelta(days=rng.randint(0, 25)), direction)
                       for a in (_random_amount(rng) / 3 for _ in range(3))]
            total = sum(ledger_rows[int(e[0][3:])]["amount"] for e in entries)
            desc = _messy_bank_description(rng, name, total, entries[0][1], us_style)
            txn = add_bank(case_id, desc, total, shift(date), direction)
            links += [(txn, e[0], kind, case_id) for e in entries]
        else:
            entry_id, invoice = add_ledger(case_id, name, amount, date, direction)
            if kind == "split":
                first = round(amount * rng.uniform(0.3, 0.7), 2)
                for part, d in ((first, shift(date)), (round(amount - first, 2), shift(date, 3, 15))):
                    txn = add_bank(case_id, _messy_bank_description(rng, name, part, invoice, us_style), part, d, direction)
                    links.append((txn, entry_id, kind, case_id))
            else:
                paid = amount
                if kind == "deduction":
                    cut = (round(amount * rng.choice([0.01, 0.02, 0.10]), 2) if rng.random() < 0.6
                           else round(rng.uniform(10, 500), 2))
                    paid = round(amount - cut, 2)
                txn = add_bank(case_id, _messy_bank_description(rng, name, paid, invoice, us_style), paid,
                               shift(date), direction)
                links.append((txn, entry_id, kind, case_id))

        # decoys: look-alike ledger records with no bank partner
        for _ in range(rng.randint(3, 6)):
            other = rng.choice([p for p in parties if p != name][:200])
            style = rng.random()
            if style < 0.4:      # same amount, another party, close date
                add_ledger(case_id, other, amount, shift(date, -6, 6), direction)
            elif style < 0.8:    # same party, near amount, another invoice
                add_ledger(case_id, name, amount * rng.uniform(0.98, 1.02), shift(date, -6, 6), direction)
            else:                # another party, near amount
                add_ledger(case_id, other, amount * rng.uniform(0.98, 1.02), shift(date, -6, 6), direction)

    links_df = pd.DataFrame(links, columns=["txn_id", "entry_id", "kind", "case_id"]).assign(label=1)
    return pd.DataFrame(bank_rows), pd.DataFrame(ledger_rows), links_df


def from_synthetic(n: int = 3000, seed: int = 42, us_descriptions: list[str] | None = None) -> pd.DataFrame:
    """Synthetic pairs: every true link = 1, plus 3-5 hard negatives per positive pair.

    Negatives only come from ledger records of cases in the same split.

    ``group_id`` is the case id, so both halves of a split payment stay in one split.
    """
    rng = random.Random(seed + 1)
    bank_raw, ledger_raw, links = make_synthetic(n, seed, us_descriptions)
    bank = normalize_bank(bank_raw)
    ledger = normalize_ledger(ledger_raw)
    group_of = dict(zip(bank_raw["txn_id"], "syn-" + bank_raw["case_id"]))
    bank_split = {t: split_of_group(g, "synthetic") for t, g in group_of.items()}
    ledger_split = {e: split_of_group("syn-" + c, "synthetic") for e, c in zip(ledger_raw["entry_id"], ledger_raw["case_id"])}
    negs = hard_negatives(bank, ledger, links, rng, bank_split=bank_split, ledger_split=ledger_split)
    negs = negs.assign(label=0, kind="hard_negative")
    all_links = pd.concat([links[["txn_id", "entry_id", "label", "kind"]], negs], ignore_index=True)
    return _pairs_frame(_linked_pairs(bank, ledger, all_links, "synthetic", group_of))


def load_us_descriptions(raw_dir: Path = RAW_DIR) -> list[str]:
    """Fee and interest descriptions from the US bank dataset, used for bank-only lines."""
    path = raw_dir / "us_bank_txn_categories" / "train.parquet"
    if not path.exists():
        return _BANK_ONLY_FALLBACK
    df = pd.read_parquet(path)
    mask = df["category"].eq("Fees") | df["description"].str.contains("interest", case=False)
    return sorted(df.loc[mask, "description"].drop_duplicates().tolist())


# --------------------------------------------------------------------------- combine and split

def drop_duplicates_and_conflicts(pairs: pd.DataFrame) -> pd.DataFrame:
    """Remove repeated (bank_text, ledger_text) pairs; drop a pair entirely if it has both labels."""
    labels = pairs.groupby(["bank_text", "ledger_text"])["label"].nunique()
    conflicts = set(labels[labels > 1].index)
    keep = [(b, l) not in conflicts for b, l in zip(pairs["bank_text"], pairs["ledger_text"])]
    return pairs[keep].drop_duplicates(subset=["bank_text", "ledger_text"]).reset_index(drop=True)


def split_of_group(group_id: str, source: str, ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)) -> str:
    """Decide a group's split from a hash of its id, so it is the same every run.

    recon-eval: its eval lines always go to test; its train lines go to train/val in
    the ratio 70:15. Other sources: 70/15/15. Because the answer only depends on the id,
    the split is known before hard negatives are chosen.
    """
    frac = int(hashlib.md5(group_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if source == "recon_eval":
        if group_id.startswith("B-eval-"):
            return "test"
        return "train" if frac < ratios[0] / (ratios[0] + ratios[1]) else "val"
    if frac < ratios[0]:
        return "train"
    return "val" if frac < ratios[0] + ratios[1] else "test"


def assign_splits(pairs: pd.DataFrame) -> pd.Series:
    """Give each pair the split of its ``group_id`` (a group never appears in two splits)."""
    return pd.Series([split_of_group(g, s) for g, s in zip(pairs["group_id"], pairs["source"])],
                     index=pairs.index)


def build_dataset(n_synthetic: int = 3000, seed: int = 42, processed_dir: Path = PROCESSED_DIR,
                  verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Combine all sources, de-duplicate, split by group and save pairs_{train,val,test}.parquet."""
    parts = [from_recon_eval(seed=seed), from_samyx(verbose=verbose),
             from_synthetic(n_synthetic, seed, load_us_descriptions())]
    pairs = drop_duplicates_and_conflicts(pd.concat(parts, ignore_index=True))
    pairs["split"] = assign_splits(pairs)
    processed_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for split in ("train", "val", "test"):
        df = pairs[pairs["split"] == split].reset_index(drop=True)
        df.to_parquet(processed_dir / f"pairs_{split}.parquet", index=False)
        out[split] = df
    if verbose:
        print(describe_dataset(out))
    return out


def describe_dataset(splits: dict[str, pd.DataFrame], n_examples: int = 5, seed: int = 0) -> str:
    """Counts per split and source, positive share, and example positive / hard negative pairs."""
    lines = []
    for name, df in splits.items():
        share = df["label"].mean() if len(df) else 0
        lines.append(f"{name:<5} {len(df):>6,} pairs | positives {int(df['label'].sum()):>5,} ({share:.1%},"
                     f" 1 in {1 / share:.1f}) | groups {df['group_id'].nunique():,}")
    allp = pd.concat(splits.values(), ignore_index=True)
    lines += ["", "by source (pairs / positive share):"]
    for src, g in allp.groupby("source"):
        lines.append(f"  {src:<11} {len(g):>6,} / {g['label'].mean():.1%}")
    syn = allp[allp["source"] == "synthetic"]
    for title, sel in (("positive", syn["label"] == 1), ("hard negative", syn["kind"] == "hard_negative")):
        lines += ["", f"{n_examples} synthetic {title} examples:"]
        for r in syn[sel].sample(min(n_examples, int(sel.sum())), random_state=seed).itertuples():
            lines += [f"  bank:   {r.bank_text}", f"  ledger: {r.ledger_text}", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- labelling helper

def export_to_check(pairs: pd.DataFrame, path: Path = INTERIM_DIR / "to_check.csv", n: int = 200,
                    seed: int = 7) -> Path:
    """Write ``n`` random synthetic pairs to a CSV with an empty ``my_label`` column to fill in (1 or 0)."""
    syn = pairs[pairs["source"] == "synthetic"]
    sample = syn.sample(min(n, len(syn)), random_state=seed)
    out = sample[["pair_id", "bank_text", "ledger_text", "label"]].rename(columns={"label": "generated_label"})
    out["my_label"] = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def read_checked(path: Path = INTERIM_DIR / "to_check.csv") -> dict:
    """Read a filled-in to_check.csv and report agreement with the generated labels.

    Rows with an empty ``my_label`` are ignored. Returns checked, agree, agreement
    and a DataFrame of disagreements.
    """
    df = pd.read_csv(path, dtype={"my_label": "string"})
    filled = df[df["my_label"].fillna("").str.strip().isin(["0", "1"])].copy()
    filled["my_label"] = filled["my_label"].str.strip().astype(int)
    agree = int((filled["my_label"] == filled["generated_label"]).sum())
    return {"checked": len(filled), "agree": agree,
            "agreement": agree / len(filled) if len(filled) else 0.0,
            "disagreements": filled[filled["my_label"] != filled["generated_label"]]}


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build training pairs.")
    parser.add_argument("--build", action="store_true", help="build pairs_{train,val,test}.parquet")
    parser.add_argument("--n-synthetic", type=int, default=3000)
    parser.add_argument("--export-check", action="store_true", help="write data/interim/to_check.csv")
    parser.add_argument("--read-check", action="store_true", help="report agreement in to_check.csv")
    args = parser.parse_args(argv)
    if args.build:
        build_dataset(args.n_synthetic)
    if args.export_check:
        pairs = pd.concat([pd.read_parquet(PROCESSED_DIR / f"pairs_{s}.parquet") for s in ("train", "val", "test")])
        print(f"wrote {export_to_check(pairs).relative_to(PROJECT_ROOT)}; fill my_label with 1 (match) or 0")
    if args.read_check:
        result = read_checked()
        print(f"checked {result['checked']} | agree {result['agree']} | agreement {result['agreement']:.1%}")
        if len(result["disagreements"]):
            print(result["disagreements"][["pair_id", "bank_text", "ledger_text", "generated_label", "my_label"]]
                  .to_string(index=False))
    if not (args.build or args.export_check or args.read_check):
        parser.print_help()


if __name__ == "__main__":
    main()
