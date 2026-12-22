"""Build the instruction dataset for the Layer 3 LLM (Qwen3-1.7B + LoRA).

Examples = pairs the cross-encoder is unsure about (score 0.4 to its high threshold)
plus every recon-eval exception pair. Each example is a chat:
    system    - the task and the answer format
    user      - bank line and ledger record as "key: value" lines, plus computed hints
    assistant - {"decision": "MATCH" | "NO_MATCH" | "REVIEW", "reason": "one sentence"}

Run from the project root:
    python -m recon.llm_data     # writes data/processed/llm_{train,val,test}.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from recon.normalize import clean_text, normalize_bank, normalize_ledger
from recon.pairs import load_us_descriptions, make_synthetic

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SYSTEM_PROMPT = (
    "You reconcile bank statement lines with ledger records. Decide if the bank line and the ledger record "
    "are the same transaction. Answer with JSON only: "
    '{"decision": "MATCH" | "NO_MATCH" | "REVIEW", "reason": "<one sentence>"}. '
    "Use REVIEW when a person must check."
)
DECISIONS = ("MATCH", "NO_MATCH", "REVIEW")

#: recon-eval exception type -> (decision, reason template). {pct} = amount difference in %.
EXCEPTION_RULES: dict[str, tuple[str, str]] = {
    "AMOUNT_MISMATCH": ("NO_MATCH", "Amounts differ by {pct}%, beyond the rounding tolerance."),
    "BENEFICIARY_MISMATCH": ("NO_MATCH", "The beneficiary names on the two sides are different."),
    "COUNTERPARTY_MISMATCH": ("NO_MATCH", "The counterparty bank codes on the two sides do not agree."),
    "FX_CONVERSION_ERROR": ("NO_MATCH", "The currencies differ and the amounts do not fit a sensible FX rate."),
    "VALUE_DATE_MISMATCH": ("NO_MATCH", "The value dates do not agree."),
    "MISSING_MESSAGE": ("NO_MATCH", "One side of the transaction is missing."),
    "PARTIAL_MATCH": ("REVIEW", "Only some fields agree, so a person should check it."),
    "FIELD_CORRUPTION": ("REVIEW", "One side has a malformed field, so a person should check it."),
    "DUPLICATE": ("REVIEW", "It looks like a duplicate of an already booked payment, so a person should check it."),
}


# --------------------------------------------------------------------------- prompt pieces

def _fmt(value: object) -> str:
    """Show a value as short text; empty values become 'none'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "none"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, (list, tuple)) or hasattr(value, "tolist"):
        items = list(value)
        return " ".join(map(str, items)) if items else "none"
    return str(value) or "none"


def compute_hints(bank: dict | pd.Series, ledger: dict | pd.Series) -> dict:
    """Amount difference (%), days apart and name similarity for a pair (None when unknown)."""
    a, b = bank.get("amount"), ledger.get("amount")
    pct = None if a is None or b is None or pd.isna(a) or pd.isna(b) or max(a, b) <= 0 else 100 * abs(a - b) / max(a, b)
    d1 = pd.to_datetime(bank.get("date"), errors="coerce")
    d2 = pd.to_datetime(ledger.get("date"), errors="coerce")
    days = None if pd.isna(d1) or pd.isna(d2) else abs((d1 - d2).days)
    n1, n2 = bank.get("clean_text") or "", ledger.get("name") or ledger.get("clean_text") or ""
    name = int(round(fuzz.token_set_ratio(n1, n2))) if n1 and n2 else 0
    return {"amount_diff_pct": pct, "days_apart": days, "name_similarity": name}


def user_message(bank: dict | pd.Series, ledger: dict | pd.Series, hints: dict) -> str:
    """The user turn: both records as 'key: value' lines plus the computed hints."""
    pct = hints["amount_diff_pct"]
    lines = [
        "Bank line:",
        f"date: {_fmt(bank.get('date'))}",
        f"amount: {_fmt(bank.get('amount'))}",
        f"currency: {_fmt(bank.get('currency'))}",
        f"direction: {_fmt(bank.get('direction'))}",
        f"description: {_fmt(bank.get('clean_text'))}",
        f"references: {_fmt(bank.get('refs'))}",
        "",
        "Ledger record:",
        f"date: {_fmt(ledger.get('date'))}",
        f"amount: {_fmt(ledger.get('amount'))}",
        f"currency: {_fmt(ledger.get('currency'))}",
        f"direction: {_fmt(ledger.get('direction'))}",
        f"counterparty: {_fmt(ledger.get('name'))}",
        f"description: {_fmt(ledger.get('clean_text'))}",
        f"references: {_fmt(ledger.get('refs'))}",
        "",
        "Computed:",
        f"amount difference: {'unknown' if pct is None else f'{pct:.2f}%'}",
        f"days apart: {'unknown' if hints['days_apart'] is None else hints['days_apart']}",
        f"name similarity: {hints['name_similarity']}",
    ]
    return "\n".join(lines)


def target_answer(label: int, kind: str, exception_type: str | None, hints: dict) -> dict:
    """The answer the model should learn, with a one-sentence reason."""
    pct = hints["amount_diff_pct"] or 0.0
    days = hints["days_apart"]
    name = hints["name_similarity"]
    if exception_type in EXCEPTION_RULES:
        decision, template = EXCEPTION_RULES[exception_type]
        return {"decision": decision, "reason": template.format(pct=f"{pct:.2f}")}
    if label == 1:
        if kind == "split":
            reason = f"Same counterparty; the bank amount is a part payment ({100 - pct:.0f}% of the invoice)."
        elif kind == "multi3":
            reason = "Same counterparty; one deposit covers several invoices including this one."
        elif kind == "deduction":
            reason = f"Same counterparty; the bank amount is {pct:.2f}% lower, consistent with TDS or a bank fee."
        elif pct <= 0.5:
            reason = f"Names agree (similarity {name}) and amounts differ by only {pct:.2f}%."
        else:
            reason = f"Same counterparty and dates {days} day(s) apart; the {pct:.2f}% amount gap is acceptable here."
        return {"decision": "MATCH", "reason": reason}
    if name < 85:
        return {"decision": "NO_MATCH", "reason": f"The counterparty names do not agree (similarity {name})."}
    if pct > 0.5:
        return {"decision": "NO_MATCH", "reason": f"Same counterparty but the amounts differ by {pct:.2f}% and the references differ."}
    return {"decision": "NO_MATCH", "reason": "Same counterparty and amount, but the invoice references differ."}


def make_example(example_id: str, split: str, source: str, kind: str, bank: dict | pd.Series,
                 ledger: dict | pd.Series, label: int, exception_type: str | None) -> dict:
    """One JSONL row with chat ``messages`` and some metadata for evaluation."""
    hints = compute_hints(bank, ledger)
    answer = target_answer(label, kind, exception_type, hints)
    return {
        "id": example_id, "split": split, "source": source, "kind": kind, "label": int(label),
        "exception_type": exception_type, "decision": answer["decision"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message(bank, ledger, hints)},
            {"role": "assistant", "content": json.dumps(answer)},
        ],
    }


# --------------------------------------------------------------------------- dataset

def _tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cleaned bank and ledger rows for recon-eval and synthetic data, plus recon-eval gold."""
    bank = normalize_bank(pd.read_parquet(INTERIM_DIR / "bank_lines.parquet"))
    ledger = normalize_ledger(pd.read_parquet(INTERIM_DIR / "ledger.parquet"))
    sb, sl, _ = make_synthetic(3000, 42, load_us_descriptions())  # same settings as pairs.build_dataset
    bank = pd.concat([bank, normalize_bank(sb.drop(columns="case_id"))], ignore_index=True)
    ledger = pd.concat([ledger, normalize_ledger(sl.drop(columns="case_id"))], ignore_index=True)
    ledger["name"] = [clean_text(c) for c in ledger["counterparty"]]
    gold = pd.read_parquet(INTERIM_DIR / "gold_matches.parquet")
    return bank.set_index("txn_id", drop=False), ledger.set_index("entry_id", drop=False), gold


def score_pairs(pairs: pd.DataFrame, cache: Path = INTERIM_DIR / "pair_scores.parquet") -> pd.Series:
    """Cross-encoder scores for the pairs (cached, since scoring 20,000 pairs takes ~3 minutes on CPU)."""
    if cache.exists():
        cached = pd.read_parquet(cache).set_index("pair_id")["score"]
        if set(pairs["pair_id"]) <= set(cached.index):
            return pairs["pair_id"].map(cached)
    from recon.scorer import PairScorer

    scores = PairScorer().score(list(zip(pairs["bank_text"], pairs["ledger_text"])))
    pd.DataFrame({"pair_id": pairs["pair_id"], "score": scores}).to_parquet(cache, index=False)
    return pd.Series(scores, index=pairs.index)


def select_pairs(pairs: pd.DataFrame, scores: pd.Series, low: float, high: float) -> pd.DataFrame:
    """Keep pairs with low <= score < high, plus every recon-eval exception pair."""
    unsure = (scores >= low) & (scores < high)
    return pairs[unsure | (pairs["kind"] == "exception")].copy()


def build_llm_dataset(processed_dir: Path = PROCESSED_DIR, verbose: bool = True) -> dict[str, list[dict]]:
    """Build and save ``llm_{train,val,test}.jsonl`` from the Phase 4 pairs (same splits)."""
    from recon.scorer import DEFAULT_MODEL_DIR

    thresholds = json.loads((DEFAULT_MODEL_DIR / "thresholds.json").read_text())
    pairs = pd.concat([pd.read_parquet(processed_dir / f"pairs_{s}.parquet") for s in ("train", "val", "test")],
                      ignore_index=True)
    pairs = pairs[pairs["source"] != "samyx"].reset_index(drop=True)
    chosen = select_pairs(pairs, score_pairs(pairs), thresholds.get("unsure_low", 0.4), thresholds["high"])
    bank, ledger, gold = _tables()
    exc = gold.set_index(["txn_id", "entry_id"])["exception_type"].to_dict()

    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in chosen.itertuples():
        _, txn_id, entry_id = r.pair_id.split(":")
        exception_type = exc.get((txn_id, entry_id)) if r.source == "recon_eval" else None
        if exception_type is not None and pd.isna(exception_type):
            exception_type = None
        out[r.split].append(make_example(r.pair_id, r.split, r.source, r.kind, bank.loc[txn_id],
                                         ledger.loc[entry_id], r.label, exception_type))
    for split, rows in out.items():
        with open(processed_dir / f"llm_{split}.jsonl", "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    if verbose:
        for split, rows in out.items():
            counts = pd.Series([r["decision"] for r in rows]).value_counts().to_dict()
            print(f"{split:<5} {len(rows):>5,} examples | {counts}")
    return out


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    argparse.ArgumentParser(description="Build the LLM instruction dataset.").parse_args(argv)
    rows = build_llm_dataset()
    example = rows["train"][0]["messages"]
    print("\nexample user message:\n" + example[1]["content"] + "\n\nexample answer: " + example[2]["content"])


if __name__ == "__main__":
    main()
