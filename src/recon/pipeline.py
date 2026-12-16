"""End-to-end pipeline.

    python -m recon.pipeline --stage rules             # eval split, writes matches_rules.parquet
    python -m recon.pipeline --stage rules --split train
    python -m recon.pipeline --stage tune              # threshold sweep on the train split only
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import replace
from pathlib import Path

import pandas as pd

from recon.candidates import find_candidates
from recon.evaluate import evaluate, format_report
from recon.normalize import normalize_bank, normalize_ledger
from recon.rules import RuleConfig, apply_rules

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

#: Thresholds chosen on the train split by ``--stage tune`` (see PROGRESS.md).
TUNED_CONFIG = RuleConfig(amount_date_days=0, fuzzy_days=0)


def load_split(split: str, interim_dir: Path = INTERIM_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load interim bank, ledger and gold rows of one recon-eval split (ids carry the split name)."""
    bank = pd.read_parquet(interim_dir / "bank_lines.parquet")
    ledger = pd.read_parquet(interim_dir / "ledger.parquet")
    gold = pd.read_parquet(interim_dir / "gold_matches.parquet")
    return (bank[bank["txn_id"].str.startswith(f"B-{split}-")].reset_index(drop=True),
            ledger[ledger["entry_id"].str.startswith(f"L-{split}-")].reset_index(drop=True),
            gold[gold["split"] == split].reset_index(drop=True))


def run_rules(bank_raw: pd.DataFrame, ledger_raw: pd.DataFrame, config: RuleConfig = TUNED_CONFIG,
              date_window: int = 7, near_pct: float = 0.02) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean both tables, build candidates and apply the rules. Returns (matches, bank, ledger)."""
    bank = normalize_bank(bank_raw)
    ledger = normalize_ledger(ledger_raw)
    window = max(date_window, config.fuzzy_days, config.amount_date_days)
    cands = find_candidates(bank, ledger, amount_tol=config.amount_tol, date_window=window, near_pct=near_pct)
    return apply_rules(bank, ledger, cands, config), bank, ledger


def stage_rules(split: str = "eval", out_path: Path = PROCESSED_DIR / "matches_rules.parquet") -> dict:
    """Run the rules stage on one split, save the matches table and print the evaluation."""
    bank_raw, ledger_raw, gold = load_split(split)
    matches, bank, ledger = run_rules(bank_raw, ledger_raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(out_path, index=False)
    result = evaluate(matches, gold)
    print(f"split: {split} | config: {TUNED_CONFIG}")
    print(format_report(result, bank, ledger))
    print(f"\nwrote {len(matches):,} rows -> {out_path.relative_to(PROJECT_ROOT)}")
    return result


# A first, wider sweep (amount_tol 0.01/0.5/1.0, amount_date_days 0/1/3, fuzzy_days 3/7,
# fuzzy_threshold 85/90/95) showed amount_tol and fuzzy_threshold make no difference on train,
# so this grid focuses on the date windows.
TUNE_GRID = {
    "amount_tol": [1.0],
    "amount_date_days": [0, 1, 3],
    "fuzzy_days": [0, 1, 3, 7],
    "fuzzy_threshold": [85.0],
}


def stage_tune(split: str = "train") -> pd.DataFrame:
    """Try every combination in ``TUNE_GRID`` on ``split`` and rank by precision, then recall."""
    if split == "eval":
        raise ValueError("Tune on train only; eval is kept for the final numbers.")
    bank_raw, ledger_raw, gold = load_split(split)
    bank, ledger = normalize_bank(bank_raw), normalize_ledger(ledger_raw)
    rows = []
    keys = list(TUNE_GRID)
    for values in itertools.product(*TUNE_GRID.values()):
        cfg = replace(RuleConfig(), **dict(zip(keys, values)))
        window = max(7, cfg.fuzzy_days, cfg.amount_date_days)
        cands = find_candidates(bank, ledger, amount_tol=cfg.amount_tol, date_window=window)
        o = evaluate(apply_rules(bank, ledger, cands, cfg), gold)["overall"]
        rows.append({**dict(zip(keys, values)), **{k: o[k] for k in ("precision", "recall", "f1", "auto_rate")}})
    table = pd.DataFrame(rows).sort_values(["precision", "recall"], ascending=False).reset_index(drop=True)
    print(table.head(15).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return table


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run the reconciliation pipeline.")
    parser.add_argument("--stage", choices=["rules", "tune"], required=True)
    parser.add_argument("--split", default=None, help="recon-eval split (rules: eval, tune: train)")
    args = parser.parse_args(argv)
    if args.stage == "rules":
        stage_rules(args.split or "eval")
    else:
        stage_tune(args.split or "train")


if __name__ == "__main__":
    main()
