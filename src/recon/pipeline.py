"""End-to-end pipeline.

    python -m recon.pipeline --stage rules             # eval split, writes matches_rules.parquet
    python -m recon.pipeline --stage rules --split train
    python -m recon.pipeline --stage tune              # threshold sweep on the train split only
    python -m recon.pipeline --stage model             # rules + trained pair scorer, eval split
    python -m recon.pipeline --stage llm               # rules + scorer + LLM on unsure lines (optional, slow on CPU)
"""

from __future__ import annotations

import argparse
import itertools
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from recon.candidates import find_candidates
from recon.evaluate import evaluate, format_report
from recon.normalize import normalize_bank, normalize_ledger
from recon.pairs import hinted_bank_text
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
              date_window: int = 7, near_pct: float = 0.02, return_candidates: bool = False):
    """Clean both tables, build candidates and apply the rules.

    Returns (matches, bank, ledger), plus the candidates table if ``return_candidates``.
    """
    bank = normalize_bank(bank_raw)
    ledger = normalize_ledger(ledger_raw)
    window = max(date_window, config.fuzzy_days, config.amount_date_days)
    cands = find_candidates(bank, ledger, amount_tol=config.amount_tol, date_window=window, near_pct=near_pct)
    matches = apply_rules(bank, ledger, cands, config)
    return (matches, bank, ledger, cands) if return_candidates else (matches, bank, ledger)


def apply_model(matches: pd.DataFrame, bank: pd.DataFrame, ledger: pd.DataFrame, candidates: pd.DataFrame,
                scorer, double_check: bool = False) -> pd.DataFrame:
    """Layer 2: score the candidates of lines the rules left open and update their status.

    - score >= scorer.high: auto-match (method "model"); the highest score is decided
      first and each ledger record is used once
    - scorer.low <= best score < high: status "unsure" (best record kept as a suggestion)
    - otherwise: stays "review"
    With ``double_check``, rule matches whose pairs score below ``scorer.high`` are
    first sent back to review.
    """
    out = matches.copy().set_index("txn_id", drop=False)
    b_rows = bank.set_index("txn_id", drop=False)
    l_rows = ledger.set_index("entry_id", drop=False)
    use_hints = getattr(scorer, "input_format", "plain") == "hints"

    def texts(t: str, e: str) -> tuple[str, str]:
        first = hinted_bank_text(b_rows.loc[t], l_rows.loc[e]) if use_hints else b_rows.at[t, "pair_text"]
        return first, l_rows.at[e, "pair_text"]

    all_cands = candidates.groupby("txn_id")["entry_id"].apply(list).to_dict()

    if double_check:
        auto = out[out["status"] == "auto"]
        pairs = [(t, e) for t, ids in zip(auto["txn_id"], auto["entry_ids"]) for e in ids]
        scores = scorer.score([texts(t, e) for t, e in pairs])
        low_lines = {t for (t, _), sc in zip(pairs, scores) if sc < scorer.high}
        for t in low_lines:
            out.at[t, "status"], out.at[t, "method"] = "review", "none"
            out.at[t, "reason"] = "rule match rejected by the model double-check"
            out.at[t, "entry_ids"], out.at[t, "score"] = [], 0.0
    used = {e for ids in out.loc[out["status"] == "auto", "entry_ids"] for e in ids}

    open_lines = out.index[out["status"] != "auto"]
    pairs = [(t, e) for t in open_lines for e in all_cands.get(t, []) if e not in used]
    scores = scorer.score([texts(t, e) for t, e in pairs])
    scored = sorted(zip(scores, pairs), key=lambda x: -x[0])

    decided: set[str] = set()
    for sc, (t, e) in scored:
        if sc < scorer.high:
            break
        if t in decided or e in used:
            continue
        decided.add(t)
        used.add(e)
        for col, value in {"entry_ids": [e], "score": round(float(sc), 4), "method": "model",
                           "reason": f"model score {sc:.3f}", "status": "auto", "candidate_ids": []}.items():
            out.at[t, col] = value
    best: dict[str, tuple[float, str]] = {}
    for sc, (t, e) in scored:
        if t not in decided and e not in used and t not in best:
            best[t] = (float(sc), e)
    for t in open_lines:
        if t in decided:
            continue
        sc, e = best.get(t, (0.0, None))
        out.at[t, "candidate_ids"] = [c for c in all_cands.get(t, []) if c not in used]
        out.at[t, "score"] = round(sc, 4)
        if e is not None and sc >= scorer.low:
            out.at[t, "status"], out.at[t, "entry_ids"] = "unsure", [e]
            out.at[t, "reason"] = f"best model score {sc:.3f} is in the unsure band"
        else:
            out.at[t, "status"], out.at[t, "entry_ids"] = "review", []
            if e is not None:
                out.at[t, "reason"] = f"best model score {sc:.3f} is too low"
    return out.reset_index(drop=True)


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


def apply_llm(matches: pd.DataFrame, bank: pd.DataFrame, ledger: pd.DataFrame, judge) -> pd.DataFrame:
    """Layer 3: ask the LLM about each "unsure" line's best candidate.

    MATCH (and the record still free) -> auto-match with method "llm"; NO_MATCH, REVIEW or
    an unreadable answer -> review. The LLM never rejects a line on its own.
    """
    out = matches.copy().set_index("txn_id", drop=False)
    b_rows = bank.set_index("txn_id", drop=False)
    l_rows = ledger.set_index("entry_id", drop=False)
    used = {e for ids in out.loc[out["status"] == "auto", "entry_ids"] for e in ids}
    unsure = out[out["status"] == "unsure"].sort_values("score", ascending=False)
    for t, ids in zip(unsure["txn_id"], unsure["entry_ids"]):
        e = ids[0]
        answer = judge.decide(b_rows.loc[t], l_rows.loc[e])
        if answer["decision"] == "MATCH" and e not in used:
            used.add(e)
            out.at[t, "status"], out.at[t, "method"] = "auto", "llm"
            out.at[t, "reason"] = f"LLM: {answer['reason']}"
        else:
            out.at[t, "status"], out.at[t, "entry_ids"] = "review", []
            out.at[t, "reason"] = f"LLM said {answer['decision']}: {answer['reason']}"
    return out.reset_index(drop=True)


def _summary_row(name: str, matches: pd.DataFrame, gold: pd.DataFrame) -> dict:
    """One row of the comparison table."""
    res = evaluate(matches, gold)
    o, per_rule = res["overall"], res["per_rule"].set_index("rule")
    n = len(matches)
    model_p = per_rule.at["model", "precision"] if "model" in per_rule.index else float("nan")
    return {"variant": name, "precision": o["precision"], "recall": o["recall"], "f1": o["f1"],
            "auto": o["auto_rate"], "unsure": (matches["status"] == "unsure").sum() / n,
            "review": (matches["status"] == "review").sum() / n,
            "model_auto_lines": int((matches["method"] == "model").sum()), "model_precision": model_p}


def stage_model(split: str = "eval", model_dir: Path | str | None = None,
                out_path: Path = PROCESSED_DIR / "matches_model.parquet") -> pd.DataFrame:
    """Compare rules only, rules + model, and rules + model with double-check on one split."""
    from recon.scorer import DEFAULT_MODEL_DIR, PairScorer

    scorer = PairScorer(model_dir or DEFAULT_MODEL_DIR)
    bank_raw, ledger_raw, gold = load_split(split)
    rules, bank, ledger, cands = run_rules(bank_raw, ledger_raw, return_candidates=True)
    with_model = apply_model(rules, bank, ledger, cands, scorer)
    checked = apply_model(rules, bank, ledger, cands, scorer, double_check=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with_model.to_parquet(out_path, index=False)

    table = pd.DataFrame([_summary_row("rules only", rules, gold),
                          _summary_row("rules + model", with_model, gold),
                          _summary_row("rules + model + double-check", checked, gold)])
    print(f"split: {split} | model threshold {scorer.high:.4f}, unsure from {scorer.low}")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n" + format_report(evaluate(with_model, gold), bank, ledger, n_examples=5))
    print(f"\nwrote {len(with_model):,} rows -> {out_path.relative_to(PROJECT_ROOT)}")
    return table


def stage_llm(split: str = "eval", model_dir: Path | str | None = None, adapter_dir: Path | str | None = None,
              out_path: Path = PROCESSED_DIR / "matches_llm.parquet") -> pd.DataFrame:
    """Rules -> cross-encoder -> LLM on unsure lines; 3-way table with seconds per 1,000 bank lines."""
    from recon.llm import DEFAULT_ADAPTER_DIR, LLMJudge
    from recon.scorer import DEFAULT_MODEL_DIR, PairScorer

    bank_raw, ledger_raw, gold = load_split(split)
    n = len(bank_raw)
    t0 = time.time()
    rules, bank, ledger, cands = run_rules(bank_raw, ledger_raw, return_candidates=True)
    t_rules = time.time() - t0
    scorer = PairScorer(model_dir or DEFAULT_MODEL_DIR)
    t0 = time.time()
    with_model = apply_model(rules, bank, ledger, cands, scorer)
    t_model = time.time() - t0
    judge = LLMJudge(adapter_dir or DEFAULT_ADAPTER_DIR)
    t0 = time.time()
    with_llm = apply_llm(with_model, bank, ledger, judge)
    t_llm = time.time() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with_llm.to_parquet(out_path, index=False)

    rows = [_summary_row("rules", rules, gold), _summary_row("+ model", with_model, gold),
            _summary_row("+ LLM", with_llm, gold)]
    for row, secs in zip(rows, (t_rules, t_rules + t_model, t_rules + t_model + t_llm)):
        row["sec_per_1000_lines"] = 1000 * secs / n
    llm_lines = with_llm[with_llm["method"] == "llm"]
    rows[2]["llm_auto_lines"] = len(llm_lines)
    table = pd.DataFrame(rows).drop(columns=["model_precision"])
    print(f"split: {split} | unsure lines sent to the LLM: {(with_model['status'] == 'unsure').sum()}"
          f" | LLM time {t_llm:.0f} s on {judge.device}")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    res = evaluate(with_llm, gold)["per_rule"]
    print("\n" + res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nwrote {len(with_llm):,} rows -> {out_path.relative_to(PROJECT_ROOT)}")
    return table


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run the reconciliation pipeline.")
    parser.add_argument("--stage", choices=["rules", "tune", "model", "llm"], required=True)
    parser.add_argument("--split", default=None, help="recon-eval split (rules: eval, tune: train)")
    parser.add_argument("--model-dir", default=None, help="model folder (default models/pair-scorer-v2)")
    parser.add_argument("--adapter-dir", default=None, help="LLM adapter folder (default models/llm-adapter-v1)")
    args = parser.parse_args(argv)
    if args.stage == "rules":
        stage_rules(args.split or "eval")
    elif args.stage == "model":
        stage_model(args.split or "eval", args.model_dir)
    elif args.stage == "llm":
        stage_llm(args.split or "eval", args.model_dir, args.adapter_dir)
    else:
        stage_tune(args.split or "train")


if __name__ == "__main__":
    main()
