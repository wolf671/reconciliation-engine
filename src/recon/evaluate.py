"""Compare predicted matches with the gold labels and report precision, recall and rates.

Definitions (pair level):
    a predicted pair = (txn_id, entry_id) from an automatic match
    correct (TP)     = predicted pair that is a gold MATCH (label 1)
    wrong (FP)       = predicted pair that is not a gold MATCH
    missed (FN)      = gold MATCH pair that was not auto-matched
    precision = TP / (TP + FP)   "when we auto-match, how often are we right?"
    recall    = TP / (TP + FN)   "of the true matches, how many did we find automatically?"
"""

from __future__ import annotations

import pandas as pd


def _safe_div(a: float, b: float) -> float:
    """Divide, returning 0.0 when the denominator is 0."""
    return a / b if b else 0.0


def predicted_pairs(matches: pd.DataFrame) -> pd.DataFrame:
    """Turn auto matches into one row per (txn_id, entry_id) with the rule that made it."""
    auto = matches[matches["status"] == "auto"][["txn_id", "entry_ids", "method"]]
    pairs = auto.explode("entry_ids").rename(columns={"entry_ids": "entry_id"})
    return pairs.dropna(subset=["entry_id"]).reset_index(drop=True)


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Precision, recall and F1 from counts."""
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate(matches: pd.DataFrame, gold: pd.DataFrame) -> dict:
    """Score a matches table against gold pairs (only bank lines present in ``matches`` count).

    Returns a dict with ``overall`` metrics, a ``per_rule`` DataFrame, and the
    ``wrong`` and ``missed`` pairs as DataFrames.
    """
    lines = set(matches["txn_id"])
    gold = gold[gold["txn_id"].isin(lines)]
    positives = gold[gold["label"] == 1][["txn_id", "entry_id"]]
    pred = predicted_pairs(matches)

    pred = pred.merge(gold[["txn_id", "entry_id", "label", "exception_type"]], on=["txn_id", "entry_id"], how="left")
    pred["correct"] = pred["label"].fillna(0).astype(int) == 1
    tp = int(pred["correct"].sum())
    fp = int((~pred["correct"]).sum())
    found = set(zip(pred.loc[pred["correct"], "txn_id"], pred.loc[pred["correct"], "entry_id"]))
    missed = positives[[(t, e) not in found for t, e in zip(positives["txn_id"], positives["entry_id"])]]
    fn = len(missed)

    n_lines = len(matches)
    n_auto = int((matches["status"] == "auto").sum())
    no_cands = int(((matches["status"] != "auto") & (matches["candidate_ids"].apply(len) == 0)).sum())
    overall = {
        **prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn, "bank_lines": n_lines,
        "auto_rate": _safe_div(n_auto, n_lines), "review_rate": _safe_div(n_lines - n_auto, n_lines),
        "no_candidates": no_cands,
    }

    per_rule = []
    for method, grp in pred.groupby("method"):
        rtp, rfp = int(grp["correct"].sum()), int((~grp["correct"]).sum())
        auto_lines = grp["txn_id"].nunique()
        per_rule.append({"rule": method, "auto_lines": auto_lines, "tp": rtp, "fp": rfp,
                         "precision": _safe_div(rtp, rtp + rfp),
                         "recall_share": _safe_div(rtp, len(positives)),
                         "auto_rate": _safe_div(auto_lines, n_lines)})
    per_rule_df = pd.DataFrame(per_rule, columns=["rule", "auto_lines", "tp", "fp", "precision",
                                                  "recall_share", "auto_rate"])

    missed = missed.merge(matches[["txn_id", "status", "method", "reason"]], on="txn_id", how="left")
    return {"overall": overall, "per_rule": per_rule_df, "wrong": pred[~pred["correct"]], "missed": missed}


def format_report(result: dict, bank: pd.DataFrame | None = None, ledger: pd.DataFrame | None = None,
                  n_examples: int = 10) -> str:
    """Render an evaluation result as readable text, with example errors if tables are given."""
    o = result["overall"]
    lines = [
        "=== overall",
        f"bank lines {o['bank_lines']:,} | auto-matched {o['auto_rate']:.1%} | review {o['review_rate']:.1%}"
        f" (of which no candidates: {o['no_candidates']:,})",
        f"precision {o['precision']:.3f} | recall {o['recall']:.3f} | F1 {o['f1']:.3f}"
        f" | correct {o['tp']:,} wrong {o['fp']:,} missed {o['fn']:,}",
        "",
        "=== per rule",
        result["per_rule"].to_string(index=False, float_format=lambda x: f"{x:.3f}") if len(result["per_rule"]) else "(no auto matches)",
    ]
    text_b = bank.set_index("txn_id")["pair_text"] if bank is not None else None
    text_l = ledger.set_index("entry_id")["pair_text"] if ledger is not None else None

    lines += ["", f"=== wrong matches (up to {n_examples})"]
    for row in result["wrong"].head(n_examples).itertuples():
        lines.append(f"- {row.txn_id} -> {row.entry_id} by {row.method} (gold: {row.exception_type or 'not a pair'})")
        if text_b is not None:
            lines.append(f"    bank:   {text_b.get(row.txn_id, '')}")
            lines.append(f"    ledger: {text_l.get(row.entry_id, '')}")
    lines += ["", f"=== missed matches (up to {n_examples})"]
    for row in result["missed"].head(n_examples).itertuples():
        lines.append(f"- {row.txn_id} should match {row.entry_id}; got {row.status}: {row.reason}")
        if text_b is not None:
            lines.append(f"    bank:   {text_b.get(row.txn_id, '')}")
            lines.append(f"    ledger: {text_l.get(row.entry_id, '')}")
    return "\n".join(lines)
