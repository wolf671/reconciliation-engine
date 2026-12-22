"""Phase 7: everything the review app does, as plain functions (no Streamlit here).

- ``run_files``: rules -> model -> (optional) LLM on mapped tables, with progress callbacks
- ``top_candidates``: the 5 best ledger records for each line that needs review
- ``record_decision`` / ``load_decisions``: reviewer decisions in a Parquet file
- ``build_sections``: the four result tables and the summary numbers, after decisions
- ``to_excel_bytes`` / ``to_csv_bytes``: downloads

Keeping this logic out of the app file means it can be tested with pytest.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from recon.pipeline import apply_llm, apply_model, run_rules
from recon.rules import _ledger_name, name_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: Where decisions are saved. Set RECON_DECISIONS_PATH to use another file (the tests do).
DECISIONS_PATH = Path(os.environ.get("RECON_DECISIONS_PATH",
                                     PROJECT_ROOT / "data" / "processed" / "review_decisions.parquet"))
DECISION_COLUMNS = ["timestamp", "run_id", "txn_id", "action", "entry_ids", "suggested_id"]
SECTIONS = ["Auto-matched", "Needs review", "Unmatched bank lines", "Unmatched ledger records"]

Progress = Callable[[float, str], None]


@dataclass
class RunResult:
    """One matching run: the cleaned tables, the matches and the top-5 candidates per open line."""

    run_id: str
    bank: pd.DataFrame
    ledger: pd.DataFrame
    matches: pd.DataFrame
    top: pd.DataFrame                       # txn_id, entry_id, score, rank (1 = best)
    seconds: float
    layers: list[str] = field(default_factory=list)


def make_run_id(*file_bytes: bytes) -> str:
    """A short id from the uploaded files' contents: same files -> same id, so decisions reload."""
    digest = hashlib.sha1()
    for data in file_bytes:
        digest.update(hashlib.sha1(data).digest())
    return digest.hexdigest()[:12]


def heuristic_score(bank_row: pd.Series, ledger_row: pd.Series) -> float:
    """A 0-1 score used to rank candidates when no trained model is available.

    Half name similarity, 30% amount closeness (0 at 10% apart), 20% date closeness (0 at 7 days).
    """
    name = name_score(bank_row["clean_text"], _ledger_name(ledger_row)) / 100
    amount_gap = abs(bank_row["amount"] - ledger_row["amount"]) / max(bank_row["amount"], 1.0)
    days = abs((bank_row["date"] - ledger_row["date"]).days) if bank_row["date"] and ledger_row["date"] else 7
    return round(0.5 * name + 0.3 * max(0.0, 1 - amount_gap * 10) + 0.2 * max(0.0, 1 - days / 7), 4)


def top_candidates(matches: pd.DataFrame, bank: pd.DataFrame, ledger: pd.DataFrame, candidates: pd.DataFrame,
                   scorer=None, k: int = 5) -> pd.DataFrame:
    """The ``k`` best free ledger records for every line that is not auto-matched.

    Scores come from the cross-encoder when ``scorer`` is given, otherwise from
    ``heuristic_score``. Records already used by an auto-match are left out.
    """
    used = {e for ids in matches.loc[matches["status"] == "auto", "entry_ids"] for e in ids}
    open_lines = set(matches.loc[matches["status"] != "auto", "txn_id"])
    pairs = candidates[candidates["txn_id"].isin(open_lines) & ~candidates["entry_id"].isin(used)]
    pairs = pairs[["txn_id", "entry_id"]].drop_duplicates().reset_index(drop=True)
    if pairs.empty:
        return pd.DataFrame(columns=["txn_id", "entry_id", "score", "rank"])
    b_rows = bank.set_index("txn_id", drop=False)
    l_rows = ledger.set_index("entry_id", drop=False)
    if scorer is not None:
        from recon.pairs import hinted_bank_text
        hints = getattr(scorer, "input_format", "plain") == "hints"
        texts = [(hinted_bank_text(b_rows.loc[t], l_rows.loc[e]) if hints else b_rows.at[t, "pair_text"],
                  l_rows.at[e, "pair_text"]) for t, e in zip(pairs["txn_id"], pairs["entry_id"])]
        pairs["score"] = [round(float(s), 4) for s in scorer.score(texts)]
    else:
        pairs["score"] = [heuristic_score(b_rows.loc[t], l_rows.loc[e])
                          for t, e in zip(pairs["txn_id"], pairs["entry_id"])]
    pairs = pairs.sort_values(["txn_id", "score"], ascending=[True, False])
    pairs["rank"] = pairs.groupby("txn_id").cumcount() + 1
    return pairs[pairs["rank"] <= k].reset_index(drop=True)


def run_files(bank_raw: pd.DataFrame, ledger_raw: pd.DataFrame, run_id: str, scorer=None, judge=None,
              progress: Progress | None = None) -> RunResult:
    """Match two mapped tables: rules, then the model (if ``scorer``), then the LLM (if ``judge``).

    ``progress(fraction, message)`` is called between steps (the app draws a progress bar).
    """
    say = progress or (lambda f, m: None)
    start = time.perf_counter()
    say(0.05, "Cleaning both files and applying the rules")
    matches, bank, ledger, cands = run_rules(bank_raw, ledger_raw, return_candidates=True)
    layers = ["rules"]
    if scorer is not None:
        say(0.4, "Scoring open lines with the model")
        matches = apply_model(matches, bank, ledger, cands, scorer)
        layers.append("model")
    if judge is not None:
        say(0.65, "Asking the LLM about unsure lines (slow)")
        matches = apply_llm(matches, bank, ledger, judge)
        layers.append("llm")
    say(0.85, "Ranking the top 5 candidates for review")
    top = top_candidates(matches, bank, ledger, cands, scorer)
    say(1.0, "Done")
    return RunResult(run_id, bank, ledger, matches, top, round(time.perf_counter() - start, 1), layers)


# --------------------------------------------------------------------------- decisions

def record_decision(run_id: str, txn_id: str, action: str, entry_ids: list[str] | None = None,
                    suggested_id: str | None = None, path: Path = DECISIONS_PATH) -> pd.DataFrame:
    """Append one reviewer decision (with a UTC timestamp) to the decisions file and return the row.

    ``action`` is "accept" (the suggested record), "pick" (another record) or "reject".
    """
    if action not in {"accept", "pick", "reject"}:
        raise ValueError(f"Unknown action {action!r}")
    row = pd.DataFrame([{"timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                         "run_id": run_id, "txn_id": txn_id, "action": action,
                         "entry_ids": ",".join(entry_ids or []), "suggested_id": suggested_id or ""}],
                       columns=DECISION_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.concat([pd.read_parquet(path), row], ignore_index=True) if path.exists() else row
    table.to_parquet(path, index=False)
    return row


def load_decisions(run_id: str, path: Path = DECISIONS_PATH) -> dict[str, dict]:
    """The latest decision per bank line for one run: {txn_id: {"action": ..., "entry_ids": [...]}}."""
    if not path.exists():
        return {}
    table = pd.read_parquet(path)
    table = table[table["run_id"] == run_id]
    latest = {}
    for row in table.itertuples():                       # later rows overwrite earlier ones
        latest[row.txn_id] = {"action": row.action, "timestamp": row.timestamp,
                              "entry_ids": [e for e in row.entry_ids.split(",") if e]}
    return latest


# --------------------------------------------------------------------------- result tables

def final_matches(result: RunResult, decisions: dict[str, dict]) -> pd.DataFrame:
    """The matches table after reviewer decisions, with a ``section`` and a ``suggested_id``.

    - auto-matched lines and accepted/picked lines -> "Auto-matched" (method "reviewer" for decided ones)
    - rejected lines and open lines without any candidate -> "Unmatched bank lines"
    - other open lines -> "Needs review", suggesting the unsure record or else the top candidate
    """
    out = result.matches.copy()
    best = result.top[result.top["rank"] == 1].set_index("txn_id")["entry_id"].to_dict()
    has_cands = set(result.top["txn_id"])
    sections, suggested = [], []
    for i, row in out.iterrows():
        decision = decisions.get(row["txn_id"])
        if row["status"] == "auto":
            sections.append(SECTIONS[0]); suggested.append(None)
        elif decision and decision["action"] in {"accept", "pick"}:
            out.at[i, "entry_ids"], out.at[i, "method"] = decision["entry_ids"], "reviewer"
            out.at[i, "reason"] = ("reviewer accepted the suggestion" if decision["action"] == "accept"
                                   else "reviewer picked another record")
            sections.append(SECTIONS[0]); suggested.append(None)
        elif decision and decision["action"] == "reject":
            out.at[i, "entry_ids"], out.at[i, "reason"] = [], "rejected by reviewer"
            sections.append(SECTIONS[2]); suggested.append(None)
        elif row["txn_id"] in has_cands or len(row["entry_ids"]) > 0:
            sections.append(SECTIONS[1])
            suggested.append(row["entry_ids"][0] if len(row["entry_ids"]) else best.get(row["txn_id"]))
        else:
            sections.append(SECTIONS[2]); suggested.append(None)
    out["section"], out["suggested_id"] = sections, suggested
    return out


def _join(values) -> str:
    """Several values as one cell: 'a; b'."""
    return "; ".join("" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v) for v in values)


def _ledger_cells(ids: list[str], l_rows: pd.DataFrame) -> dict:
    """Ledger columns for one or more records (group matches show all records in one cell)."""
    ids = [e for e in ids if e in l_rows.index]
    return {"ledger_id": _join(ids),
            "ledger_date": _join(l_rows.loc[e, "date"] for e in ids),
            "ledger_amount": round(float(sum(l_rows.loc[e, "amount"] for e in ids)), 2) if ids else None,
            "ledger_party": _join(l_rows.loc[e, "counterparty"] for e in ids),
            "ledger_description": _join(l_rows.loc[e, "description"] for e in ids)}


def build_sections(result: RunResult, decisions: dict[str, dict]) -> tuple[dict[str, pd.DataFrame], dict]:
    """The four display tables (both sides, score, method, reason) and the summary numbers."""
    final = final_matches(result, decisions)
    b_rows = result.bank.set_index("txn_id", drop=False)
    l_rows = result.ledger.set_index("entry_id", drop=False)
    rows = {name: [] for name in SECTIONS[:3]}
    for row in final.itertuples():
        b = b_rows.loc[row.txn_id]
        ids = list(row.entry_ids) if row.section == SECTIONS[0] else ([row.suggested_id] if row.suggested_id else [])
        rows[row.section].append({
            "txn_id": row.txn_id, "bank_date": b["date"], "bank_amount": b["amount"],
            "direction": b["direction"], "bank_description": b["description"],
            **_ledger_cells(ids, l_rows),
            "score": row.score, "method": row.method, "reason": row.reason})
    tables = {name: pd.DataFrame(r) for name, r in rows.items()}
    for name in SECTIONS[:3]:
        if tables[name].empty:
            tables[name] = pd.DataFrame(columns=["txn_id", "bank_date", "bank_amount", "direction",
                                                 "bank_description", "ledger_id", "ledger_date", "ledger_amount",
                                                 "ledger_party", "ledger_description", "score", "method", "reason"])
    tables[SECTIONS[1]] = tables[SECTIONS[1]].rename(columns={"ledger_id": "suggested_ledger_id"})
    used = {e for ids in final.loc[final["section"] == SECTIONS[0], "entry_ids"] for e in ids}
    tables[SECTIONS[3]] = (result.ledger[~result.ledger["entry_id"].isin(used)]
                           [["entry_id", "date", "amount", "direction", "counterparty", "description", "invoice_no"]]
                           .reset_index(drop=True))
    total = len(final)
    auto = int(((final["section"] == SECTIONS[0]) & (final["method"] != "reviewer")).sum())
    summary = {"bank_lines": total, "ledger_records": len(result.ledger),
               "auto_matched": auto, "reviewed": int((final["method"] == "reviewer").sum()),
               "auto_rate": round(auto / total, 3) if total else 0.0,
               "needs_review": len(tables[SECTIONS[1]]),
               "review_rate": round(len(tables[SECTIONS[1]]) / total, 3) if total else 0.0,
               "unmatched_bank": len(tables[SECTIONS[2]]), "unmatched_ledger": len(tables[SECTIONS[3]]),
               "decisions": len(decisions)}
    return tables, summary


def candidate_table(result: RunResult, txn_id: str, taken: set[str]) -> pd.DataFrame:
    """The top-5 ledger records for one line (records already matched elsewhere are left out)."""
    top = result.top[(result.top["txn_id"] == txn_id) & ~result.top["entry_id"].isin(taken)]
    l_rows = result.ledger.set_index("entry_id")
    return pd.DataFrame([{"entry_id": e, "score": s, "date": l_rows.at[e, "date"], "amount": l_rows.at[e, "amount"],
                          "party": l_rows.at[e, "counterparty"], "description": l_rows.at[e, "description"],
                          "invoice_no": l_rows.at[e, "invoice_no"]}
                         for e, s in zip(top["entry_id"], top["score"])])


# --------------------------------------------------------------------------- downloads

def to_excel_bytes(tables: dict[str, pd.DataFrame], summary: dict) -> bytes:
    """An Excel workbook: a Summary sheet plus one sheet per result table."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame(list(summary.items()), columns=["measure", "value"]).to_excel(writer, sheet_name="Summary", index=False)
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)   # Excel sheet names: max 31 chars
    return buffer.getvalue()


def to_csv_bytes(tables: dict[str, pd.DataFrame]) -> bytes:
    """One CSV with all four tables stacked and a ``section`` column saying which table a row is from."""
    stacked = pd.concat([t.assign(section=name) for name, t in tables.items()], ignore_index=True)
    stacked = stacked[["section"] + [c for c in stacked.columns if c != "section"]]
    return stacked.to_csv(index=False).encode("utf-8")
