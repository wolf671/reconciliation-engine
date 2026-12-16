"""Layer 1: deterministic matching rules.

Rules run in this order, and each ledger record can be used only once:
    a. exact_ref          same amount and a shared invoice/reference number
    b. amount_date        same amount, dates within a few days, only one such candidate,
                          and (by default) names that agree
    c. amount_fuzzy_name  same amount, dates within a week, names similar enough
    d. group_sum          2-3 open ledger records of one counterparty that add up to the bank amount

A rule only auto-matches when exactly one answer fits. Anything ambiguous goes to review,
because a wrong automatic match is worse than a line sent to a person.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import pandas as pd
from rapidfuzz import fuzz, process

from recon.candidates import currencies_compatible, directions_compatible
from recon.normalize import clean_text

MATCH_COLUMNS = ["txn_id", "entry_ids", "score", "method", "reason", "status", "candidate_ids"]


@dataclass(frozen=True)
class RuleConfig:
    """Thresholds for the rules. Tune these on the train split only."""

    amount_tol: float = 1.00          # "same amount" means within this many currency units
    amount_date_days: int = 3         # rule b date window
    amount_date_name_check: bool = True  # rule b also needs name score >= fuzzy_threshold
    fuzzy_days: int = 7               # rule c date window
    fuzzy_threshold: float = 85.0     # rule c and d name similarity (0-100)
    group_days: int = 30              # rule d date window
    group_max_records: int = 30       # rule d: most records tried per counterparty
    group_sizes: tuple[int, ...] = (2, 3)


def name_score(a: str, b: str) -> float:
    """RapidFuzz token_set_ratio of two cleaned names (0-100); 0 if either is empty."""
    if not a or not b:
        return 0.0
    return float(fuzz.token_set_ratio(a, b))


def _ledger_name(row: pd.Series) -> str:
    """Cleaned counterparty name of a ledger record (falls back to clean_text)."""
    name = clean_text(row.get("counterparty"))
    return name or row.get("clean_text") or ""


class RuleMatcher:
    """Applies the rules to one set of bank lines, ledger records and candidates."""

    def __init__(self, bank: pd.DataFrame, ledger: pd.DataFrame, candidates: pd.DataFrame,
                 config: RuleConfig = RuleConfig()) -> None:
        self.config = config
        self.bank = bank.set_index("txn_id", drop=False)
        self.ledger = ledger.set_index("entry_id", drop=False)
        self.ledger_names = {eid: _ledger_name(row) for eid, row in self.ledger.iterrows()}
        self.by_name: dict[str, list[str]] = {}
        for eid, name in self.ledger_names.items():
            self.by_name.setdefault(name, []).append(eid)
        cands = candidates.copy()
        cands["exact_amount"] = cands["amount_diff"] <= config.amount_tol + 1e-9
        self.candidates = {tid: grp for tid, grp in cands.groupby("txn_id")}
        self.used: set[str] = set()
        self.results: dict[str, dict] = {}

    # ----------------------------------------------------------------- helpers
    def _exact(self, txn_id: str) -> pd.DataFrame:
        """Exact-amount candidates of a bank line (used ones included)."""
        grp = self.candidates.get(txn_id)
        if grp is None:
            return pd.DataFrame(columns=["entry_id", "date_diff"])
        return grp[grp["exact_amount"]]

    def _record(self, txn_id: str, entry_ids: list[str], score: float, method: str, reason: str) -> None:
        """Store an automatic match and mark its ledger records as used."""
        self.used.update(entry_ids)
        self.results[txn_id] = {"txn_id": txn_id, "entry_ids": entry_ids, "score": round(score, 3),
                                "method": method, "reason": reason, "status": "auto", "candidate_ids": []}

    def _open_lines(self) -> list[str]:
        """Bank lines that are not matched yet, in a fixed order."""
        return [t for t in sorted(self.bank.index) if t not in self.results]

    # ----------------------------------------------------------------- rules
    def rule_exact_ref(self) -> None:
        """a. Same amount and at least one shared reference; exactly one such open record."""
        for txn_id in self._open_lines():
            bank_refs = set(self.bank.at[txn_id, "refs"] if self.bank.at[txn_id, "refs"] is not None else [])
            if not bank_refs:
                continue
            hits = []
            for eid in self._exact(txn_id)["entry_id"]:
                led_refs = self.ledger.at[eid, "refs"]
                shared = bank_refs & set(led_refs if led_refs is not None else [])
                if shared:
                    hits.append((eid, shared))
            if len(hits) == 1 and hits[0][0] not in self.used:
                eid, shared = hits[0]
                self._record(txn_id, [eid], 1.0, "exact_ref", f"same amount, shared ref {', '.join(sorted(shared))}")

    def rule_amount_date(self) -> None:
        """b. Same amount, dates within ``amount_date_days``, only one such candidate overall, names agree."""
        for txn_id in self._open_lines():
            exact = self._exact(txn_id)
            close = exact[exact["date_diff"] <= self.config.amount_date_days]
            if len(close) == 1:
                eid = close["entry_id"].iloc[0]
                if eid in self.used:
                    continue
                days = int(close["date_diff"].iloc[0])
                reason = f"only same-amount record within {days} day(s)"
                if self.config.amount_date_name_check:
                    score = name_score(self.bank.at[txn_id, "clean_text"] or "", self.ledger_names[eid])
                    if score < self.config.fuzzy_threshold:
                        continue
                    reason += f", name similarity {score:.0f}"
                self._record(txn_id, [eid], 0.95, "amount_date", reason)

    def rule_amount_fuzzy_name(self) -> None:
        """c. Same amount, dates within ``fuzzy_days`` and name score >= threshold; exactly one fits."""
        cfg = self.config
        for txn_id in self._open_lines():
            exact = self._exact(txn_id)
            exact = exact[exact["date_diff"] <= cfg.fuzzy_days]
            bank_name = self.bank.at[txn_id, "clean_text"] or ""
            hits = [(eid, name_score(bank_name, self.ledger_names[eid])) for eid in exact["entry_id"]]
            hits = [h for h in hits if h[1] >= cfg.fuzzy_threshold]
            if len(hits) == 1 and hits[0][0] not in self.used:
                eid, score = hits[0]
                self._record(txn_id, [eid], 0.8 + 0.15 * score / 100, "amount_fuzzy_name",
                             f"same amount, name similarity {score:.0f}")

    def rule_group_sum(self) -> None:
        """d. 2-3 open records of one counterparty within ``group_days`` summing to the bank amount.

        Auto-matches only when exactly one combination fits.
        """
        cfg = self.config
        names = sorted(set(self.ledger_names.values()) - {""})
        ledger_dates = pd.to_datetime(self.ledger["date"], errors="coerce")
        for txn_id in self._open_lines():
            line = self.bank.loc[txn_id]
            bank_date = pd.to_datetime(line["date"], errors="coerce")
            bank_name = line["clean_text"] or ""
            if pd.isna(bank_date) or not bank_name or pd.isna(line["amount"]):
                continue
            similar = {n for n, s, _ in process.extract(bank_name, names, scorer=fuzz.token_set_ratio,
                                                        score_cutoff=cfg.fuzzy_threshold, limit=None)}
            fits = []
            for name in similar:
                pool = [
                    eid for eid in self.by_name[name]
                    if eid not in self.used
                    and not pd.isna(ledger_dates[eid])
                    and abs((ledger_dates[eid] - bank_date).days) <= cfg.group_days
                    and self.ledger.at[eid, "amount"] < line["amount"] + cfg.amount_tol
                    and directions_compatible(line["direction"], self.ledger.at[eid, "direction"])
                    and currencies_compatible(line["currency"], self.ledger.at[eid, "currency"])
                ]
                pool = sorted(pool, key=lambda e: abs((ledger_dates[e] - bank_date).days))[: cfg.group_max_records]
                for size in cfg.group_sizes:
                    for combo in itertools.combinations(pool, size):
                        total = sum(self.ledger.at[e, "amount"] for e in combo)
                        if abs(total - line["amount"]) <= cfg.amount_tol + 1e-9:
                            fits.append(list(combo))
                            if len(fits) > 1:
                                break
                    if len(fits) > 1:
                        break
                if len(fits) > 1:
                    break
            if len(fits) == 1:
                self._record(txn_id, sorted(fits[0]), 0.9, "group_sum",
                             f"{len(fits[0])} records of the same counterparty add up to the amount")

    # ----------------------------------------------------------------- run
    def run(self) -> pd.DataFrame:
        """Apply rules a-d in order and return one row per bank line (auto or review)."""
        self.rule_exact_ref()
        self.rule_amount_date()
        self.rule_amount_fuzzy_name()
        self.rule_group_sum()
        rows = []
        for txn_id in sorted(self.bank.index):
            if txn_id in self.results:
                rows.append(self.results[txn_id])
                continue
            grp = self.candidates.get(txn_id)
            cand_ids = [] if grp is None else [e for e in grp["entry_id"] if e not in self.used]
            reason = f"{len(cand_ids)} candidate(s), no rule was certain" if cand_ids else "no candidates"
            rows.append({"txn_id": txn_id, "entry_ids": [], "score": 0.0, "method": "none",
                         "reason": reason, "status": "review", "candidate_ids": cand_ids})
        return pd.DataFrame(rows, columns=MATCH_COLUMNS)


def apply_rules(bank: pd.DataFrame, ledger: pd.DataFrame, candidates: pd.DataFrame,
                config: RuleConfig = RuleConfig()) -> pd.DataFrame:
    """Run all rules and return the matches table (see ``MATCH_COLUMNS``)."""
    return RuleMatcher(bank, ledger, candidates, config).run()
