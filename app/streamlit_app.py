"""Phase 7: the review app.

Run:  streamlit run app/streamlit_app.py

How Streamlit works, in short: this whole file runs again from top to bottom
every time you click or type anything. Normal variables are therefore forgotten
between clicks. Anything that must survive a click lives in ``st.session_state``
(a dictionary kept per browser tab), in a file on disk (profiles, decisions), or in
a cache (``st.cache_resource`` keeps the loaded model, so it loads once).

All the matching logic lives in ``src/recon`` (mapping.py, review.py); this file
only draws the page and calls those functions.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from recon import mapping as mp
from recon import review as rv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "pair-scorer-v2"
ADAPTER_DIR = PROJECT_ROOT / "models" / "llm-adapter-v1"
# Read on every rerun, so tests can point these at temporary files.
PROFILES_PATH = Path(os.environ.get("RECON_CONFIG_DIR", PROJECT_ROOT / "config")) / "column_maps.json"
DECISIONS_PATH = Path(os.environ.get("RECON_DECISIONS_PATH", rv.DECISIONS_PATH))
PAGE_SIZE = 10
NONE = "(not in file)"

st.set_page_config(page_title="Bank reconciliation review", layout="wide")


# --------------------------------------------------------------------------- cached helpers

@st.cache_resource(show_spinner="Loading the pair-scoring model...")
def load_scorer():
    """The cross-encoder, loaded once per app process (not on every click)."""
    from recon.scorer import PairScorer
    return PairScorer(MODEL_DIR)


@st.cache_resource(show_spinner="Loading the LLM (this takes a minute)...")
def load_judge():
    """The optional LLM judge, loaded once."""
    from recon.llm import LLMJudge
    return LLMJudge(ADAPTER_DIR)


@st.cache_data(show_spinner=False)
def read_upload(data: bytes, name: str) -> pd.DataFrame:
    """Read an uploaded file once; the cache is keyed by the file's bytes."""
    return mp.read_table(data, name)


def money(value) -> str:
    """12345.5 -> '₹12,345.50' for labels."""
    return "" if value is None or pd.isna(value) else f"₹{float(value):,.2f}"


# --------------------------------------------------------------------------- sidebar: settings

with st.sidebar:
    st.header("Settings")
    model_ready = (MODEL_DIR / "thresholds.json").exists()
    llm_ready = (ADAPTER_DIR / "adapter_config.json").exists()
    use_model = st.toggle("Use the pair-scoring model (Layer 2)", value=model_ready, disabled=not model_ready,
                          help=None if model_ready else f"No model in {MODEL_DIR}; rules only.")
    use_llm = st.toggle("Use the LLM for unsure lines (Layer 3, slow)", value=False,
                        disabled=not (llm_ready and use_model),
                        help="Off by default: in Phase 6 it was not precise enough.")
    if not model_ready:
        st.caption("No trained model found, so matching uses the rules only.")
    if st.button("Start over"):
        st.session_state.clear()          # forget the run; saved decisions stay on disk
        st.rerun()

st.title("Bank reconciliation review")

# --------------------------------------------------------------------------- 1. upload

st.subheader("1. Upload")
left, right = st.columns(2)
bank_file = left.file_uploader("Bank statement (CSV or Excel)", type=["csv", "xlsx"], key="bank_file")
ledger_file = right.file_uploader("Ledger (CSV or Excel)", type=["csv", "xlsx"], key="ledger_file")
if bank_file is None or ledger_file is None:
    st.info("Upload both files to continue. Demo files: `data/interim/demo/` (make them with `python -m recon.demo`).")
    st.stop()                             # nothing below runs until both files are there

files = {"bank": (bank_file.getvalue(), bank_file.name), "ledger": (ledger_file.getvalue(), ledger_file.name)}
run_id = rv.make_run_id(files["bank"][0], files["ledger"][0])
if st.session_state.get("result") is not None and st.session_state["result"].run_id != run_id:
    st.session_state["result"] = None    # new files: the old results no longer apply

# --------------------------------------------------------------------------- 2. column mapping

st.subheader("2. Map your columns")


def mapping_form(kind: str, raw: pd.DataFrame, box) -> dict:
    """Draw the mapping widgets for one file and return the chosen mapping.

    Widget keys include the profile name, so picking another profile resets the widgets to it.
    """
    columns = list(raw.columns)
    profiles = mp.load_profiles(PROFILES_PATH)[kind]
    found = mp.find_profile(columns, kind, PROFILES_PATH)
    options = ["New mapping"] + sorted(profiles)
    profile = box.selectbox(f"Saved {kind} profile", options, key=f"{kind}_profile",
                            index=options.index(found) if found else 0)
    if found:
        box.caption(f"Profile '{found}' matches this file's columns.")
    start = profiles[profile] if profile in profiles else mp.guess_mapping(columns, kind)
    choices = [NONE] + columns

    def pick(field: str, label: str) -> str | None:
        current = start.get(field)
        value = box.selectbox(label, choices, key=f"{kind}_{profile}_{field}",
                              index=choices.index(current) if current in columns else 0)
        return None if value == NONE else value

    chosen = {"date": pick("date", "Date column")}
    chosen["date_format"] = box.selectbox("Date format (for text dates)", mp.DATE_FORMATS,
                                          key=f"{kind}_{profile}_date_format",
                                          index=mp.DATE_FORMATS.index(start.get("date_format", "DD/MM/YYYY")))
    for field in mp.FIELDS[kind]["required"][1:] + mp.FIELDS[kind]["optional"]:
        chosen[field] = pick(field, field.replace("_", " ").capitalize() + " column"
                             + ("" if field in mp.FIELDS[kind]["required"] else " (optional)"))
    mode = box.radio("Amounts are in", ["one +/- column", "money in / money out columns"],
                     key=f"{kind}_{profile}_amount_mode", horizontal=True,
                     index=1 if start.get("amount_mode") == "in_out" else 0)
    chosen["amount_mode"] = "in_out" if mode.startswith("money") else "signed"
    if chosen["amount_mode"] == "in_out":
        chosen["money_in"] = pick("money_in", "Money in column")
        chosen["money_out"] = pick("money_out", "Money out column")
    else:
        chosen["amount"] = pick("amount", "Amount column")
        chosen["positive_is_in"] = box.checkbox("Positive amounts are money received",
                                                value=start.get("positive_is_in", True),
                                                key=f"{kind}_{profile}_positive_is_in")
    name = box.text_input("Save as profile", value="" if profile == "New mapping" else profile,
                          key=f"{kind}_{profile}_name", placeholder="e.g. HDFC current account")
    if box.button(f"Save {kind} profile", key=f"{kind}_save"):
        if not name.strip():
            box.warning("Type a profile name first.")
        else:
            mp.save_profile(name.strip(), kind, chosen, columns, PROFILES_PATH)
            box.success(f"Saved '{name.strip()}'. Next time this layout is picked automatically.")
    return chosen


mapped, problems = {}, []
for kind, box in zip(["bank", "ledger"], st.columns(2)):
    box.markdown(f"**{'Bank statement' if kind == 'bank' else 'Ledger'}**: `{files[kind][1]}`")
    try:
        raw = read_upload(*files[kind])
    except Exception as err:            # a broken file: say why and stop
        st.error(f"Could not read {files[kind][1]}: {err}")
        st.stop()
    chosen = mapping_form(kind, raw, box)
    issues = mp.check_mapping(chosen, list(raw.columns), kind)
    if issues:
        problems += [f"{kind}: {p}" for p in issues]
        continue
    try:
        mapped[kind] = mp.apply_mapping(raw, chosen, kind)
        box.caption(f"Preview ({len(mapped[kind])} rows after mapping):")
        box.dataframe(mapped[kind].head(5), hide_index=True)
    except ValueError as err:
        problems.append(f"{kind}: {err}")

for problem in problems:
    st.warning(problem)

# --------------------------------------------------------------------------- 3. run

st.subheader("3. Run matching")
if st.button("Run matching", type="primary", disabled=bool(problems)):
    bar = st.progress(0.0, text="Starting")
    scorer = load_scorer() if use_model else None
    judge = load_judge() if (use_llm and scorer is not None) else None
    st.session_state["result"] = rv.run_files(mapped["bank"], mapped["ledger"], run_id, scorer, judge,
                                              progress=lambda f, m: bar.progress(f, text=m))

result: rv.RunResult | None = st.session_state.get("result")
if result is None:
    st.stop()

# --------------------------------------------------------------------------- 4. results

decisions = rv.load_decisions(run_id, DECISIONS_PATH)      # read from disk on every rerun
tables, summary = rv.build_sections(result, decisions)

st.subheader("4. Results")
st.caption(f"Layers used: {' + '.join(result.layers)}; matching took {result.seconds} s. "
           f"Decisions so far: {summary['decisions']} (saved to {DECISIONS_PATH.name}).")
cols = st.columns(5)
cols[0].metric("Bank lines", summary["bank_lines"])
cols[1].metric("Auto-match rate", f"{summary['auto_rate']:.0%}", help=f"{summary['auto_matched']} lines; "
               f"{summary['reviewed']} more matched by you")
cols[2].metric("Review rate", f"{summary['review_rate']:.0%}", help=f"{summary['needs_review']} lines left")
cols[3].metric("Unmatched bank lines", summary["unmatched_bank"])
cols[4].metric("Unmatched ledger records", summary["unmatched_ledger"])


def decide(txn_id: str, action: str, suggested: str | None) -> None:
    """Button callback: runs *before* the rerun, so the page already shows the decision."""
    chosen = st.session_state.get(f"pick_{run_id}_{txn_id}")
    if action == "reject":
        rv.record_decision(run_id, txn_id, "reject", [], suggested, DECISIONS_PATH)
    else:
        rv.record_decision(run_id, txn_id, "accept" if chosen == suggested else "pick", [chosen],
                           suggested, DECISIONS_PATH)


tabs = st.tabs([f"{name} ({len(tables[name])})" for name in rv.SECTIONS])
for name in ["Auto-matched", "Unmatched bank lines", "Unmatched ledger records"]:
    tabs[rv.SECTIONS.index(name)].dataframe(tables[name], hide_index=True, width="stretch")

with tabs[1]:
    review = tables["Needs review"]
    if review.empty:
        st.success("Nothing left to review.")
    else:
        pages = (len(review) - 1) // PAGE_SIZE + 1
        page = st.number_input(f"Page (of {pages})", 1, pages, 1, key="review_page")
        taken = {e for ids in tables["Auto-matched"]["ledger_id"] for e in str(ids).split("; ") if e}
        for row in review.iloc[(page - 1) * PAGE_SIZE: page * PAGE_SIZE].itertuples():
            with st.container(border=True):
                st.markdown(f"**{row.txn_id}** · {row.bank_date} · {money(row.bank_amount)} {row.direction} · "
                            f"`{row.bank_description}`  \n_{row.reason}_")
                cands = rv.candidate_table(result, row.txn_id, taken)
                if cands.empty:
                    st.caption("No free ledger record left for this line.")
                    ids = []
                else:
                    ids = list(cands["entry_id"])
                    labels = {r.entry_id: f"{r.entry_id} · {r.date} · {money(r.amount)} · {r.party} · "
                                          f"{r.invoice_no} · score {r.score:.2f}" for r in cands.itertuples()}
                    suggested = row.suggested_ledger_id if row.suggested_ledger_id in ids else ids[0]
                    st.radio("Ledger record (top 5 candidates)", ids, index=ids.index(suggested),
                             format_func=labels.get, key=f"pick_{run_id}_{row.txn_id}")
                a, r, _ = st.columns([1, 1, 6])
                a.button("Accept", key=f"accept_{row.txn_id}", disabled=not ids, type="primary",
                         on_click=decide, args=(row.txn_id, "accept", row.suggested_ledger_id))
                r.button("Reject", key=f"reject_{row.txn_id}",
                         on_click=decide, args=(row.txn_id, "reject", row.suggested_ledger_id))

# --------------------------------------------------------------------------- 5. downloads

st.subheader("5. Download")
d1, d2 = st.columns(2)
d1.download_button("Download Excel (one sheet per tab)", rv.to_excel_bytes(tables, summary),
                   file_name=f"recon_results_{run_id}.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
d2.download_button("Download CSV (all rows, with a section column)", rv.to_csv_bytes(tables),
                   file_name=f"recon_results_{run_id}.csv", mime="text/csv")
