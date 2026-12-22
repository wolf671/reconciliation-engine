# recon-engine

A bank reconciliation engine. For every line on a bank statement it finds the matching
ledger record(s), gives a confidence score from 0 to 1, and sends anything uncertain to a
human review queue. **Precision matters more than recall**: a wrong automatic match is worse
than a line a person has to look at.

It has three matching layers and a review app:

1. **Rules**: fast, explainable, deterministic.
2. **Cross-encoder pair scorer**: a small fine-tuned transformer that scores (bank line, ledger record) pairs.
3. **LLM judge (optional, off by default)**: Qwen3-1.7B + LoRA for the pairs the scorer is unsure about.
4. **Streamlit review app**: upload real CSV/Excel exports, map the columns, run matching, accept or reject suggestions, and download the result.

Status: phases 1–7 are built (see [PROGRESS.md](PROGRESS.md) for the full log with numbers).
Phase 8, a FastAPI service, is planned. `api/` is an empty placeholder for it.

---

## Table of contents

- [The problem](#the-problem)
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Project layout: what each folder and file is for](#project-layout-what-each-folder-and-file-is-for)
- [Common use cases](#common-use-cases)
- [Data schema](#data-schema)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)

---

## The problem

A finance team gets a bank statement (for example 300 lines a month) and has a ledger from
its accounting system (for example 320 vouchers). Each bank line should link to one or more
ledger records, but:

- bank narrations are messy: `NEFT/HDFCN52011/KAVERI MOTO/INV 19856` vs `Kaveri Motors Pvt Ltd`, invoice `INV-19856`
- amounts drift: bank fees, TDS deductions, FX rounding
- dates drift: value date vs booking date, 0–5 days apart
- one deposit can pay several invoices, and some lines exist on only one side (bank charges, interest, unpaid invoices)
- look-alike records exist: same amount, same day, different party

Doing this by hand is slow. Doing it carelessly is costly, because an incorrect match hides a real discrepancy.

## How it works

```mermaid
flowchart LR
    A[Bank CSV / Excel] --> M[Column mapping<br/>mapping.py]
    B[Ledger CSV / Excel] --> M
    M --> N[Normalise<br/>normalize.py]
    N --> C[Candidate pairs<br/>candidates.py]
    C --> R{Layer 1: rules<br/>rules.py}
    R -- one clear answer --> AUTO[Auto-matched]
    R -- open lines --> S{Layer 2: pair scorer<br/>scorer.py}
    S -- score >= 0.994 --> AUTO
    S -- 0.4 to 0.994 --> U[Unsure]
    S -- below 0.4 --> REV[Needs review / unmatched]
    U -- LLM off: default --> REV
    U -- LLM on --> L{Layer 3: LLM judge<br/>llm.py}
    L -- MATCH --> AUTO
    L -- NO_MATCH / REVIEW --> REV
    AUTO --> APP[Review app<br/>accept / reject / pick from top 5]
    REV --> APP
    APP --> OUT[Excel / CSV download]
```

### Step by step

**1. Column mapping (`mapping.py`).** Every bank and accounting tool names its columns
differently. The app guesses which column is the date, amount, narration and so on, checks
the guess, and turns the file into the common schema. It supports one signed amount column
or separate money-in/money-out columns, and DD/MM, MM/DD or ISO dates. Mappings can be
saved as *profiles* in `config/column_maps.json`, and a profile is picked automatically the
next time a file with the same columns is uploaded.

**2. Normalisation (`normalize.py`).**
- Dates: `2026-03-04`, `04/03/2026`, `04-03-26`, `04 Mar 2026` → a date (day-first by default).
- Amounts: `1,00,000.00`, `(15,250.50)`, `45000 Dr`, `₹ 2,35,000` → positive number + direction.
- Text: lower-cased; payment-rail words (NEFT/UPI/IMPS/RTGS/ACH), UPI handles, long digit runs and filler removed; short forms expanded.
- References: invoice numbers (`INV-0981` → `981`) and UTR-like codes are extracted.
- Each row also gets a `pair_text`, a compact one-line description the model reads, e.g.
  `amount 45000.00 inr | debit | 2026-03-04 | acme trading private limited | refs 981`.

**3. Candidate generation (`candidates.py`).** Comparing every bank line with every ledger
record would be slow and noisy, so it only keeps pairs that *could* match: same direction
and currency, dates within a window, and an amount that is either exact (±1.00) or near
(within 2%).

**4. Layer 1: rules (`rules.py`).** Applied in order, and each ledger record can be used once:

| rule | fires when |
|---|---|
| `exact_ref` | same amount and a shared invoice/reference number |
| `amount_date` | same amount, dates within the window, only one such candidate, and names agree (similarity ≥ 85) |
| `amount_fuzzy_name` | same amount, dates within a week, names similar enough |
| `group_sum` | 2–3 open ledger records of one counterparty add up to the bank amount |

A rule only auto-matches when **exactly one** answer fits. Anything ambiguous stays open.

**5. Layer 2: pair scorer (`scorer.py`).** A cross-encoder
(`cross-encoder/ms-marco-MiniLM-L6-v2`, fine-tuned) reads the bank text and ledger text
together and outputs a probability that they are the same transaction. The bank side is
prefixed with computed hints the model can't reliably work out from text alone, e.g.
`amount diff 0.26% (very close) | days apart 0 | name similarity 100 || amount 55661.89 usd | ...`.
The auto-match threshold (0.994) was chosen on the validation split as the lowest one with
precision ≥ 0.99. It is stored in `thresholds.json` next to the model.

**6. Layer 3: LLM judge (`llm.py`, optional).** Only for `unsure` lines. It answers
`{"decision": "MATCH" | "NO_MATCH" | "REVIEW", "reason": "..."}`. Anything unreadable
becomes REVIEW. It is **switched off by default**: the current adapter only reached 77%
precision on auto-matches (see [Results](#results)).

**7. Review (`review.py` + `app/streamlit_app.py`).** Results land in four tabs:
**Auto-matched**, **Needs review**, **Unmatched bank lines**, **Unmatched ledger records**.
For each line needing review the app shows the top 5 candidate records. The reviewer can
accept the suggestion, reject it, or pick another one. Decisions are saved with a
timestamp and run id in `data/processed/review_decisions.parquet`, so re-uploading the
same files brings them back. Everything can be downloaded as Excel (one sheet per tab) or CSV.

## Results

All numbers come from [PROGRESS.md](PROGRESS.md).

**recon-eval eval split (755 bank lines, public benchmark):**

| variant | precision | recall | F1 | auto-matched | needs review |
|---|---|---|---|---|---|
| rules only | 0.758 | 0.902 | 0.824 | 66.1% | 33.9% |
| **rules + pair scorer v2** (default) | **0.764** | **0.936** | **0.841** | 67.9% | 27.2% |
| + LLM (CPU mini adapter, not recommended) | 0.765 | 1.000 | 0.867 | 72.6% | 27.4% |

The pair scorer's own auto-matches were 14 of 14 correct. The remaining precision gap comes
from rule-layer errors on recon-eval's deliberately tricky exceptions (duplicates,
counterparty bank mismatches).

**Pair scorer v2, held-out test pairs:** precision 0.988, recall 0.544 at threshold 0.994.

**Synthetic demo month (300 bank lines, 320 ledger records):**

| | rules only | rules + model |
|---|---|---|
| auto-matched | 188 (62.7%) | 198 (66.0%) |
| needs review | 66 | 55 |
| precision of auto-matches | 1.000 | 1.000 |
| top suggestion correct in Needs review | 63 / 66 | 53 / 55 |

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

# Option A: just the review app (no torch, rules + heuristic suggestions)
pip install -r requirements-app.txt

# Option B: everything (model scoring, training helpers, tests)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # small CPU-only torch
pip install -r requirements.txt

pip install -e .                       # makes `import recon` work
```

### Try the review app on demo data

```bash
python -m recon.demo                   # writes data/interim/demo/ (bank_statement.csv, ledger.xlsx, demo_gold.csv)
streamlit run app/streamlit_app.py     # opens http://localhost:8501
```

Upload `data/interim/demo/bank_statement.csv` and `data/interim/demo/ledger.xlsx`, check the
guessed column mappings, press **Run matching**, then work through the **Needs review** tab.

> **The trained model is not in this repository.** `models/` is git-ignored because of its
> size. Without `models/pair-scorer-v2/`, the app runs **rules only** and ranks review
> suggestions with a name/amount/date heuristic. To get the model, train it with
> `notebooks/05_train_cross_encoder.ipynb` (see below) and put the output folder in `models/`.

### Rebuild everything from public data

```bash
python -m recon.io --download          # Hugging Face datasets -> data/raw/ (Parquet, never edited)
python -m recon.io --convert           # recon-eval -> data/interim/ in the common schema
python -m recon.io --summary           # row counts, columns, samples
python -m recon.normalize              # -> data/processed/bank_clean.parquet, ledger_clean.parquet
python -m recon.pipeline --stage tune  # threshold sweep, train split only (~3 min)
python -m recon.pipeline --stage rules # rules baseline on the eval split
python -m recon.pairs --build          # training pairs -> data/processed/pairs_{train,val,test}.parquet
# train the scorer: notebooks/05_train_cross_encoder.ipynb (Colab T4, or ~17 min on CPU)
python -m recon.pipeline --stage model # rules vs rules + model comparison
python -m recon.try_scorer             # type a bank line + ledger record by hand, see the score
pytest                                 # 163 tests
```

Optional LLM layer:

```bash
python -m recon.llm_data               # -> data/processed/llm_{train,val,test}.jsonl
# train: notebooks/06_lora_qwen3.ipynb (Colab T4), copy llm-adapter-v1 into models/
python -m recon.pipeline --stage llm
```

Tokens (e.g. `HF_TOKEN`) are read from environment variables, never written into files.

## Project layout: what each folder and file is for

```
recon-engine/
├── src/recon/            the engine (importable package `recon`)
├── app/                  Streamlit review app
├── notebooks/            model training (Colab)
├── tests/                pytest suite
├── api/                  placeholder for the Phase 8 FastAPI service (empty)
├── .streamlit/           Streamlit settings
├── data/                 git-ignored: raw, interim, processed data
├── models/               git-ignored: trained scorer and LLM adapter
├── config/               created at runtime: saved column-mapping profiles
├── pyproject.toml        package + pytest config
├── requirements.txt      full pinned dependencies
├── requirements-app.txt  light install: review app only
├── PROGRESS.md           phase-by-phase build log, decisions and measured results
└── README.md             this file
```

### `src/recon/`: the engine

The core logic is here. The app and the pipeline are thin wrappers around these modules.

| file | role | when you touch it |
|---|---|---|
| `io.py` | Downloads the 3 public Hugging Face datasets and converts recon-eval into the common schema (`bank_lines`, `ledger`, `gold_matches`). CLI: `--download / --convert / --summary`. | Adding a new public dataset or changing the raw → interim conversion. |
| `normalize.py` | Parses messy dates and amounts, cleans narration text, extracts invoice/UTR references, and builds `pair_text`. The editable word lists `ABBREVIATIONS`, `RAIL_WORDS` and `NOISE_WORDS` are at the top. | A new bank's narration style is not being cleaned well. This is usually the first place to tune. |
| `candidates.py` | Finds plausible (bank, ledger) pairs by amount bucket, date window, direction and currency. | Matches are missed because the right record never became a candidate (e.g. a larger fee deduction). |
| `rules.py` | Layer 1. `RuleConfig` (thresholds) and `RuleMatcher` (the 4 rules, ambiguity → review, each record used once). | Adding a rule or changing how strict a rule is. |
| `evaluate.py` | Pair-level precision, recall, F1, auto/review rates, a per-rule breakdown, and examples of wrong and missed matches. | Measuring any change against gold labels. |
| `pipeline.py` | Command-line entry point. Stages: `rules`, `tune` (threshold sweep on train), `model` (rules + scorer), `llm` (rules + scorer + LLM). Holds `TUNED_CONFIG`. | Running experiments and comparisons on recon-eval. |
| `pairs.py` | Builds the labelled training pairs: recon-eval gold, samyx, and generated Indian-style transactions (split payments, TDS/fee deductions, bank-only lines, decoys), plus hard negatives. Splits by group with no text leakage across splits. Also `pair_hints` / `hinted_bank_text`, which the model input uses. | Retraining the scorer, or adding new kinds of hard cases. |
| `scorer.py` | Layer 2. `PairScorer` loads the cross-encoder and `thresholds.json` and scores pairs in batches on CPU. `choose_threshold` picks the precision ≥ 0.99 cut-off. | Swapping in a new model version. |
| `llm_data.py` | Builds the chat-format instruction dataset for Layer 3 from unsure pairs and recon-eval exceptions. | Retraining the LLM adapter. |
| `llm.py` | Layer 3. `LLMJudge` (Qwen3-1.7B + LoRA adapter) and `parse_answer`, which falls back to REVIEW on bad output. | Enabling or replacing the LLM layer. |
| `mapping.py` | Reads uploaded CSV/Excel, guesses and validates column mappings, converts to the schema, and saves/loads profiles. | A new bank or ERP export format doesn't map correctly. |
| `review.py` | Everything the app does, as plain testable functions: `run_files`, `top_candidates`, `record_decision` / `load_decisions`, `build_sections`, and Excel/CSV export. | Changing review behaviour or the shape of the output tables. |
| `demo.py` | Generates a realistic synthetic month (`bank_statement.csv`, `ledger.xlsx`, `demo_gold.csv`) in real-export shape. | Demos, manual testing, screenshots. |
| `try_scorer.py` | Interactive CLI: type a bank line and a ledger record, see the model score and what the app would do with it. | Getting a feel for the model, or debugging a surprising score. |

### `app/`

- `streamlit_app.py`: the review UI (upload → map columns → run → four tabs → accept/reject/pick → download).
  It only draws the page. All logic lives in `recon.mapping` and `recon.review`. The model is cached with
  `st.cache_resource` so it loads once. Decisions use `on_click` callbacks and are written to disk.

### `notebooks/`

- `05_train_cross_encoder.ipynb`: fine-tunes the pair scorer (Colab T4 or CPU), picks the
  threshold on val, reports test metrics and the worst mistakes, and saves the model + `thresholds.json`.
- `06_lora_qwen3.ipynb`: LoRA fine-tuning of Qwen3-1.7B with TRL + PEFT. It saves only the adapter.

### `tests/`

163 tests, all runnable offline. Model-dependent stages use fake scorers/judges, so torch
is not needed for them.

| file | covers |
|---|---|
| `test_io.py` | dataset conversion, ids, labels, summary |
| `test_normalize.py` | 61 cases of date/amount/text parsing |
| `test_rules.py` | each rule, one-to-many, ambiguity → review, used-once, metrics |
| `test_pairs.py` | pair building, synthetic generator, splits and leakage |
| `test_model_stage.py` | Layer 2 thresholds and pipeline behaviour (fake scorer) |
| `test_llm.py` | answer parsing, prompt format, Layer 3 pipeline (fake judge) |
| `test_mapping.py` | column guessing, validation, amount/date modes, profiles |
| `test_review.py` | run, top-5 candidates, decisions, sections, exports |
| `test_demo.py` | demo month shape and gold links |
| `test_app.py` | clicks through the real app with Streamlit's `AppTest` (upload, map, run, review, download) |

### Other files

- `.streamlit/config.toml`: turns off Streamlit usage statistics and sets a 50 MB upload limit.
- `pyproject.toml`: makes `src/recon` an installable package and tells pytest where the code and tests are.
- `requirements.txt` / `requirements-app.txt`: full vs light (app-only, no torch) pinned installs.
- `PROGRESS.md`: the detailed build log with every decision, dataset count and metric. Read it to understand *why* things are the way they are.

### Git-ignored folders (created locally)

- `data/raw/`: untouched Parquet downloads from Hugging Face.
- `data/interim/`: common-schema tables, the demo month, and `to_check.csv` for label spot-checks.
- `data/processed/`: cleaned tables, training pairs, LLM datasets, match outputs, and `review_decisions.parquet`.
- `models/pair-scorer-v2/`: the trained cross-encoder + `thresholds.json`.
- `models/llm-adapter-v1/`: the optional LoRA adapter.
- `config/column_maps.json`: saved column-mapping profiles. It is created when you save a profile in the app. The location can be overridden with `RECON_CONFIG_DIR`.

## Common use cases

| I want to… | do this |
|---|---|
| Reconcile a month's bank statement against my ledger | Run the app and upload both files. Save a column profile the first time. Review the **Needs review** tab, then download Excel. |
| Add support for a new bank's export format | Upload it in the app and fix the mapping. Save it as a profile. If narrations aren't cleaned well, add words to `RAIL_WORDS` / `NOISE_WORDS` in `normalize.py`. |
| Check how good matching is on a benchmark | `python -m recon.pipeline --stage rules` or `--stage model`. |
| Make the rules stricter or looser | Edit `RuleConfig` / `TUNED_CONFIG`, then rerun `--stage tune` on train and `--stage rules` on eval. |
| Retrain the scorer with new hard cases | Extend `pairs.py`, run `python -m recon.pairs --build`, run notebook 05, then compare with `--stage model`. |
| Understand why a pair scored the way it did | `python -m recon.try_scorer` |
| Try the LLM layer | Train with notebook 06. Only enable it if test MATCH precision reaches 0.99. |

## Data schema

- **bank_lines**: txn_id, date (YYYY-MM-DD), amount (positive), direction, currency, description, reference
- **ledger**: entry_id, date, amount, direction, currency, counterparty, description, invoice_no
- **gold_matches**: txn_id, entry_id, label (1 = MATCH), exception_type, split
- **matches**: txn_id, entry_ids, score, method, reason, status (`auto` / `unsure` / `review`)

Public datasets used: `caiotheodoro/recon-eval`, `bluecopa/samyx-structured-1k`,
`DoDataThings/us-bank-transaction-categories`.

## Design decisions

- **Precision first.** Every layer only auto-matches when it is confident, and everything else goes to a person. Thresholds target 99% precision on auto-matches.
- **Rules before models.** Most matches are obvious. Rules are fast and explainable, and the model only sees what the rules leave open.
- **Hints in the model input.** The model reads amounts as text and could not tell a 0.3% difference from a 1.4% one. Prefixing computed hints raised recall from 0.902 to 0.936 with 14/14 correct model matches.
- **LLM off by default.** It finds more matches but at 77% precision and about 100× the CPU time. It is kept as an opt-in layer.
- **Logic outside the UI.** `review.py` holds all app logic, so it is unit-tested. The Streamlit file only draws.
- **Data and models never go into git.** Everything can be rebuilt from public datasets plus the notebooks.

## Limitations

- recon-eval has no debit/credit direction, invoice numbers or UTRs, so `exact_ref` and `group_sum` are tested on synthetic and demo data only.
- Rule-layer errors on duplicates and counterparty-bank mismatches cap overall recon-eval precision at about 0.76.
- The LLM layer has only been trained on a small CPU run so far. A full Colab run is pending.
- There is no API yet (Phase 8).
