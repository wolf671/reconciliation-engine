# Progress

## Phase 1: project setup and datasets (done 2026-12-16)

### What was built
- Folder layout, `.venv`, pinned `requirements.txt`, `.gitignore`, `pyproject.toml` (makes `src/recon` importable and tells pytest where code lives), git repository.
- `src/recon/io.py`
  - `download_dataset` / `download_all`: saves every split of 3 Hugging Face datasets to `data/raw/<name>/<split>.parquet`.
  - `parse_amount`, `parse_date`, `statement_to_bank_line`, `ledger_to_record`, `convert_recon_eval`, `build_interim`: turn recon-eval into `bank_lines`, `ledger`, `gold_matches` in `data/interim/`.
  - `summarize` and the `--download / --convert / --summary` command.
- `tests/test_io.py`: 8 tests (dates parse, amounts positive, no missing ids, missing statements, labels, split in ids, end-to-end summary).

### How to run
```bash
source .venv/bin/activate
python -m recon.io --download
python -m recon.io --convert
python -m recon.io --summary
pytest
```

### Results
| dataset | splits | rows |
|---|---|---|
| caiotheodoro/recon-eval | train, eval (no `golden` split exists) | 3,198 + 800 |
| bluecopa/samyx-structured-1k | train | 990 |
| DoDataThings/us-bank-transaction-categories | train | 16,000 |

Interim tables: 3,773 bank lines, 3,998 ledger records, 3,773 gold pairs
(2,163 MATCH, 1,610 not MATCH). `pytest`: 8 passed.

### Data decisions (confirmed)
- recon-eval has no debit/credit, so `direction = "unknown"`.
- Added a `currency` column (about 11% of pairs use different currencies).
- Ids include the split (`B-train-recon-000001`) because 632 task_ids repeat across train and eval.
- 225 rows have no statement (MISSING_MESSAGE): ledger record kept, no bank line, no gold pair.
- Only year-first dates are accepted; 33 broken or ambiguous bank dates (e.g. `2026-13-01`, `07-08-2026`) are left empty.


## Phase 2: cleaning and normalising (done 2026-12-16)

### What was built
- `src/recon/normalize.py`
  - `parse_date(text, dayfirst=True)`: `2026-03-04`, `04/03/2026`, `04-03-26`, `04 Mar 2026` -> `datetime.date`. Day-first by default (India); impossible dates -> None.
  - `parse_amount(text)`: `1,00,000.00`, `100,000.00`, `-45000`, `45000 Dr`, `45000 Cr`, `(15,250.50)`, `₹ 2,35,000` -> (positive float, direction).
  - `clean_text(text)`: lower-case, no punctuation, removes rail words, filler words, UPI handles, invoice numbers, SWIFT types, 6+ digit runs and letter+digit codes; expands short forms.
  - Editable lists at the top of the file: `ABBREVIATIONS`, `RAIL_WORDS`, `NOISE_WORDS`.
  - `extract_refs(text)`: invoice numbers (`INV-0981` -> `981`) and UTR-like codes.
  - `to_pair_text(row)`: `amount 45000.00 inr | debit | 2026-03-04 | acme trading private limited | refs 981`.
  - `normalize_bank`, `normalize_ledger`, `build_processed`; `--examples` prints 10 messy before/after lines.
- `tests/test_normalize.py`: 61 test cases.

### How to run
```bash
python -m recon.normalize            # writes data/processed/bank_clean.parquet and ledger_clean.parquet
python -m recon.normalize --examples # 10 before/after examples
pytest                               # 69 passed (8 io + 61 normalize)
```

### Results
- bank_clean: 3,773 rows; ledger_clean: 3,998 rows. Each has clean_text, refs, pair_text.
- Decisions: currency is in the pair text; recon-eval pair ids (`CP-INS-000001`) are not used as refs because they agree in 100% of pairs, even non-matches; the 33 corrupted recon-eval bank dates stay empty.
- recon-eval has no invoice numbers or UTRs, so its refs lists are empty; refs matter for Indian-style data later.
- Known limit: single letters such as the `D` in `ACH D-` are kept, because they can also be name initials (`PRIYA S`).

### Next step
Phase 3: rules layer and candidate pairs.

## Phase 3: rules baseline and evaluation (done 2026-12-16)

### What was built
- `candidates.py`: `find_candidates` merges on rounded amount (exact, tolerance 1.00) and log-amount buckets (near, within 2%), then filters by date window (7 days), direction (`unknown` fits anything) and currency (must agree).
- `rules.py`: `RuleConfig` + `apply_rules` with rules in order exact_ref -> amount_date -> amount_fuzzy_name -> group_sum. A rule fires only when exactly one answer fits; each ledger record is used once; unmatched lines keep `candidate_ids` for Layer 2.
- `evaluate.py`: pair-level precision, recall, F1, auto-match rate, review rate (and lines with no candidates), per-rule table, 10 wrong and 10 missed examples.
- `pipeline.py`: `--stage rules` (eval split by default, writes `data/processed/matches_rules.parquet`) and `--stage tune` (train split only).
- `tests/test_rules.py`: 16 tests (every rule, one-to-many, two same-amount records go to review, ambiguous group, used-once, metrics). All tests: 85 passed.

### How to run
```bash
python -m recon.pipeline --stage tune     # about 3 minutes, train split only
python -m recon.pipeline --stage rules    # eval split, prints the report
pytest
```

### Tuning (train split only)
A wider sweep showed amount tolerance (0.01 / 0.5 / 1.0) and name threshold (85 / 90 / 95) change nothing on train.
Date windows matter because every true match in recon-eval has the same date on both sides:
best = `amount_date_days=0, fuzzy_days=0` -> train precision 0.711, recall 0.904 (defaults gave 0.672 / 0.904).

### Baseline on the eval split (tuned thresholds)
| metric | value |
|---|---|
| precision | **0.691** (378 correct, 169 wrong) |
| recall | **0.902** (41 missed) |
| F1 | 0.783 |
| auto-match rate | **72.5%** of 755 bank lines |
| review rate | 27.5% (110 lines with no candidates) |

All automatic matches came from `amount_date`. `exact_ref` and `group_sum` never fire on recon-eval (no refs, all one-to-one);
`amount_fuzzy_name` only got cases `amount_date` had rejected, and with 0-day windows it found none.

Wrong matches by gold exception: beneficiary mismatch 42, counterparty mismatch 37, partial match 32, duplicate 31,
field corruption 15, value date 12. `amount_date` ignores names and bank codes, so it cannot see the first two.
Missed matches: true matches whose amounts differ by up to 0.3% (about 10% of matches), outside the 1.00 tolerance.

### Update: name check added to amount_date (your decision, 2026-12-16)
`amount_date` now also needs name similarity >= 85 (`RuleConfig.amount_date_name_check=True`). Thresholds unchanged.

| metric (eval split) | before | after |
|---|---|---|
| precision | 0.691 | **0.758** (378 correct, 121 wrong) |
| recall | 0.902 | **0.902** (no true match lost) |
| F1 | 0.783 | 0.824 |
| auto-match rate | 72.5% | **66.1%** |
| review rate | 27.5% | 33.9% |

Train split after the change: precision 0.773, recall 0.904. Tests: 87 passed.
Remaining wrong matches: counterparty bank mismatch 37, duplicate 31, partial match 26, field corruption 15, value date 12.
All 41 missed matches are true matches whose amounts differ by up to 0.3%.

### Next step
Phase 4: synthetic matched pairs and labels.

## Phase 4: synthetic matched pairs and labels (built 2026-12-16, waiting for your check of to_check.csv)

### What was built
- `src/recon/pairs.py`
  - `from_recon_eval()`: gold MATCH = 1, every exception = 0, plus up to 5 hard negatives per positive from candidates in the same split (not forced).
  - `from_samyx()`: exact_match = 1, non_match = 0; **218 "similarity" rows dropped**, 772 kept.
  - `make_synthetic(n, seed)`: Indian names, INR amounts, invoice numbers, 2025-2026 dates; messy bank lines (NEFT/UPI/IMPS/RTGS/ACH, upper case, name cut to 10-20 characters, 30% invoice dropped or mangled, date +0-5 days). Hard cases: 10% split payments, 5% three invoices in one deposit, 5% TDS or bank fee deductions, 5% bank-only lines (charges, interest, using US dataset styles). 3-6 decoy ledger records per case.
  - `hard_negatives()`: 3-5 wrong ledger records per positive pair from the Phase 3 candidate generator (wider search fills gaps), only from ledger records in the same split.
  - `build_dataset()`: combines sources, drops duplicates and conflicting pairs, splits by group with a stable hash, saves `data/processed/pairs_{train,val,test}.parquet`.
  - `export_to_check()` / `read_checked()`: 200 random synthetic pairs in `data/interim/to_check.csv`.
- `tests/test_pairs.py`: 17 tests. All tests: 103 passed.
- `normalize.py`: `ppd` and `id` added to `RAIL_WORDS` (from US-style ACH lines). Rules baseline unchanged (P 0.758, R 0.902).

### How to run
```bash
python -m recon.pairs --build          # about 10 seconds
python -m recon.pairs --export-check   # writes data/interim/to_check.csv
python -m recon.pairs --read-check     # after you fill my_label with 1 or 0
pytest
```

### Results
| split | pairs | positives | share |
|---|---|---|---|
| train | 16,346 | 4,062 | 24.9% (1 in 4.0) |
| val | 2,768 | 833 | 30.1% (1 in 3.3) |
| test | 3,236 | 1,018 | 31.5% (1 in 3.2) |
| all | 22,350 | 5,913 | 26.5% (1 in 3.8) |

By source: synthetic 15,039 pairs (23.4% positive), recon-eval 6,539 (33.1%), samyx 772 (30.3%).
Val and test have more positives because recon-eval (whose eval lines all sit in test) has few look-alike records to use as negatives.

Leakage checks: no bank text and no ledger text appears in more than one split.

### Next step
Check `to_check.csv`, run `--read-check`, then Phase 5.

## Phase 5: cross-encoder pair scorer (done 2026-12-16 with v2; v1 kept below for the record)

### What was built
- `notebooks/05_train_cross_encoder.ipynb` (Colab, T4): installs `sentence-transformers[train]==6.3.0`, mounts Drive, reads
  `MyDrive/recon-engine/data/processed/pairs_{train,val,test}.parquet`, fine-tunes `cross-encoder/ms-marco-MiniLM-L6-v2`
  (`num_labels=1`, `BinaryCrossEntropyLoss`, 2 epochs, batch 32, lr 2e-5, val evaluation each epoch), picks the lowest val
  threshold with precision >= 0.99, reports test metrics, confusion matrix and 20 worst mistakes, saves the model and
  `thresholds.json` to `MyDrive/recon-engine/models/pair-scorer-v1/`.
- `src/recon/scorer.py`: `PairScorer` (CPU, batches, sigmoid scores, reads thresholds.json), `choose_threshold`, `score_band`.
- `pipeline.py --stage model`: rules first, then the model scores leftover candidates; >= high threshold auto-matches
  (highest score first, each ledger record once), 0.4 to high = `unsure`, below = `review`. Also reports a
  "double-check" variant where the model can veto rule matches.
- `tests/test_model_stage.py`: 8 tests with a fake scorer. All tests: 111 passed.
- New libraries: torch 2.15.0, transformers 5.27.1, sentence-transformers 6.3.0 (training extra only on Colab).

### Training run (done here on CPU with the same notebook, about 17 minutes)
| epoch | val loss | val F1 | val precision | val recall |
|---|---|---|---|---|
| 1 | 0.238 | 0.874 | 0.894 | 0.854 |
| 2 | 0.183 | 0.885 | 0.892 | 0.879 |
Val loss still falling at epoch 2: no sign of overfitting.

Chosen threshold: **0.926** (val precision 0.991, val recall 0.521).

Test split at that threshold: **precision 0.990, recall 0.472, F1 0.639** (TP 480, FP 5, FN 538, TN 2,213).
By source: synthetic precision 0.995 / recall 0.765; samyx 1.000 / 0.892; recon-eval 0.850 / 0.041.

### Rules only vs rules + model (recon-eval eval split, 755 bank lines)
| variant | precision | recall | F1 | auto | unsure | review | model auto-matches |
|---|---|---|---|---|---|---|---|
| rules only | 0.758 | 0.902 | 0.824 | 66.1% | 0% | 33.9% | 0 |
| rules + model | 0.758 | 0.902 | 0.824 | 66.1% | 9.1% | 24.8% | 0 |
| rules + model + double-check | 0.895 | 0.041 | 0.078 | 2.5% | 69.1% | 28.3% | 0 |

The model adds **no** automatic matches on recon-eval, so recall does not improve. It does move 69 lines (9.1%)
from review to `unsure`, which is where Layer 3 would look.

Why: on the lines the rules leave open, true matches differ in amount by up to 0.3% and score 0.1-0.4, while
look-alike exceptions with equal amounts score higher. Among these leftovers the best precision at any threshold
is about 0.44 (train split), so no threshold reaches 99%. The model reads amounts as text and cannot tell a 0.3%
difference (a match in recon-eval) from a 1.4%+ difference (an AMOUNT_MISMATCH).

### v2: computed hints in the pair (your decision, 2026-12-16)
Each pair's first text is now `hints || bank pair_text`, for example
`amount diff 0.26% (very close) | days apart 0 | name similarity 100 || amount 55661.89 usd | ...`
(`pairs.pair_hints`, `pairs.hinted_bank_text`). The ledger text is unchanged. Model saved as `models/pair-scorer-v2`;
`thresholds.json` has `"input_format": "hints"` so the pipeline builds the same text. Pair counts are unchanged.

| epoch | val loss | val F1 | val precision | val recall |
|---|---|---|---|---|
| 1 | 0.191 | 0.940 | 0.925 | 0.957 |
| 2 | 0.137 | 0.950 | 0.931 | 0.970 |

Threshold on val: **0.994** (val precision 0.990, recall 0.605).
Test split: **precision 0.988, recall 0.544, F1 0.702** (TP 554, FP 7, FN 464, TN 2,211).
By source: synthetic 0.996 / 0.867, samyx 1.000 / 0.865, recon-eval 0.875 / 0.084.

### Rules only vs rules + model v2 (recon-eval eval split, 755 bank lines)
| variant | precision | recall | F1 | auto | unsure | review | model auto-matches (precision) |
|---|---|---|---|---|---|---|---|
| rules only | 0.758 | 0.902 | 0.824 | 66.1% | 0% | 33.9% | 0 |
| **rules + model v2** | **0.764** | **0.936** | **0.841** | **67.9%** | 4.9% | 27.2% | **14 (1.000)** |
| rules + model v2 + double-check | 0.875 | 0.084 | 0.153 | 5.3% | 64.5% | 30.2% | 15 (0.933) |

Done condition met: recall 0.902 -> 0.936 and the model's own matches are 14 of 14 correct (above 99%).
Overall precision stays near 0.76 because the rule-layer errors (duplicates, bank-code mismatches) are unchanged.
27 true matches are still missed; most now sit in `unsure` with scores 0.9-0.99, which is Layer 3's job.

### How to run
```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # small CPU-only torch
pip install -r requirements.txt && pip install -e .
python -m recon.pairs --build                    # pairs with hints
# train: notebooks/05_train_cross_encoder.ipynb on Colab, or unpack pair-scorer-v2 into models/
python -m recon.pipeline --stage model           # comparison table on the eval split
pytest                                           # 117 passed
```

### Next step
Phase 6: Layer 3 (Qwen3-1.7B LoRA) for the `unsure` lines.

## Phase 6 (optional): small LLM for unsure pairs (built 2026-12-16; verdict: NOT worth switching on yet)

### What was built
- `src/recon/llm_data.py`: chat examples from pairs the v2 cross-encoder is unsure about (0.4 to 0.994) plus all
  recon-eval exception pairs. User message = bank line and ledger record as `key: value` lines plus computed hints;
  answer = `{"decision": ..., "reason": ...}`. MATCH -> MATCH; AMOUNT/BENEFICIARY/COUNTERPARTY/FX/VALUE_DATE
  mismatches and synthetic hard negatives -> NO_MATCH; PARTIAL_MATCH, FIELD_CORRUPTION, DUPLICATE -> REVIEW.
  Same transaction-level split as Phase 4: `llm_train.jsonl` 2,616, `llm_val.jsonl` 534, `llm_test.jsonl` 781.
- `notebooks/06_lora_qwen3.ipynb` (Colab T4, TRL + PEFT): Qwen/Qwen3-1.7B, `enable_thinking=False`, LoRA r=16,
  alpha=32 on attention + MLP (17.4M trainable weights, 1.0%), lr 2e-4, 2 epochs, effective batch 16; evaluates
  accuracy, MATCH precision/recall, invalid-JSON rate; saves only the adapter to `models/llm-adapter-v1`.
- `src/recon/llm.py`: `LLMJudge` (base model + adapter, GPU if available), one pair at a time, `parse_answer`
  falls back to REVIEW on anything unreadable.
- `pipeline.py --stage llm`: rules -> cross-encoder -> LLM on `unsure` lines only. LLM MATCH = auto-match,
  anything else = review. It only runs when you ask for this stage; `--stage model` stays the default path.
- `tests/test_llm.py`: 18 tests (fake judge). All tests: 135 passed.

### CPU mini run (here, because there is no GPU in this workspace)
Full training on CPU would take about 17 hours, so this run used **300 training examples and 1 epoch** (55 minutes).
Val loss 0.320. On 120 test examples: accuracy 0.683, **MATCH precision 0.653**, MATCH recall 0.941,
invalid JSON 0%, 5.3 s per pair on CPU. It never answered REVIEW (too few REVIEW examples in 300).

### 3-way comparison (recon-eval eval split, 755 bank lines, CPU)
| variant | precision | recall | F1 | auto | review | seconds per 1,000 bank lines |
|---|---|---|---|---|---|---|
| rules | 0.758 | 0.902 | 0.824 | 66.1% | 33.9% | 1.4 |
| + model v2 | 0.764 | 0.936 | 0.841 | 67.9% | 27.2% | 4.1 |
| + LLM (CPU mini adapter) | 0.765 | 1.000 | 0.867 | 72.6% | 27.4% | 451 |

The LLM looked at the 37 unsure lines (337 seconds on this CPU) and auto-matched 35:
27 right, **8 wrong (precision 0.771)**. It found every remaining true match, but 77% precision is far below the
99% we require for automatic matches, and it costs about 100x the time of the rest of the pipeline on CPU.

**Verdict: not worth it yet. Leave it switched off.** Its answers are still useful as a hint for the person
reviewing unsure lines. Worth retrying after the full Colab run (all 2,616 examples, 2 epochs); if the
notebook's test MATCH precision reaches 0.99, rerun `python -m recon.pipeline --stage llm` with that adapter.

### How to run
```bash
python -m recon.llm_data                    # writes data/processed/llm_{train,val,test}.jsonl
# train: notebooks/06_lora_qwen3.ipynb on Colab, then copy llm-adapter-v1 into models/
python -m recon.pipeline --stage llm        # needs models/llm-adapter-v1 (or --adapter-dir ...)
```

### Next step
Phase 7: the Streamlit review app.

## Phase 7: the review app (built 2026-12-16)

### What was built
- `src/recon/demo.py`: a synthetic month (November 2026) in real-export shape: `bank_statement.csv`
  (Txn Date DD/MM/YYYY, Narration, Chq/Ref No, Withdrawal Amt, Deposit Amt, Closing Balance; 300 lines) and
  `ledger.xlsx` (Voucher No, Date, Party, Particulars, Invoice No, signed Amount; 320 records), plus
  `demo_gold.csv` with the true links. Mix: 200 easy, 50 hard (fee taken off, 2-5 days late, invoice often
  missing), 5 deposits paying 2-3 invoices, 45 bank-only lines, 58 ledger-only records (25 same-amount decoys).
- `src/recon/mapping.py`: reads CSV/Excel, guesses a column mapping, checks it, turns the file into our schema
  (one signed amount column, or money in / money out columns; DD/MM, MM/DD or ISO dates). Mappings are saved
  as profiles in `config/column_maps.json`; a profile is picked automatically when a file has the same columns.
- `src/recon/review.py`: `run_files` (rules -> model -> LLM if switched on, with progress), top-5 candidates per
  open line (model score, or a name/amount/date heuristic if there is no model), reviewer decisions in
  `data/processed/review_decisions.parquet` (timestamp, run id, line, action, record), the four result tables
  and summary numbers, and Excel/CSV downloads.
- `app/streamlit_app.py`: upload -> map columns -> Run matching (progress bar) -> summary bar -> four tabs ->
  Accept / Reject / pick another of the top 5 -> download Excel (one sheet per tab) or CSV.
- New libraries: streamlit 1.68.0 (the app), openpyxl 3.1.5 (Excel read/write). `.streamlit/config.toml`
  turns off Streamlit's usage statistics.
- Tests: `test_demo.py` (4), `test_mapping.py` (12), `test_review.py` (10), `test_app.py` (2, clicks through
  the real app with Streamlit's AppTest: upload, save a profile, run, review 10 lines incl. a pick and
  rejects, downloads). All tests: 163 passed.

### How to run
```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m recon.demo                       # writes data/interim/demo/
streamlit run app/streamlit_app.py         # opens http://localhost:8501
```
Then upload `data/interim/demo/bank_statement.csv` and `data/interim/demo/ledger.xlsx`. The mappings are
already guessed correctly for the demo; type a profile name and press Save if you want to keep them. Press
Run matching, review lines in the Needs review tab, then download.

### Results on the demo month (rules + model v2, CPU, about 3 s)
| | rules only | rules + model |
|---|---|---|
| auto-matched | 188 (62.7%) | 198 (66.0%) |
| needs review | 66 (22.0%) | 55 (18.3%) |
| unmatched bank lines | 46 | 47 |
| precision of auto-matches (vs demo_gold) | 1.000 | 1.000 |
| top suggestion correct in Needs review | 63 / 66 | 53 / 55 |

### How Streamlit keeps state
Streamlit runs the whole script again from top to bottom on every click. Ordinary variables are therefore
rebuilt every time. Three things survive a click:
1. `st.session_state`, a dictionary per browser tab. The matching result is stored there, so a click on
   Accept does not rerun the matching. Each widget with a `key` also keeps its value there, for example
   the record you picked in a radio list.
2. Files on disk. Decisions are appended to `review_decisions.parquet` and read back on every rerun. The
   run id is a hash of the two uploaded files, so uploading the same files later shows your earlier
   decisions again.
3. Caches. `st.cache_resource` loads the model once per app process. `st.cache_data` reads each uploaded
   file once.
Accept and Reject use `on_click` callbacks. A callback runs before the rerun, so the page already shows
the decision when it redraws.

### Next step
Phase 8: the FastAPI service.
