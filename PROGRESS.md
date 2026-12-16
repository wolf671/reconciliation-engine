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
Check `to_check.csv`, run `--read-check`, then Phase 5: fine-tune the cross-encoder on Colab.
