# recon-engine

A bank reconciliation engine. For each bank statement line it finds the matching ledger
record(s), gives a confidence score from 0 to 1, and sends uncertain lines to a human
review queue. Precision matters more than recall.

Layers: (1) rules, (2) a fine-tuned cross-encoder pair scorer, (3) an optional LoRA-tuned
Qwen3-1.7B for borderline pairs, plus a Streamlit review app and a FastAPI service.

## Setup (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # makes `import recon` work
```

## Data (public datasets only)

```bash
python -m recon.io --download      # Hugging Face -> data/raw/ (Parquet, never edited)
python -m recon.io --convert       # recon-eval -> data/interim/ in the common schema
python -m recon.io --summary       # row counts, columns, samples, MATCH balance
pytest                             # run the tests
```

`data/` and `models/` are git-ignored. Tokens (e.g. `HF_TOKEN`) are read from environment
variables, never written into files.

## Common schema

- **bank_lines**: txn_id, date (YYYY-MM-DD), amount (positive), direction, currency, description, reference
- **ledger**: entry_id, date, amount, direction, currency, counterparty, description, invoice_no
- **gold_matches**: txn_id, entry_id, label (1 = MATCH), exception_type, split
- **matches** (later phases): txn_id, entry_ids, score, method, reason, status

See PROGRESS.md for what is built so far.
