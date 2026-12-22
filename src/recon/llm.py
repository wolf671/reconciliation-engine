"""Layer 3: Qwen3-1.7B + LoRA adapter that decides "unsure" pairs.

It reads one bank line and one ledger record (same prompt format as llm_data.py) and
answers {"decision": "MATCH" | "NO_MATCH" | "REVIEW", "reason": "..."}. Anything that is
not valid JSON with a known decision becomes REVIEW.

Speed (measured on this project's pairs, about 250 prompt tokens and 30 answer tokens):
    T4 GPU (Colab), fp16, batches of 16   - well under 0.5 s per pair
    4-core laptop CPU, float32            - about 5-6 s per pair
CPU options if you have no GPU: keep it switched off (default), run it only on the few
unsure lines, or run it overnight. Quantised CPU runtimes (llama.cpp / GGUF) are faster
but would need the adapter merged and converted, which is not set up here.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd

from recon.llm_data import DECISIONS, SYSTEM_PROMPT, compute_hints, user_message
from recon.normalize import clean_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "models" / "llm-adapter-v1"

_JSON_OBJECT = re.compile(r"\{.*\}", re.S)


def parse_answer(text: str) -> dict:
    """Read the model's JSON answer; fall back to REVIEW if it is missing or malformed."""
    match = _JSON_OBJECT.search(text or "")
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or data.get("decision") not in DECISIONS:
        return {"decision": "REVIEW", "reason": "The model's answer could not be read.", "valid": False}
    return {"decision": data["decision"], "reason": str(data.get("reason", "")).strip(), "valid": True}


def build_messages(bank_row: dict | pd.Series, ledger_row: dict | pd.Series) -> list[dict]:
    """System + user messages for one pair, exactly as in training."""
    ledger = dict(ledger_row)
    ledger.setdefault("name", clean_text(ledger.get("counterparty")))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message(bank_row, ledger, compute_hints(bank_row, ledger))}]


class LLMJudge:
    """Load the base model + LoRA adapter and decide one pair at a time."""

    def __init__(self, adapter_dir: Path | str = DEFAULT_ADAPTER_DIR, device: str | None = None,
                 max_new_tokens: int = 60) -> None:
        adapter_dir = Path(adapter_dir)
        if not (adapter_dir / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"No LoRA adapter in {adapter_dir}. Train it with notebooks/06_lora_qwen3.ipynb and copy "
                "the llm-adapter-v1 folder into models/.")
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        meta_path = adapter_dir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        base = meta.get("base_model", "Qwen/Qwen3-1.7B")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(self.device)
        self.model = PeftModel.from_pretrained(model, str(adapter_dir)).eval()
        self.max_new_tokens = max_new_tokens
        self._torch = torch

    def prompt(self, bank_row: dict | pd.Series, ledger_row: dict | pd.Series) -> str:
        """The chat-formatted prompt with thinking mode off."""
        return self.tokenizer.apply_chat_template(build_messages(bank_row, ledger_row), tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    def decide(self, bank_row: dict | pd.Series, ledger_row: dict | pd.Series) -> dict:
        """Return {decision, reason, valid, raw, seconds} for one pair."""
        start = time.time()
        enc = self.tokenizer(self.prompt(bank_row, ledger_row), return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        raw = self.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return {**parse_answer(raw), "raw": raw, "seconds": time.time() - start}
