"""Layer 2: score (bank_text, ledger_text) pairs with the fine-tuned cross-encoder.

The model is trained in notebooks/05_train_cross_encoder.ipynb and saved with a
thresholds.json next to it. Scores are probabilities from 0 to 1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "pair-scorer-v2"


def choose_threshold(scores: Sequence[float], labels: Sequence[int], target: float = 0.99,
                     min_matches: int = 20) -> tuple[float, float]:
    """Return (threshold, precision): the lowest score cut-off whose precision >= ``target``.

    Precision is measured on pairs with score >= threshold, and at least ``min_matches``
    pairs must pass. If no cut-off reaches the target, the cut-off that lets exactly
    ``min_matches`` pairs through is returned with its (lower) precision.
    """
    s_all, y_all = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    order = np.argsort(-s_all, kind="stable")
    s, y = s_all[order], y_all[order]
    precision = np.cumsum(y) / np.arange(1, len(y) + 1)
    ok = [i for i in range(min_matches - 1, len(s))
          if precision[i] >= target and (i + 1 == len(s) or s[i + 1] < s[i])]
    if not ok:
        i = min(min_matches, len(s)) - 1
        return float(s[i]), float(precision[i])
    return float(s[ok[-1]]), float(precision[ok[-1]])


def score_band(score: float, high: float, low: float = 0.4) -> str:
    """Name the decision band of a score: ``auto`` (>= high), ``unsure`` (>= low) or ``review``."""
    if score >= high:
        return "auto"
    return "unsure" if score >= low else "review"


class PairScorer:
    """Load the saved cross-encoder on CPU and score text pairs in batches."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR, batch_size: int = 64, device: str = "cpu") -> None:
        model_dir = Path(model_dir)
        if not (model_dir / "thresholds.json").exists():
            raise FileNotFoundError(
                f"No trained model in {model_dir}. Train it with notebooks/05_train_cross_encoder.ipynb "
                "and copy the pair-scorer-v1 folder into models/.")
        import torch  # imported here so the rest of the project works without torch
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(str(model_dir), device=device)
        self._sigmoid = torch.nn.Sigmoid()
        self.batch_size = batch_size
        self.thresholds = json.loads((model_dir / "thresholds.json").read_text())
        self.high = float(self.thresholds["high"])
        self.low = float(self.thresholds.get("unsure_low", 0.4))
        #: "hints" = the model expects "hints || bank pair_text" as its first text (v2); "plain" = v1
        self.input_format = self.thresholds.get("input_format", "plain")

    def score(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """Return one probability (0-1) per (bank_text, ledger_text) pair."""
        if len(pairs) == 0:
            return np.zeros(0)
        return np.asarray(self.model.predict(list(pairs), batch_size=self.batch_size,
                                             activation_fn=self._sigmoid, show_progress_bar=False), dtype=float)
