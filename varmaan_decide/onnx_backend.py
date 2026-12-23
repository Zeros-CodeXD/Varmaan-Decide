"""Optional ONNX multi-head inference adapter for Varmaan-Decide (DeBERTa-v3-large)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _softmax(xs: list[float], temperature: float = 1.0) -> list[float]:
    t = max(0.25, float(temperature))
    scaled = [float(x) / t for x in xs]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


@dataclass
class MultiHeadPrediction:
    pii_prob: float
    safety_prob: float
    tier: str  # "fast_cheap" | "standard" | "frontier_reasoning"
    tier_probs: dict[str, float]
    tier_confidence: float


class ONNXDecideBackend:
    """Runs exported decide_multihead_fp32.onnx (or verified INT8) in a single CPU forward pass."""

    def __init__(self, model_dir: Path) -> None:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        from transformers import AutoTokenizer  # type: ignore

        self._np = np
        onnx_path = model_dir / "decide_multihead_fp32.onnx"
        if not onnx_path.is_file():
            onnx_path = model_dir / "decide_multihead_int8.onnx"
        if not onnx_path.is_file():
            raise FileNotFoundError(f"No decide_multihead*.onnx found in {model_dir}")

        cal_path = model_dir / "calibration.json"
        self.meta: dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else {}
        self.temps: dict[str, float] = dict(self.meta.get("temperatures") or {})
        self.max_len = int(self.meta.get("max_len") or 512)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.model_name = f"deberta_v3_large_onnx ({onnx_path.name})"

    def predict(self, text: str) -> MultiHeadPrediction:
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            return_tensors="np",
        )
        ids = enc["input_ids"].astype(self._np.int64)
        mask = enc["attention_mask"].astype(self._np.int64)
        pii_lg, saf_lg, tier_lg = self.session.run(
            ["pii_logits", "safety_logits", "tier_logits"],
            {"input_ids": ids, "attention_mask": mask},
        )
        p_probs = _softmax(list(pii_lg[0]), self.temps.get("pii", 1.0))
        s_probs = _softmax(list(saf_lg[0]), self.temps.get("safety", 1.0))
        t_probs = _softmax(list(tier_lg[0]), self.temps.get("tier", 1.0))
        tier_names = ("fast_cheap", "standard", "frontier_reasoning")
        best_i = max(range(3), key=lambda i: t_probs[i])
        return MultiHeadPrediction(
            pii_prob=round(p_probs[1], 4),
            safety_prob=round(s_probs[1], 4),
            tier=tier_names[best_i],
            tier_probs={tier_names[i]: round(t_probs[i], 4) for i in range(3)},
            tier_confidence=round(t_probs[best_i], 4),
        )
