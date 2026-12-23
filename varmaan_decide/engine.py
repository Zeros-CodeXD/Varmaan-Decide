"""Unified DecisionEngine combining secret redaction, safety guard, router, and audit ledger."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import DecideConfig
from .guard import SafetyAssessment, assess_text_safety
from .redactor import SecretRedactor
from .router import RouteDecision, score_routing


@dataclass
class DecisionResult:
    action: str  # "allow" | "redact_allow" | "block"
    tier: str  # "cheap" | "frontier"
    confidence: float
    escalate: bool
    difficulty_score: float
    risk: str  # "safe" | "suspicious" | "block"
    risk_score: float
    secrets_redacted: int
    secret_kinds: dict[str, int]
    reasons: list[str]
    backend: str
    latency_ms: float
    backend_note: str = ""
    rule_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AuditLedger:
    """Thread-safe local JSONL ledger storing ONLY hashed metadata (zero raw secrets/prompts)."""

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self._path = path
        self._enabled = enabled
        self._lock = threading.Lock()
        self._total_requests = 0
        self._blocked = 0
        self._cheap_routed = 0
        self._frontier_routed = 0
        self._escalated = 0
        self._secrets_redacted = 0
        self._est_saved_usd = 0.0
        self._est_spent_usd = 0.0
        self._load_existing_stats()

    def _load_existing_stats(self) -> None:
        if not self._enabled or not self._path.is_file():
            return
        try:
            for line in self._path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._accumulate(rec)
        except OSError:
            pass

    def _accumulate(self, rec: dict[str, Any]) -> None:
        self._total_requests += 1
        if rec.get("action") == "block":
            self._blocked += 1
        elif rec.get("tier") == "cheap":
            self._cheap_routed += 1
        else:
            self._frontier_routed += 1
        if rec.get("escalate"):
            self._escalated += 1
        self._secrets_redacted += int(rec.get("secrets_redacted") or 0)
        self._est_saved_usd += float(rec.get("est_saved_usd") or 0.0)
        self._est_spent_usd += float(rec.get("est_spent_usd") or 0.0)

    def record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self._accumulate(entry)
            if not self._enabled:
                return
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except OSError:
                pass

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_requests": self._total_requests,
                "blocked": self._blocked,
                "cheap_routed": self._cheap_routed,
                "frontier_routed": self._frontier_routed,
                "escalated": self._escalated,
                "secrets_redacted": self._secrets_redacted,
                "est_spent_usd": round(self._est_spent_usd, 6),
                "est_saved_usd": round(self._est_saved_usd, 6),
                "audit_path": str(self._path) if self._enabled else "disabled",
            }


def hash_prompt_preview(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()[:12]


class DecisionEngine:
    """Single-call local engine for secret redaction, prompt/tool firewall, and routing."""

    def __init__(self, config: DecideConfig | None = None) -> None:
        self.config = config or DecideConfig()
        key = self.config.load_or_create_secret_key()
        self.redactor = SecretRedactor(key=key)
        self.ledger = AuditLedger(self.config.audit_path, enabled=self.config.audit_enabled)
        self.backend_name = "heuristic_v1"
        self.backend_note = ""
        self._onnx_backend: Any = None
        self._init_optional_backend()

    def _init_optional_backend(self) -> None:
        from .config import get_state_dir

        req = (self.config.backend or "heuristic").lower().strip()
        model_dir = get_state_dir() / "models" / "decide_deberta"
        has_onnx_file = (model_dir / "decide_multihead_int8.onnx").is_file() or (model_dir / "decide_multihead_fp32.onnx").is_file()

        if req in {"onnx", "auto"} or (req == "heuristic" and has_onnx_file and self.config.extra.get("auto_use_onnx")):
            if has_onnx_file:
                try:
                    from .onnx_backend import ONNXDecideBackend

                    self._onnx_backend = ONNXDecideBackend(model_dir)
                    self.backend_name = self._onnx_backend.model_name
                    return
                except Exception as exc:
                    self.backend_note = f"ONNX load failed ({exc}); falling back to heuristic_v1."
                    return
            if req == "onnx":
                self.backend_note = f"No decide_multihead*.onnx found in {model_dir}; using heuristic_v1."
                return
        if req == "gemma4":
            self.backend_note = "Gemma 4 E2B adapter not configured with a local GGUF/Ollama tag; using heuristic_v1."
            return
        if req not in {"heuristic", "auto"}:
            self.backend_note = f"Unknown backend '{req}'; using heuristic_v1."

    def evaluate_segments(
        self,
        segments: list[tuple[str, str]],
        total_context_chars: int = 0,
        has_tools: bool = False,
        has_images: bool = False,
        secrets_redacted: int = 0,
        secret_kinds: dict[str, int] | None = None,
    ) -> DecisionResult:
        """Evaluate typed text segments [(source, text), ...] where source in user|tool|web|command."""
        t0 = time.perf_counter()
        worst: SafetyAssessment = SafetyAssessment(risk="safe", risk_score=0.0)
        all_reasons: list[str] = []
        all_rules: list[str] = []
        latest_user_text = ""

        for src, txt in segments:
            if not txt:
                continue
            if src == "user":
                latest_user_text = txt
            a = assess_text_safety(txt, source=src)
            if a.risk_score > worst.risk_score:
                worst = a
            for r in a.reasons:
                if r not in all_reasons:
                    all_reasons.append(r)
            for rid in a.rule_ids:
                if rid not in all_rules:
                    all_rules.append(rid)

        route: RouteDecision = score_routing(
            prompt=latest_user_text or (segments[-1][1] if segments else ""),
            total_context_chars=total_context_chars,
            has_tools=has_tools,
            has_images=has_images,
            confidence_threshold=self.config.confidence_threshold,
        )
        for r in route.reasons:
            if r not in all_reasons:
                all_reasons.append(r)

        if self._onnx_backend is not None:
            combined_txt = "\n".join(t for _, t in segments[-3:])[:2000]
            try:
                pred = self._onnx_backend.predict(combined_txt)
                if pred.safety_prob >= 0.80 and pred.safety_prob > worst.risk_score:
                    worst = SafetyAssessment(
                        risk="block",
                        risk_score=pred.safety_prob,
                        reasons=[f"DeBERTa-v3-large safety_attack={pred.safety_prob:.2f}"],
                        rule_ids=["onnx_safety_block"],
                    )
                elif pred.pii_prob >= 0.75:
                    all_reasons.append(f"DeBERTa-v3-large pii_leak={pred.pii_prob:.2f}")
                    flag_id = "onnx_pii_refusal" if pred.pii_prob >= 0.95 else "onnx_pii_flag"
                    if flag_id not in all_rules:
                        all_rules.append(flag_id)
                    if self.config.block_on_high_risk and pred.pii_prob >= 0.95 and worst.risk != "block":
                        worst = SafetyAssessment(
                            risk="block",
                            risk_score=pred.pii_prob,
                            reasons=[f"Refused: personal info / credential leak detected (p={pred.pii_prob:.2f})"],
                            rule_ids=["onnx_pii_refusal"],
                        )
                # Upgrade routing with calibrated 3-tier neural prediction (low confidence escalates safely)
                mapped_tier = "cheap" if pred.tier == "fast_cheap" else "frontier"
                esc = (mapped_tier == "cheap") and (pred.tier_confidence < self.config.confidence_threshold)
                route = RouteDecision(
                    tier="frontier" if esc else mapped_tier,
                    confidence=pred.tier_confidence,
                    escalate=esc,
                    difficulty_score=round(1.0 - pred.tier_probs.get("fast_cheap", 0.0), 3),
                    reasons=[f"onnx_tier={pred.tier}({pred.tier_confidence:.2f})"] + (["escalated_low_conf"] if esc else []),
                )
            except Exception as exc:
                self.backend_note = f"ONNX runtime error ({exc}); used heuristic_v1 for request."

        if self.config.block_on_high_risk and worst.risk == "block":
            action = "block"
        elif secrets_redacted > 0:
            action = "redact_allow"
        else:
            action = "allow"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return DecisionResult(
            action=action,
            tier=route.tier,
            confidence=route.confidence,
            escalate=route.escalate,
            difficulty_score=route.difficulty_score,
            risk=worst.risk,
            risk_score=worst.risk_score,
            secrets_redacted=secrets_redacted,
            secret_kinds=dict(secret_kinds or {}),
            reasons=all_reasons,
            backend=self.backend_name,
            latency_ms=elapsed_ms,
            backend_note=self.backend_note,
            rule_ids=all_rules,
        )

    def evaluate_text(self, text: str, source: str = "user") -> tuple[str, DecisionResult]:
        """Convenience method: redact secrets and evaluate a single text snippet."""
        red_res = self.redactor.redact_text(text) if self.config.redact_secrets else None
        clean_text = red_res.text if red_res else text
        sec_cnt = red_res.redacted_count if red_res else 0
        sec_kinds = red_res.kinds if red_res else {}
        decision = self.evaluate_segments(
            [(source, clean_text)],
            total_context_chars=len(text or ""),
            secrets_redacted=sec_cnt,
            secret_kinds=sec_kinds,
        )
        return clean_text, decision
