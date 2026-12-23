"""Calibrated complexity scorer and confidence-gated model router."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

_EASY_TASK_RE = re.compile(
    r"\b(?:rename|typo|comment|docstring|format|lint|sort\s+imports|capitaliz|pluraliz|"
    r"boilerplate|getter|setter|simple\s+regex|one-?liner|hello\s+world|convert\s+json|"
    r"add\s+type\s+hint|fix\s+indentation|explain\s+this\s+(?:line|snippet)|what\s+does|"
    r"summarize|list\s+files|print\s+|log\s+message|css\s+color|change\s+text|bump\s+version)\b",
    re.I,
)

_HARD_TASK_RE = re.compile(
    r"\b(?:race\s+condition|deadlock|memory\s+leak|distributed|consensus|raft|paxos|"
    r"architect(?:ure|ural)?|refactor\s+(?:the\s+)?(?:entire|whole|multi)|migration|"
    r"security\s+audit|cryptograph\w*|timing\s+attack|zero-?day|kernel|compiler|parser|ast\s+transform|"
    r"concurrency|async\s+bug|multithread\w*|lock-?free|database\s+index|query\s+plan|"
    r"production\s+incident|outage|root\s+cause|multi-?file|cross-?module|end-?to-?end|"
    r"optimize\s+(?:performance|latency|memory)|algorithm|dynamic\s+programming|"
    r"graph\s+(?:cycle|shortest)|formal\s+proof|reverse\s+engineer|oauth|jwt\s+vulnerab\w*|"
    r"sql\s+injection|ssrf|xss|csrf|deserializ\w*|vulnerabilit\w*|heap|stack\s+overflow|flaky\s+test|"
    r"regression\s+across|design\s+(?:a\s+)?(?:system|schema|protocol))\b",
    re.I,
)

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_STACK_TRACE_RE = re.compile(r"(?:Traceback \(most recent call last\)|Exception:|Error:\s+\S|at\s+\S+:\d+:\d+)")
_FILE_REF_RE = re.compile(r"\b[\w./\\-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|cpp|c|sql|yaml|yml|json)\b")


@dataclass
class RouteDecision:
    tier: str  # "cheap" | "frontier"
    confidence: float  # calibrated probability in [0.5, 1.0]
    escalate: bool
    difficulty_score: float  # 0.0 (trivial) .. 1.0 (very hard)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


def score_routing(
    prompt: str,
    total_context_chars: int = 0,
    has_tools: bool = False,
    has_images: bool = False,
    confidence_threshold: float = 0.72,
    temperature: float = 1.15,
) -> RouteDecision:
    """Compute a calibrated cheap vs frontier routing decision with safe escalation."""
    text = (prompt or "").strip()
    logit = -0.35  # Slight bias toward cheap only when clearly simple
    reasons: list[str] = []

    easy_hits = _EASY_TASK_RE.findall(text)
    hard_hits = _HARD_TASK_RE.findall(text)
    if easy_hits:
        delta = min(2.4, 1.35 * len(easy_hits))
        logit -= delta
        reasons.append(f"easy_signals={len(easy_hits)}")
    if hard_hits:
        delta = min(3.8, 1.65 * len(hard_hits))
        logit += delta
        reasons.append(f"hard_signals={len(hard_hits)}")

    code_blocks = len(_CODE_BLOCK_RE.findall(text))
    if code_blocks >= 2:
        logit += 1.0
        reasons.append(f"multi_code_blocks={code_blocks}")
    elif code_blocks == 1 and len(text) > 700:
        logit += 0.65
        reasons.append("long_code_block")

    if _STACK_TRACE_RE.search(text):
        logit += 1.15
        reasons.append("stack_trace")

    file_refs = set(_FILE_REF_RE.findall(text))
    if len(file_refs) >= 3:
        logit += 1.3
        reasons.append(f"multi_file_refs={len(file_refs)}")

    ctx_len = max(len(text), total_context_chars)
    if ctx_len >= 12_000:
        logit += 1.1
        reasons.append(f"large_context={ctx_len}c")
    elif ctx_len >= 4_000:
        logit += 0.55
        reasons.append(f"medium_context={ctx_len}c")
    elif ctx_len <= 140 and not hard_hits and not has_images:
        logit -= 0.75
        reasons.append("short_prompt")

    if has_images:
        logit += 0.9
        reasons.append("multimodal_image")
    if has_tools and hard_hits:
        logit += 0.45
        reasons.append("agent_tool_use")

    # Calibrated probability P(frontier)
    prob_frontier = _sigmoid(logit / max(0.25, temperature))
    raw_tier = "frontier" if prob_frontier >= 0.5 else "cheap"
    confidence = round(prob_frontier if raw_tier == "frontier" else (1.0 - prob_frontier), 3)

    # Ambiguous prompts safely escalate to frontier so quality never silently degrades.
    escalate = (raw_tier == "cheap") and (confidence < confidence_threshold)
    final_tier = "frontier" if escalate else raw_tier
    if escalate:
        reasons.append(f"escalated_low_conf({confidence:.2f}<{confidence_threshold:.2f})")

    return RouteDecision(
        tier=final_tier,
        confidence=confidence,
        escalate=escalate,
        difficulty_score=round(prob_frontier, 3),
        reasons=reasons,
    )
