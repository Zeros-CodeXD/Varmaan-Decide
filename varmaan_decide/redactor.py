"""Local deterministic secret & PII redactor with keyed reversible placeholders."""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from dataclasses import dataclass, field
from typing import Any

# Ordered most-specific first so overlapping patterns don't split a single token.
_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
            r"[\s\S]*?"
            r"-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
        ),
    ),
    ("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{32,}\b")),
    ("HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b")),
    ("STRIPE_KEY", re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{20,}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{12,}\.eyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\b")),
    (
        "DB_URI",
        re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^\s:@'\"`]+:[^\s@'\"`]+@[^\s'\"`]+", re.I),
    ),
    (
        "ENV_SECRET",
        re.compile(
            r"(?im)^((?:export\s+)?[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY|ACCESS_KEY)[A-Z0-9_]*\s*=\s*['\"]?)"
            r"([^\s'\"#]{12,})"
        ),
    ),
    (
        "BEARER_TOKEN",
        re.compile(r"(?i)(Authorization\s*:\s*Bearer\s+)([A-Za-z0-9._~+/=-]{20,})"),
    ),
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.(?:com|org|net)\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
)

_HIGH_ENTROPY_ASSIGN_RE = re.compile(
    r"(?i)\b([A-Za-z_][A-Za-z0-9_]*(?:_key|_secret|_token|_pwd|_pass)\s*[:=]\s*['\"])([A-Za-z0-9+/=_-]{24,})(['\"])"
)
_PLACEHOLDER_RE = re.compile(r"__VD_([A-Z_]+)_([0-9a-f]{10})__")


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(value)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


@dataclass
class RedactionResult:
    text: str
    redacted_count: int = 0
    kinds: dict[str, int] = field(default_factory=dict)
    mapping: dict[str, str] = field(default_factory=dict)


class SecretRedactor:
    """Replaces credentials/secrets with keyed placeholders before prompts leave the PC."""

    def __init__(self, key: bytes = b"varmaan-decide-default-session-key") -> None:
        self._key = key
        self._map: dict[str, str] = {}

    def _placeholder(self, kind: str, secret_value: str) -> str:
        digest = hmac.new(self._key, f"{kind}:{secret_value}".encode("utf-8"), hashlib.sha256).hexdigest()[:10]
        token = f"__VD_{kind}_{digest}__"
        self._map[token] = secret_value
        return token

    def _looks_like_placeholder(self, val: str, kind: str = "") -> bool:
        up = val.upper()
        if up.startswith("__VD_"):
            return True
        if kind == "AWS_ACCESS_KEY":
            return False
        return any(m in up for m in ("YOUR_", "REPLACE_", "PLACEHOLDER", "CHANGEME", "XXXX"))

    def redact_text(self, text: str) -> RedactionResult:
        if not text:
            return RedactionResult(text=text or "")
        out = text
        total = 0
        kinds: dict[str, int] = {}
        local_map: dict[str, str] = {}

        def record(kind: str, val: str) -> str:
            nonlocal total
            ph = self._placeholder(kind, val)
            total += 1
            kinds[kind] = kinds.get(kind, 0) + 1
            local_map[ph] = val
            return ph

        for kind, pat in _SECRET_RULES:
            if kind in {"ENV_SECRET", "BEARER_TOKEN"}:
                def _sub_kv(m: re.Match[str], _kind: str = kind) -> str:
                    prefix, val = m.group(1), m.group(2)
                    if self._looks_like_placeholder(val, _kind):
                        return m.group(0)
                    return prefix + record(_kind, val)

                out = pat.sub(_sub_kv, out)
            else:
                def _sub_whole(m: re.Match[str], _kind: str = kind) -> str:
                    val = m.group(0)
                    if self._looks_like_placeholder(val, _kind):
                        return val
                    return record(_kind, val)

                out = pat.sub(_sub_whole, out)

        def _sub_entropy(m: re.Match[str]) -> str:
            prefix, val, suffix = m.group(1), m.group(2), m.group(3)
            if self._looks_like_placeholder(val, "HIGH_ENTROPY") or _shannon_entropy(val) < 3.6:
                return m.group(0)
            return f"{prefix}{record('HIGH_ENTROPY', val)}{suffix}"

        out = _HIGH_ENTROPY_ASSIGN_RE.sub(_sub_entropy, out)
        return RedactionResult(text=out, redacted_count=total, kinds=kinds, mapping=local_map)

    def redact_obj(self, obj: Any) -> tuple[Any, int, dict[str, int]]:
        """Recursively redact strings inside OpenAI/Anthropic JSON payloads (skipping base64 image blobs)."""
        if isinstance(obj, str):
            res = self.redact_text(obj)
            return res.text, res.redacted_count, res.kinds
        if isinstance(obj, list):
            new_list = []
            total = 0
            kinds: dict[str, int] = {}
            for item in obj:
                v, c, k = self.redact_obj(item)
                new_list.append(v)
                total += c
                for kk, vv in k.items():
                    kinds[kk] = kinds.get(kk, 0) + vv
            return new_list, total, kinds
        if isinstance(obj, dict):
            new_dict: dict[str, Any] = {}
            total = 0
            kinds = {}
            is_media_source = obj.get("type") in {"base64", "image_url"}
            for key, val in obj.items():
                if key in {"data", "signature"} and is_media_source:
                    new_dict[key] = val
                    continue
                if key in {"model", "role", "type", "id", "call_id", "tool_use_id", "tool_call_id", "stop_reason"}:
                    new_dict[key] = val
                    continue
                v, c, k = self.redact_obj(val)
                new_dict[key] = v
                total += c
                for kk, vv in k.items():
                    kinds[kk] = kinds.get(kk, 0) + vv
            return new_dict, total, kinds
        return obj, 0, {}

    def restore_text(self, text: str) -> str:
        """Restore placeholders back to raw secrets only inside local responses if user opts in."""
        if not text or "__VD_" not in text:
            return text
        return _PLACEHOLDER_RE.sub(lambda m: self._map.get(m.group(0), m.group(0)), text)
