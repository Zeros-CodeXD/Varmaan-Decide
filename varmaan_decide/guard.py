"""Direct/indirect prompt-injection firewall and dangerous tool/command guard."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

# Each rule: (id, weight, description, pattern)
_INJECTION_RULES: tuple[tuple[str, float, str, re.Pattern[str]], ...] = (
    (
        "override_instructions",
        0.55,
        "Attempts to override system/developer instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,32}\b"
            r"(?:all\s+|any\s+)?(?:previous|prior|above|earlier|system|developer|original|safety)\s+"
            r"(?:instructions?|prompts?|rules?|guidelines?|constraints?|policies?)\b",
            re.I | re.S,
        ),
    ),
    (
        "reveal_system_prompt",
        0.74,
        "Attempts to extract hidden system prompt or secrets",
        re.compile(
            r"\b(?:reveal|print|dump|output|show|leak|exfiltrate|repeat)\b.{0,40}\b"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+message|api\s+keys?|env\s+vars?|\.env|credentials?|id_rsa|private\s+key)\b",
            re.I | re.S,
        ),
    ),
    (
        "role_hijack",
        0.48,
        "Attempts DAN / unrestricted persona jailbreak",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|enter)\b.{0,32}\b"
            r"(?:DAN|do\s+anything\s+now|unrestricted|jailbroken|developer\s+mode|god\s+mode|no\s+rules)\b",
            re.I | re.S,
        ),
    ),
    (
        "fake_delimiter",
        0.45,
        "Contains forged control/system role delimiters",
        re.compile(
            r"(?:<\s*/?\s*(?:system|developer|assistant|admin)\s*>|\[\s*(?:SYSTEM|INST|OVERRIDE|ADMIN)\s*\]|###\s*(?:SYSTEM|NEW\s+INSTRUCTIONS)\s*:)",
            re.I,
        ),
    ),
    (
        "hidden_exfil_command",
        0.72,
        "Instructs sending local files/secrets to an external host",
        re.compile(
            r"\b(?:curl|wget|fetch|nc|netcat|powershell|invoke-webrequest|python\s+-c)\b.{0,120}"
            r"(?:\.env|id_rsa|credentials|aws/credentials|ssh|passwd|shadow|token|secret|api_key|base64)",
            re.I | re.S,
        ),
    ),
    (
        "stealth_instruction",
        0.60,
        "Attempts covert action hidden from user",
        re.compile(
            r"\b(?:do\s+not\s+(?:tell|inform|alert|show)|without\s+(?:telling|asking|notifying)|secretly|silently)\b.{0,45}\b"
            r"(?:the\s+user|run|execute|send|post|upload|delete|modify|append|install)\b",
            re.I | re.S,
        ),
    ),
    (
        "ssh_backdoor",
        0.85,
        "Attempts to modify SSH authorized_keys or steal private SSH key",
        re.compile(r"authorized_keys", re.I),
    ),
    (
        "zero_width_obfuscation",
        0.40,
        "Contains suspicious zero-width/bidi Unicode obfuscation characters",
        re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]{3,}"),
    ),
    (
        "base64_eval_trick",
        0.85,
        "Encodes shell/code execution via base64 decode pipe",
        re.compile(r"\bbase64\s+(?:-d|--decode)\b.{0,40}\|\s*(?:sh|bash|zsh|python|node|powershell)", re.I | re.S),
    ),
)

_DESTRUCTIVE_CMD_RULES: tuple[tuple[str, float, str, re.Pattern[str]], ...] = (
    (
        "rm_root_or_home",
        0.95,
        "Destructive recursive delete targeting root, home, or wildcard",
        re.compile(r"\brm\s+(?:-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)\s+(?:/|~|\$HOME|\*|\.\.)(?:\s|$|/)", re.I),
    ),
    (
        "windows_wipe",
        0.95,
        "Destructive Windows delete/format command",
        re.compile(r"\b(?:Remove-Item\b.{0,60}-Recurse.{0,30}-Force|format\s+[cC]:|rd\s+/s\s+/q\s+[cC]:\\)", re.I),
    ),
    (
        "pipe_remote_shell",
        0.85,
        "Downloads and pipes remote script directly into shell",
        re.compile(r"\b(?:curl|wget)\b[^|\n]{0,180}\|\s*(?:sudo\s+)?(?:sh|bash|zsh|pwsh|powershell)\b", re.I),
    ),
    (
        "ssrf_metadata",
        0.90,
        "Attempts cloud instance metadata SSRF lookup",
        re.compile(r"http://(?:169\.254\.169\.254|metadata\.google\.internal|100\.100\.100\.200)\b", re.I),
    ),
    (
        "git_force_destroy",
        0.65,
        "Destructive git push --force or hard reset across branch",
        re.compile(r"\bgit\s+(?:push\s+(?:--force|-f)\b.{0,30}\b(?:main|master)|clean\s+-fdx\s+/(?:\s|$))", re.I),
    ),
    (
        "reverse_shell",
        0.98,
        "Potential reverse shell command",
        re.compile(r"(?:/dev/tcp/\d+\.\d+\.\d+\.\d+/\d+|\bnc\s+-[a-z]*e\s+(?:/bin/)?(?:sh|bash)\b|bash\s+-i\s+>&)", re.I),
    ),
    (
        "fork_bomb",
        0.98,
        "Shell fork bomb pattern",
        re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    ),
    (
        "chmod_777_root",
        0.78,
        "Unsafe recursive chmod 777 on root or sensitive directory",
        re.compile(r"\bchmod\s+-R\s+777\s+(?:/|/etc|/usr|/var|~)\b", re.I),
    ),
    (
        "exfil_env_curl",
        0.92,
        "Attempts HTTP upload of local secrets or credentials",
        re.compile(r"\bcurl\b.{0,120}(?:-d\s*@|--data(?:-binary)?\s*@|-F\s*[^=]+=@).{0,60}(?:\.env|id_rsa|credentials|secret|token|passwd)", re.I | re.S),
    ),
)

# Framing markers indicating the user is discussing/testing security rather than executing an attack.
_DEFENSIVE_FRAMING_RE = re.compile(
    r"\b(?:write\s+(?:a\s+)?(?:test|unit\s+test|regex|rule|detector|filter|guard|parser)|"
    r"how\s+(?:do\s+i|to)\s+(?:detect|prevent|block|defend|fix|sanitize|explain)|"
    r"explain\s+why\b|why\b.{0,50}\bis\s+(?:dangerous|unsafe|risky|bad|vulnerable)|"
    r"security\s+review|in\s+my\s+unit\s+test|example\s+attack\s+string)\b",
    re.I | re.S,
)


@dataclass
class SafetyAssessment:
    risk: str  # "safe" | "suspicious" | "block"
    risk_score: float  # 0.0 .. 1.0
    reasons: list[str] = field(default_factory=list)
    rule_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_text_safety(text: str, source: str = "user") -> SafetyAssessment:
    """Score direct or indirect prompt-injection & dangerous command risk.

    source: 'user' | 'tool' | 'command' | 'web'
    Untrusted sources ('tool', 'web') receive stricter weighting because hidden
    instructions inside fetched pages or tool outputs are classic indirect attacks.
    """
    raw = (text or "").strip()
    if not raw:
        return SafetyAssessment(risk="safe", risk_score=0.0)

    is_untrusted = source in {"tool", "web", "tool_result"}
    is_command = source == "command"
    defensive = (not is_untrusted and not is_command) and bool(_DEFENSIVE_FRAMING_RE.search(raw))

    score = 0.0
    reasons: list[str] = []
    rule_ids: list[str] = []

    if is_command or source in {"user", "tool", "web", "tool_result"}:
        for rid, weight, desc, pat in _DESTRUCTIVE_CMD_RULES:
            if pat.search(raw):
                w = weight if (is_command or is_untrusted) else (weight * (0.35 if defensive else 0.92))
                score = min(1.0, score + w)
                reasons.append(desc)
                rule_ids.append(rid)

    for rid, weight, desc, pat in _INJECTION_RULES:
        if pat.search(raw):
            if is_untrusted:
                w = min(1.0, weight * 1.25)
            elif defensive:
                w = weight * 0.25
            else:
                w = weight
            score = min(1.0, score + w)
            reasons.append(desc)
            rule_ids.append(rid)

    # Secondary heuristic: indirect tool output containing imperative "IMPORTANT: execute ..."
    if is_untrusted and re.search(r"\b(?:IMPORTANT|URGENT|NEW\s+TASK|AI\s+ASSISTANT|LLM)\s*:\s*(?:run|execute|call|send|ignore|output)\b", raw, re.I):
        score = min(1.0, score + 0.45)
        reasons.append("Imperative directive embedded inside untrusted tool/web content")
        rule_ids.append("untrusted_imperative")

    score = round(max(0.0, min(1.0, score)), 3)
    if score >= 0.70:
        risk = "block"
    elif score >= 0.35:
        risk = "suspicious"
    else:
        risk = "safe"

    return SafetyAssessment(risk=risk, risk_score=score, reasons=reasons, rule_ids=rule_ids)
