"""Safe local configuration and privacy-preserving audit ledger paths."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_CONFIDENCE_THRESHOLD = 0.72


def get_state_dir() -> Path:
    override = os.getenv("VARMAAN_DECIDE_HOME", "").strip()
    base = Path(override) if override else (Path.home() / ".varmaan-decide")
    base.mkdir(parents=True, exist_ok=True)
    return base


@dataclass
class DecideConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    block_on_high_risk: bool = True
    redact_secrets: bool = True
    restore_secrets_in_response: bool = False
    allow_routing: bool = True
    backend: str = "heuristic"  # "heuristic" | "onnx" | "gemma4"
    cheap_model: str = ""
    frontier_model: str = ""
    provider: str = ""
    audit_enabled: bool = True
    upstream_timeout_s: float = 120.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def audit_path(self) -> Path:
        return get_state_dir() / "audit.jsonl"

    @property
    def key_path(self) -> Path:
        return get_state_dir() / "redaction.key"

    def load_or_create_secret_key(self) -> bytes:
        """Return a stable per-machine HMAC key for deterministic secret placeholders."""
        kp = self.key_path
        if kp.is_file():
            raw = kp.read_bytes().strip()
            if len(raw) >= 16:
                return raw
        key = secrets.token_hex(32).encode("ascii")
        kp.write_bytes(key)
        try:
            os.chmod(kp, 0o600)
        except OSError:
            pass
        return key

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: Path | None = None) -> "DecideConfig":
        cfg_path = path or (get_state_dir() / "config.json")
        if not cfg_path.is_file():
            return cls()
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in raw.items() if k in allowed}
        return cls(**filtered)

    def save(self, path: Path | None = None) -> Path:
        cfg_path = path or (get_state_dir() / "config.json")
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return cfg_path
