"""Zero-config provider auto-detection and built-in cheap/frontier model pairings."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    protocol: str  # "openai" | "anthropic"
    env_var: str
    default_base_url: str
    cheap_model: str
    frontier_model: str
    cheap_in_per_1m: float
    cheap_out_per_1m: float
    frontier_in_per_1m: float
    frontier_out_per_1m: float


# Built-in smart model pairs (users never have to type model IDs unless they want to).
# Reference prices are approximate list USD per 1M tokens for transparent cost estimates.
PROVIDER_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="anthropic",
        protocol="anthropic",
        env_var="ANTHROPIC_API_KEY",
        default_base_url="https://api.anthropic.com",
        cheap_model="claude-haiku-4-5",
        frontier_model="claude-sonnet-4-6",
        cheap_in_per_1m=1.0,
        cheap_out_per_1m=5.0,
        frontier_in_per_1m=3.0,
        frontier_out_per_1m=15.0,
    ),
    ProviderSpec(
        name="openai",
        protocol="openai",
        env_var="OPENAI_API_KEY",
        default_base_url="https://api.openai.com/v1",
        cheap_model="gpt-4.1-mini",
        frontier_model="gpt-4.1",
        cheap_in_per_1m=0.40,
        cheap_out_per_1m=1.60,
        frontier_in_per_1m=2.0,
        frontier_out_per_1m=8.0,
    ),
    ProviderSpec(
        name="gemini",
        protocol="openai",
        env_var="GEMINI_API_KEY",
        default_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        cheap_model="gemini-2.5-flash",
        frontier_model="gemini-2.5-pro",
        cheap_in_per_1m=0.15,
        cheap_out_per_1m=0.60,
        frontier_in_per_1m=1.25,
        frontier_out_per_1m=10.0,
    ),
    ProviderSpec(
        name="openrouter",
        protocol="openai",
        env_var="OPENROUTER_API_KEY",
        default_base_url="https://openrouter.ai/api/v1",
        cheap_model="google/gemini-2.5-flash",
        frontier_model="anthropic/claude-sonnet-4.6",
        cheap_in_per_1m=0.15,
        cheap_out_per_1m=0.60,
        frontier_in_per_1m=3.0,
        frontier_out_per_1m=15.0,
    ),
    ProviderSpec(
        name="deepseek",
        protocol="openai",
        env_var="DEEPSEEK_API_KEY",
        default_base_url="https://api.deepseek.com/v1",
        cheap_model="deepseek-chat",
        frontier_model="deepseek-reasoner",
        cheap_in_per_1m=0.27,
        cheap_out_per_1m=1.10,
        frontier_in_per_1m=0.55,
        frontier_out_per_1m=2.19,
    ),
)

PROVIDER_MAP: dict[str, ProviderSpec] = {p.name: p for p in PROVIDER_SPECS}


@dataclass
class DetectedProvider:
    name: str
    protocol: str
    base_url: str
    cheap_model: str
    frontier_model: str
    source: str  # "env" | "ollama" | "none"
    cheap_in_per_1m: float = 0.0
    cheap_out_per_1m: float = 0.0
    frontier_in_per_1m: float = 0.0
    frontier_out_per_1m: float = 0.0
    available_models: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_ollama_models(base_url: str = "http://127.0.0.1:11434", timeout_s: float = 0.8) -> list[str]:
    """Quickly probe local Ollama for installed models without hanging if not running."""
    url = base_url.rstrip("/") + "/api/tags"
    req = urllib.request.Request(url, headers={"User-Agent": "varmaan-decide/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return []
    models = data.get("models") or []
    return [str(m["name"]) for m in models if isinstance(m, dict) and m.get("name")]


def _estimate_ollama_pair(models: list[str]) -> tuple[str, str]:
    """Pick smallest and largest installed Ollama tag heuristically by parameter hint."""
    import re

    def size_key(name: str) -> float:
        m = re.search(r"(\d+(?:\.\d+)?)b\b", name.lower())
        return float(m.group(1)) if m else 7.0

    ordered = sorted(models, key=size_key)
    return ordered[0], ordered[-1]


def detect_providers(
    env: dict[str, str] | None = None,
    check_ollama: bool = True,
) -> list[DetectedProvider]:
    """Auto-detect all configured cloud API providers and local Ollama (never prints key values)."""
    environ = os.environ if env is None else env
    found: list[DetectedProvider] = []
    for spec in PROVIDER_SPECS:
        key_val = (environ.get(spec.env_var) or "").strip()
        if not key_val:
            continue
        base_override = ""
        if spec.name == "anthropic":
            base_override = (environ.get("VARMAAN_ANTHROPIC_UPSTREAM") or "").strip()
        elif spec.name == "openai":
            base_override = (environ.get("VARMAAN_OPENAI_UPSTREAM") or "").strip()
        found.append(
            DetectedProvider(
                name=spec.name,
                protocol=spec.protocol,
                base_url=(base_override or spec.default_base_url).rstrip("/"),
                cheap_model=spec.cheap_model,
                frontier_model=spec.frontier_model,
                source="env",
                cheap_in_per_1m=spec.cheap_in_per_1m,
                cheap_out_per_1m=spec.cheap_out_per_1m,
                frontier_in_per_1m=spec.frontier_in_per_1m,
                frontier_out_per_1m=spec.frontier_out_per_1m,
            )
        )

    if check_ollama:
        ollama_host = (environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
        if not ollama_host.startswith(("http://", "https://")):
            ollama_host = "http://" + ollama_host
        ollama_models = probe_ollama_models(ollama_host)
        if ollama_models:
            cheap, big = _estimate_ollama_pair(ollama_models)
            found.append(
                DetectedProvider(
                    name="ollama",
                    protocol="openai",
                    base_url=ollama_host.rstrip("/") + "/v1",
                    cheap_model=cheap,
                    frontier_model=big,
                    source="ollama",
                    cheap_in_per_1m=0.0,
                    cheap_out_per_1m=0.0,
                    frontier_in_per_1m=0.0,
                    frontier_out_per_1m=0.0,
                    available_models=ollama_models,
                )
            )
    return found


def pick_primary_provider(
    protocol: str,
    preferred: str = "",
    env: dict[str, str] | None = None,
    check_ollama: bool = True,
) -> DetectedProvider:
    """Select the best matching detected provider for an incoming protocol ('openai' or 'anthropic')."""
    detected = detect_providers(env=env, check_ollama=check_ollama)
    if preferred:
        for p in detected:
            if p.name == preferred and (p.protocol == protocol or protocol == "any"):
                return p
    for p in detected:
        if p.protocol == protocol:
            return p
    # Fallback spec when nothing is configured (still lets safety guard + secret redaction run locally)
    spec = PROVIDER_MAP["anthropic" if protocol == "anthropic" else "openai"]
    return DetectedProvider(
        name=spec.name,
        protocol=spec.protocol,
        base_url=spec.default_base_url,
        cheap_model=spec.cheap_model,
        frontier_model=spec.frontier_model,
        source="none",
        cheap_in_per_1m=spec.cheap_in_per_1m,
        cheap_out_per_1m=spec.cheap_out_per_1m,
        frontier_in_per_1m=spec.frontier_in_per_1m,
        frontier_out_per_1m=spec.frontier_out_per_1m,
    )


def estimate_cost_usd(
    in_tokens: int,
    out_tokens: int,
    in_per_1m: float,
    out_per_1m: float,
) -> float:
    return max(0.0, (in_tokens * in_per_1m + out_tokens * out_per_1m) / 1_000_000.0)


def lookup_model_pricing(model: str, provider: DetectedProvider) -> tuple[float, float]:
    """Return approximate (input_usd_per_1m, output_usd_per_1m) for a model name."""
    ml = (model or "").lower()
    if any(k in ml for k in ("haiku", "mini", "nano", "flash", "lite")):
        return provider.cheap_in_per_1m, provider.cheap_out_per_1m
    if provider.source == "ollama":
        return 0.0, 0.0
    return provider.frontier_in_per_1m, provider.frontier_out_per_1m
