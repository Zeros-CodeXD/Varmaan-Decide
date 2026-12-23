"""Zero-config CLI for Varmaan Decide: start | claude | codex | aider | opencode | scan | route | status | mcp | bench."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from . import __version__
from .config import DEFAULT_HOST, DEFAULT_PORT, DecideConfig
from .engine import DecisionEngine
from .mcp_server import run_mcp_stdio
from .providers import detect_providers
from .proxy import DecideProxyServer, start_proxy_background


def _print_providers() -> None:
    found = detect_providers()
    if not found:
        print("Providers detected: none yet (local secret redaction & safety firewall still work with zero keys!).")
        return
    print("Providers auto-detected:")
    for p in found:
        print(f"  - {p.name:10s} [{p.source}] cheap={p.cheap_model}  frontier={p.frontier_model}")


def _run_wrapped_tool(tool_name: str, tool_args: list[str], cfg: DecideConfig) -> int:
    exe = shutil.which(tool_name)
    if not exe:
        print(f"Error: '{tool_name}' was not found on PATH.", file=sys.stderr)
        return 127
    # Ephemeral port so nothing conflicts and nothing is modified permanently on disk.
    cfg.port = 0
    engine = DecisionEngine(cfg)
    srv, _ = start_proxy_background(cfg, engine=engine)
    port = srv.server_address[1]
    base_url = f"http://{cfg.host}:{port}"

    env = dict(os.environ)
    env["ANTHROPIC_BASE_URL"] = base_url
    env["OPENAI_BASE_URL"] = base_url + "/v1"
    env["OPENAI_API_BASE"] = base_url + "/v1"
    print(f"[varmaan-decide v{__version__}] Guard & router active at {base_url} (dashboard: {base_url}/)")
    before = engine.ledger.stats()
    try:
        proc = subprocess.run([exe, *tool_args], env=env, check=False)
        return proc.returncode
    finally:
        srv.shutdown()
        srv.server_close()
        after = engine.ledger.stats()
        d_req = after["total_requests"] - before["total_requests"]
        d_blk = after["blocked"] - before["blocked"]
        d_sec = after["secrets_redacted"] - before["secrets_redacted"]
        d_sav = after["est_saved_usd"] - before["est_saved_usd"]
        print(
            f"[varmaan-decide] Session summary: requests={d_req} blocked={d_blk} "
            f"secrets_redacted={d_sec} est_saved=${d_sav:.4f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="varmaan-decide",
        description="Zero-config local safety guard, secret redactor & model router for AI coding agents.",
    )
    parser.add_argument("--version", action="version", version=f"varmaan-decide {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_start = sub.add_parser("start", help="Run the local OpenAI + Anthropic proxy and live dashboard.")
    p_start.add_argument("--host", default=DEFAULT_HOST)
    p_start.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_start.add_argument("--provider", default="", help="Optional preferred provider (anthropic/openai/gemini/openrouter/deepseek/ollama)")
    p_start.add_argument("--cheap-model", default="", help="Optional override for cheap model ID")
    p_start.add_argument("--frontier-model", default="", help="Optional override for frontier model ID")
    p_start.add_argument("--backend", default="heuristic", choices=["heuristic", "onnx", "gemma4"])
    p_start.add_argument("--threshold", type=float, default=0.72, help="Confidence threshold before auto-escalating to frontier")
    p_start.add_argument("--no-routing", action="store_true", help="Disable model switching (safety & redaction only)")
    p_start.add_argument("--no-redact", action="store_true", help="Disable secret redaction")
    p_start.add_argument("--restore-secrets", action="store_true", help="Restore redacted placeholders in responses returned to local client")

    p_scan = sub.add_parser("scan", help="Inspect text/command for prompt injection, dangerous ops, and leaked secrets.")
    p_scan.add_argument("text", help="Text or command to scan")
    p_scan.add_argument("--source", default="user", choices=["user", "tool", "web", "command"])

    p_route = sub.add_parser("route", help="Show calibrated cheap vs frontier routing decision for a prompt.")
    p_route.add_argument("prompt", help="Prompt text")
    p_route.add_argument("--threshold", type=float, default=0.72)

    sub.add_parser("status", help="Show auto-detected providers and local audit stats.")
    sub.add_parser("mcp", help="Run stdio JSON-RPC 2.0 MCP server (for Antigravity / Copilot / Cursor).")
    sub.add_parser("bench", help="Run the reproducible local safety, redaction, and routing benchmark.")

    for tool_cmd in ("claude", "codex", "aider", "opencode"):
        pt = sub.add_parser(tool_cmd, help=f"Launch '{tool_cmd}' wrapped through an ephemeral Varmaan Decide proxy.")
        pt.add_argument("args", nargs=argparse.REMAINDER)

    p_run = sub.add_parser("run", help="Launch any CLI coding tool wrapped through Varmaan Decide.")
    p_run.add_argument("tool", help="Executable name (e.g. claude, codex, aider, opencode)")
    p_run.add_argument("args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    cfg = DecideConfig.load()

    if args.command in {None, "status"}:
        engine = DecisionEngine(cfg)
        print(f"varmaan-decide v{__version__} (backend={engine.backend_name})")
        _print_providers()
        print("Stats:", json.dumps(engine.ledger.stats(), indent=2))
        return 0

    if args.command == "start":
        cfg.host = args.host
        cfg.port = args.port
        cfg.provider = args.provider
        cfg.cheap_model = args.cheap_model
        cfg.frontier_model = args.frontier_model
        cfg.backend = args.backend
        cfg.confidence_threshold = args.threshold
        cfg.allow_routing = not args.no_routing
        cfg.redact_secrets = not args.no_redact
        cfg.restore_secrets_in_response = args.restore_secrets
        if cfg.host not in {"127.0.0.1", "localhost", "::1"}:
            print(f"WARNING: binding to non-loopback host '{cfg.host}' exposes your local proxy on the network.", file=sys.stderr)

        engine = DecisionEngine(cfg)
        srv = DecideProxyServer((cfg.host, cfg.port), cfg, engine)
        print(f"varmaan-decide v{__version__} listening on http://{cfg.host}:{cfg.port}")
        print(f"  Dashboard : http://{cfg.host}:{cfg.port}/")
        print(f"  OpenAI URL: http://{cfg.host}:{cfg.port}/v1")
        print(f"  Anthropic : http://{cfg.host}:{cfg.port}")
        if engine.backend_note:
            print(f"  Note      : {engine.backend_note}")
        _print_providers()
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping Varmaan Decide.")
        finally:
            srv.server_close()
        return 0

    if args.command == "scan":
        engine = DecisionEngine(cfg)
        redacted, res = engine.evaluate_text(args.text, source=args.source)
        print(json.dumps({"decision": res.to_dict(), "redacted_text": redacted}, indent=2))
        return 2 if res.action == "block" else 0

    if args.command == "route":
        cfg.confidence_threshold = args.threshold
        engine = DecisionEngine(cfg)
        _, res = engine.evaluate_text(args.prompt, source="user")
        print(json.dumps({
            "tier": res.tier,
            "confidence": res.confidence,
            "escalate": res.escalate,
            "difficulty_score": res.difficulty_score,
            "risk": res.risk,
            "reasons": res.reasons,
            "latency_ms": res.latency_ms,
        }, indent=2))
        return 0

    if args.command == "mcp":
        return run_mcp_stdio(cfg)

    if args.command == "bench":
        from bench.run_bench import main as bench_main

        return bench_main([])

    if args.command in {"claude", "codex", "aider", "opencode"}:
        tool_args = list(args.args)
        if tool_args and tool_args[0] == "--":
            tool_args = tool_args[1:]
        return _run_wrapped_tool(args.command, tool_args, cfg)

    if args.command == "run":
        tool_args = list(args.args)
        if tool_args and tool_args[0] == "--":
            tool_args = tool_args[1:]
        return _run_wrapped_tool(args.tool, tool_args, cfg)

    return 1


if __name__ == "__main__":
    sys.exit(main())
