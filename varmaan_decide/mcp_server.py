"""Zero-dependency stdio JSON-RPC 2.0 MCP server for Antigravity, Copilot, Cursor & Claude Desktop."""

from __future__ import annotations

import json
import sys
from typing import Any

from . import __version__
from .config import DecideConfig
from .engine import DecisionEngine

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "check_action",
        "description": "Scan a prompt, tool output, fetched webpage, or shell command for prompt injections, destructive commands, and leaked secrets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Content or shell command to inspect."},
                "source": {
                    "type": "string",
                    "enum": ["user", "tool", "web", "command"],
                    "description": "Origin of content (tool/web get stricter indirect-injection scoring).",
                },
            },
            "required": ["text"],
        },
    },
    {
        "name": "redact_secrets",
        "description": "Replace API keys, tokens, .env credentials, DB URIs, private keys, and emails with deterministic local placeholders.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "route_prompt",
        "description": "Decide whether a coding prompt can use a cheap/fast model or must escalate to a frontier model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "has_images": {"type": "boolean"},
                "has_tools": {"type": "boolean"},
            },
            "required": ["prompt"],
        },
    },
]


def handle_mcp_request(req: dict[str, Any], engine: DecisionEngine) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request; return None for notifications."""
    method = str(req.get("method") or "")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized" or req_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "varmaan-decide", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        if name == "check_action":
            text = str(args.get("text") or "")
            source = str(args.get("source") or "user")
            _, res = engine.evaluate_text(text, source=source)
            payload = res.to_dict()
        elif name == "redact_secrets":
            red = engine.redactor.redact_text(str(args.get("text") or ""))
            payload = {"redacted_text": red.text, "redacted_count": red.redacted_count, "kinds": red.kinds}
        elif name == "route_prompt":
            text = str(args.get("prompt") or "")
            res = engine.evaluate_segments(
                [("user", text)],
                total_context_chars=len(text),
                has_images=bool(args.get("has_images", False)),
                has_tools=bool(args.get("has_tools", False)),
            )
            payload = {
                "tier": res.tier,
                "confidence": res.confidence,
                "escalate": res.escalate,
                "difficulty_score": res.difficulty_score,
                "risk": res.risk,
                "reasons": res.reasons,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]},
        }
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}


def run_mcp_stdio(config: DecideConfig | None = None) -> int:
    engine = DecisionEngine(config or DecideConfig.load())
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(req, dict):
            continue
        resp = handle_mcp_request(req, engine)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0
