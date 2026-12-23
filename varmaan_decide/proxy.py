"""Zero-dependency OpenAI + Anthropic local reverse proxy with redaction, guard, and routing."""

from __future__ import annotations

import html as html_lib
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from . import __version__
from .config import DecideConfig
from .engine import DecisionEngine, DecisionResult, hash_prompt_preview
from .providers import DetectedProvider, estimate_cost_usd, lookup_model_pricing, pick_primary_provider

_HOP_BY_HOP = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "upgrade",
    "accept-encoding",
}

_BLOCKED_METADATA_HOSTS = {"169.254.169.254", "metadata.google.internal", "100.100.100.200"}


def _is_safe_upstream(url: str) -> tuple[bool, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False, f"Unsupported upstream scheme: {parsed.scheme}"
    host = (parsed.hostname or "").lower()
    if not host:
        return False, "Missing upstream host"
    if host in _BLOCKED_METADATA_HOSTS:
        return False, f"Blocked metadata host: {host}"
    return True, ""


def _extract_text_from_blocks(content: Any) -> tuple[list[tuple[str, str]], bool]:
    """Extract (source, text) segments and whether images are present from OpenAI/Anthropic blocks."""
    segments: list[tuple[str, str]] = []
    has_images = False
    if isinstance(content, str):
        return ([("", content)] if content else []), False
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                segments.append(("", part))
                continue
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "").lower()
            if ptype in {"image", "image_url", "input_image"}:
                has_images = True
            elif ptype in {"text", "input_text", "output_text"} and isinstance(part.get("text"), str):
                segments.append(("", part["text"]))
            elif ptype == "tool_result":
                inner, inner_img = _extract_text_from_blocks(part.get("content"))
                has_images = has_images or inner_img
                for _, t in inner:
                    segments.append(("tool", t))
            elif ptype == "tool_use":
                segments.append(("command", json.dumps(part.get("input") or {}, ensure_ascii=False)))
    return segments, has_images


def extract_request_signals(
    protocol: str,
    path: str,
    payload: dict[str, Any],
) -> tuple[list[tuple[str, str]], int, bool, bool]:
    """Return (typed_segments, total_context_chars, has_tools, has_images) from request JSON."""
    segments: list[tuple[str, str]] = []
    has_tools = bool(payload.get("tools"))
    has_images = False
    total_chars = 0

    if protocol == "anthropic":
        sys_val = payload.get("system")
        if sys_val:
            total_chars += len(json.dumps(sys_val, ensure_ascii=False))
        for msg in payload.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user").lower()
            raw_content = msg.get("content")
            total_chars += len(json.dumps(raw_content, ensure_ascii=False))
            parts, img = _extract_text_from_blocks(raw_content)
            has_images = has_images or img
            for forced_src, txt in parts:
                segments.append((forced_src or ("user" if role == "user" else "assistant"), txt))
    elif path.startswith("/v1/responses"):
        instr = payload.get("instructions")
        if isinstance(instr, str):
            total_chars += len(instr)
        inp = payload.get("input")
        if isinstance(inp, str):
            total_chars += len(inp)
            segments.append(("user", inp))
        elif isinstance(inp, list):
            for item in inp:
                if not isinstance(item, dict):
                    continue
                itype = str(item.get("type") or "").lower()
                total_chars += len(json.dumps(item, ensure_ascii=False))
                if itype == "function_call_output":
                    out = item.get("output")
                    segments.append(("tool", out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)))
                elif itype == "function_call":
                    segments.append(("command", str(item.get("arguments") or "")))
                else:
                    role = str(item.get("role") or "user").lower()
                    parts, img = _extract_text_from_blocks(item.get("content"))
                    has_images = has_images or img
                    for forced_src, txt in parts:
                        segments.append((forced_src or ("user" if role == "user" else "assistant"), txt))
    else:
        for msg in payload.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user").lower()
            raw_content = msg.get("content")
            total_chars += len(json.dumps(raw_content, ensure_ascii=False))
            if role == "tool":
                parts, img = _extract_text_from_blocks(raw_content)
                has_images = has_images or img
                for _, txt in parts:
                    segments.append(("tool", txt))
            elif role == "user":
                parts, img = _extract_text_from_blocks(raw_content)
                has_images = has_images or img
                for forced_src, txt in parts:
                    segments.append((forced_src or "user", txt))
            elif role == "assistant":
                tcs = msg.get("tool_calls") or []
                for tc in tcs:
                    if isinstance(tc, dict):
                        fn = tc.get("function") or {}
                        segments.append(("command", str(fn.get("arguments") or "")))

    # Focus safety check on the most recent window (prevents ancient turns from poisoning routing),
    # while checking ALL untrusted tool outputs from the latest turns.
    latest_segments: list[tuple[str, str]] = []
    for src, txt in segments[-8:]:
        if src in {"user", "tool", "web", "command"}:
            latest_segments.append((src, txt))
    return latest_segments, total_chars, has_tools, has_images


def _estimate_tokens_from_chars(chars: int) -> int:
    return max(1, chars // 4) if chars > 0 else 0


def _parse_usage_from_json(protocol: str, body: dict[str, Any]) -> tuple[int, int]:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return 0, 0
    if protocol == "anthropic":
        return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
    in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    return in_tok, out_tok


def _parse_usage_from_sse(text: str) -> tuple[int, int]:
    in_tok, out_tok = 0, 0
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        usage = obj.get("usage")
        if isinstance(usage, dict):
            in_tok = max(in_tok, int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0))
            out_tok = max(out_tok, int(usage.get("completion_tokens") or usage.get("output_tokens") or 0))
        msg = obj.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
            mu = msg["usage"]
            in_tok = max(in_tok, int(mu.get("input_tokens") or 0))
            out_tok = max(out_tok, int(mu.get("output_tokens") or 0))
        resp = obj.get("response")
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            ru = resp["usage"]
            in_tok = max(in_tok, int(ru.get("input_tokens") or ru.get("prompt_tokens") or 0))
            out_tok = max(out_tok, int(ru.get("output_tokens") or ru.get("completion_tokens") or 0))
    return in_tok, out_tok


def _render_dashboard_html(stats: dict[str, Any], cfg: DecideConfig, providers: list[DetectedProvider]) -> str:
    prov_rows = "".join(
        f"<tr><td>{html_lib.escape(p.name)}</td><td>{html_lib.escape(p.cheap_model)}</td>"
        f"<td>{html_lib.escape(p.frontier_model)}</td><td>{html_lib.escape(p.source)}</td></tr>"
        for p in providers
    ) or "<tr><td colspan='4' style='color:#94a3b8'>No API keys or Ollama detected yet (local secret/safety guard still active).</td></tr>"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Varmaan Decide — Local Firewall &amp; Router</title>
  <style>
    :root {{ --bg:#09090b; --card:#111114; --border:#27272a; --ink:#f4f4f5; --muted:#a1a1aa; --accent:#10b981; --warn:#f59e0b; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:system-ui,-apple-system,'Segoe UI',sans-serif; background:var(--bg); color:var(--ink); padding:2rem 1.25rem; line-height:1.5; }}
    main {{ max-width:960px; margin:0 auto; display:grid; gap:1.25rem; }}
    h1 {{ margin:0; font-size:1.35rem; letter-spacing:-.02em; }}
    .sub {{ color:var(--muted); font-size:.9rem; margin:.25rem 0 0; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:.85rem; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:1rem; }}
    .k {{ color:var(--muted); font-size:.75rem; text-transform:uppercase; font-weight:600; }}
    .v {{ font-size:1.5rem; font-weight:700; font-variant-numeric:tabular-nums; margin-top:.2rem; }}
    table {{ width:100%; border-collapse:collapse; font-size:.875rem; }}
    th, td {{ text-align:left; padding:.65rem .75rem; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); font-weight:600; font-size:.75rem; text-transform:uppercase; }}
    tr:last-child td {{ border-bottom:0; }}
    .pill {{ display:inline-block; background:rgba(16,185,129,.12); color:var(--accent); border:1px solid rgba(16,185,129,.35); padding:.15rem .55rem; border-radius:999px; font-size:.75rem; font-weight:600; }}
    code {{ background:#18181b; padding:.12rem .35rem; border-radius:6px; font-size:.85em; }}
  </style>
</head>
<body>
  <main>
    <header style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap;">
      <div>
        <h1>Varmaan Decide <span class="pill">v{html_lib.escape(__version__)} · local</span></h1>
        <p class="sub">Zero-config secret redactor, prompt-injection guard &amp; model router on <code>http://{html_lib.escape(cfg.host)}:{cfg.port}</code></p>
      </div>
    </header>
    <section class="grid">
      <div class="card"><div class="k">Requests</div><div class="v">{stats['total_requests']}</div></div>
      <div class="card"><div class="k">Blocked Attacks</div><div class="v" style="color:var(--warn)">{stats['blocked']}</div></div>
      <div class="card"><div class="k">Secrets Redacted</div><div class="v">{stats['secrets_redacted']}</div></div>
      <div class="card"><div class="k">Cheap / Frontier</div><div class="v">{stats['cheap_routed']} / {stats['frontier_routed']}</div></div>
      <div class="card"><div class="k">Est. Saved (USD)</div><div class="v" style="color:var(--accent)">${stats['est_saved_usd']:.4f}</div></div>
    </section>
    <section class="card">
      <div class="k" style="margin-bottom:.6rem;">Auto-Detected Providers</div>
      <table>
        <thead><tr><th>Provider</th><th>Cheap Tier</th><th>Frontier Tier</th><th>Source</th></tr></thead>
        <tbody>{prov_rows}</tbody>
      </table>
    </section>
    <section class="card" style="font-size:.85rem;color:var(--muted);">
      Privacy guarantee: bound to <code>127.0.0.1</code> only. Raw prompts, API keys, and secrets are never written to <code>audit.jsonl</code>. Cost savings are approximate list-rate estimates.
    </section>
  </main>
</body>
</html>"""


class DecideProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        config: DecideConfig,
        engine: DecisionEngine,
        env: dict[str, str] | None = None,
        check_ollama: bool = True,
    ) -> None:
        self.config = config
        self.engine = engine
        self.env = env
        self.check_ollama = check_ollama
        super().__init__(server_address, _DecideProxyHandler)


class _DecideProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep terminal output quiet and never leak request lines

    def _send_json(self, code: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _srv(self) -> DecideProxyServer:
        return self.server  # type: ignore[return-value]

    def do_GET(self) -> None:  # noqa: N802
        srv = self._srv()
        path = urllib.parse.urlparse(self.path).path
        if path == "/health":
            self._send_json(200, {"status": "ok", "version": __version__, "backend": srv.engine.backend_name})
            return
        if path == "/stats":
            self._send_json(200, srv.engine.ledger.stats())
            return
        if path == "/v1/models":
            prov = pick_primary_provider("openai", srv.config.provider, env=srv.env, check_ollama=srv.check_ollama)
            data = [
                {"id": prov.cheap_model, "object": "model", "owned_by": prov.name},
                {"id": prov.frontier_model, "object": "model", "owned_by": prov.name},
            ]
            self._send_json(200, {"object": "list", "data": data})
            return
        if path in {"/", "/dashboard"}:
            from .providers import detect_providers

            provs = detect_providers(env=srv.env, check_ollama=srv.check_ollama)
            body = _render_dashboard_html(srv.engine.ledger.stats(), srv.config, provs).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}", "type": "not_found"}})

    def do_POST(self) -> None:  # noqa: N802
        srv = self._srv()
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/v1/messages"):
            self._handle_llm_request("anthropic", path)
            return
        if path.startswith(("/v1/chat/completions", "/v1/responses")):
            self._handle_llm_request("openai", path)
            return
        self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}", "type": "not_found"}})

    def _build_upstream_url(self, provider: DetectedProvider, path: str) -> str:
        base = provider.base_url.rstrip("/")
        if base.endswith("/v1") and path.startswith("/v1/"):
            return base + path[3:]
        return base + path

    def _select_model(self, requested: str, decision: DecisionResult, provider: DetectedProvider, cfg: DecideConfig) -> str:
        if not cfg.allow_routing:
            return requested or provider.frontier_model
        if decision.tier == "cheap":
            return cfg.cheap_model or provider.cheap_model or requested
        return requested or cfg.frontier_model or provider.frontier_model

    def _forward(
        self,
        url: str,
        payload_bytes: bytes,
        cfg: DecideConfig,
    ) -> urllib.response.addinfourl:
        ok, err = _is_safe_upstream(url)
        if not ok:
            raise ValueError(err)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        for k, v in self.headers.items():
            if k.lower() in _HOP_BY_HOP or k.lower() == "content-type":
                continue
            headers[k] = v
        req = urllib.request.Request(url, data=payload_bytes, headers=headers, method="POST")
        return urllib.request.urlopen(req, timeout=cfg.upstream_timeout_s)

    def _record_audit(
        self,
        protocol: str,
        prompt_hash: str,
        decision: DecisionResult,
        requested_model: str,
        selected_model: str,
        provider: DetectedProvider,
        in_tok: int,
        out_tok: int,
    ) -> None:
        sel_in_p, sel_out_p = lookup_model_pricing(selected_model, provider)
        base_in_p, base_out_p = lookup_model_pricing(requested_model or provider.frontier_model, provider)
        spent = estimate_cost_usd(in_tok, out_tok, sel_in_p, sel_out_p)
        would_spend = estimate_cost_usd(in_tok, out_tok, base_in_p, base_out_p)
        saved = max(0.0, would_spend - spent)
        self._srv().engine.ledger.record({
            "ts": round(time.time(), 3),
            "protocol": protocol,
            "prompt_hash": prompt_hash,
            "action": decision.action,
            "tier": decision.tier,
            "confidence": decision.confidence,
            "escalate": decision.escalate,
            "risk": decision.risk,
            "risk_score": decision.risk_score,
            "secrets_redacted": decision.secrets_redacted,
            "model_requested": requested_model,
            "model_selected": selected_model,
            "provider": provider.name,
            "latency_ms": decision.latency_ms,
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "est_spent_usd": round(spent, 6),
            "est_saved_usd": round(saved, 6),
        })

    def _handle_llm_request(self, protocol: str, path: str) -> None:
        srv = self._srv()
        cfg = srv.config
        raw = self._read_body()
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": {"message": "Request body must be a JSON object.", "type": "invalid_request_error"}})
            return

        requested_model = str(payload.get("model") or "")
        provider = pick_primary_provider(protocol, cfg.provider, env=srv.env, check_ollama=srv.check_ollama)

        # 1. Local secret redaction (never mutates base64 image payloads)
        sec_cnt = 0
        sec_kinds: dict[str, int] = {}
        clean_payload = payload
        if cfg.redact_secrets:
            clean_payload, sec_cnt, sec_kinds = srv.engine.redactor.redact_obj(payload)

        # 2. Local safety firewall + calibrated difficulty router
        segments, total_chars, has_tools, has_images = extract_request_signals(protocol, path, clean_payload)
        decision = srv.engine.evaluate_segments(
            segments,
            total_context_chars=total_chars,
            has_tools=has_tools,
            has_images=has_images,
            secrets_redacted=sec_cnt,
            secret_kinds=sec_kinds,
        )
        p_hash = hash_prompt_preview("\n".join(t for _, t in segments[-2:]))

        if decision.action == "block":
            self._record_audit(protocol, p_hash, decision, requested_model, "BLOCKED", provider, 0, 0)
            msg = f"Blocked by Varmaan Decide ({decision.risk}, score={decision.risk_score}): " + "; ".join(decision.reasons[:3])
            if protocol == "anthropic":
                self._send_json(403, {"type": "error", "error": {"type": "permission_error", "message": msg}})
            else:
                self._send_json(403, {"error": {"message": msg, "type": "varmaan_decide_blocked", "code": "policy_blocked"}})
            return

        selected_model = self._select_model(requested_model, decision, provider, cfg)
        out_payload = dict(clean_payload)
        if selected_model:
            out_payload["model"] = selected_model

        upstream_url = self._build_upstream_url(provider, path)
        send_bytes = json.dumps(out_payload, ensure_ascii=False).encode("utf-8")

        resp = None
        try:
            resp = self._forward(upstream_url, send_bytes, cfg)
        except urllib.error.HTTPError as err:
            # Safe fallback: if the swapped cheap model isn't available upstream (400/404), retry original once.
            if err.code in {400, 404} and requested_model and selected_model != requested_model:
                selected_model = requested_model
                out_payload["model"] = requested_model
                send_bytes = json.dumps(out_payload, ensure_ascii=False).encode("utf-8")
                try:
                    resp = self._forward(upstream_url, send_bytes, cfg)
                except urllib.error.HTTPError as err2:
                    body_err = err2.read()
                    self._relay_error(err2.code, err2.headers.get("Content-Type", "application/json"), body_err)
                    return
                except Exception as exc2:
                    self._send_json(502, {"error": {"message": f"Upstream error: {exc2}", "type": "bad_gateway"}})
                    return
            else:
                body_err = err.read()
                self._relay_error(err.code, err.headers.get("Content-Type", "application/json"), body_err)
                return
        except Exception as exc:
            self._send_json(502, {"error": {"message": f"Upstream unreachable ({upstream_url}): {exc}", "type": "bad_gateway"}})
            return

        ctype = resp.headers.get("Content-Type", "application/json")
        is_sse = "text/event-stream" in ctype.lower() or bool(payload.get("stream"))
        try:
            if is_sse:
                self._stream_sse_response(resp, ctype, protocol, p_hash, decision, requested_model, selected_model, provider, total_chars)
            else:
                body_bytes = resp.read()
                body_text = body_bytes.decode("utf-8", errors="replace")
                in_tok, out_tok = 0, 0
                try:
                    body_json = json.loads(body_text)
                    if isinstance(body_json, dict):
                        in_tok, out_tok = _parse_usage_from_json(protocol, body_json)
                except json.JSONDecodeError:
                    pass
                if in_tok == 0:
                    in_tok = _estimate_tokens_from_chars(total_chars)
                if out_tok == 0:
                    out_tok = _estimate_tokens_from_chars(len(body_text))
                if cfg.restore_secrets_in_response and sec_cnt > 0:
                    body_bytes = srv.engine.redactor.restore_text(body_text).encode("utf-8")

                self._record_audit(protocol, p_hash, decision, requested_model, selected_model, provider, in_tok, out_tok)
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body_bytes)))
                self.send_header("X-Varmaan-Model", selected_model)
                self.send_header("X-Varmaan-Tier", decision.tier)
                self.send_header("X-Varmaan-Secrets-Redacted", str(decision.secrets_redacted))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body_bytes)
        finally:
            resp.close()

    def _relay_error(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _stream_sse_response(
        self,
        resp: Any,
        ctype: str,
        protocol: str,
        p_hash: str,
        decision: DecisionResult,
        requested_model: str,
        selected_model: str,
        provider: DetectedProvider,
        total_chars: int,
    ) -> None:
        srv = self._srv()
        self.send_response(resp.status)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Varmaan-Model", selected_model)
        self.send_header("X-Varmaan-Tier", decision.tier)
        self.send_header("X-Varmaan-Secrets-Redacted", str(decision.secrets_redacted))
        self.send_header("Connection", "close")
        self.end_headers()

        captured: list[str] = []
        try:
            while True:
                chunk = resp.readline()
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")
                captured.append(text)
                if srv.config.restore_secrets_in_response and decision.secrets_redacted > 0:
                    text = srv.engine.redactor.restore_text(text)
                self.wfile.write(text.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        full_sse = "".join(captured)
        in_tok, out_tok = _parse_usage_from_sse(full_sse)
        if in_tok == 0:
            in_tok = _estimate_tokens_from_chars(total_chars)
        if out_tok == 0:
            out_tok = _estimate_tokens_from_chars(len(full_sse) // 2)
        self._record_audit(protocol, p_hash, decision, requested_model, selected_model, provider, in_tok, out_tok)


def start_proxy_background(
    config: DecideConfig,
    engine: DecisionEngine | None = None,
    env: dict[str, str] | None = None,
    check_ollama: bool = True,
) -> tuple[DecideProxyServer, threading.Thread]:
    eng = engine or DecisionEngine(config)
    srv = DecideProxyServer((config.host, config.port), config, eng, env=env, check_ollama=check_ollama)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, thread
