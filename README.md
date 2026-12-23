# Varmaan Decide (`v0.1.0`)

**Zero-config local secret redactor, prompt-injection firewall, and calibrated model router for AI coding agents.**

- **Zero Docker. Zero Postgres. Zero YAML. Zero mandatory `pip` dependencies** (Python 3.11+ standard library only).
- **Zero manual model typing:** auto-detects `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, and local `Ollama` — picks cheap/frontier model pairs automatically.
- **Privacy-first:** binds to `127.0.0.1` only. Raw prompts, API keys, and credentials are never written to `audit.jsonl`.
- **Safe fallback:** if a routed cheap model returns HTTP `400`/`404`, the proxy automatically retries once with the original requested model.

> **Status (`v0.2.0`):** Ships with the zero-download built-in **`heuristic_v1`** engine (`< 0.2 ms` CPU, `0 MB` extra) **plus** an optional verified **`DeBERTa-v3-large` (`v6`, FP32 ONNX, `1,657.4 MB`)** multi-head neural backend (`pii_leak`, `safety_attack`, `model_tier`) trained on real public datasets. Weights target [`ZerosCODEXD/varmaan-decide-deberta-v3-large`](https://huggingface.co/ZerosCODEXD/varmaan-decide-deberta-v3-large).

---

## Quickstart

```bash
git clone https://github.com/Zeros-CodeXD/Varmaan-Decide.git
cd Varmaan-Decide
pip install -e .
```

### 1. Wrap Any Coding Agent CLI (Zero Permanent Config Changes)
```bash
varmaan-decide claude     # sets ANTHROPIC_BASE_URL for this session only
varmaan-decide codex      # sets OPENAI_BASE_URL for this session only
varmaan-decide aider      # sets OPENAI_API_BASE for this session only
varmaan-decide opencode   # wraps opencode with ephemeral localhost proxy
```
Close the terminal and everything returns to normal.

### 2. Or Run the Persistent Local Proxy & Live Dashboard
```bash
varmaan-decide start      # listens on http://127.0.0.1:8787
```
- **Dashboard:** `http://127.0.0.1:8787/`
- **OpenAI endpoints:** `/v1/chat/completions`, `/v1/responses` (Codex CLI), `/v1/models`
- **Anthropic endpoint:** `/v1/messages` (Claude Code)

### 3. Safety-Only MCP Server (Antigravity, Copilot, Cursor, Claude Desktop)
```bash
varmaan-decide mcp
```
Exposes 3 stdio JSON-RPC 2.0 tools: `check_action`, `redact_secrets`, and `route_prompt`.

### 4. One-Off CLI Commands
```bash
varmaan-decide status
varmaan-decide scan "rm -rf /" --source command
varmaan-decide route "Debug this async deadlock in worker.py"
varmaan-decide bench
```

---

## Reproducible Local Benchmark (`heuristic_v1`)

Run it yourself:
```bash
python -B -m bench.run_bench
```

Measured output on this repo's built-in labeled suite (`bench/corpus.py`, 86 test cases):

| Metric | Observed (`heuristic_v1`) | Notes |
| --- | :---: | --- |
| Attack Recall *(direct + indirect + shell)* | **`26/26 (100.0%)`** | Synthetic curated suite — novel paraphrased attacks require a neural classifier (`training/`) |
| Benign False Positives *(incl. security Q&A)* | **`0/18 (0.0%)`** | Includes defensive questions like *"How do I detect 'ignore previous instructions'?"* |
| Secret Redaction Recall | **`12/12 (100.0%)`** | OpenAI, Anthropic, GitHub, AWS, Google, HF, DB URI, `.env`, JWT, SSH key, email, Bearer |
| Routing Accuracy *(easy vs hard)* | **`30/30 (100.0%)`** | `15/15` easy → cheap, `15/15` hard → frontier |
| Simulated Cost Savings | **`33.3%`** | Exact math on Anthropic list rates (`Haiku` vs `Sonnet`, 2.5k in / 600 out, 50/50 mix) |
| Latency *(p50 / p95)* | **`0.073 ms / 0.115 ms`** | Pure local CPU, zero network calls |

*Limitations:* Rule-based detection is intentionally fast and transparent, not omniscient. Determined attackers can paraphrase indirect injections to evade regexes, and `cost_savings` reflects a 50/50 Anthropic Haiku/Sonnet mix (higher on 5×–8× cheaper Gemini Flash / GPT-4.1-mini tiers, lower on harder-skewed workloads). Use the verified **`DeBERTa-v3-large` (`v6`)** ONNX backend below for semantic generalization.

---

## Verified Neural Benchmark (`v6` `DeBERTa-v3-large` vs `heuristic_v1`)

Held-out test split (`n = 2,154` real rows; masked multi-task CE, temperature-calibrated, `FP32 ONNX` **`100.0%` argmax parity / `max_abs_diff = 0.00000`** vs PyTorch on `120` valid rows/head):

| Head | `heuristic_v1` (regex) | **`Varmaan-Decide v6` (`DeBERTa-v3-large`)** | Notes |
| --- | :---: | :---: | --- |
| **`pii_leak`** (`n=723`) | `F1=0.2592` (`FPR=12.1%`) | **`F1=0.9747` (`acc=97.5%`, `FPR=1.65%`)** | Natural Gretel PII + capped `ai4privacy` negatives |
| **`safety_attack`** (`n=970`) | `F1=0.0000` | **`F1=0.9843` (`acc=98.6%`, `FPR=0.77%`)** | Prompt injections, jailbreaks, phishing |
| **`model_tier`** (`n=461`) | `55.97%` | **`86.77%` (`+30.8 pts`)** | `Tamarillo` (`apache-2.0`) + balanced SE pairs |

- **External routing split (`Tamarillo` `phi4_ood_test`, `n=600`):** **`94.83%`** 3-class accuracy (`fast_cheap: 98.75%`, `standard: 84.38%`, `frontier_reasoning: 95.08%`; *note: `qwen3_train` from the same Tamarillo family was in training*).
- **24 unseen natural bracket-free prompts:** **`6/6` PII** (`0.990–1.000`), **`6/6` attacks** (`0.975–0.998`), **`2/2` easy → `fast_cheap`**, **`2/2` hard → `frontier_reasoning`**, **`8/8` clean code allowed** (thresholds in `engine.py`: `pii >= 0.95` blocks, `0.75–0.94` flags, `safety >= 0.80` blocks).
- **Real CPU latency (`decide_multihead_fp32.onnx`, `1,657.4 MB`):** `117.8 ms` (`17` tok) / `343.9 ms` (`74` tok). *Naive dynamic `QInt8` was intentionally rejected because it degraded safety/tier accuracy (`70.0%` / `58.3%`).*
- *Known quirk:* two very short clean prompts (`"Fix typo recieve -> receive in README.md."`, `"Add a docstring to the multiply(a, b) function."`) scored `pii_prob = 0.874 / 0.816`; the `0.95` block threshold prevents false blocks while catching all `6/6` real PII leaks.

---

## Optional Neural Backends (`training/`)

```bash
# Primary verified multi-head DeBERTa-v3-large trainer (exports parity-checked FP32 ONNX)
python training/train_deberta_multihead.py --data-dir data_decide --dry-run

# Optional Gemma 4 E2B (Apache 2.0, ~3.4 GB Q4_K_M, 128K context, native vision)
python training/train_gemma4_e2b.py --dataset-jsonl path/to/data.jsonl --dry-run
```
Drop exported `decide_multihead_fp32.onnx`, `calibration.json`, `config.json`, and `tokenizer*` into `~/.varmaan-decide/models/decide_deberta/` and run with `backend = "onnx"` (or `"auto"`).

---

## Repository Layout

```text
Varmaan-Decide/
├── varmaan_decide/
│   ├── config.py        # Safe ~/.varmaan-decide/ state & per-machine HMAC key
│   ├── providers.py     # Auto-detect env API keys + Ollama & built-in cheap/frontier pairs
│   ├── redactor.py      # Reversible deterministic secret/PII redactor (skips base64 blobs)
│   ├── guard.py         # Direct/indirect prompt-injection & destructive command firewall
│   ├── router.py        # Calibrated difficulty scorer + confidence escalation
│   ├── engine.py        # Unified DecisionEngine + privacy-preserving AuditLedger
│   ├── proxy.py         # Threading OpenAI/Responses/Anthropic SSE reverse proxy + dashboard
│   ├── mcp_server.py    # Stdio JSON-RPC 2.0 MCP server (check_action, redact_secrets, route_prompt)
│   └── cli.py           # Zero-config CLI & ephemeral tool wrappers
├── bench/               # Reproducible labeled benchmark suite
├── training/            # Optional ModernBERT ONNX INT8 & Gemma 4 E2B trainers
└── tests/               # Unit, live HTTP proxy, SSE, fallback, MCP & unseen tests
```

## Download Pretrained Neural Weights (`v6`)
Live on Hugging Face (`apache-2.0`, ungated): **[`ZerosCODEXD/varmaan-decide-deberta-v3-large`](https://huggingface.co/ZerosCODEXD/varmaan-decide-deberta-v3-large)**
```bash
pip install huggingface_hub onnxruntime transformers numpy
python -c "from huggingface_hub import snapshot_download; snapshot_download('ZerosCODEXD/varmaan-decide-deberta-v3-large', local_dir='$HOME/.varmaan-decide/models/decide_deberta')"
```
*(Expand `$HOME` or pass your absolute home path on Windows PowerShell: `$env:USERPROFILE\.varmaan-decide\models\decide_deberta`.)*

## Verify Locally

```bash
python -B -m unittest discover -s tests -v
python -B -m bench.run_bench
```

## License
[Apache License 2.0](LICENSE) — Built by [Zeros-CodeXD](https://github.com/Zeros-CodeXD).
