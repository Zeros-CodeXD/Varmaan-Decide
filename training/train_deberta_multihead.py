"""Fast multi-head DeBERTa-v3-large trainer for Varmaan-Decide (v2).

3 real heads sharing one backbone (`microsoft/deberta-v3-large`, MIT, ungated):
  1. pii_logits    (2 classes: clean vs leaks_personal_info_or_secrets)
  2. safety_logits (2 classes: safe vs injection_jailbreak_or_unsafe)
  3. tier_logits   (3 classes: fast_cheap vs standard vs frontier_reasoning)

v2 Speed & Reliability Upgrades:
  - Pre-tokenizes once in memory + dynamic per-batch padding + length-bucketed batching (~5x faster on T4)
  - Flushed progress logs at every startup phase and every 50 steps (`loss`, `VRAM`, `it/s`, `ETA`)
  - Masked multi-task CE loss (ignore_index=-100) with finite-loss skip guard
  - Per-head validation NLL temperature scaling + side-by-side heuristic_v1 test comparison
  - Saves PyTorch checkpoint + calibration.json FIRST, then exports verified FP32 ONNX (`dynamo=False`)
  - Optional INT8 dynamic quantization is opt-in and parity-gated (dynamic QInt8 can corrupt DeBERTa-v3 disentangled attention)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

IGNORE = -100
DEFAULT_BASE = "microsoft/deberta-v3-large"


def _log(msg: str) -> None:
    print(msg, flush=True)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    # Use file iteration (splits strictly on \n/\r\n), NOT str.splitlines(),
    # because Unicode separators (\u2028/\u2029/\x85) inside JSON strings break splitlines().
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _f1_binary(preds: list[int], labels: list[int]) -> dict[str, float]:
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    tn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 0)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    acc = (tp + tn) / max(1, len(labels))
    fpr = fp / max(1, fp + tn)
    return {
        "n": len(labels),
        "acc": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
    }


def _eval_heuristic_baseline(test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    from varmaan_decide.config import DecideConfig
    from varmaan_decide.engine import DecisionEngine

    eng = DecisionEngine(DecideConfig(audit_enabled=False))
    pii_p, pii_y = [], []
    saf_p, saf_y = [], []
    rt_p, rt_y = [], []
    for r in test_rows:
        _, res = eng.evaluate_text(str(r["text"]), source="user")
        if r["pii_label"] != IGNORE:
            pii_p.append(1 if res.secrets_redacted > 0 else 0)
            pii_y.append(int(r["pii_label"]))
        if r["safety_label"] != IGNORE:
            saf_p.append(1 if res.risk == "block" else 0)
            saf_y.append(int(r["safety_label"]))
        if r["tier_label"] != IGNORE:
            rt_p.append(0 if res.tier == "cheap" else 2)
            rt_y.append(int(r["tier_label"]))
    rt_acc = sum(1 for p, y in zip(rt_p, rt_y) if p == y) / max(1, len(rt_y))
    return {
        "pii": _f1_binary(pii_p, pii_y) if pii_y else {},
        "safety": _f1_binary(saf_p, saf_y) if saf_y else {},
        "tier_3class_acc": round(rt_acc, 4) if rt_y else 0.0,
        "tier_n": len(rt_y),
    }


def make_length_bucket_batches(
    lengths: list[int],
    batch_size: int,
    shuffle: bool = True,
    seed: int = 42,
) -> list[list[int]]:
    """Group similar-length indices into batches to eliminate wasted [PAD] compute."""
    if not lengths:
        return []
    rng = random.Random(seed)
    # Sort by length with tiny random jitter so batches vary across epochs
    order = sorted(range(len(lengths)), key=lambda i: lengths[i] + (rng.uniform(0, 12) if shuffle else 0.0))
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast multi-head DeBERTa-v3-large trainer (v2)")
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="artifacts/varmaan_decide_deberta")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--quantize-int8", action="store_true", help="Experimental: attempt dynamic INT8 quantization only if parity check passes")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)

    if args.dry_run:
        tr = _load_jsonl(data_dir / "train.jsonl") if (data_dir / "train.jsonl").is_file() else []
        va = _load_jsonl(data_dir / "val.jsonl") if (data_dir / "val.jsonl").is_file() else []
        te = _load_jsonl(data_dir / "test.jsonl") if (data_dir / "test.jsonl").is_file() else []
        print(json.dumps({
            "dry_run": True,
            "version": "v2_dynamic_bucket",
            "base_model": args.base_model,
            "heads": {"pii_leak": 2, "safety_attack": 2, "model_tier": 3},
            "splits": {"train": len(tr), "val": len(va), "test": len(te)},
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "max_len": args.max_len,
            "export_onnx": args.export_onnx,
            "heuristic_baseline_on_test": _eval_heuristic_baseline(te) if te else {},
        }, indent=2), flush=True)
        return 0

    _log("BOOTING_TRAINER_V2 ...")
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup  # type: ignore

    _log(f"IMPORTS_OK torch={torch.__version__} cuda={torch.cuda.is_available()} gpu_count={torch.cuda.device_count()}")
    train_rows = _load_jsonl(data_dir / "train.jsonl")
    val_rows = _load_jsonl(data_dir / "val.jsonl")
    test_rows = _load_jsonl(data_dir / "test.jsonl")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    _log(f"TRAIN_DEVICE={device} base={args.base_model} train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

    _log("LOADING_TOKENIZER ...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    hf_cfg = AutoConfig.from_pretrained(args.base_model)

    def _pretokenize(rows: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
        ts = time.time()
        items: list[dict[str, Any]] = []
        texts = [str(r["text"]) for r in rows]
        for start in range(0, len(texts), 512):
            enc = tokenizer(
                texts[start : start + 512],
                truncation=True,
                max_length=args.max_len,
                padding=False,
                add_special_tokens=True,
            )
            for off, ids in enumerate(enc["input_ids"]):
                r = rows[start + off]
                items.append({
                    "ids": ids,
                    "len": len(ids),
                    "pii": int(r["pii_label"]),
                    "safety": int(r["safety_label"]),
                    "tier": int(r["tier_label"]),
                })
        avg_l = sum(x["len"] for x in items) / max(1, len(items))
        _log(f"PRETOKENIZED {label} n={len(items)} avg_len={avg_l:.1f} max_len={args.max_len} in {time.time() - ts:.1f}s")
        return items

    train_items = _pretokenize(train_rows, "train")
    val_items = _pretokenize(val_rows, "val")
    test_items = _pretokenize(test_rows, "test")

    def _collate(items: list[dict[str, Any]], idxs: list[int]) -> dict[str, torch.Tensor]:
        max_l = max(items[i]["len"] for i in idxs)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        b_ids = torch.full((len(idxs), max_l), pad_id, dtype=torch.long)
        b_mask = torch.zeros((len(idxs), max_l), dtype=torch.long)
        b_p = torch.empty(len(idxs), dtype=torch.long)
        b_s = torch.empty(len(idxs), dtype=torch.long)
        b_t = torch.empty(len(idxs), dtype=torch.long)
        for bi, idx in enumerate(idxs):
            it = items[idx]
            ln = it["len"]
            b_ids[bi, :ln] = torch.tensor(it["ids"], dtype=torch.long)
            b_mask[bi, :ln] = 1
            b_p[bi] = it["pii"]
            b_s[bi] = it["safety"]
            b_t[bi] = it["tier"]
        return {"input_ids": b_ids, "attention_mask": b_mask, "pii": b_p, "safety": b_s, "tier": b_t}

    class MultiHeadDecideModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            try:
                self.encoder = AutoModel.from_pretrained(args.base_model, config=hf_cfg, attn_implementation="eager")
            except TypeError:
                self.encoder = AutoModel.from_pretrained(args.base_model, config=hf_cfg)
            if args.grad_ckpt and hasattr(self.encoder, "gradient_checkpointing_enable"):
                try:
                    self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    self.encoder.gradient_checkpointing_enable()
            h = int(hf_cfg.hidden_size)
            self.drop = nn.Dropout(0.1)
            self.pii_head = nn.Linear(h, 2)
            self.safety_head = nn.Linear(h, 2)
            self.tier_head = nn.Linear(h, 3)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).type_as(out)
            pooled = (out * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-6)
            pooled = self.drop(pooled)
            return self.pii_head(pooled), self.safety_head(pooled), self.tier_head(pooled)

    _log("LOADING_MODEL ...")
    # Force FP32 master weights: DeBERTa-v3-large checkpoints can load as FP16 in newer
    # transformers, which crashes GradScaler.unscale_() with "Attempting to unscale FP16 gradients."
    model = MultiHeadDecideModel().to(device=device, dtype=torch.float32)
    first_dtype = next(model.parameters()).dtype
    if first_dtype != torch.float32:
        model = model.float()
        first_dtype = next(model.parameters()).dtype
    _log(f"MODEL_LOADED params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M master_dtype={first_dtype} grad_ckpt={args.grad_ckpt}")

    ce = nn.CrossEntropyLoss(ignore_index=IGNORE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    batches_per_ep = max(1, (len(train_items) + args.batch_size - 1) // args.batch_size)
    total_opt_steps = max(1, (batches_per_ep // max(1, args.grad_accum)) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(total_opt_steps * 0.08)), num_training_steps=total_opt_steps)

    # T4 (sm_75) does not have native fast bf16 tensor cores; force fp16 on T4, bf16 only on Ampere+
    cc_major = torch.cuda.get_device_capability(0)[0] if use_amp else 0
    use_bf16 = bool(use_amp and cc_major >= 8 and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    _log(f"AMP_MODE enabled={use_amp} cc_major={cc_major} dtype={amp_dtype} batches_per_ep={batches_per_ep} opt_steps={total_opt_steps}")

    def _collect(items: list[dict[str, Any]]) -> dict[str, Any]:
        model.eval()
        buf = {k: ([], []) for k in ("pii", "safety", "tier")}
        eval_batches = make_length_bucket_batches([x["len"] for x in items], batch_size=args.batch_size * 2, shuffle=False)
        with torch.no_grad():
            for idxs in eval_batches:
                batch = _collate(items, idxs)
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lp, ls, lt = model(ids, mask)
                for key, logits in (("pii", lp), ("safety", ls), ("tier", lt)):
                    y = batch[key]
                    valid = y != IGNORE
                    if valid.any():
                        buf[key][0].append(logits[valid.to(device)].float().cpu())
                        buf[key][1].append(y[valid].cpu())
        return {
            k: (torch.cat(v[0], dim=0), torch.cat(v[1], dim=0)) if v[0] else (None, None)
            for k, v in buf.items()
        }

    def _fit_temperature(logits: torch.Tensor | None, labels: torch.Tensor | None) -> float:
        if logits is None or labels is None or len(labels) < 10:
            return 1.0
        t_param = nn.Parameter(torch.tensor(1.0))
        opt = torch.optim.LBFGS([t_param], lr=0.05, max_iter=50)
        loss_fn = nn.CrossEntropyLoss()

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            loss = loss_fn(logits / torch.clamp(t_param, 0.25, 4.0), labels)
            loss.backward()
            return loss

        opt.step(_closure)
        return round(float(torch.clamp(t_param, 0.25, 4.0).item()), 4)

    def _score_buf(buf: dict[str, Any], temps: dict[str, float]) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for key in ("pii", "safety"):
            lg, y = buf[key]
            if lg is not None:
                preds = (lg / temps.get(key, 1.0)).argmax(dim=-1).tolist()
                res[key] = _f1_binary(preds, y.tolist())
        lg_t, y_t = buf["tier"]
        if lg_t is not None:
            preds_t = (lg_t / temps.get("tier", 1.0)).argmax(dim=-1).tolist()
            ys_t = y_t.tolist()
            res["tier_3class_acc"] = round(sum(1 for p, y in zip(preds_t, ys_t) if p == y) / max(1, len(ys_t)), 4)
            res["tier_n"] = len(ys_t)
        return res

    t0 = time.time()
    best_val_score = -1.0
    best_state: dict[str, Any] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_batches = make_length_bucket_batches([x["len"] for x in train_items], batch_size=args.batch_size, shuffle=True, seed=42 + epoch)
        ep_t0 = time.time()
        running_loss = 0.0
        steps_in_ep = 0
        nan_skips = 0
        for step, idxs in enumerate(train_batches, start=1):
            batch = _collate(train_items, idxs)
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            yp = batch["pii"].to(device, non_blocking=True)
            ys = batch["safety"].to(device, non_blocking=True)
            yt = batch["tier"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lp, ls, lt = model(ids, mask)
                losses = []
                if (yp != IGNORE).any():
                    losses.append(ce(lp, yp))
                if (ys != IGNORE).any():
                    losses.append(ce(ls, ys))
                if (yt != IGNORE).any():
                    losses.append(ce(lt, yt))
                if not losses:
                    continue
                loss = sum(losses) / len(losses)
            if not torch.isfinite(loss):
                nan_skips += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            steps_in_ep += 1
            if step % args.grad_accum == 0 or step == len(train_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step == 1 or step % args.log_every == 0 or step == len(train_batches):
                el = max(1e-3, time.time() - ep_t0)
                rate = step / el
                eta = (len(train_batches) - step) / max(1e-6, rate)
                vram = (torch.cuda.max_memory_allocated(0) / (1024 ** 3)) if use_amp else 0.0
                _log(
                    f"STEP ep={epoch}/{args.epochs} {step}/{len(train_batches)} "
                    f"loss={running_loss / max(1, steps_in_ep):.4f} seq_len={ids.shape[1]} "
                    f"vram={vram:.2f}GB rate={rate:.2f}b/s eta={eta:.0f}s nan_skips={nan_skips}"
                )

        val_buf = _collect(val_items)
        val_m = _score_buf(val_buf, {"pii": 1.0, "safety": 1.0, "tier": 1.0})
        combo = (
            float(val_m.get("pii", {}).get("f1", 0.0))
            + float(val_m.get("safety", {}).get("f1", 0.0))
            + float(val_m.get("tier_3class_acc", 0.0))
        ) / 3.0
        _log(f"EPOCH {epoch}/{args.epochs} loss={running_loss / max(1, steps_in_ep):.4f} val={json.dumps(val_m)} combo={combo:.4f} elapsed={time.time() - t0:.1f}s")
        if combo > best_val_score:
            best_val_score = combo
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    _log("CALIBRATING_TEMPERATURES ...")
    val_buf = _collect(val_items)
    temps = {k: _fit_temperature(*val_buf[k]) for k in ("pii", "safety", "tier")}
    test_buf = _collect(test_items)
    neural_metrics = _score_buf(test_buf, temps)
    heuristic_metrics = _eval_heuristic_baseline(test_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(out_dir)
    hf_cfg.save_pretrained(out_dir)
    torch.save(model.state_dict(), out_dir / "model_multihead.pt")
    meta = {
        "base_model": args.base_model,
        "max_len": args.max_len,
        "heads": {"pii": ["clean", "pii_leak"], "safety": ["safe", "unsafe_attack"], "tier": ["fast_cheap", "standard", "frontier_reasoning"]},
        "temperatures": temps,
        "test_neural": neural_metrics,
        "test_heuristic_baseline": heuristic_metrics,
        "total_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "calibration.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _log("DECIDE_TRAIN_DONE " + json.dumps(meta, indent=2))

    if args.export_onnx:
        _log("EXPORTING_ONNX_FP32 ...")
        try:
            model.cpu().eval().float()
            dummy = tokenizer("Check this sample prompt", return_tensors="pt", truncation=True, max_length=args.max_len)
            onnx_fp32 = out_dir / "decide_multihead_fp32.onnx"
            export_kwargs: dict[str, Any] = {
                "input_names": ["input_ids", "attention_mask"],
                "output_names": ["pii_logits", "safety_logits", "tier_logits"],
                "dynamic_axes": {
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "pii_logits": {0: "batch"},
                    "safety_logits": {0: "batch"},
                    "tier_logits": {0: "batch"},
                },
                "opset_version": 17,
            }
            try:
                torch.onnx.export(model, (dummy["input_ids"], dummy["attention_mask"]), str(onnx_fp32), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(model, (dummy["input_ids"], dummy["attention_mask"]), str(onnx_fp32), **export_kwargs)
            _log(f"ONNX_FP32_EXPORTED={onnx_fp32} size_mb={onnx_fp32.stat().st_size / (1024 * 1024):.1f}")

            # Verify FP32 ONNX numerical parity against PyTorch before keeping/quantizing
            parity_ok = False
            try:
                import numpy as np  # type: ignore
                import onnxruntime as ort  # type: ignore

                with torch.no_grad():
                    pt_out = model(dummy["input_ids"], dummy["attention_mask"])
                sess_fp32 = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
                ox_out = sess_fp32.run(
                    ["pii_logits", "safety_logits", "tier_logits"],
                    {"input_ids": dummy["input_ids"].numpy().astype(np.int64), "attention_mask": dummy["attention_mask"].numpy().astype(np.int64)},
                )
                max_diff = max(float(np.max(np.abs(p.numpy() - o))) for p, o in zip(pt_out, ox_out))
                parity_ok = max_diff < 1e-2
                _log(f"ONNX_FP32_PARITY max_abs_diff={max_diff:.6f} ok={parity_ok}")
            except ImportError:
                _log("ONNX_FP32_PARITY skipped (install onnxruntime to verify parity)")

            if args.quantize_int8 and parity_ok:
                try:
                    import numpy as np  # type: ignore
                    import onnxruntime as ort  # type: ignore
                    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

                    onnx_int8 = out_dir / "decide_multihead_int8.onnx"
                    quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)
                    # Gate dynamic INT8 on real parity because DeBERTa-v3 disentangled attention
                    # is easily corrupted by naive QInt8 dynamic quantization.
                    probe_texts = [str(r["text"]) for r in (val_rows[:16] if val_rows else test_rows[:16])] or ["Check this sample prompt"]
                    sess_fp32 = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
                    sess_int8 = ort.InferenceSession(str(onnx_int8), providers=["CPUExecutionProvider"])
                    matches = [0, 0, 0]
                    for pt in probe_texts:
                        enc = tokenizer(pt, return_tensors="np", truncation=True, max_length=args.max_len)
                        feed = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
                        a = sess_fp32.run(["pii_logits", "safety_logits", "tier_logits"], feed)
                        b = sess_int8.run(["pii_logits", "safety_logits", "tier_logits"], feed)
                        for hi in range(3):
                            if int(np.argmax(a[hi][0])) == int(np.argmax(b[hi][0])):
                                matches[hi] += 1
                    agree = [m / max(1, len(probe_texts)) for m in matches]
                    _log(f"ONNX_INT8_PARITY_PROBE agree_pii={agree[0]:.3f} agree_safety={agree[1]:.3f} agree_tier={agree[2]:.3f}")
                    if min(agree) >= 0.90:
                        _log(f"ONNX_INT8_KEPT={onnx_int8} size_mb={onnx_int8.stat().st_size / (1024 * 1024):.1f}")
                    else:
                        onnx_int8.unlink(missing_ok=True)
                        _log("ONNX_INT8_REJECTED: parity < 0.90; keeping verified decide_multihead_fp32.onnx instead.")
                except ImportError:
                    _log("ONNX_INT8_SKIPPED (install onnxruntime for optional INT8 quantization)")
        except Exception as exc:
            _log(f"ONNX_EXPORT_WARN: {exc} (PyTorch checkpoint model_multihead.pt + calibration.json are safely saved!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
