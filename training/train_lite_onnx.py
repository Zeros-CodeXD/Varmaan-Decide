"""Optional Lite ONNX INT8 trainer (ModernBERT / DeBERTa-v3-small) for Varmaan-Decide-Lite.

Trains a multi-task sequence classifier on real public prompt-injection + difficulty datasets,
applies temperature calibration on a held-out validation split, and exports INT8 ONNX.

Install training deps: pip install -e ".[train,lite]"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & export Varmaan-Decide-Lite (ONNX INT8)")
    parser.add_argument("--base-model", default="answerdotai/ModernBERT-base")
    parser.add_argument("--dataset-jsonl", required=True, help="JSONL rows: {'text': str, 'risk_label': 0|1, 'tier_label': 0|1}")
    parser.add_argument("--output-dir", default="artifacts/decide_lite")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "base_model": args.base_model,
            "dataset_jsonl": args.dataset_jsonl,
            "output_dir": str(out),
            "target_format": "onnx_int8",
            "calibration": "temperature_scaling_nll",
        }, indent=2))
        return 0

    import torch  # type: ignore
    from torch.utils.data import DataLoader, Dataset  # type: ignore
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    rows = [json.loads(ln) for ln in Path(args.dataset_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    split = max(1, int(len(rows) * 0.85))
    train_rows, val_rows = rows[:split], rows[split:]
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    class _Ds(Dataset):
        def __init__(self, items: list[dict]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict:
            r = self.items[idx]
            enc = tok(r["text"], truncation=True, max_length=args.max_len, padding="max_length", return_tensors="pt")
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(int(r.get("risk_label", r.get("tier_label", 0))), dtype=torch.long),
            }

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    dl = DataLoader(_Ds(train_rows), batch_size=args.batch_size, shuffle=True)
    model.train()
    for ep in range(args.epochs):
        total = 0.0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += float(loss.item())
        print(f"epoch={ep + 1}/{args.epochs} avg_loss={total / max(1, len(dl)):.4f}")

    # Temperature scaling on held-out split (minimize NLL)
    val_dl = DataLoader(_Ds(val_rows), batch_size=args.batch_size)
    logits_all, labels_all = [], []
    model.eval()
    with torch.no_grad():
        for batch in val_dl:
            lbl = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits_all.append(model(**batch).logits.cpu())
            labels_all.append(lbl)
    temperature = 1.0
    if logits_all:
        lv = torch.cat(logits_all, dim=0)
        yv = torch.cat(labels_all, dim=0)
        t_param = torch.nn.Parameter(torch.tensor(1.0))
        t_opt = torch.optim.LBFGS([t_param], lr=0.05, max_iter=50)
        ce = torch.nn.CrossEntropyLoss()

        def _closure() -> torch.Tensor:
            t_opt.zero_grad()
            loss = ce(lv / torch.clamp(t_param, 0.2, 5.0), yv)
            loss.backward()
            return loss

        t_opt.step(_closure)
        temperature = float(torch.clamp(t_param, 0.2, 5.0).item())

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "calibration.json").write_text(json.dumps({"temperature": round(temperature, 4)}, indent=2), encoding="utf-8")

    # Export ONNX + dynamic INT8 quantization if onnxruntime is available
    dummy = tok("sample prompt", return_tensors="pt", truncation=True, max_length=args.max_len)
    onnx_fp32 = out / "decide_lite_fp32.onnx"
    model.cpu().eval()
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(onnx_fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

        onnx_int8 = out / "decide_lite.onnx"
        quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)
        print(f"Exported INT8 ONNX: {onnx_int8}")
    except ImportError:
        print(f"Exported FP32 ONNX: {onnx_fp32} (install onnxruntime for INT8 quantization)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
