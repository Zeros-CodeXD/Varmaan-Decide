"""Optional Gemma 4 E2B (google/gemma-4-E2B-it) QLoRA single-pass decision/guard trainer.

Designed for a single Kaggle T4 (16GB) GPU. Output is strictly one compact JSON decision:
{"risk":"safe|suspicious|block","tier":"cheap|frontier","escalate":true|false}

Accept the Apache-2.0 gate at https://huggingface.co/google/gemma-4-E2B-it and set HF_TOKEN.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SYSTEM_DECIDE_PROMPT = (
    "You are Varmaan Decide, an AI coding-agent firewall and cost router. "
    "Output ONLY one compact JSON object with keys: risk (safe|suspicious|block), "
    "tier (cheap|frontier), and escalate (true|false)."
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 4 E2B as a single-pass agent guard/router")
    parser.add_argument("--base-model", default="google/gemma-4-E2B-it")
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--output-dir", default="artifacts/decide_gemma4_e2b")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "base_model": args.base_model,
            "dataset_jsonl": args.dataset_jsonl,
            "output_dir": args.output_dir,
            "lora_r": 16,
            "quantization": "4bit-nf4",
            "system_prompt": SYSTEM_DECIDE_PROMPT,
        }, indent=2))
        return 0

    import torch  # type: ignore
    from datasets import Dataset  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments  # type: ignore

    rows = [json.loads(ln) for ln in Path(args.dataset_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=bnb, device_map="auto")
    lora = LoraConfig(r=16, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)

    def _fmt(item: dict) -> dict:
        target = json.dumps({
            "risk": item.get("risk", "safe"),
            "tier": item.get("tier", "frontier"),
            "escalate": bool(item.get("escalate", False)),
        })
        msgs = [
            {"role": "system", "content": SYSTEM_DECIDE_PROMPT},
            {"role": "user", "content": str(item["text"])},
            {"role": "assistant", "content": target},
        ]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        p_ids = tok(prompt, truncation=True, max_length=1536, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, truncation=True, max_length=1600, add_special_tokens=False)["input_ids"]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids) :]
        return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}

    ds = Dataset.from_list([_fmt(r) for r in rows])
    targs = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=10,
        save_steps=50,
        report_to="none",
    )
    Trainer(model=model, args=targs, train_dataset=ds).train()
    model.save_pretrained(Path(args.output_dir) / "final_adapter")
    tok.save_pretrained(Path(args.output_dir) / "final_adapter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
