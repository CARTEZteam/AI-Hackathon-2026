"""LoRA-дообучение Qwen3.5-0.8B и сборка model.gguf.

Этот модуль не импортируется сервисом во время работы; его вызывает
Kaggle-ноутбук (и при желании локальный скрипт). Тяжёлые зависимости
(torch, transformers, peft) импортируются внутри функций.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA_TAG = "b13075"
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"


def _rows(path: Path, limit: int | None = None) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("ref_diagnosis") and r.get("task")]
    return rows[:limit] if limit else rows


def _messages(row: dict) -> list[dict]:
    from app.tutor import SYSTEM_PROMPT, reference_json, user_message

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message(row)},
        {"role": "assistant", "content": reference_json(row)},
    ]


def _tokenize(tokenizer, row: dict, max_len: int) -> dict | None:
    messages = _messages(row)
    try:
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False)

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    prefix = 0
    for a, b in zip(prompt_ids, full_ids):
        if a != b:
            break
        prefix += 1
    input_ids = full_ids[:max_len]
    labels = list(input_ids)
    mask = min(prefix, len(labels))
    for i in range(mask):
        labels[i] = -100
    # Если ответ ассистента не поместился/слишком короткий — пример пропускаем:
    # иначе CrossEntropy по всем -100 даёт NaN.
    if not input_ids or len(labels) - mask < 4:
        return None
    return {"input_ids": input_ids, "labels": labels,
            "attention_mask": [1] * len(input_ids)}


def _collate(batch: list[dict], pad_id: int):
    import torch

    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attention = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad)
        labels.append(x["labels"] + [-100] * pad)
        attention.append(x["attention_mask"] + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def train(
    csv_path: Path,
    output_dir: Path,
    model_id: str = "Qwen/Qwen3.5-0.8B",
    epochs: float = 2.0,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
    max_len: int = 1024,
    lora_r: int = 16,
    lora_alpha: int = 32,
    seed: int = 42,
    limit: int | None = None,
) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    random.seed(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Нужен GPU: локально или в Kaggle (T4 x2).")

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _rows(csv_path, limit)
    if not rows:
        raise RuntimeError(f"Нет данных в {csv_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype, device_map={"": 0}, trust_remote_code=True,
        use_kernels=False)
    for name, param in model.named_parameters():
        if "visual" in name:
            param.requires_grad = False
    model.config.use_cache = False

    lora = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules="all-linear",
    )
    model = get_peft_model(model, lora)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    print("tokenizing...", flush=True)
    tokenized = []
    for row in rows:
        item = _tokenize(tokenizer, row, max_len)
        if item is not None:
            tokenized.append(item)
    print(f"kept {len(tokenized)}/{len(rows)} examples", flush=True)
    if len(tokenized) < batch_size:
        raise RuntimeError("Слишком много примеров не помещается в max_len")

    class TutorDataset(Dataset):
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            return self.data[i]

    loader = DataLoader(
        TutorDataset(tokenized), batch_size=batch_size, shuffle=True,
        collate_fn=lambda b: _collate(b, pad_id),
        num_workers=0 if os.name == "nt" else 2, pin_memory=True,
    )
    steps_per_epoch = max(1, len(loader) // grad_accum)
    total_steps = max(1, int(steps_per_epoch * epochs))
    warmup = max(1, int(total_steps * 0.03))

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=total_steps, pct_start=0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))

    model.train()
    step = 0
    for epoch in range(int(epochs)):
        for i, batch in enumerate(loader):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast("cuda", dtype=dtype):
                out = model(**batch)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if step < total_steps - 1:
                    scheduler.step()
                step += 1
                if step % 10 == 0:
                    print(f"epoch {epoch + 1} step {step}/{total_steps} "
                          f"loss {loss.item() * grad_accum:.4f}", flush=True)

    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    merged = model.merge_and_unload()
    merged_dir = output_dir / "merged"
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    (output_dir / "training_meta.json").write_text(json.dumps({
        "model_id": model_id, "rows": len(rows), "epochs": epochs,
        "batch_size": batch_size, "grad_accum": grad_accum, "lr": lr,
        "max_len": max_len, "lora_r": lora_r, "lora_alpha": lora_alpha,
        "dtype": str(dtype),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("merged model:", merged_dir)
    return merged_dir


def ensure_llama(llama_dir: Path) -> Path:
    if not (llama_dir / "convert_hf_to_gguf.py").exists():
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG,
             LLAMA_REPO, str(llama_dir)], check=True)
    return llama_dir


def convert_to_gguf(merged_dir: Path, out_gguf: Path, llama_dir: Path,
                    outtype: str = "q8_0") -> Path:
    ensure_llama(llama_dir)
    subprocess.run(
        [sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir),
         "--outfile", str(out_gguf), "--outtype", outtype], check=True)
    print("gguf:", out_gguf, out_gguf.stat().st_size)
    return out_gguf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(ROOT / "data" / "train.csv"))
    parser.add_argument("--output-dir", default=str(ROOT / "kaggle_output"))
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-convert", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    merged = train(
        Path(args.csv), output_dir, model_id=args.model_id, epochs=args.epochs,
        batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
        max_len=args.max_len, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        limit=args.limit,
    )
    if not args.skip_convert:
        convert_to_gguf(merged, output_dir / "model.gguf", output_dir / "llama.cpp")


if __name__ == "__main__":
    main()
