"""Fine-tune Qwen with answer-only supervision and select by validation loss."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

from common import BASE_ID, REVISION, device_and_dtype, messages, read_split


def encode(tokenizer, row):
    prompt = tokenizer.apply_chat_template(messages(row["text"]), tokenize=False, add_generation_prompt=True)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    answer = tokenizer.encode(row["label"], add_special_tokens=False) + [tokenizer.eos_token_id]
    return prefix + answer, answer


def loss_for_batch(model, rows, pad_token, device):
    # Left-align the padding so every target ends at the final sequence position.
    width = max(len(ids) for ids, _ in rows)
    target_width = max(len(target) for _, target in rows)
    ids = torch.tensor([[pad_token] * (width - len(seq)) + seq for seq, _ in rows], device=device)
    mask = torch.tensor([[0] * (width - len(seq)) + [1] * len(seq) for seq, _ in rows], device=device)
    targets = torch.tensor([[-100] * (target_width - len(t)) + t for _, t in rows], device=device)
    positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
    # Only the logits immediately preceding supervised tokens enter the loss.
    logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                   use_cache=False, logits_to_keep=target_width + 1).logits[:, :-1, :]
    loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.flatten())
    return loss, sum(len(target) for _, target in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    set_seed(args.seed)
    rng = random.Random(args.seed)
    device, dtype = device_and_dtype()
    base = Path(".work/base")
    if not (base / "model.safetensors").exists():
        snapshot_download(BASE_ID, revision=REVISION, local_dir=base,
                          allow_patterns=["LICENSE", "*.json", "*.txt", "model.safetensors"])
    tok = AutoTokenizer.from_pretrained(base)
    train = [encode(tok, row) for row in read_split("train")]
    valid = [encode(tok, row) for row in read_split("valid")]
    frozen = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(device)
    lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
                      target_modules=["q_proj", "v_proj"], bias="none")
    model = get_peft_model(frozen, lora)
    model.peft_config["default"].base_model_name_or_path = BASE_ID
    model.peft_config["default"].revision = REVISION
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    counts = model.get_nb_trainable_parameters()
    print(f"Device {device}, dtype {dtype}, parameters {counts[0]:,} trainable / {counts[1]:,}", flush=True)
    adapter = Path(".work/adapter")
    best = math.inf
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        for step, offset in enumerate(range(0, len(train), args.batch_size), start=1):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = loss_for_batch(model, train[offset:offset + args.batch_size], tok.pad_token_id, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            if step == 1 or step % 10 == 0:
                print(f"Epoch {epoch} step {step}: loss {loss.item():.4f}", flush=True)
        model.eval()
        val_total, tokens = 0.0, 0
        with torch.inference_mode():
            for offset in range(0, len(valid), args.batch_size):
                loss, n = loss_for_batch(model, valid[offset:offset + args.batch_size], tok.pad_token_id, device)
                val_total += loss.item() * n
                tokens += n
        val_loss = val_total / tokens
        history.append({"epoch": epoch, "validation_token_loss": val_loss})
        print(f"Epoch {epoch}: validation token loss {val_loss:.4f}", flush=True)
        if not math.isfinite(val_loss):
            raise RuntimeError("Non-finite validation loss")
        if val_loss < best:
            best = val_loss
            model.save_pretrained(adapter, save_embedding_layers=False)
    elapsed = time.perf_counter() - start
    # Reload the selected adapter and fuse it with a fresh copy of the original weights.
    del model, frozen, optimizer, trainable
    fresh = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
    merged = PeftModel.from_pretrained(fresh, adapter).merge_and_unload(safe_merge=True)
    merged.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=16, eos_token_id=fresh.generation_config.eos_token_id,
        pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
    )
    merged.save_pretrained(".work/model")
    tok.save_pretrained(".work/model")
    summary = {**vars(args), "device": device, "dtype": str(dtype), "trainable": counts[0],
               "total_with_adapter": counts[1], "base_parameters": merged.num_parameters(),
               "steps": args.epochs * math.ceil(len(train) / args.batch_size),
               "train_validation_seconds": elapsed, "epochs_history": history,
               "selected_epoch": min(history, key=lambda item: item["validation_token_loss"])["epoch"]}
    Path(".work/train.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
