"""QLoRA fine-tuning of the student on filtered teacher trajectories.

python -m agentforge.train --data data/sft/teacher_train-strict-all.jsonl --out runs/qwen2.5-1.5b-strict-all

Loss is computed only on assistant turns (plan, actions, reflections, final answer);
system/user/observation tokens are masked with -100.
Fits an 8 GB GPU for 1.5B (and 3B with max_seq_len 2048, batch 1, gradient checkpointing).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentforge.config import dump_json, load_config, read_jsonl, resolve


def build_example(tok, messages: list[dict], max_len: int) -> dict | None:
    """Tokenise a conversation and label only assistant spans."""
    full = tok.apply_chat_template(messages, tokenize=False)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = tok.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        upto = tok.apply_chat_template(messages[: i + 1], tokenize=False)
        if not (full.startswith(upto) and upto.startswith(prefix)):
            raise ValueError("chat template is not prefix-stable; cannot locate assistant spans")
        spans.append((len(prefix), len(upto)))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        return None          # drop rather than truncate: a cut trajectory teaches the wrong ending
    labels = [-100] * len(ids)
    for j, (a, b) in enumerate(offsets):
        if any(s <= a < e for s, e in spans):
            labels[j] = ids[j]
    return {"input_ids": ids, "labels": labels}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab), "attention_mask": torch.tensor(att)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--max-seq-len", type=int, default=None)
    args = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainingArguments)

    cfg = load_config(args.config)
    tc = cfg["train"]
    base = args.base_model or tc["base_model"]
    max_len = args.max_seq_len or tc["max_seq_len"]
    out = resolve(args.out)

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = read_jsonl(resolve(args.data))
    examples = [e for e in (build_example(tok, r["messages"], max_len) for r in rows) if e]
    n_label = sum(sum(1 for x in e["labels"] if x != -100) for e in examples)
    print(f"{len(rows)} conversations -> {len(examples)} examples (<= {max_len} tokens), "
          f"{n_label} supervised tokens")
    if not examples:
        raise SystemExit("no training examples; raise --max-seq-len or check the data file")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, dtype=torch.bfloat16,
                                                 device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=tc["gradient_checkpointing"])
    model = get_peft_model(model, LoraConfig(r=tc["lora_r"], lora_alpha=tc["lora_alpha"],
                                             lora_dropout=tc["lora_dropout"], target_modules=tc["target_modules"],
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    import inspect
    # transformers 5 removed warmup_ratio; warmup_steps now also accepts a fraction in [0, 1).
    if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters:
        warmup = {"warmup_ratio": tc["warmup_ratio"]}
    else:
        warmup = {"warmup_steps": tc["warmup_ratio"]}
    targs = TrainingArguments(
        output_dir=str(out), num_train_epochs=args.epochs or tc["epochs"],
        per_device_train_batch_size=tc["per_device_batch_size"], gradient_accumulation_steps=tc["grad_accum"],
        learning_rate=tc["learning_rate"], lr_scheduler_type="cosine", **warmup,
        bf16=True, logging_steps=5, save_strategy="epoch", save_total_limit=1,
        gradient_checkpointing=tc["gradient_checkpointing"], optim="paged_adamw_8bit",
        report_to=tc["report_to"], seed=cfg["seed"], remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=examples, data_collator=Collator(tok.pad_token_id))
    trainer.train()
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    dump_json(out / "agentforge_train.json", {"base_model": base, "data": args.data, "n_examples": len(examples),
                                              "train_cfg": tc, "log": trainer.state.log_history})
    print(f"adapter saved to {out}")


if __name__ == "__main__":
    main()
