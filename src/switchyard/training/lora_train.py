"""Fine-tune a LoRA adapter on prompt and completion pairs with PEFT and TRL, for the specialist of M17 (M29).

It runs as a script, `python lora_train.py --base <repo> --data <pairs.jsonl>
--out <folder>`, in whatever environment holds torch, transformers, PEFT and
TRL, which on the GPU machine is `var/train/` and on a laptop the project's own
environment with the `train` extra, so it imports nothing from switchyard. Each
line of the data is a JSON object with the chat `messages` of a prompt and the
`completion` that answered it. The prompt is rendered with the base model's own
chat template, which is what vLLM applies when it serves the adapter, the loss
counts only the completion, and the adapter sits on the text model alone. It never sets `trust_remote_code`, loads the
base from safetensors at a pinned revision, and writes the adapter in PEFT's
format, which vLLM serves with `--lora-modules`, with `train.json` beside it
saying what it did and how long it took.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

# A prompt for a base model without a chat template, such as the tiny one of the smoke test.
PLAIN_ROLES = {"system": "System", "user": "User", "assistant": "Assistant", "tool": "Tool"}
# The layers of a transformer's attention and feed-forward blocks, by the names that most
# open-weight models share, and the parts of a model that read images or sound.
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
OTHER_SENSES = r".*(vision|audio).*"


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune a LoRA adapter with PEFT and TRL (M29).")
    p.add_argument("--base", required=True, help="The base model's Hugging Face repository")
    p.add_argument("--revision", default=None, help="The base model's pinned commit")
    p.add_argument("--data", required=True, type=Path, help="JSON Lines of messages and completion")
    p.add_argument("--out", required=True, type=Path, help="Where the adapter goes")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=-1, help="Overrides --epochs when above zero")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true", help="Train on the CPU, as the smoke test does")
    return p.parse_args(argv)


def render(tokenizer: Any, messages: list[dict[str, Any]]) -> str:
    """A prompt as the served model sees it, up to where the answer starts.

    The chat template's own opening token is left off, because the trainer
    adds the tokenizer's special tokens itself and would otherwise add it twice.
    """
    if getattr(tokenizer, "chat_template", None):
        text = str(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
        bos = getattr(tokenizer, "bos_token", None)
        return text[len(bos) :] if bos and text.startswith(bos) else text
    lines = [f"{PLAIN_ROLES.get(m['role'], m['role'])}: {m.get('content') or ''}" for m in messages]
    return "\n".join([*lines, "Assistant: "])


def pairs(path: Path, tokenizer: Any) -> list[dict[str, str]]:
    """The training rows, as the rendered prompt and the completion ended by the model's EOS."""
    eos = str(getattr(tokenizer, "eos_token", None) or "")
    rows: list[dict[str, str]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(
            {"prompt": render(tokenizer, row["messages"]), "completion": row["completion"] + eos}
        )
    return rows


def targets(linear: Iterable[str]) -> dict[str, Any]:
    """Which layers the adapter trains, given the names of the model's linear layers.

    They are the text model's own attention and feed-forward projections. A
    model that also reads images and sound has layers for those that text
    never reaches, so an adapter on them learns nothing, and vLLM serves
    adapters on the text model. A model that names its layers in another
    way, such as the tiny one of the smoke test, gets one on every layer.
    """
    mine = [n for n in linear if not re.fullmatch(OTHER_SENSES, n)]
    found = sorted({n.rsplit(".", 1)[-1] for n in mine} & set(PROJECTIONS))
    if not found:
        return {"target_modules": "all-linear"}
    return {"target_modules": found, "exclude_modules": OTHER_SENSES}


def load(name: str) -> Any:
    """A module of the `train` extra, typed loosely, so the type checker reads this file the
    same way whether or not the extra is installed."""
    return importlib.import_module(name)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse(argv)
    torch, peft, trl = load("torch"), load("peft"), load("trl")
    transformers, datasets = load("transformers"), load("datasets")
    began = time.perf_counter()
    torch.manual_seed(args.seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.base, revision=args.revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = pairs(args.data, tokenizer)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.base, revision=args.revision, use_safetensors=True, torch_dtype="auto"
    )
    linear = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    trained = targets(linear)
    lora = peft.LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        task_type="CAUSAL_LM",
        **trained,
    )
    on_gpu = bool(not args.cpu and torch.cuda.is_available())
    config = trl.SFTConfig(
        output_dir=str(args.out / "trainer"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        completion_only_loss=True,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        use_cpu=args.cpu,
        bf16=bool(on_gpu and torch.cuda.is_bf16_supported()),
        # Recomputing activations in the backward pass keeps a 16 GB base within a 24 GB GPU.
        activation_checkpointing=on_gpu,
    )
    trainer = trl.SFTTrainer(
        model=model,
        args=config,
        train_dataset=datasets.Dataset.from_list(rows),
        processing_class=tokenizer,
        peft_config=lora,
    )
    result = trainer.train()
    adapter = args.out / "adapter"
    trainer.model.save_pretrained(str(adapter), safe_serialization=True)
    tokenizer.save_pretrained(str(adapter))
    report: dict[str, Any] = {
        "base": args.base,
        "revision": args.revision,
        "rows": len(rows),
        "steps": int(result.global_step),
        "loss": float(result.training_loss),
        "seconds": round(time.perf_counter() - began, 1),
        "target_modules": trained["target_modules"],
        "rank": args.rank,
        "alpha": args.alpha,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "device": "cuda" if on_gpu else "cpu",
        "versions": {
            name: str(module.__version__)
            for name, module in (
                ("torch", torch),
                ("transformers", transformers),
                ("peft", peft),
                ("trl", trl),
            )
        },
    }
    (args.out / "train.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True))
