"""A few steps of the specialist's LoRA training on a tiny model on the CPU, then the adapter answers (M29).

It needs the `train` extra, which `uv run --extra train` installs, and it
downloads EleutherAI's Pythia with 14 million parameters at a pinned revision,
about 30 MB of safetensors, tokenizer and config, so it is slow and skipped
where the extra is missing. It checks that the training script runs and that
PEFT loads what it writes and answers with it, and says nothing about quality.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from switchyard.training import lora_train

TINY = "EleutherAI/pythia-14m"
# Its commit on 2026-12-15, whose license is Apache 2.0 and which is not gated.
TINY_REVISION = "cf967c0a9a04383db6f7b1108d86b2962634b4ac"  # pragma: allowlist secret
FILES = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


@pytest.mark.slow
@pytest.mark.enable_socket
def test_a_few_steps_on_the_cpu_write_an_adapter_that_loads_and_answers(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    peft: Any = pytest.importorskip("peft")
    pytest.importorskip("trl")
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = snapshot_download(TINY, revision=TINY_REVISION, allow_patterns=FILES)
    data = tmp_path / "pairs.jsonl"
    rows = [
        {
            "messages": [
                {"role": "system", "content": "Reply with JSON only."},
                {"role": "user", "content": f"Order {3000 + k} costs {k + 10} dollars."},
            ],
            "completion": json.dumps({"order": 3000 + k, "price": k + 10}),
        }
        for k in range(8)
    ]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = lora_train.main(
        [
            "--base",
            base,
            "--data",
            str(data),
            "--out",
            str(tmp_path / "out"),
            "--rank",
            "4",
            "--alpha",
            "8",
            "--max-steps",
            "3",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--max-length",
            "128",
            "--cpu",
        ]
    )
    assert report["steps"] == 3
    assert report["rows"] == 8
    assert report["device"] == "cpu"
    adapter = tmp_path / "out" / "adapter"
    assert (adapter / "adapter_model.safetensors").exists()
    config = json.loads((adapter / "adapter_config.json").read_text())
    assert config["r"] == 4
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = peft.PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(base, use_safetensors=True), str(adapter)
    )
    prompt = lora_train.render(tokenizer, rows[0]["messages"])
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    answered = out[0][inputs["input_ids"].shape[1] :]
    assert len(answered) > 0
    assert isinstance(tokenizer.decode(answered), str)
