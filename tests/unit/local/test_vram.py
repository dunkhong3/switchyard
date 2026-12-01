"""Planner results against hand calculations (an acceptance check of M10)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from switchyard.local.vram import (
    GIB,
    LayerGroup,
    Shape,
    fetch,
    kv_bytes_per_sequence,
    kv_bytes_per_token,
    plan,
    recommend,
    shape_from_config,
    weights_bytes,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "model_configs"


def load(name: str) -> dict[str, object]:
    return json.loads((FIXTURES / name).read_text())


def test_the_design_s_worked_example() -> None:
    shape = shape_from_config(load("illustrative.json"))
    # 2 x 48 x 8 x 128 x 2 bytes = 196,608 bytes, which is 192 KiB per token.
    assert kv_bytes_per_token(shape) == 196_608
    tokens = int(10 * GIB // kv_bytes_per_token(shape))
    assert tokens == 54_613
    assert tokens // 8_192 == 6
    # FP8 doubles both.
    assert int(10 * GIB // kv_bytes_per_token(shape, "fp8")) == 2 * 54_613


def test_a_plan_subtracts_weights_and_the_reserve() -> None:
    shape = shape_from_config(load("illustrative.json"))
    gpu = 80 * GIB
    weights = 40 * GIB
    out = plan(gpu, weights, shape, max_model_len=32_768)
    # 0.9 x 80 - 40 - (1.5 + 1.6) = 28.9 GiB of KV.
    assert out.kv_bytes == pytest.approx(28.9 * GIB)
    assert out.kv_tokens == int(28.9 * GIB // 196_608)
    assert out.sequences_at_full == int(28.9 * GIB // (196_608 * 32_768))
    assert out.fits
    assert "sequences at 32,768 tokens" in out.summary()
    assert not plan(24 * GIB, 40 * GIB, shape, max_model_len=8_192).fits


def test_sliding_window_layers_hold_only_their_window() -> None:
    shape = shape_from_config(load("hybrid_multimodal.json"))
    assert shape == Shape(
        groups=(LayerGroup(2, 2, 128), LayerGroup(4, 2, 128, 512)), max_position=32_768
    )
    per_layer_token = 2 * 2 * 128 * 2
    assert kv_bytes_per_sequence(shape, 8_192) == per_layer_token * (2 * 8_192 + 4 * 512)
    assert kv_bytes_per_sequence(shape, 256) == per_layer_token * 6 * 256


def test_recommendations_prefer_bf16_and_long_context() -> None:
    shape = shape_from_config(load("illustrative.json"))
    roomy = recommend(80 * GIB, 40 * GIB, shape)
    assert roomy is not None
    assert roomy.kv_dtype == "bf16"
    assert roomy.sequences_at_full >= 8
    # 0.9 x 48 - 24 - 2.46 = 16.74 GiB of KV, which holds five BF16 sequences
    # of 16K but eleven in FP8, so FP8 at 16K is the plan.
    tight = recommend(48 * GIB, 24 * GIB, shape)
    assert tight is not None
    assert (tight.kv_dtype, tight.max_model_len, tight.sequences_at_full) == ("fp8", 16_384, 11)
    # With 30 GiB of weights not even FP8 fits eight sequences of 16K.
    assert recommend(48 * GIB, 30 * GIB, shape) is None
    assert recommend(24 * GIB, 40 * GIB, shape) is None
    assert weights_bytes({"metadata": {"total_size": 123}}) == 123


def test_shared_layers_hold_no_cache_and_global_layers_have_their_own_heads() -> None:
    shape = shape_from_config(load("kv_shared_global.json"))
    # The last 3 of 12 layers reuse earlier caches, which leaves 6 sliding and
    # 3 full layers, and the full ones have 1 KV head of 256.
    assert shape.groups == (LayerGroup(3, 1, 256), LayerGroup(6, 2, 128, 256))
    full, sliding = 2 * 3 * 1 * 256 * 2, 2 * 6 * 2 * 128 * 2
    assert (full, sliding) == (3_072, 6_144)
    assert kv_bytes_per_token(shape) == 9_216
    assert kv_bytes_per_sequence(shape, 4_096) == 3_072 * 4_096 + 6_144 * 256 == 14_155_776


def test_linear_attention_layers_cost_a_fixed_state_per_sequence() -> None:
    shape = shape_from_config(load("hybrid_linear.json"))
    # Six linear layers, each with a float32 state of 4 x 64 x 64 x 4 = 65,536
    # bytes and a convolution state of (2 x 2 x 64 + 4 x 64) x 3 x 2 = 3,072.
    assert shape.state_bytes == 6 * (65_536 + 3_072) == 411_648
    assert shape.groups == (LayerGroup(2, 2, 128),)
    assert kv_bytes_per_token(shape) == 2_048
    assert kv_bytes_per_sequence(shape, 1_000) == 2_048 * 1_000 + 411_648
    assert kv_bytes_per_sequence(shape, 2_000) - kv_bytes_per_sequence(shape, 1_000) == 2_048_000
    broken = {**load("hybrid_linear.json")}
    del broken["linear_num_value_heads"]
    with pytest.raises(ValueError, match="linear_num_value_heads"):
        shape_from_config(broken)


def test_a_uniform_shape_matches_the_config_reading() -> None:
    assert shape_from_config(load("illustrative.json")).groups == Shape.uniform(48, 8, 128).groups


def test_fetch_sums_safetensors_files_when_there_is_no_index(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"num_hidden_layers": 1}))

    def download(repo: str, filename: str, **_: object) -> str:
        if filename == "config.json":
            return str(config)
        raise EntryNotFoundError(f"{filename} is not in {repo}")

    class File:
        def __init__(self, name: str, size: int) -> None:
            self.rfilename, self.size = name, size

    class Api:
        def model_info(self, repo: str, **_: object) -> object:
            names = [("model-1.safetensors", 100), ("model-2.safetensors", 50), ("x.json", 7)]
            return type("Info", (), {"siblings": [File(n, s) for n, s in names]})()

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    assert fetch("org/model", "abc", tmp_path) == ({"num_hidden_layers": 1}, 150)
