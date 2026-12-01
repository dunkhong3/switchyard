"""The VRAM planner, which works out how much KV cache a model leaves on a GPU (design section 9.7).

It reads only a model's `config.json` and safetensors index from the Hub,
never its weights. The weights take the index's total size, the activation
and CUDA-graph reserve takes 1.5 GiB plus 2% of the GPU, and the KV cache,
which is the memory that holds the keys and values of past tokens, gets the
rest of the `gpu_memory_utilization` share. Each token of context needs
2 x layers x KV heads x head size x bytes per element, where the 2 counts
keys and values, but newer models differ from layer to layer, so the planner
reads the layer types from the config and sizes each group of layers on its
own. A layer with a sliding window holds at most its window. Full-attention
layers may have their own KV heads and head size (`num_global_key_value_heads`
and `global_head_dim`). The last `num_kv_shared_layers` layers reuse the
cache of earlier layers and hold none of their own. A linear-attention layer,
which keeps a fixed-size recurrent state in place of a growing cache, costs
the same per sequence whatever its length. The planner does not use
`attention_k_eq_v`, so for models that set it, it counts keys and values
separately and may overstate their KV cache, which errs on the safe side.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

GIB = 2**30
DTYPE_BYTES = {
    "auto": 2,
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "fp8": 1,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "float32": 4,
    "fp32": 4,
}
RESERVE_FIXED = 1.5 * GIB
RESERVE_SHARE = 0.02


@dataclass(frozen=True)
class LayerGroup:
    """Layers that keep the same cache per token, with the window that caps it when they slide."""

    count: int
    kv_heads: int
    head_dim: int
    window: int | None = None

    def bytes_per_token(self, kv_dtype: str) -> int:
        return 2 * self.count * self.kv_heads * self.head_dim * DTYPE_BYTES[kv_dtype]


@dataclass(frozen=True)
class Shape:
    """The KV-relevant shape of a model, as groups of layers plus any fixed state per sequence."""

    groups: tuple[LayerGroup, ...]
    state_bytes: int = 0
    max_position: int | None = None

    @classmethod
    def uniform(
        cls, layers: int, kv_heads: int, head_dim: int, max_position: int | None = None
    ) -> Shape:
        return cls((LayerGroup(layers, kv_heads, head_dim),), max_position=max_position)


def _linear_state_bytes(text: dict[str, Any]) -> int:
    """The recurrent and convolution state of one linear-attention layer for one sequence."""
    try:
        v_heads = int(text["linear_num_value_heads"])
        k_heads = int(text["linear_num_key_heads"])
        k_dim = int(text["linear_key_head_dim"])
        v_dim = int(text["linear_value_head_dim"])
    except KeyError as exc:
        raise ValueError(f"cannot size a linear-attention layer without {exc}") from None
    kernel = int(text.get("linear_conv_kernel_dim") or 4)
    ssm = v_heads * k_dim * v_dim * DTYPE_BYTES[str(text.get("mamba_ssm_dtype") or "float32")]
    conv = (2 * k_heads * k_dim + v_heads * v_dim) * (kernel - 1) * 2
    return ssm + conv


def shape_from_config(config: dict[str, Any]) -> Shape:
    """The shape of a model's text part, reading `text_config` when the model is multimodal."""
    text: dict[str, Any] = cast(dict[str, Any], config.get("text_config") or config)
    layers = int(text["num_hidden_layers"])
    heads = int(text["num_attention_heads"])
    kv_heads = int(text.get("num_key_value_heads") or heads)
    head_dim = int(text.get("head_dim") or int(text["hidden_size"]) // heads)
    window = text.get("sliding_window") if text.get("use_sliding_window") is not False else None
    types = list(cast(list[str], text.get("layer_types") or ["full_attention"] * layers))
    own = types[: layers - int(text.get("num_kv_shared_layers") or 0)]
    linear = sum(1 for t in own if "linear" in t or "mamba" in t)
    sliding = sum(1 for t in own if "sliding" in t) if window else 0
    full = len(own) - linear - sliding
    groups: list[LayerGroup] = []
    if full:
        groups.append(
            LayerGroup(
                full,
                int(text.get("num_global_key_value_heads") or kv_heads),
                int(text.get("global_head_dim") or head_dim),
            )
        )
    if sliding:
        groups.append(LayerGroup(sliding, kv_heads, head_dim, int(cast(int, window))))
    return Shape(
        groups=tuple(groups),
        state_bytes=linear * _linear_state_bytes(text) if linear else 0,
        max_position=text.get("max_position_embeddings"),
    )


def kv_bytes_per_token(shape: Shape, kv_dtype: str = "bf16") -> int:
    """b_kv = 2 L H_kv d_head s_kv summed over the groups, for every layer holding the whole context."""
    return sum(g.bytes_per_token(kv_dtype) for g in shape.groups)


def kv_bytes_per_sequence(shape: Shape, context: int, kv_dtype: str = "bf16") -> int:
    """Cache bytes for one sequence of this length, with sliding layers capped at their window
    and the fixed state of any linear-attention layers added once."""
    held = sum(
        g.bytes_per_token(kv_dtype) * (min(context, g.window) if g.window else context)
        for g in shape.groups
    )
    return held + shape.state_bytes


def weights_bytes(index: dict[str, Any]) -> int:
    return int(cast(dict[str, Any], index["metadata"])["total_size"])


@dataclass(frozen=True)
class Plan:
    gpu_bytes: int
    weights_bytes: int
    reserve_bytes: float
    kv_bytes: float
    kv_tokens: int
    sequences_at_full: int
    max_model_len: int
    kv_dtype: str
    fits: bool

    def summary(self) -> str:
        return (
            f"weights {self.weights_bytes / GIB:.1f} GiB, reserve {self.reserve_bytes / GIB:.1f} GiB, "
            f"KV {self.kv_bytes / GIB:.1f} GiB holding {self.kv_tokens:,} tokens, which is "
            f"{self.sequences_at_full} sequences at {self.max_model_len:,} tokens in {self.kv_dtype}"
        )


def plan(
    gpu_bytes: int,
    weights: int,
    shape: Shape,
    *,
    max_model_len: int,
    kv_dtype: str = "bf16",
    utilization: float = 0.90,
) -> Plan:
    reserve = RESERVE_FIXED + RESERVE_SHARE * gpu_bytes
    kv = utilization * gpu_bytes - weights - reserve
    per_sequence = kv_bytes_per_sequence(shape, max_model_len, kv_dtype)
    per_token = kv_bytes_per_token(shape, kv_dtype)
    tokens = int(max(0.0, kv) // per_token) if per_token else 0
    sequences = int(max(0.0, kv) // per_sequence) if per_sequence else 0
    return Plan(
        gpu_bytes,
        weights,
        reserve,
        kv,
        tokens,
        sequences,
        max_model_len,
        kv_dtype,
        kv > 0 and sequences > 0,
    )


def recommend(
    gpu_bytes: int, weights: int, shape: Shape, *, concurrency: int = 8, min_context: int = 16_384
) -> Plan | None:
    """The longest context that still serves `concurrency` sequences, in BF16 if possible and FP8 if not,
    never below `min_context`, which is the bar of design section 10.2."""
    longest = shape.max_position or 131_072
    for kv_dtype in ("bf16", "fp8"):
        best: Plan | None = None
        context = min_context
        while context <= longest:
            candidate = plan(gpu_bytes, weights, shape, max_model_len=context, kv_dtype=kv_dtype)
            if candidate.sequences_at_full < concurrency:
                break
            best = candidate
            context *= 2
        if best is not None:
            return best
    return None


def fetch(
    repo: str, revision: str | None, folder: Path | None = None
) -> tuple[dict[str, Any], int]:
    """A model's config and weight size from the Hub, never its weights (design section 16.5).

    The size is the safetensors index's total, or, for a model whose weights
    have no index or whose index leaves out the total, the summed size of its
    safetensors files in the listing.
    """
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    hub: Any = huggingface_hub
    config_path = hub.hf_hub_download(repo, "config.json", revision=revision, cache_dir=folder)
    config = json.loads(Path(config_path).read_text())
    try:
        index_path = hub.hf_hub_download(
            repo, "model.safetensors.index.json", revision=revision, cache_dir=folder
        )
        index: dict[str, Any] = json.loads(Path(index_path).read_text())
        if cast(dict[str, Any], index.get("metadata") or {}).get("total_size"):
            return config, weights_bytes(index)
    except EntryNotFoundError:
        pass
    info = hub.HfApi().model_info(repo, revision=revision, files_metadata=True)
    sizes = [s.size or 0 for s in info.siblings or [] if s.rfilename.endswith(".safetensors")]
    if not sizes:
        raise ValueError(f"{repo} has no safetensors weights")
    return config, sum(sizes)
