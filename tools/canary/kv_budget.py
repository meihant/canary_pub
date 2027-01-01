"""Estimate a shared BF16 KV budget from the visible GPU and both checkpoints."""

import json
import math
from pathlib import Path

GIB = 1 << 30


def weight_bytes(model):
    """Count BF16 parameters from local safetensors headers without loading tensors."""
    from safetensors import safe_open

    directory = Path(model)
    if not directory.is_dir():
        from huggingface_hub import snapshot_download

        directory = Path(snapshot_download(repo_id=str(model), local_files_only=True))
    config = json.loads((directory / "config.json").read_text())
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        files = set(json.loads(index.read_text())["weight_map"].values())
    else:
        files = {"model.safetensors"}
    shapes = {}
    for name in files:
        with safe_open(directory / name, framework="pt", device="cpu") as f:
            for key in f.keys():
                shapes[key] = f.get_slice(key).get_shape()
    text = config.get("text_config", config)
    if text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)):
        # Some exporters store a second copy even though the runtime ties them.
        if any(k.endswith("embed_tokens.weight") for k in shapes):
            for k in list(shapes):
                if k.endswith("lm_head.weight"):
                    shapes.pop(k)
    return 2 * sum(math.prod(shape) for shape in shapes.values())


def pair_budget(total, small, large):
    whole_gib = (total * 9 // 10 - small - large) // GIB
    if whole_gib < 1:
        raise ValueError("Less than 1 GiB available for KV after both BF16 models")
    return whole_gib * GIB


def _text_configs(models):
    configs = []
    for model in models:
        path = Path(model) / "config.json"
        if not path.is_file():
            return []
        cfg = json.loads(path.read_text())
        configs.append(cfg.get("text_config", cfg))
    return configs


def _gemma_pair(configs):
    return [(c.get("model_type"), c.get("num_hidden_layers")) for c in configs] == [
        ("gemma3_text", 26), ("gemma3_text", 62)
    ]


def needs_uniform_kv(small, large):
    """The dual Gemma scheduler must account for both full KV histories."""
    return _gemma_pair(_text_configs((small, large)))


def context_budget(models, context):
    """Minimum pair budget for a 32K request on the supported local models."""
    configs = _text_configs(models)
    if not configs:
        return 0
    # The Gemma 27B pool uses 20 times as many bytes per block as the 1B
    # pool. Equal block counts require over 17 GiB total at 32K context.
    if _gemma_pair(configs):
        return 18 * GIB
    if any(c.get("model_type") != "qwen3" or c.get("use_sliding_window") for c in configs):
        return 0
    # BF16 keys and values, including a reserved block per pool.
    kv_per_token = sum(
        4 * c["num_hidden_layers"] * c["num_key_value_heads"] * c["head_dim"]
        for c in configs
    )
    tokens = (math.ceil(context / 16) + 1) * 16
    return math.ceil(kv_per_token * tokens / GIB) * GIB


def resolve_budget(a):
    if a.kv_cache_memory_bytes is not None:
        return {"mode": "explicit", "kv_bytes": a.kv_cache_memory_bytes}
    import torch

    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    total = gpu.total_memory
    try:
        small, large = weight_bytes(a.small_model), weight_bytes(a.large_model)
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(
            "Automatic KV budgeting needs both local safetensors checkpoints. Supply --kv-cache-memory-bytes for other formats."
        ) from exc
    a.kv_cache_memory_bytes = pair_budget(total, small, large)
    # At 32K the Qwen3 0.6B/32B pair needs 12 GiB even on an 80 GB card.
    # Apply the same budget to pure and routed runs.
    if getattr(a, "context_window", None) == 32768:
        minimum = context_budget((a.small_model, a.large_model), a.context_window)
        if minimum + small + large >= total:
            raise ValueError("Insufficient memory for one full context on both models")
        a.kv_cache_memory_bytes = max(a.kv_cache_memory_bytes, minimum)
    return {
        "mode": "pair_bf16",
        "gpu_bytes": total,
        "small_bytes": small,
        "large_bytes": large,
        "kv_bytes": a.kv_cache_memory_bytes,
    }
