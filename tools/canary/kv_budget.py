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
    return {
        "mode": "pair_bf16",
        "gpu_bytes": total,
        "small_bytes": small,
        "large_bytes": large,
        "kv_bytes": a.kv_cache_memory_bytes,
    }
