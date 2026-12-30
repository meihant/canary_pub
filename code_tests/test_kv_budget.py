"""Pair budget tests with no GPU allocation."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from tools.canary.kv_budget import GIB, pair_budget, context_budget, resolve_budget, weight_bytes


class BudgetTests(unittest.TestCase):
    def test_tied_sharded_checkpoint_and_integer_rounding(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mapping = {
                "model.embed_tokens.weight": "p1.safetensors",
                "lm_head.weight": "p2.safetensors",
            }
            for name, shard in mapping.items():
                save_file(
                    {name: torch.ones((8, 4), dtype=torch.bfloat16)}, str(root / shard)
                )
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": mapping})
            )
            for tied, expected in ((True, 64), (False, 128)):
                (root / "config.json").write_text(
                    json.dumps({"tie_word_embeddings": tied})
                )
                self.assertEqual(weight_bytes(root), expected)
        self.assertEqual(pair_budget(97871 << 20, 1192099840, 16381470720), 69 * GIB)
        self.assertEqual(pair_budget(10 * GIB, 2 * GIB, 2 * GIB + 1), 4 * GIB)
        with self.assertRaises(ValueError):
            pair_budget(10 * GIB, 2 * GIB, 8 * GIB)

    def test_32k_context_floor(self):
        with tempfile.TemporaryDirectory() as folder:
            models = [Path(folder) / name for name in ("small", "large")]
            for path, layers in zip(models, (28, 64)):
                path.mkdir()
                config = dict(model_type="qwen3", num_hidden_layers=layers,
                              num_key_value_heads=8, head_dim=128)
                (path / "config.json").write_text(json.dumps(config))
            self.assertEqual(context_budget(models, 32768), 12 * GIB)
            (models[1] / "config.json").write_text('{"model_type":"gemma3"}')
            self.assertEqual(context_budget(models, 32768), 0)

            for path, layers in zip(models, (26, 62)):
                cfg = dict(model_type="gemma3_text", num_hidden_layers=layers)
                if layers == 62:
                    cfg = dict(model_type="gemma3", text_config=cfg)
                (path / "config.json").write_text(json.dumps(cfg))
            self.assertEqual(context_budget(models, 32768), 18 * GIB)

    def test_explicit_needs_no_model_or_gpu(self):
        a = SimpleNamespace(kv_cache_memory_bytes=12345)
        self.assertEqual(resolve_budget(a)["kv_bytes"], 12345)

    def test_pure_and_dual_use_both_weights(self):
        for mode in ("canary", "slm", "llm"):
            a = SimpleNamespace(
                router=mode,
                small_model="small",
                large_model="large",
                kv_cache_memory_bytes=None,
            )
            with (
                patch("torch.cuda.current_device", return_value=0),
                patch(
                    "torch.cuda.get_device_properties",
                    return_value=SimpleNamespace(total_memory=97871 << 20),
                ),
                patch(
                    "tools.canary.kv_budget.weight_bytes",
                    side_effect=[1192099840, 16381470720],
                ) as count,
            ):
                self.assertEqual(resolve_budget(a)["kv_bytes"], 69 * GIB)
            self.assertEqual(count.call_count, 2)
