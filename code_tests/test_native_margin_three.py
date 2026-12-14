"""Check training and deployment compatibility without launching a GPU job."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

from tools.evaluation import load_checkpoint
from tools.canary.checkpoint import CanaryHead, save

ROOT = Path(__file__).resolve().parents[1]


def runtime_head():
    path = ROOT / "archive/hf_eval/code/all_states/comb_jellies/r2r_disagreement_head.py"
    spec = importlib.util.spec_from_file_location("canary_runtime_head", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeMarginThreeTests(unittest.TestCase):
    def test_head_matches_deployment_forward_and_gradients(self):
        config = dict(hidden_dim=8, top_k=4, projection_dim=5, widths=[16, 8])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            head = CanaryHead(**config)
            torch.manual_seed(42)
            reference = runtime_head().R2RDisagreementHead(**config)
            features = torch.randn(7, 20).half()
            targets = torch.linspace(0, 1, steps=7)
            for model in (head, reference):
                model.mean.copy_(features.float().mean(0))
                model.std.copy_(features.float().std(0))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model(features), targets
                )
                loss.backward()
            torch.testing.assert_close(
                head(features), reference(features), rtol=0, atol=0
            )
            for p, q in zip(head.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_checkpoint_round_trip(self):
        loader = runtime_head()
        original, _ = loader.load(ROOT / "checkpoints/native_three_margin.pt")
        head = CanaryHead(**original.config)
        head.load_state_dict(original.state_dict(), strict=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.pt"
            save(path, head, {"training_target": "soft_margin"})
            loaded, meta = load_checkpoint(path)
            self.assertEqual(meta["training_target"], "soft_margin")
            features = torch.zeros(2, sum(head.feature_dims), dtype=torch.float16)
            torch.testing.assert_close(
                loaded(features), original(features), rtol=0, atol=0
            )
            with self.assertRaises(FileExistsError):
                save(path, head, {})


if __name__ == "__main__":
    unittest.main()
