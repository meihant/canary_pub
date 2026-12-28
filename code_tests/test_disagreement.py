import unittest
from types import SimpleNamespace

import torch

from experiments.disagreement import count


class DisagreementTest(unittest.TestCase):
    def test_golden_prefix(self):
        # Prompt 1 is exempt. Generated 2 loses to unseen 3.
        table = torch.tensor([[0., 0., 0., 0.], [0., 11., 10., 0.],
                              [-8., -8., -1., -1.1], [0., 0., 0., 1.]])
        model = SimpleNamespace(
            device="cpu", config=SimpleNamespace(vocab_size=4),
            model=lambda input_ids, use_cache: SimpleNamespace(last_hidden_state=table[input_ids]),
            lm_head=torch.nn.Identity(),
        )
        rows = [(2, [0, 1, 2, 3]), (1, [1, 1])]
        self.assertEqual(count(model, rows[:1]), (1, 2, 2))
        self.assertEqual(count(model, rows[1:]), (0, 0, 1))
        self.assertEqual(count(model, rows, chunk=1), (1, 2, 3))
        self.assertEqual(count(model, rows), (1, 2, 3))
