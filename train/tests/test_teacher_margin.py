import unittest

import torch

from comb_jellies.teacher_margin import relative_margin, selected_margins


class RelativeMarginTests(unittest.TestCase):
    def test_matches_probability_ratio_and_fresh_teacher_argmax(self):
        logits = torch.tensor([[1., 3., -2.], [8., 7., 6.], [-3., -1., 5.]])
        small = torch.tensor([0, 0, 1])
        margin, teacher = relative_margin(logits, small)
        probability = logits.double().softmax(-1)
        expected = 1 - probability.gather(1, small[:, None]).squeeze(1) / probability.max(-1).values
        torch.testing.assert_close(margin.double(), expected, rtol=1e-6, atol=1e-7)
        self.assertEqual(teacher.tolist(), [1, 0, 2])
        self.assertEqual(margin[1].item(), 0.)
        self.assertEqual(margin.dtype, torch.float32)
        self.assertEqual(teacher.dtype, torch.int64)

    def test_near_ties_extreme_gaps_and_ties(self):
        logits = torch.tensor([[0., -1e-8], [0., -1000.], [2., 2.]])
        margin, teacher = relative_margin(logits, [1, 1, 1])
        self.assertGreater(margin[0].item(), 0.)
        self.assertAlmostEqual(margin[0].item(), 1e-8, delta=1e-14)
        self.assertEqual(margin[1].item(), 1.)
        self.assertEqual(margin[2].item(), 0.)
        self.assertEqual(teacher.tolist(), [0, 0, 0])

    def test_low_precision_inputs_and_additive_offset(self):
        for dtype in (torch.float16, torch.bfloat16):
            logits = torch.tensor([[3., 2., -4.], [-2., -1., -3.]], dtype=dtype)
            a, ell = relative_margin(logits, [1, 2])
            b, shifted_ell = relative_margin(logits + 16, [1, 2])
            self.assertEqual(a.dtype, torch.float32)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertTrue(torch.equal(ell, shifted_ell))

    def test_invalid_inputs(self):
        for candidates in ([3], [-1], [.5], [True], [0, 1]):
            with self.assertRaises(ValueError):
                relative_margin(torch.zeros(1, 3), candidates)
        for logits in (torch.tensor([[float('nan'), 0.]]),
                       torch.tensor([[float('inf'), 0.]]), torch.zeros(1, 0)):
            with self.assertRaises(ValueError):
                relative_margin(logits, [0])


class TeacherPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(42)
        cls.model = Qwen3ForCausalLM(Qwen3Config(vocab_size=47, hidden_size=32,
            intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, max_position_embeddings=128)).eval()
        cls.ids = [4, 7, 9, 2, 8, 3, 6, 14, 12, 19, 20, 21, 22]

    def test_selected_states_match_individual_raw_prefixes(self):
        positions, small = [1, 3, 6, 9, 12], torch.tensor([0, 2, 4, 6, 8])
        selected = selected_margins(self.model, self.ids, positions, small, chunk_size=3)
        expected, teachers = [], []
        for position, candidate in zip(positions, small):
            with torch.inference_mode():
                logits = self.model(torch.tensor([self.ids[:position]])).logits[0, -1]
                margin, teacher = relative_margin(logits, candidate)
            expected.append(margin)
            teachers.append(teacher)
        torch.testing.assert_close(selected['margins'], torch.stack(expected), rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(selected['large_candidates'], torch.stack(teachers)))
        self.assertEqual(selected['margins'].device.type, 'cpu')
        self.assertEqual(selected['margins'].shape, (len(positions),))
        # The returned training targets must be usable outside inference mode.
        predictions = torch.zeros_like(selected['margins'], requires_grad=True)
        torch.nn.functional.binary_cross_entropy_with_logits(predictions, selected['margins']).backward()

    def test_future_tokens_are_not_observed(self):
        positions, small = [1, 3, 6, 9, 12], [0, 2, 4, 6, 8]
        expected = selected_margins(self.model, self.ids, positions, small, chunk_size=4)
        changed = self.ids[:1] + [25] * (len(self.ids) - 1)
        actual = selected_margins(self.model, changed, positions, small, chunk_size=4)
        torch.testing.assert_close(actual['margins'][:1], expected['margins'][:1], rtol=0, atol=0)
        self.assertTrue(torch.equal(actual['large_candidates'][:1], expected['large_candidates'][:1]))
        # The target token at the final selected position is never consumed.
        changed = self.ids[:-1] + [26]
        actual = selected_margins(self.model, changed, positions, small, chunk_size=4)
        torch.testing.assert_close(actual['margins'], expected['margins'], rtol=0, atol=0)

    def test_empty_and_invalid_selections(self):
        empty = selected_margins(self.model, self.ids, [], [])
        self.assertEqual(empty['margins'].shape, (0,))
        self.assertEqual(empty['margins'].dtype, torch.float32)
        self.assertEqual(empty['large_candidates'].dtype, torch.int64)
        for positions, small in [([0], [1]), ([13], [1]), ([3, 1], [1, 2]),
                                 ([1, 1], [1, 2]), ([1, 2], [1]), ([1.5], [1])]:
            with self.assertRaises(ValueError):
                selected_margins(self.model, self.ids, positions, small)
        with self.assertRaises(ValueError):
            selected_margins(self.model, self.ids, [1], [1], chunk_size=0)


if __name__ == '__main__':
    unittest.main()
