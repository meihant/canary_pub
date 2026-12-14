"""Native-format and exact test-contamination policy regression tests."""
import unittest
from tools.canary.native_corpus import normalize_native_response, normalize_training_response, canonical_question
from tools.canary.heldout import HeldoutMatcher, ProtectedMatcher


class CorpusTests(unittest.TestCase):
    def test_preserve_native_reasoning(self):
        response='<|begin_of_thought|>a\n b<|end_of_thought|>\n<|begin_of_solution|>42<|end_of_solution|>'
        self.assertEqual(normalize_native_response(response)['assistant'],'<think>a\n b</think>\n42')
        with self.assertRaises(ValueError): normalize_native_response('The answer is 42.')

    def test_structural_conversion_preserves_text(self):
        cases = [
            ('reason\n</think>42', '<think>reason\n</think>42'),
            ('reason\n<answer>42</answer>', '<think>reason\n</think>42'),
            ('reason\n## Final answer: 42\n', '<think>reason\n</think>## Final answer: 42\n'),
            ('reason\n最终答案：42', '<think>reason\n</think>最终答案：42'),
        ]
        for original, expected in cases:
            with self.subTest(original=original):
                result = normalize_training_response(original)
                self.assertEqual(result['assistant'], expected)
                self.assertEqual(result['format_category'], 'structural')
                self.assertEqual(normalize_training_response(expected)['assistant'], expected)
                with self.assertRaises(ValueError):
                    normalize_training_response(original, 'native_only')

    def test_ambiguous_or_malformed_is_not_repaired(self):
        for value in ('The answer is 42.', 'reason \\boxed{42}',
                      '<think>reason', '<think></think>42',
                      'reason\nFinal answer: 1\nFinal answer: 2',
                      'reason\n```\nFinal answer: 42\n```'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_training_response(value)

    def test_exact_identity_preserves_internal_space_and_case(self):
        self.assertNotEqual(canonical_question('A  B'),canonical_question('A B'))
        self.assertNotEqual(canonical_question('A'),canonical_question('a'))
        self.assertEqual(canonical_question(' Return your final response within \\boxed{}.\nX '),'X')

    def test_validation_and_test_decontamination(self):
        rows=[dict(benchmark='a',split='validation',heldout_id='dev',question='  Say YES '),
              dict(benchmark='b',split='test',heldout_id='test',question='a b c d e f g h i j k l m n o p q r s t')]
        matcher=ProtectedMatcher(rows)
        hit=matcher.match('say   yes')
        self.assertEqual(hit[0]['split'],'validation')
        self.assertEqual(hit[0]['method'],'normalized_exact')
        near=matcher.match('a b c d e f g h i j k l m n o p q r s t u')
        self.assertEqual(near[0]['split'],'test')
        self.assertEqual(near[0]['method'],'word5gram_jaccard_ge_0.8')
        self.assertFalse(matcher.match('unrelated training question'))
        self.assertFalse(matcher.match(''))

    def test_test_only_word_gram_rule(self):
        row=dict(benchmark='fixture',split='test',heldout_id='one',question='a b c d e f g h i j')
        matcher=HeldoutMatcher([row])
        self.assertTrue(matcher.match(row['question']))
        self.assertFalse(matcher.match('a b c'))
        self.assertFalse(matcher.match('no matching words here at all'))
        with self.assertRaises(ValueError): HeldoutMatcher([dict(row,split='validation')])


if __name__=='__main__': unittest.main()
