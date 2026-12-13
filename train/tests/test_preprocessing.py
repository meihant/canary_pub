"""Native-format and exact test-contamination policy regression tests."""
import unittest
from scripts.native_corpus import normalize_native_response, canonical_question
from scripts.heldout import HeldoutMatcher


class CorpusTests(unittest.TestCase):
    def test_preserve_native_reasoning(self):
        response='<|begin_of_thought|>a\n b<|end_of_thought|>\n<|begin_of_solution|>42<|end_of_solution|>'
        self.assertEqual(normalize_native_response(response)['assistant'],'<think>a\n b</think>\n42')
        with self.assertRaises(ValueError): normalize_native_response('The answer is 42.')

    def test_exact_identity_preserves_internal_space_and_case(self):
        self.assertNotEqual(canonical_question('A  B'),canonical_question('A B'))
        self.assertNotEqual(canonical_question('A'),canonical_question('a'))
        self.assertEqual(canonical_question(' Return your final response within \\boxed{}.\nX '),'X')

    def test_test_only_word_gram_rule(self):
        row=dict(benchmark='fixture',split='test',heldout_id='one',question='a b c d e f g h i j')
        matcher=HeldoutMatcher([row])
        self.assertTrue(matcher.match(row['question']))
        self.assertFalse(matcher.match('a b c'))
        self.assertFalse(matcher.match('no matching words here at all'))
        with self.assertRaises(ValueError): HeldoutMatcher([dict(row,split='validation')])


if __name__=='__main__': unittest.main()
