"""Validate budget stops without changing the token prefix or inventing EOS."""
import copy
import unittest
from tools.canary.development_prefix import generation_record, encode_prefix


class DevelopmentPrefixTests(unittest.TestCase):
    def test_length_prefix_preserved_without_eos(self):
        record=generation_record([1,2],[3,4,5],[9],3)
        ids,positions,meta=encode_prefix(record,5,10)
        self.assertEqual(ids,[1,2,3,4,5])
        self.assertEqual(positions,[2,3,4])
        self.assertTrue(meta['budget_limited'])
        self.assertFalse(meta['truncated'])

    def test_eos_at_or_before_budget_is_complete(self):
        for response in ([3,9],[3,4,9]):
            record=generation_record([1,2],response,[8,9],3)
            ids,positions,meta=encode_prefix(record,5,10)
            self.assertEqual(meta['stop_reason'],'eos')
            self.assertEqual(ids[-1],9)
            self.assertEqual(len(positions),len(response))

    def test_incomplete_stop_before_budget_rejected(self):
        with self.assertRaises(ValueError):
            encode_prefix(generation_record([1],[2],[9],3),5,10)

    def test_empty_over_budget_and_context_overflow_rejected(self):
        with self.assertRaises(ValueError):generation_record([1],[],[9],3)
        for prompt,response,budget,context in [([1],[2,3,4],2,5),([1,2],[3,4,5],3,4)]:
            with self.assertRaises(ValueError):
                encode_prefix(generation_record(prompt,response,[9],budget),context,10)

    def test_tampered_ids_stop_reason_and_oov_rejected(self):
        record=generation_record([1,2],[3,4,5],[9],3)
        for field,value in [('stop_reason','eos'),('response_token_ids',[3,4,6]),
                            ('prompt_token_ids',[1,100]),('policy','unknown')]:
            bad=copy.deepcopy(record);bad[field]=value
            with self.assertRaises(ValueError):encode_prefix(bad,5,10)

    def test_tokens_after_eos_rejected(self):
        with self.assertRaises(ValueError):
            encode_prefix(generation_record([1],[9,3],[9],2),3,10)


if __name__=='__main__':unittest.main()
