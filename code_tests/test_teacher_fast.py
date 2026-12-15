import unittest
from types import SimpleNamespace
import torch
from tools.canary.model_pair import extract_states
from tools.canary.teacher_fast import extract_teacher


class FakeLM:
    def __init__(self, dtype=torch.bfloat16):
        self.embedding=torch.nn.Embedding(97,8)
        generator=torch.Generator().manual_seed(44)
        self.logits=torch.randn(80,97,generator=generator).to(dtype)
        self.logits[5,:]=0  # First-index tie behavior.
    def get_input_embeddings(self):return self.embedding
    def get_output_embeddings(self):return self.embedding
    def __call__(self,input_ids,past_key_values=None,logits_to_keep=None,**kwargs):
        start=past_key_values or 0
        return SimpleNamespace(logits=self.logits[start+logits_to_keep][None],past_key_values=start+input_ids.shape[1])


class FastTeacherTests(unittest.TestCase):
    def test_exact_sparse_dense_and_ties(self):
        for dtype in (torch.float32,torch.bfloat16,torch.float16):
            for positions in (list(range(1,73)),[18,21,39,40,72]):
                model=FakeLM(dtype)
                candidates=torch.arange(len(positions),dtype=torch.int64)%97
                args=(model,list(range(73)),positions,8,3,candidates)
                old=extract_states(*args);new=extract_teacher(*args)
                for key in old:self.assertTrue(torch.equal(old[key],new[key]),(dtype,key))
    def test_invalid_candidates_and_nonfinite(self):
        model=FakeLM()
        with self.assertRaises(ValueError):extract_teacher(model,[1,2],[1],8,3,torch.tensor([97]))
        model.logits[0,0]=float('nan')
        with self.assertRaises(ValueError):extract_teacher(model,[1,2],[1],8,3,torch.tensor([1]))
    def test_bad_positions(self):
        with self.assertRaises(ValueError):extract_teacher(FakeLM(),[1,2],[0],8,3,torch.tensor([1]))


if __name__=='__main__':unittest.main()
