"""Check causal indexing, chunking and actual family forward semantics on tiny LMs."""
import unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Gemma3TextConfig, Gemma3ForCausalLM
from tools.canary.model_pair import extract_states
from tools.canary.teacher_margin import relative_margin


class ModelPairTests(unittest.TestCase):
    def test_causal_feature_and_margin_parity(self):
        torch.manual_seed(42)
        configurations = [
            (Qwen3ForCausalLM,Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,
                num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8)),
            (Gemma3ForCausalLM,Gemma3TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
                num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                sliding_window=16,max_position_embeddings=64,final_logit_softcapping=3.0))]
        ids=[1,8,7,4,5,9,3];positions=[1,3,6]
        for cls,config in configurations:
            with self.subTest(family=cls.__name__):
                model=cls(config).eval()
                with torch.no_grad():
                    direct=model(torch.tensor([ids[:-1]]),output_hidden_states=True)
                    logits=direct.logits[0,torch.tensor(positions)-1]
                    hidden=direct.hidden_states[-1][0,torch.tensor(positions)-1]
                    tokens=logits.argmax(-1)
                    expected=torch.cat([hidden,logits.topk(5,sorted=True).values,model.get_input_embeddings()(tokens)],-1).half()
                actual=extract_states(model,ids,positions,2,5)
                torch.testing.assert_close(actual['features'],expected,atol=.003,rtol=.003)
                self.assertTrue(torch.equal(actual['candidates'],tokens))
                candidates=(tokens+1)%128
                teacher=extract_states(model,ids,positions,2,5,candidates)
                expected_margin,_=relative_margin(logits,candidates)
                torch.testing.assert_close(teacher['margin'],expected_margin,atol=1e-5,rtol=1e-5)

    def test_future_tokens_do_not_change_features(self):
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8)).eval()
        first=extract_states(model,[1,4,7,9],[1,2],2,5)
        second=extract_states(model,[1,4,88,99],[1,2],2,5)
        torch.testing.assert_close(first['features'],second['features'])


class DeviceContextTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2, 'requires two actual CUDA devices')
    def test_second_device_features_margin_and_context_restoration(self):
        """Match explicit-device reference and restore the caller's current GPU."""
        torch.manual_seed(42)
        config=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8)
        model=Qwen3ForCausalLM(config).to('cuda:1').eval()
        ids=[1,8,7,4,5,9,3];positions=[1,3,6]
        with torch.cuda.device(0):
            with torch.cuda.device(1):reference=extract_states(model,ids,positions,3,10)
            result=extract_states(model,ids,positions,3,10)
            for key in reference:torch.testing.assert_close(reference[key],result[key],rtol=0,atol=0)
            self.assertEqual(torch.cuda.current_device(),0)
            with torch.cuda.device(1):reference=extract_states(model,ids,positions,3,10,result['candidates'])
            result=extract_states(model,ids,positions,3,10,result['candidates'])
            for key in reference:torch.testing.assert_close(reference[key],result[key],rtol=0,atol=0)
            self.assertEqual(torch.cuda.current_device(),0)


if __name__=='__main__': unittest.main()
