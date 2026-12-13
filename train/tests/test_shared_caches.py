"""Cache boundaries: identical SLM inputs share; teachers and mutable files do not."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from scripts.validation_cache import cache_binding,write_response,read_response,finish,record_path,link_work
from scripts.development_prefix import generation_record
from scripts.slm_cache import model_identity,input_key,get_features,read_reference


class CacheTests(unittest.TestCase):
    def test_response_binding_ignores_teacher_but_binds_generation_inputs(self):
        config=dict(slm='one',llm='8b',family='qwen3',context_window=32768)
        binding=cache_binding(config,{'model.safetensors':'abc'},'release')
        self.assertEqual(binding,cache_binding(dict(config,llm='32b',learning_rates=[1]),{'model.safetensors':'abc'},'release'))
        self.assertNotEqual(binding,cache_binding(dict(config,context_window=4096),{'model.safetensors':'abc'},'release'))
        self.assertNotEqual(binding,cache_binding(config,{'model.safetensors':'changed'},'release'))
        self.assertNotEqual(binding,cache_binding(config,{'model.safetensors':'abc'},'other_release'))

    def test_response_freeze_and_tamper_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);binding=cache_binding(dict(family='qwen3',context_window=32),{},'release')
            question=dict(id='q',benchmark='math',problem='hello')
            row=dict(question_id='q',benchmark_release_sha256='release',generation=generation_record([1],[2,9],[9],3))
            path=record_path(root,question);write_response(path,binding,question,row)
            self.assertEqual(read_response(path,binding,question,10),row)
            finish(root,binding,[question],[row],True);finish(root,binding,[question],[row],False)
            before=(root/'development_messages.jsonl').read_bytes()
            finish(root,binding,[question],[row],False)
            self.assertEqual(before,(root/'development_messages.jsonl').read_bytes())
            with self.assertRaises(FileExistsError):write_response(path,binding,question,row)
            bad=json.loads(path.read_text());bad['record']['generation']['response_token_ids']=[2,8]
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):read_response(path,binding,question,10)

    def test_feature_key_excludes_teacher_but_requires_exact_prefix(self):
        plan=dict(model_pins=dict(slm=dict(files={'model.safetensors':'a'},path='/a'),llm=dict(path='8b')),
                  contract=dict(feature_version='v1'),extraction_chunk=256,top_k=100)
        first=model_identity(plan,{'torch':'test'})
        other=copy.deepcopy(plan);other['model_pins']['llm']['path']='32b'
        self.assertEqual(first,model_identity(other,{'torch':'test'}))
        self.assertNotEqual(input_key(first,[1,2,3],[1,2]),input_key(first,[1,2,4],[1,2]))
        self.assertNotEqual(input_key(first,[1,2,3],[1,2]),input_key(first,[1,2,3],[2]))
        other['model_pins']['slm']['files']['model.safetensors']='changed'
        self.assertNotEqual(first,model_identity(other,{'torch':'test'}))

    def test_feature_cache_hit_does_not_compute_and_detects_corruption(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]
            def compute():
                calls.append(1)
                return dict(features=torch.ones(2,4,dtype=torch.float16),candidates=torch.tensor([2,3]))
            first,hit=get_features(tmp,{'slm':'a'},[1,2,3],[1,2],4,compute)
            self.assertFalse(hit)
            second,hit=get_features(tmp,{'slm':'a'},[1,2,3],[1,2],4,compute)
            self.assertTrue(hit);self.assertEqual(len(calls),1)
            torch.testing.assert_close(first['features'],second['features'],rtol=0,atol=0)
            self.assertEqual(first['reference'],second['reference'])
            torch.testing.assert_close(read_reference(second['reference'])['features'],first['features'])
            with Path(first['reference']['path']).open('ab') as stream:stream.write(b'changed')
            with self.assertRaises(ValueError):get_features(tmp,{'slm':'a'},[1,2,3],[1,2],4,compute)

class EndToEndCacheTests(unittest.TestCase):
    def test_two_teachers_reuse_same_responses_without_loading_generator(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        import preprocessing
        class Inputs(dict):
            def to(self,device):return self
        class Tokenizer:
            def __len__(self):return 100
            def apply_chat_template(self,*args,**kwargs):return 'question<|im_start|>assistant\n'
            def __call__(self,text,**kwargs):
                return Inputs(input_ids=torch.tensor([[1,2]])) if kwargs.get('return_tensors') else dict(input_ids=[1,2])
            def decode(self,*args,**kwargs):return 'answer'
        calls=[]
        class Model:
            generation_config=SimpleNamespace(eos_token_id=9)
            def generate(self,**kwargs):
                calls.append(1);return torch.tensor([[1,2,4,9]])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bench=root/'bench';bench.mkdir();(bench/'release.json').write_text('{}')
            questions=[dict(id=str(i),benchmark='math',domain='math',problem='Question '+str(i)) for i in range(2)]
            (bench/'development_questions.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in questions))
            args=[]
            for teacher in ('8b','32b'):
                work=root/teacher;work.mkdir();(work/'model_config.json').write_text(json.dumps(dict(slm='same',llm=teacher,family='qwen3',context_window=64)))
                args.append(SimpleNamespace(work=work,benchmark_root=bench,config=None,smoke=True,cached_only=False,
                    response_cache_root=None,import_responses_from=None,device='cpu'))
            with patch.object(preprocessing,'verify_benchmark_release'),patch('scripts.validation_cache.model_files',return_value={'model.safetensors':'same'}),patch('transformers.AutoTokenizer.from_pretrained',return_value=Tokenizer()),patch('scripts.model_pair.load_model',return_value=Model()) as load:
                preprocessing.generate_development(args[0])
                self.assertEqual(len(calls),2);self.assertEqual(load.call_count,1)
                args[0].smoke=False;preprocessing.generate_development(args[0])
                self.assertEqual(load.call_count,1)
                args[1].smoke=False;args[1].cached_only=True
                preprocessing.generate_development(args[1]);self.assertEqual(load.call_count,1)
                a=args[0].work/'development_responses/development_messages.jsonl'
                b=args[1].work/'development_responses/development_messages.jsonl'
                self.assertEqual(a.resolve(),b.resolve());self.assertEqual(a.read_bytes(),b.read_bytes())
                a.write_text('changed')
                with self.assertRaises(ValueError):preprocessing.generate_development(args[1])

    def test_grouped_validation_keeps_overall_selection_metric(self):
        from unittest.mock import patch
        import torch
        from scripts import train_margin
        rows=[dict(id='a',response_tokens=2,domain='math',stop_reason='eos'),dict(id='b',response_tokens=1,domain='math',stop_reason='length')]
        data={r['id']:dict(features=torch.ones(r['response_tokens'],1,dtype=torch.float16),
                           margin=torch.full((r['response_tokens'],),0.25),disagree=torch.zeros(r['response_tokens'],dtype=torch.bool)) for r in rows}
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.bias=torch.nn.Parameter(torch.zeros(()))
            def forward(self,x):return torch.zeros(len(x))+self.bias
        with patch.object(train_margin,'rows_for',return_value=rows),patch.object(train_margin,'load_record',side_effect=lambda study,plan,row:data[row['id']]):
            _,metrics,n,_=train_margin.validation(Path('/unused'),dict(feature_dim=1,metric_groups=['math']),Model())
        self.assertEqual(n,3);self.assertAlmostEqual(metrics['soft_bce'],0.69314718056)
        self.assertEqual(metrics['by_stop_reason']['eos']['states'],2)
        self.assertEqual(metrics['by_stop_reason']['length']['states'],1)
        self.assertEqual(metrics['length_response_fraction'],0.5)


class ImportTests(unittest.TestCase):
    def test_import_preserves_canonical_tokens_and_rejects_changed_config(self):
        from scripts.validation_cache import import_response
        from scripts.release_io import object_sha
        class Tokenizer:
            def __len__(self):return 100
            def apply_chat_template(self,*args,**kwargs):return 'prompt'
            def __call__(self,*args,**kwargs):return dict(input_ids=[1,2])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'development_response_smoke').mkdir()
            q=dict(id='q',benchmark='math',problem='question')
            binding=cache_binding(dict(family='qwen3',context_window=64),{},'release')
            old={key:binding[key] for key in ('release_sha256','seed','do_sample','repetition_penalty','generation_policy')}
            old['config_sha256']='config'
            row=dict(question_id='q',benchmark_release_sha256='release',generation=generation_record([1,2],[4,9],[9],54))
            path=root/'development_response_smoke'/(object_sha(['math','q'])[:24]+'.json')
            path.write_text(json.dumps(dict(binding=old,question_sha256=object_sha(q),record=row)))
            imported,provenance=import_response(root,q,binding,Tokenizer(),'config')
            self.assertEqual(imported,row);self.assertEqual(provenance['kind'],'imported_canonical_response')
            with self.assertRaises(ValueError):import_response(root,q,binding,Tokenizer(),'changed')


if __name__=='__main__':unittest.main()
