"""Actual two-device extraction and head training/save/resume gate on downloaded models."""
import argparse
import copy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from train import train


def generate_budget(config, dev, destination):
    """Own and release a CUDA context in an isolated process before worker pools."""
    import torch
    from tools.canary.release_io import atomic_json
    from transformers import AutoTokenizer
    from tools.canary.model_pair import load_model
    from tools.canary.development_prefix import generation_record, encode_prefix
    tokenizer=AutoTokenizer.from_pretrained(config['slm'],local_files_only=True)
    small=load_model(config['slm'],config.get('slm_revision'),'cuda:0')
    prompt=tokenizer.apply_chat_template(dev['messages'][:1],tokenize=False,add_generation_prompt=True)
    inputs=tokenizer(prompt,add_special_tokens=False,return_tensors='pt').to('cuda:0')
    eos=small.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else eos or []
    with torch.inference_mode(), torch.cuda.device(0):
        output=small.generate(**inputs,do_sample=False,repetition_penalty=1.1,max_new_tokens=8,
                              suppress_tokens=eos,forced_eos_token_id=None)
    prompt_ids=inputs['input_ids'][0].tolist()
    response=output[0,len(prompt_ids):].tolist()
    limited=copy.deepcopy(dev);limited.update(id='dev-budget',group_id='dev-budget')
    limited['generation']=generation_record(prompt_ids,response,eos,8)
    assert limited['generation']['stop_reason']=='length'
    ids,positions,_=encode_prefix(limited['generation'],config['context_window'],len(tokenizer))
    assert ids==output[0].tolist() and len(positions)==8 and ids[-1] not in eos
    limited['messages'][1]['content']=tokenizer.decode(response,skip_special_tokens=True)
    atomic_json(destination,limited)
    del small,output,inputs
    torch.cuda.empty_cache()


def main():
    """Run the public stages on small native conversations, then compare exact resume."""
    import torch
    from tools.canary.release_io import atomic_json, torch_save, object_sha
    from train import train_margin
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--generation-only',action='store_true')
    a=p.parse_args()
    if a.generation_only:
        generate_budget(json.loads(a.config.read_text()),json.loads((a.work/'generation_input.json').read_text()),a.work/'budget_generation.json')
        return
    if not torch.cuda.is_available() or torch.cuda.device_count()<2:
        raise RuntimeError('This smoke requires the intended two CUDA devices')
    if a.work.exists(): raise FileExistsError('Use a new smoke work directory')
    a.work.mkdir(parents=True)
    config=json.loads(a.config.read_text())
    config.setdefault('slm_feature_cache',str(a.work.parent.parent/'slm_feature_cache'))
    config.pop('development_counts', None)
    config.pop('benchmark_release_sha256', None)
    config.update(learning_rates=[3e-5],matched_final_learning_rate=3e-5,extraction_shards=1,optimization_batch=32,shuffle_buffer_states=128,
                  training_epochs=[1,2],matched_final_epoch=2,expected_development_records=2)
    atomic_json(a.work/'config.json',config)
    records=[]
    for i,key in enumerate(('stratos','nvidia','mixture')):
        records.append(dict(id=str(i),group_id=object_sha(['smoke',i]),source_key=key,
            domain=config['metric_groups'][0],messages=[dict(role='user',content=f'Compute {i}+2.'),
            dict(role='assistant',content=f'<think>Add two to {i}.</think>\n{i+2}')]))
    corpus=a.work/'corpus.jsonl'
    corpus.write_text(''.join(json.dumps(r)+'\n' for r in records))
    development=a.work/'development.jsonl'
    dev=copy.deepcopy(records[0]);dev.update(id='dev',group_id='dev')
    dev['messages'][0]['content']='Compute 8+2.'
    dev['messages'][1]['content']='<think>Eight plus two is ten.</think>\n10'
    # Exercise real SLM generation hitting its budget, then exact-token validation
    # through the same preparation/extraction/search/refit path as full runs.
    import subprocess
    atomic_json(a.work/'generation_input.json',dev)
    subprocess.run([sys.executable,'-P',__file__,'--config',str(a.work/'config.json'),
                    '--work',str(a.work),'--generation-only'],check=True)
    limited=json.loads((a.work/'budget_generation.json').read_text())
    from tools.canary.development_prefix import encode_prefix
    ids,positions,_=encode_prefix(limited['generation'],config['context_window'],config.get('vocab_size',1000000))
    response=limited['generation']['response_token_ids']
    development.write_text(json.dumps(dev)+'\n'+json.dumps(limited)+'\n')
    manifest=a.work/'manifest.json'
    atomic_json(manifest,dict(train_sha256=train.sha256(corpus),source_keys=['stratos','nvidia','mixture'],
        sources=['synthetic runtime fixtures, not training data'],test_decontamination='smoke fixtures only'))
    study=a.work/'study'
    args=SimpleNamespace(study=study,config=a.work/'config.json',slm=None,llm=None,corpus=corpus,
                         development=development,corpus_manifest=manifest)
    train.prepare(args)
    encoded=[json.loads(line) for line in (study/'input/extract-validation-000.jsonl').read_text().splitlines()]
    assert encoded[1]['input_ids']==ids and encoded[1]['positions']==positions
    # Exercise the actual persistent dynamic workers, including teacher-only cache reads.
    import subprocess
    for mode in ('slm','teacher'):
        subprocess.run([sys.executable,'-P','-u',str(Path(__file__).parent/'feature_pool.py'),
                        '--study',str(study),'--mode',mode,'--workers','2'],check=True)
    for name in ('shard-00','validation'):
        receipt=json.loads((study/f'extraction/{name}.json').read_text())
        assert receipt['slm_cache_misses']==0 and receipt['slm_cache_hits']==receipt['records']
    torch.cuda.empty_cache()
    plan=train.verify(study)
    # Run parallel search before this process acquires an exclusive GPU context.
    subprocess.run([sys.executable,'-P',str(Path(__file__).resolve().parents[2]/'train/train.py'),'normalize','--study',str(study)],check=True)
    search_study=a.work/'search_study'
    shutil.copytree(study,search_study)
    search_plan=dict(plan,learning_rates=[1e-5,3e-5],matched_final_epoch=None,matched_final_learning_rate=None)
    atomic_json(search_study/'plan.json',search_plan)
    for stage in ('search','final'):
        extra=['--search-workers','2'] if stage=='search' else []
        subprocess.run([sys.executable,'-P',str(Path(__file__).resolve().parents[2]/'train/train.py'),stage,'--study',str(search_study),*extra],check=True)

    # Uninterrupted two epochs is the reference; the second study saves at one
    # epoch and reloads its actual optimizer/model state for the second epoch.
    resumed=a.work/'resumed'
    shutil.copytree(study,resumed)
    train_margin.fit(study,plan,0)
    first=dict(plan,training_epochs=[1],completion_tag='-smoke-first')
    train_margin.fit(resumed,first,0)
    train_margin.fit(resumed,plan,0)
    lr=plan['learning_rates'][0]
    rel=f'artifacts/checkpoints/lr-{lr:.0e}/resume.pt'
    reference=torch.load(study/rel,map_location='cpu',weights_only=True)
    restarted=torch.load(resumed/rel,map_location='cpu',weights_only=True)
    for name,tensor in reference['model'].items():
        torch.testing.assert_close(tensor,restarted['model'][name],rtol=0,atol=0)
    if reference['seen']!=restarted['seen'] or reference['step']!=restarted['step']:
        raise AssertionError('Resume cursor differs')
    train_margin.select(study,plan)
    chosen=json.loads((search_study/'hyperparameter_search.json').read_text())['selected']
    chosen_lr=chosen['learning_rate']
    final_state=torch.load(search_study/'final_refit/artifacts/checkpoints'/f'lr-{chosen_lr:.0e}'/'resume.pt',map_location='cpu',weights_only=True)
    if chosen['epoch']==2 and chosen_lr==lr:
        for name,tensor in reference['model'].items():
            torch.testing.assert_close(tensor,final_state['model'][name],rtol=0,atol=0)
    atomic_json(a.work/'passed.json',dict(status='passed',model_pins=plan['model_pins'],
        code_commit=plan['code_commit'],code_sha256=plan['code_sha256'],
        devices=[torch.cuda.get_device_name(i) for i in range(2)],
        extracted_states=sum(r['response_tokens'] for r in train_margin.rows_for(study,'train')),
        exact_model_resume=True,search_and_final_refit=True,shared_slm_teacher_only=True,parallel_search_workers=2,training_steps=reference['step'],
        actual_budget_limited_validation=True,budget_generated_tokens=len(response),
        limitation='Short synthetic conversations; full-context capacity still needs representative long-record extraction'))


if __name__=='__main__': main()
