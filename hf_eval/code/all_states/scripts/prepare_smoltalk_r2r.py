"""Freeze a token-balanced, thinking-preserving, question-heldout SFT pilot."""
from portable_paths import portable_text
import ast
import copy
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import time

from comb_jellies.data import read_jsonl, sha256
from scripts.fetch_smoltalk_r2r_sources import ROOT as DATA
from scripts.prepare_gsm8k_router import write_rows
from scripts.run_comb_jellies_persistent import atomic_json


def canonical(text):
    return re.sub(r'\s+', '', text).casefold()


def fingerprint(text):
    return hashlib.sha256(canonical(text).encode()).hexdigest()


def grams(text):
    words=re.findall(r'\w+',text.casefold())
    return {tuple(words[i:i+5]) for i in range(len(words)-4)}


def make_overlap_checker(texts):
    exact={fingerprint(t) for t in texts if t}
    gs=[grams(t) for t in texts]; inverse=defaultdict(set)
    for i,g in enumerate(gs):
        for item in g:inverse[item].add(i)
    def check(text):
        if fingerprint(text) in exact:return 'exact_heldout_prompt'
        query=grams(text)
        if len(query)<10:return None
        counts=Counter(i for item in query for i in inverse.get(item,()))
        for i,n in counts.items():
            if n/(len(query)+len(gs[i])-n)>=.8:return 'heldout_5gram_jaccard_ge_0.8'
        return None
    return check


def conversation_rows(row, source_file, source_index, domain, tokenizer, context_window=32768):
    from comb_jellies.gold_disagreement import encode_thinking_reference
    kwargs=row['chat_template_kwargs']
    if kwargs.get('enable_thinking') is not True:raise ValueError('not_thinking')
    if kwargs.get('python_tools') or kwargs.get('xml_tools'):raise ValueError('tool_data')
    messages=[dict(m) for m in row['messages']]
    if any(m['role'] not in ['system','user','assistant'] for m in messages):raise ValueError('unsupported_role')
    custom=kwargs.get('custom_instructions') or ''
    if custom:
        if messages[0]['role']=='system':
            if messages[0]['content']!=custom:raise ValueError('conflicting_system_instructions')
        else:messages.insert(0,dict(role='system',content=custom))
    first=next(m['content'] for m in messages if m['role']=='user')
    # Group by the first user prompt across all sources and all assistant turns.
    # The same question with different system prompts cannot cross the split.
    group=fingerprint(first)
    split='validation' if int(group,16)%5==0 else 'train'
    result=[]
    for turn,message in enumerate(messages):
        if message['role']!='assistant':continue
        context=messages[:turn]
        try:prompt,tokens,_=encode_thinking_reference(tokenizer,context,message['content'],context_window)
        except ValueError:continue
        boundary=tokens.index(tokenizer.convert_tokens_to_ids('</think>'))+1
        result.append(dict(id=hashlib.sha256(f'{source_file}:{source_index}:{turn}'.encode()).hexdigest()[:24],
            group_id=group,split=split,domain=domain,source=row['source'],source_file=source_file,
            source_index=source_index,assistant_turn=turn,messages=context,answer=message['content'],
            prompt_tokens=len(prompt),response_tokens=len(tokens),thinking_tokens=boundary,
            final_tokens=len(tokens)-boundary))
    return result


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    root=Path(__file__).resolve().parents[1]
    name='canary_local'
    study=root/'results'/name
    work=Path(portable_text('__CANARY_WORK__/training'))/name
    if study.exists():
        from scripts.gsm8k_official_baselines import verify
        verify(study);print(study);return
    manifest=json.loads((DATA/'manifest.json').read_text())
    supplement=json.loads((DATA/'math_supplement_manifest.json').read_text())
    manifest['files']+=supplement['files']
    manifest['pool_scope']+='; '+supplement['scope']
    for item in manifest['files']:assert sha256(Path(item['path']))==item['sha256']
    baseline=root/'results/canary_local'
    eval_plan=json.loads((baseline/'plan.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(eval_plan['contract']['decoder']['small'],local_files_only=True)
    heldout=[r['problem'] for r in read_jsonl(root/'data/math500/test.jsonl')]
    heldout += [r['prompt'] for r in read_jsonl(root/'data/cross_task_sources/ifeval/instruction_following_eval/data/input_data.jsonl')]
    with gzip.open(root/'data/cross_task_sources/humaneval/data/HumanEval.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line);heldout.append(r['prompt'])
            heldout += [ast.get_docstring(n) or '' for n in ast.parse(r['prompt']).body if isinstance(n,ast.FunctionDef)]
    # Exclude both GSM8K splits: the parent has already learned some train
    # questions, which must not enter the new heldout validation pool.
    for split in ['train','test']:heldout += [r['question'] for r in read_jsonl(root/f'data/gsm8k/{split}.jsonl')]
    overlaps=make_overlap_checker(heldout)
    domain_lookup={};ambiguous=set()
    for file in sorted((DATA/'domains/data').glob('*.parquet')):
        for i,r in enumerate(pq.read_table(file).to_pylist()):
            question=next(m['value'] for m in r['conversations'] if m['from']=='human')
            key=fingerprint(question)
            entry=dict(domain=r['domain'],upstream_source=r['source'],file=str(file),row=i)
            if key in domain_lookup and domain_lookup[key]['domain']!=r['domain']:ambiguous.add(key)
            domain_lookup[key]=entry
    print(json.dumps(dict(event='domain_index',questions=len(domain_lookup),ambiguous=len(ambiguous))),flush=True)
    quotas={'math':dict(train=2_000_000,validation=500_000),
            'code':dict(train=2_000_000,validation=500_000),
            'if_multi':dict(train=1_400_000,validation=350_000),
            'if_system':dict(train=400_000,validation=100_000),
            'if_everyday':dict(train=200_000,validation=50_000)}
    requested_quotas=copy.deepcopy(quotas); quota_reallocations=[]
    totals={key:dict(train=0,validation=0) for key in quotas}
    selected=[];seen_groups=set();audit=Counter();source_stats={}
    # Whole multi-turn conversations have discrete sizes. A 2% quota tolerance
    # avoids scanning the entire pool to fill an unusably small remainder.
    quota_fraction=.98
    files=sorted((DATA/'smoltalk/SFT').glob('*.parquet'))
    for file in files:
        if file.name.startswith('OpenThoughts'):buckets=['math','code']
        elif file.name.startswith('multi_turn'):buckets=['if_multi']
        elif file.name.startswith('smoltalk_system'):buckets=['if_system']
        else:buckets=['if_everyday']
        table=pq.read_table(file);order=list(range(table.num_rows));random.Random(42).shuffle(order)
        stats=Counter(); last_progress=time.monotonic()
        for idx in order:
            if all(totals[b][s]>=quotas[b][s]*quota_fraction for b in buckets for s in ['train','validation']):break
            if time.monotonic()-last_progress>30:
                print(json.dumps(dict(event='selection_progress',file=file.name,stats=dict(stats),tokens=totals,audit=dict(audit))),flush=True)
                last_progress=time.monotonic()
            r=table.slice(idx,1).to_pylist()[0]
            user_texts=[m['content'] for m in r['messages'] if m['role']=='user']
            if not user_texts:audit['no_user']+=1;continue
            key=fingerprint(user_texts[0]);stats['visited']+=1
            if key in seen_groups:audit['duplicate_group']+=1;continue
            domain_record=None
            if buckets==['math','code']:
                if key in ambiguous or key not in domain_lookup:audit['unmatched_domain']+=1;continue
                domain_record=domain_lookup[key];domain=domain_record['domain']
                if domain not in ('math','code'):audit['other_domain']+=1;continue
                bucket=domain
            else:bucket=buckets[0];domain='instruction_following'
            split='validation' if int(key,16)%5==0 else 'train'
            if totals[bucket][split]>=quotas[bucket][split]*quota_fraction:continue
            reason=next((reason for text in user_texts if (reason:=overlaps(text))),None)
            if reason:audit[reason]+=1;continue
            try:examples=conversation_rows(r,file.name,idx,domain,tokenizer)
            except ValueError as e:audit[str(e)]+=1;continue
            if not examples:audit['no_complete_response_within_32k']+=1;continue
            # Split/deduplicate by the initial question. Generic follow-ups
            # (e.g. "make it shorter") in distinct contexts are not duplicates.
            size=sum(e['response_tokens'] for e in examples)
            if totals[bucket][split]+size>quotas[bucket][split]:
                audit['would_exceed_token_quota']+=1;continue
            for e in examples:
                e['budget_bucket']=bucket
                if domain_record:e['domain_provenance']=domain_record
            selected.extend(examples);totals[bucket][split]+=size;seen_groups.add(key)
            stats['selected_conversations']+=1;stats['selected_responses']+=len(examples)
        source_stats[file.name]=dict(stats)
        print(json.dumps(dict(event='selected_source',file=file.name,stats=dict(stats),tokens=totals,audit=dict(audit))),flush=True)
        if buckets==['if_everyday']:
            # Keep strict question grouping/filtering. The bounded everyday
            # source may not supply its quota; use independent system-instruction
            # examples next, preserving total IF train/validation token targets.
            for split in ['train','validation']:
                if totals['if_everyday'][split]<quotas['if_everyday'][split]*.95:
                    missing=quotas['if_everyday'][split]-totals['if_everyday'][split]
                    quotas['if_system'][split]+=missing
                    quotas['if_everyday'][split]=totals['if_everyday'][split]
                    quota_reallocations.append(dict(split=split,tokens=missing,source='if_everyday',destination='if_system',reason='bounded source exhausted after filtering and question deduplication'))
        del table
    assert all(totals[b][s]>=quotas[b][s]*.95 for b in quotas for s in ['train','validation']),totals
    train_groups={r['group_id'] for r in selected if r['split']=='train'}
    val_groups={r['group_id'] for r in selected if r['split']=='validation'}
    assert not train_groups & val_groups
    counts={d:{s:dict(responses=sum(r['domain']==d and r['split']==s for r in selected),
        conversations=len({r['group_id'] for r in selected if r['domain']==d and r['split']==s}),
        tokens=sum(r['response_tokens'] for r in selected if r['domain']==d and r['split']==s),
        thinking_tokens=sum(r['thinking_tokens'] for r in selected if r['domain']==d and r['split']==s))
        for s in ['train','validation']} for d in ['math','code','instruction_following']}
    study.mkdir();work.mkdir(parents=True);(study/'artifacts').symlink_to(work,target_is_directory=True)
    (work/'input').mkdir();(study/'input').symlink_to(work/'input',target_is_directory=True)
    for split in ['train','validation']:write_rows(study/f'input/{split}.jsonl',[r for r in selected if r['split']==split])
    shards=[[] for _ in range(16)];loads=[0]*16
    for r in sorted(selected,key=lambda r:r['prompt_tokens']+r['response_tokens'],reverse=True):
        i=min(range(16),key=lambda j:loads[j]);shards[i].append(r);loads[i]+=r['prompt_tokens']+r['response_tokens']
    for i,rows in enumerate(shards):write_rows(study/f'input/extract-{i:02d}.jsonl',rows)
    smoke=[min((r for r in selected if r['domain']==d),key=lambda r:r['prompt_tokens']+r['response_tokens']) for d in counts]
    smoke.append(min((r for r in selected if r['assistant_turn']>1 and r['budget_bucket']=='if_multi'),key=lambda r:r['prompt_tokens']+r['response_tokens']))
    write_rows(study/'input/smoke.jsonl',smoke)
    snapshot=study/'code_snapshot'
    shutil.copytree(baseline/'code_snapshot',snapshot,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for rel in ['comb_jellies/gold_disagreement.py','scripts/gold_r2r.py','scripts/gold_r2r_stage.sh',
                'scripts/submit_gold_r2r.py','scripts/fetch_smoltalk_r2r_sources.py','scripts/prepare_smoltalk_r2r.py',
                'scripts/fetch_smoltalk_math_supplement.py',
                'scripts/prepare_cross_task_recalibration.py','scripts/submit_cross_task_recalibration.py','scripts/quantile_calibration.py',
                'tests/test_gold_disagreement.py','tests/test_thinking_reference.py','tests/test_gold_scratch.py']:
        shutil.copy2(root/rel,snapshot/rel)
    contract=dict(feature_version=eval_plan['contract']['feature_version'],decoder=eval_plan['contract']['decoder'],
        prefix='SmolTalk2 supplied thinking+final response teacher forcing; native Qwen3 context; no generated paths',
        label='argmax SLM(prefix) != argmax LLM(prefix)',feature_position='before supplied token',
        label_positive='different_token',supervision='current assistant thinking and final tokens plus EOS; context turns masked')
    plan=dict(contract=contract,sources=manifest['sources'],source_pool_scope=manifest['pool_scope'],
        code_snapshot=str(snapshot),large_storage=str(work),thinking_trace_supervision=True,
        train_from_scratch=True,projection_dim=256,widths=[1024,512],
        comparison_checkpoint_source=str(baseline/'artifacts/d_head.pt'),
        evaluation_baseline=str(baseline),evaluation_name='canary_local',
        feature_dim=2148,extraction_shards=16,extraction_chunk=128,seed=42,
        learning_rate=1e-4,learning_rates=[3e-5,1e-4,3e-4],optimization_batch=65536,weight_decay=1e-4,training_steps=[1000,3000,10000],
        train_probe_states=0,natural_class_ratio=True,class_resampling=False,
        initialization='random seed42 for each learning rate; normalization fit on training states only; no pretrained classifier weights',
        counts=counts,token_quotas=quotas,requested_token_quotas=requested_quotas,quota_reallocations=quota_reallocations,quota_completion_fraction=quota_fraction,actual_tokens_by_bucket=totals,test_used_for_selection=False,
        checkpoint_selection='highest mean domain validation MacroF1 at per-domain15percent state selection across9 trained checkpoints; no test answers',
        validation_split='stable question hash80/20; all turns grouped; duplicates across sources removed',
        no_new_autoregressive_training_generation=True,mcts_remains_paused=True)
    paths=[DATA/'manifest.json',DATA/'math_supplement_manifest.json']
    paths += [p for folder in [snapshot,work/'input'] for p in folder.rglob('*') if p.is_file()]
    plan['artifact_sha256']={str(p):sha256(p) for p in paths}
    atomic_json(study/'plan.json',plan)
    atomic_json(study/'data_summary.json',dict(counts=counts,token_quotas=quotas,requested_token_quotas=requested_quotas,quota_reallocations=quota_reallocations,actual_tokens_by_bucket=totals,
        audit=dict(audit),source_stats=source_stats,shard_prefill_tokens=loads,
        overlap_check='all MATH500, HumanEval, IFEval, both GSM8K splits; exact normalized text and word5gram Jaccard>=.8; not semantic deduplication',
        preserved='assistant thinking+final; custom system instructions; native Qwen3 handling of earlier turns',
        selected_responses=len(selected),train_groups=len(train_groups),validation_groups=len(val_groups)))
    print(json.dumps(dict(study=str(study),counts=counts),indent=2),flush=True)


if __name__=='__main__':prepare()
