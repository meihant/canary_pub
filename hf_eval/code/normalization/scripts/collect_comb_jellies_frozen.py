"""Collect a complete round with one fixed p/v checkpoint and zero optimizer calls."""
import json
from pathlib import Path
import time

from comb_jellies.data import read_jsonl, sha256
from scripts.run_comb_jellies_online import write_identical
from scripts.run_comb_jellies_persistent import Workers, atomic_json


def collect_frozen(a,code):
    a.run,a.data=Path(a.run).resolve(),Path(a.data).resolve()
    checkpoint=a.run/'initial_network.pt'
    checkpoint_sha=sha256(checkpoint)
    rows=list(read_jsonl(a.data));expected={r['id'] for r in rows}
    heldout={r['id'] for r in read_jsonl(a.run/'input/validation.jsonl')}
    if not rows or len(expected)!=len(rows) or expected&heldout:raise ValueError('Invalid training split')
    schedule={'mode':'frozen_full_round','questions':len(rows),'data_sha256':sha256(a.data),
        'sampling_checkpoint':str(checkpoint),'sampling_checkpoint_sha256':checkpoint_sha,
        'optimizer_updates_during_collection':0,'batch_questions':a.batch_questions,
        'workers':a.workers,'simulations':a.simulations,'search_horizon':a.search_horizon,
        'max_new_tokens':a.max_new_tokens,'inference_batch':a.inference_batch,
        'temperature':a.temperature,'token_temperature':a.token_temperature,
        'token_top_p':a.token_top_p,'token_top_k':a.token_top_k,'token_seed':a.token_seed,
        'context_window':a.context_window,'task':a.task}
    cache_settings={key:str(getattr(a,key)) for key in ('prefix_cache_root','prefix_cache_source') if getattr(a,key,None)}
    if cache_settings:schedule['prefix_cache']=cache_settings
    write_identical(a.run/'collection_schedule.json',json.dumps(schedule,indent=2)+'\n')
    workers=None
    def validate_batch(folder,batch,complete=False):
        saved=[json.loads(p.read_text()) for p in folder.glob('selfplay/shard-*/episodes/*.json')]
        ids=[r['id'] for r in saved];want={r['id'] for r in batch}
        if len(set(ids))!=len(ids) or not set(ids)<=want:raise ValueError('Invalid collection IDs')
        for row in saved:
            if (row['metadata']['checkpoint_sha256']!=checkpoint_sha
                    or row['metadata']['checkpoint']!=str(checkpoint)):
                raise ValueError('Mixed sampling checkpoints')
        if complete and set(ids)!=want:raise ValueError('Incomplete collected batch')
        return saved
    try:
        for index,start in enumerate(range(0,len(rows),a.batch_questions)):
            batch=rows[start:start+a.batch_questions];folder=a.run/'batches'/f'batch-{index:03d}'
            write_identical(folder/'questions.jsonl',''.join(json.dumps(r)+'\n' for r in batch))
            sampling={'batch':index,'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_sha,
                'sampling_version':0,'learner_updates':0}
            write_identical(folder/'sampling.json',json.dumps(sampling,indent=2)+'\n')
            if (folder/'collection_complete.json').exists():
                marker=json.loads((folder/'collection_complete.json').read_text())
                if marker['sampling']!=sampling:raise ValueError('Collection marker mismatch')
                validate_batch(folder,batch,complete=True)
                continue
            validate_batch(folder,batch)
            if sha256(checkpoint)!=checkpoint_sha:raise ValueError('Frozen checkpoint changed')
            if workers is None:workers=Workers(a,code)
            commands=[];started=time.monotonic()
            for rank in range(a.workers):
                data=folder/f'questions-{rank:03d}.jsonl'
                write_identical(data,''.join(json.dumps(r)+'\n' for r in batch[rank::a.workers]))
                commands.append({'operation':'collect','batch':index,'data':str(data),
                    'output':str(folder/'selfplay'/f'shard-{rank:03d}'),'checkpoint':str(checkpoint),
                    'simulations':a.simulations,'seed':42+start+rank*100000,**cache_settings})
            print(json.dumps({'phase':'frozen_batch_search','batch':index,'questions':len(batch)}),flush=True)
            result=workers.phase(commands)
            validate_batch(folder,batch,complete=True)
            atomic_json(folder/'collection_complete.json',{'sampling':sampling,'result':result,'seconds':time.monotonic()-started})
            print(json.dumps({'phase':'frozen_batch_complete','questions_so_far':start+len(batch),'optimizer_updates':0}),flush=True)
        if workers is not None:
            workers.phase([{'operation':'stop'}]*a.workers)
            for proc in workers.processes:
                if proc.wait(timeout=60)!=0:raise RuntimeError('Worker shutdown failed')
    finally:
        if workers is not None:workers.close()
    saved=[json.loads(p.read_text()) for p in (a.run/'batches').glob('batch-*/selfplay/shard-*/episodes/*.json')]
    if len(saved)!=len(rows) or {r['id'] for r in saved}!=expected:raise ValueError('Incomplete full round')
    if sha256(checkpoint)!=checkpoint_sha:raise ValueError('Checkpoint changed during collection')
    result={**schedule,'states':sum(r['num_states'] for r in saved),
        'correct':sum(r['grade']['status']=='correct' for r in saved),
        'mean_reward':sum(r['reward'] for r in saved)/len(saved)}
    if cache_settings:
        keys={key for r in saved for key in r.get('prefix_cache',{})}
        result['prefix_cache_metrics']={key:sum(r.get('prefix_cache',{}).get(key,0) for r in saved) for key in keys}
    atomic_json(a.run/'collection_summary.json',result)
    return result
