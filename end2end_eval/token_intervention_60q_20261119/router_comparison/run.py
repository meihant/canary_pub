"""Bespoke router fine-tuned on all 60 questions; external R2R test classification."""
import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE/'code'),str(ROOT)]
from common import load,save,file_hash,digest,rows


def contract():
    plan=load(HERE/'plan.json');split=load(HERE/'split.json')
    assert file_hash(HERE/'split.json')==plan['split_sha256']
    assert file_hash(HERE/'official_test_manifest.json')==plan['official_test_manifest_sha256']
    assert file_hash(plan['base_checkpoint'])==plan['base_checkpoint_sha256']
    assert set(plan['variants'])=={'bespoken-e2e'}
    assert len(split['train'])==60 and not split['test']
    assert len({q['id'] for q in split['train']})==len({q['question_sha256'] for q in split['train']})==60
    for q in split['train']:
        path=ROOT/'questions'/q['id']/'source.json'
        assert file_hash(path)==q['source_sha256']
        assert hashlib.sha256(' '.join(load(path)['row']['problem'].split()).encode()).hexdigest()==q['question_sha256']
    return plan,split

def atomic_array(path,array):
    import numpy as np
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.save(f,array,allow_pickle=False)
    tmp.replace(path)

def extract():
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from comb_jellies.dolci_sampling import selected_features
    from worker import prompt_ids
    plan,split=contract();cfg=load(ROOT/'protocol.json');dest=HERE/'features';dest.mkdir(exist_ok=True)
    allq=sorted(split['train']+split['test'],key=lambda q:q['id'])
    pending=[q for q in allq if not (dest/q['id']/'manifest.json').exists()]
    if pending:
        tok=AutoTokenizer.from_pretrained(cfg['slm'],local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(cfg['slm'],dtype=torch.bfloat16,
            local_files_only=True,attn_implementation='sdpa').to('cuda').eval()
        for q in pending:
            folder=dest/q['id'];folder.mkdir(exist_ok=True)
            source=load(ROOT/'questions'/q['id']/'source.json')
            ds=load(ROOT/'questions'/q['id']/'disagreements.json');assert ds
            positions=[d['position'] for d in ds];assert positions==sorted(set(positions))
            prompt=prompt_ids(tok,source);ids=prompt+source['slm']['output_token_ids']
            features,candidates=selected_features(model,ids,[len(prompt)+p for p in positions],chunk_size=128)
            x=features.numpy();assert x.shape==(len(ds),2148) and np.isfinite(x).all()
            atomic_array(folder/'features.npy',x)
            atomic_array(folder/'positions.npy',np.array(positions,dtype=np.int32))
            atomic_array(folder/'raw_candidates.npy',candidates.numpy().astype(np.int32))
            save(folder/'manifest.json',dict(question_id=q['id'],source_sha256=q['source_sha256'],states=len(ds),
                files={name:file_hash(folder/name) for name in ['features.npy','positions.npy','raw_candidates.npy']},
                raw_candidate_differs_from_recorded_slm=int(sum(int(c)!=d['slm_token'] for c,d in zip(candidates,ds))),
                feature_contract='Frozen parent contract: raw logits, raw-argmax candidate embedding; no repetition penalty on features. Recorded rollout tokens use generated-only repetition penalty 1.1. Prefixes are unchanged.',
                causal_prefix='Feature at output position p reads prompt+original_slm[:p], never token p or future tokens.'))
            print('ROUTER_FEATURES',q['id'],len(ds),flush=True)
        del model;torch.cuda.empty_cache()
    manifests=[]
    for q in allq:
        p=dest/q['id'];m=load(p/'manifest.json');assert m['source_sha256']==q['source_sha256']
        for name,sha in m['files'].items():assert file_hash(p/name)==sha
        manifests.append(m)
    save(HERE/'features_complete.json',dict(complete=True,questions=60,states=sum(m['states'] for m in manifests),manifests=manifests))

def e2e_data(split_name):
    import numpy as np
    plan,split=contract()
    assert load(ROOT/'gold_validated.json')['complete']
    # Only this split's labels are materialized; test labels never enter fitting.
    chosen={q['id'] for q in split[split_name]}
    gold={r['request_id']:r for r in load(ROOT/'metric_rows.json') if r['question_id'] in chosen}
    feats=[];labels=[];metadata=[]
    for q in split[split_name]:
        p=HERE/'features'/q['id'];x=np.load(p/'features.npy');positions=np.load(p/'positions.npy')
        assert x.shape==(len(positions),2148)
        for pos in positions:
            r=gold.pop(q['id']+':'+str(pos));assert r['outcome_class'] in ('correct','incorrect','context_limit')
            assert (r['gold_status']=='correct')==(r['outcome_class']=='correct')
            labels.append(int(r['gold_status']=='correct'));metadata.append(r)
        feats.append(x)
    assert not gold
    return np.concatenate(feats),np.array(labels,dtype=np.float32),metadata

def embedding():
    import torch
    from safetensors import safe_open
    model=Path(load(ROOT/'protocol.json')['slm'])
    with safe_open(str(model/'model.safetensors'),framework='pt',device='cpu') as f:
        return f.get_tensor('model.embed_tokens.weight').to(device='cuda',dtype=torch.bfloat16)

def metrics(scores,labels):
    import numpy as np
    from comb_jellies.agreement_metrics import ranking_metrics
    z=np.asarray(scores,dtype=float);y=np.asarray(labels,dtype=bool)
    assert len(z)==len(y)>0 and np.isfinite(z).all()
    p=z>=0;tp=int((p&y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum());tn=int((~p&~y).sum())
    return dict(states=len(y),positives=int(y.sum()),tp=tp,fp=fp,fn=fn,tn=tn,
        precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,accuracy=(tp+tn)/len(y),
        predicted_positive_fraction=float(p.mean()),threshold_logit=0.,**ranking_metrics(z,y))


def test_contract():
    plan,_=contract();test=load(HERE/'official_test_manifest.json');source=Path(test['source_study'])
    for name,key in [('preflight.json','source_preflight_sha256'),
                     ('download_manifest.json','source_download_manifest_sha256'),
                     ('scores/identity.json','source_score_identity_sha256'),
                     ('test_prompts.json','test_prompts_sha256')]:
        assert file_hash(source/name)==test[key]
    identity=load(source/'scores/identity.json')
    assert identity==dict(preflight_sha256=test['source_preflight_sha256'],manifest_sha256=test['source_download_manifest_sha256'])
    assert test['parent_checkpoint_sha256']==plan['base_checkpoint_sha256']
    assert test['expected_states']==1476420 and test['expected_positives']==146471 and test['test_questions']==213
    assert len(test['files'])==17
    assert all(Path(f['rfilename']).name.startswith('test-') for f in test['files'])
    return test


def question_fingerprint(text):
    return hashlib.sha256(re.sub(r'\s+','',text).casefold().encode()).hexdigest()


def audit_overlap():
    """Compare question texts only; all requested training questions are retained."""
    from transformers import AutoTokenizer
    _,split=contract();test=test_contract()
    tok=AutoTokenizer.from_pretrained(load(ROOT/'protocol.json')['slm'],local_files_only=True)
    fingerprints=collections.defaultdict(list)
    for q in split['train']:
        text=load(ROOT/'questions'/q['id']/'source.json')['row']['problem']
        fingerprints[question_fingerprint(text)].append(q['id'])
    matched={};audit=[];prompts=load(Path(test['source_study'])/'test_prompts.json')
    assert len(prompts)==test['test_questions']
    for qid,ids in sorted(prompts.items(),key=lambda p:int(p[0])):
        text=tok.decode(ids,skip_special_tokens=False)
        match=re.search(r'<\|im_start\|>user\n(.*?)<\|im_end\|>',text,re.S)
        assert match is not None, qid
        fingerprint=question_fingerprint(match[1]);overlap=fingerprints.get(fingerprint,[])
        if overlap:matched[qid]=overlap
        audit.append(dict(test_question_id=int(qid),prompt_token_sha256=digest(ids),question_fingerprint=fingerprint,training_matches=overlap))
    save(HERE/'overlap_audit.json',dict(training_questions=60,test_questions=len(prompts),
        matched_test_ids=sorted(map(int,matched)),matches=matched,questions=audit,
        method='Exact first-user question after removing whitespace and casefolding, matching the existing parent-corpus audit.',
        test_labels_used=False,training_questions_removed=0,full_test_questions_removed=0,
        near_duplicates_checked=False,reporting='Full official test plus separate exact-nonoverlap views.',
        pretrained_parent_overlap=test['pretrained_parent_overlap']))
    print('E2E60_TEST_OVERLAP',len(matched),matched,flush=True)


def train():
    import numpy as np
    import torch
    from comb_jellies.r2r_disagreement_head import load as load_head,save as save_head
    plan,split=contract();cfg=plan['training'];dest=HERE/'bespoken-e2e';dest.mkdir(exist_ok=True)
    identity=dict(plan_sha256=file_hash(HERE/'plan.json'),data_sha256=file_hash(ROOT/'metric_rows.json'),
                  features_sha256=file_hash(HERE/'features_complete.json'),variant='bespoken-e2e')
    if (dest/'complete.json').exists():
        old=load(dest/'complete.json');assert old['identity']==identity
        assert file_hash(dest/'head.pt')==old['checkpoint_sha256'];return
    torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest');torch.set_num_threads(4)
    model,_=load_head(plan['base_checkpoint'],'cuda');model.train()
    mean,std=model.mean.clone(),model.std.clone()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    x,y,metadata=e2e_data('train')
    assert len(y)==load(ROOT/'gold_validated.json')['disagreements']==84513
    assert {r['question_id'] for r in metadata}=={q['id'] for q in split['train']}
    x=torch.from_numpy(x).to('cuda');y=torch.from_numpy(y).to('cuda')
    states=len(y);positives=int(y.sum().item());assert 0<positives<states
    checkpoint=dest/'resume.pt';first=1;updates=0;history=[];previous_seconds=0
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location='cuda',weights_only=True);assert ck['identity']==identity
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        first=ck['epoch']+1;updates=ck['updates'];history=ck['history'];previous_seconds=ck['seconds']
    started=time.monotonic()
    for epoch in range(first,cfg['epochs']+1):
        loss_sum=0.;seen=0;epoch_t=time.monotonic()
        indices=np.random.default_rng(np.random.SeedSequence([cfg['seed'],epoch])).permutation(states)
        for start in range(0,states,cfg['batch_size']):
            chosen=indices[start:start+cfg['batch_size']];ix=torch.from_numpy(chosen).to('cuda')
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x[ix]),y[ix])
            assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
            optimizer.step();loss_sum+=float(loss.detach())*len(chosen);seen+=len(chosen);updates+=1
        assert seen==states and torch.equal(model.mean,mean) and torch.equal(model.std,std)
        history.append(dict(epoch=epoch,bce=loss_sum/seen,states=seen,updates=updates,seconds=time.monotonic()-epoch_t))
        tmp=checkpoint.with_suffix('.tmp');torch.save(dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),
            epoch=epoch,updates=updates,history=history,seconds=previous_seconds+time.monotonic()-started),tmp);tmp.replace(checkpoint)
        save(dest/'progress.json',history);print('ROUTER_TRAIN',history[-1],flush=True)
    elapsed=previous_seconds+time.monotonic()-started
    meta=dict(name='bespoken-e2e',initialized_from=plan['base_checkpoint'],initialized_from_sha256=plan['base_checkpoint_sha256'],
        train_states=states,train_positive=positives,train_questions=60,updates=updates,epochs=cfg['epochs'],
        seconds=elapsed,gpu_hours=elapsed/3600,history=history,identity=identity,training=cfg,test_labels_used=False,
        target='verified_e2e_correct',official_r2r_train_used=False)
    if not (dest/'head.pt').exists():save_head(dest/'head.pt',model,meta)
    else:
        saved,saved_meta=load_head(dest/'head.pt','cuda');assert saved_meta['identity']==identity
        assert all(torch.equal(v,saved.state_dict()[k]) for k,v in model.state_dict().items())
    save(dest/'complete.json',dict(meta,complete=True,checkpoint_sha256=file_hash(dest/'head.pt')))


def vector(array,width):
    import numpy as np
    assert array.null_count==0
    values=array.flatten().to_numpy(zero_copy_only=False)
    assert len(values)==len(array)*width
    return np.asarray(values).reshape(len(array),width)


def evaluate():
    """Reuse frozen parent scores, reconstruct the identical official features."""
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from comb_jellies.r2r_disagreement_head import load as load_head
    plan,_=contract();test=test_contract();source=Path(test['source_study']);dest=HERE/'official_test';dest.mkdir(exist_ok=True)
    trained=load(HERE/'bespoken-e2e/complete.json');assert trained['complete']
    assert file_hash(HERE/'bespoken-e2e/head.pt')==trained['checkpoint_sha256']
    assert file_hash(test['embedding_weights'])==test['embedding_weights_sha256']
    identity=dict(plan_sha256=file_hash(HERE/'plan.json'),test_manifest_sha256=file_hash(HERE/'official_test_manifest.json'),
        checkpoint_sha256=trained['checkpoint_sha256'],parent_checkpoint_sha256=plan['base_checkpoint_sha256'])
    ip=dest/'identity.json'
    if ip.exists():assert load(ip)==identity
    else:save(ip,identity)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    head,_=load_head(HERE/'bespoken-e2e/head.pt','cuda');control,_=load_head(plan['base_checkpoint'],'cuda')
    emb=embedding();started=time.monotonic();receipts=[];all_arrays=collections.defaultdict(list)
    for item in test['files']:
        raw=Path(test['data_dir'])/item['rfilename'];cached=source/'scores'/(raw.stem+'.npz')
        out=dest/(raw.stem+'.npz');receipt=out.with_suffix('.json')
        assert file_hash(cached)==item['cached_scores_sha256']
        with np.load(cached,allow_pickle=False) as c:
            arrays={k:c[k].copy() for k in ['data_id','token_id','divergent','mismatch']}
            arrays['bespoken-parent']=c[test['parent_score_key']].copy()
        if out.exists() and receipt.exists():
            rec=load(receipt);assert rec['identity']==identity and file_hash(out)==rec['sha256']
            with np.load(out,allow_pickle=False) as saved:
                for k,v in arrays.items():assert np.array_equal(saved[k],v)
                arrays['bespoken-e2e']=saved['bespoken-e2e'].copy()
        else:
            assert file_hash(raw)==item['lfs']['sha256']
            scores=[];offset=0;control_error=0.;t=time.monotonic()
            columns=['data_id','token_id','mask','divergent','mismatch','small_token','small_last_hidden_states','small_logits']
            for batch in pq.ParquetFile(raw).iter_batches(batch_size=4096,columns=columns):
                f={n:batch.column(i) for i,n in enumerate(batch.schema.names)}
                valid=(f['mask'].to_numpy(zero_copy_only=False)==1)&np.isin(f['divergent'].to_numpy(zero_copy_only=False),[0,1])
                n=int(valid.sum())
                if not n:continue
                for k in ['data_id','token_id','divergent','mismatch']:
                    assert np.array_equal(f[k].to_numpy(zero_copy_only=False)[valid],arrays[k][offset:offset+n])
                hidden=torch.from_numpy(vector(f['small_last_hidden_states'],1024)[valid].copy()).to('cuda').float()
                logits=torch.from_numpy(vector(f['small_logits'],100)[valid].copy()).to('cuda').float()
                token=torch.from_numpy(f['small_token'].to_numpy(zero_copy_only=False)[valid].copy()).to('cuda').long()
                with torch.inference_mode():
                    features=torch.cat([hidden,logits,emb[token].float()],dim=-1).half()
                    if offset==0:
                        error=float(np.abs(control(features).cpu().numpy()-arrays['bespoken-parent'][:n]).max())
                        assert error<.002,('Parent score/feature mismatch',raw,error)
                        control_error=max(control_error,error)
                    values=head(features).cpu().numpy();assert np.isfinite(values).all();scores.append(values)
                offset+=n
            assert offset==len(arrays['divergent'])
            arrays['bespoken-e2e']=np.concatenate(scores)
            temp=out.with_suffix('.tmp')
            with temp.open('wb') as f:np.savez_compressed(f,**arrays)
            temp.replace(out)
            rec=dict(identity=identity,sha256=file_hash(out),raw_sha256=item['lfs']['sha256'],
                cached_scores_sha256=item['cached_scores_sha256'],states=offset,seconds=time.monotonic()-t,
                max_control_logit_error=control_error,file=out.name)
            save(receipt,rec)
        receipts.append(rec)
        for k,v in arrays.items():all_arrays[k].append(v)
        save(dest/'progress.json',dict(completed_shards=len(receipts),total_shards=17,seconds=time.monotonic()-started))
        print('OFFICIAL_TEST_SHARD',out.name,len(arrays['divergent']),flush=True)
    arrays={k:np.concatenate(v) for k,v in all_arrays.items()}
    assert len(arrays['divergent'])==test['expected_states'] and int(arrays['divergent'].sum())==test['expected_positives']
    assert len(np.unique(arrays['data_id']))==test['test_questions']
    assert len(np.unique(np.stack([arrays['data_id'],arrays['token_id']],axis=1),axis=0))==test['expected_states']
    labels=arrays['divergent'];qid=arrays['data_id'];mismatch=arrays['mismatch']==1
    assert np.isin(labels,[0,1]).all() and np.isin(arrays['mismatch'],[0,1]).all()
    overlap=load(HERE/'overlap_audit.json')
    e2e_clean=~np.isin(qid,overlap['matched_test_ids'])
    parent_clean=~np.isin(qid,test['pretrained_parent_overlap']['matched_test_ids'])
    selections=dict(official_full_test=np.ones(len(labels),dtype=bool),token_disagreements=mismatch,
        e2e60_exact_nonoverlap=e2e_clean,e2e60_exact_nonoverlap_disagreements=e2e_clean&mismatch,
        parent_stratos_exact_nonoverlap=parent_clean,parent_stratos_exact_nonoverlap_disagreements=parent_clean&mismatch)
    models={};table=[]
    for name in ['bespoken-parent','bespoken-e2e']:
        z=arrays[name];assert np.isfinite(z).all()
        groups={g:dict(metrics(z[ix],labels[ix]),questions=int(len(np.unique(qid[ix]))))
                for g,ix in selections.items() if ix.any()}
        byq={str(int(q)):metrics(z[qid==q],labels[qid==q]) for q in np.unique(qid)}
        models[name]=dict(groups=groups,per_question=byq,
            per_question_macro={k:sum(v[k] for v in byq.values())/len(byq) for k in ['precision','recall','f1','accuracy']})
        for group,value in groups.items():table.append(dict(model=name,population=group,**value))
    result=dict(complete=True,train_questions=60,test_questions=213,test_states=len(labels),models=models,
        gold='Official R2R divergent == 1; distinct from the end-to-end correctness training target.',
        training_label='Verified final correctness after one-token intervention.',threshold_selection=False,
        checkpoint_selection='Fixed epoch 5 before looking at official test metrics.',
        official_r2r_train_used=False,overlap_audit=overlap,source_shards=receipts,
        parent_scores_reused=True,plan_sha256=file_hash(HERE/'plan.json'))
    save(HERE/'metrics.json',result)
    with (HERE/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    save(dest/'complete.json',dict(complete=True,shards=len(receipts),states=len(labels),identity=identity,
        seconds=time.monotonic()-started,inference_shard_seconds=sum(r['seconds'] for r in receipts)))


def package():
    from export_results import freeze_manifest,PREFIX,validate_package
    plan,_=contract();assert load(HERE/'metrics.json')['complete']
    out=ROOT/'package'/PREFIX/'router_comparison';out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():validate_package(out);return
    for name in ['plan.json','split.json','official_test_manifest.json','overlap_audit.json','metrics.json','comparison.csv',
                 'features_complete.json','timings.json','run.py','job.slurm','launch.py','check.py','preflight.json','authorization_20261121.json']:
        shutil.copyfile(HERE/name,out/name)
    shutil.copytree(HERE/'code',out/'code',dirs_exist_ok=True)
    shutil.copytree(HERE/'official_test',out/'official_test',dirs_exist_ok=True)
    (out/'bespoken-e2e').mkdir(exist_ok=True)
    for name in ['head.pt','complete.json']:shutil.copyfile(HERE/'bespoken-e2e'/name,out/'bespoken-e2e'/name)
    (out/'README.md').write_text('''# Bespoke router: 60-question end-to-end fine-tuning on the official R2R test

`bespoken-e2e` starts from the unchanged Bespoke router and trains on all 84,513
raw disagreement points across all 60 questions. Verified final correctness
after an LLM one-token intervention is positive; incorrect and context-limit
outcomes are negative. There is no internal 50/10 split and no R2R-train fine-tune.
Only the router head is trained; parent normalization and the SLM remain frozen.
The fixed schedule is five epochs, learning rate 3e-5, batch 4096, unweighted BCE,
and logit >= 0. Official test metrics never select a checkpoint or threshold.

Both the parent and fine-tuned head are compared on the same 213-question official
R2R test, containing 1,476,420 eligible states. Evaluation gold is the supplied
semantic/reasoning divergence label; it is distinct from end-to-end correctness.
Reports include Precision, Recall, F1, accuracy, AP, ROC-AUC, positive prediction
rate, the full test and the token-mismatch subset. No answers are generated.

All 60 requested training questions are retained. Full-test results are accompanied
by separate exact-nonoverlap views for the new 60-question supervision and the
parent's Bespoke corpus. The previous parent audit found 98 matching test questions;
near duplicates were not checked. These are transfer results, not a claim that
the entire test was unseen by the parent. The overlap audit uses question text only.

Official cached parent logits are reused after file-hash and row-identity checks.
Every shard includes a fresh parent feature-reconstruction control. Fine-tuned
scores are saved beside the identical official row IDs and labels in compressed
NumPy files. Features preserve the parent's raw-argmax embedding and raw top-100
logit contract. The training features only read the original SLM prefix before
each divergence; they never read the intervention token or its future continuation.
''')
    freeze_manifest(out,dict(stage='router_comparison',train_questions=60,test_questions=213,test_states=1476420))
    save(ROOT/'router_comparison_validated.json',dict(complete=True,protocol=plan['name']))


def run():
    contract()
    # The external R2R evaluation only needs the complete deterministic training
    # labels; unrelated local-judge stages must not block this independent job.
    gold=load(ROOT/'gold_validated.json')
    assert gold['complete'] and gold['questions']==60 and gold['disagreements']==84513
    assert load(ROOT/'generation_complete.json')['complete']
    assert load(ROOT/'grading_complete.json')['complete']
    assert load(ROOT/'regrade_last_progress.json')['complete']
    assert len(load(ROOT/'metric_rows.json'))==gold['disagreements']
    checked=load(HERE/'preflight.json');assert checked['passed']
    for name,sha in checked['checksums'].items():assert file_hash(ROOT/name)==sha
    for stage in ['audit_overlap','extract','train','evaluate']:
        start=time.monotonic();save(HERE/'progress.json',dict(stage=stage,job_id=os.getenv('SLURM_JOB_ID')))
        subprocess.run([sys.executable,'-u',str(Path(__file__)),stage],check=True)
        seconds=time.monotonic()-start;p=HERE/'timings.json';old=load(p) if p.exists() else []
        old.append(dict(stage=stage,seconds=seconds,gpu_hours=seconds/3600,
            note='One GPU reserved throughout stage, including CPU work.',job_id=os.getenv('SLURM_JOB_ID')));save(p,old)
    package()
    subprocess.run([sys.executable,str(ROOT/'publish.py'),'router_comparison'],check=True)
    save(HERE/'complete.json',dict(complete=True,job_id=os.getenv('SLURM_JOB_ID'),train_questions=60,test_questions=213))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['run','audit_overlap','extract','train','evaluate','package'])
    globals()[parser.parse_args().stage]()
