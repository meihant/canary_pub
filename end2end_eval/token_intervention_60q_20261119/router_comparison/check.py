"""CPU preflight: leakage boundaries, causal features, metrics and source alignment."""
import gzip
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run
import numpy as np
import torch
import pyarrow.parquet as pq
from transformers import Qwen3Config,Qwen3ForCausalLM
from comb_jellies.dolci_sampling import selected_features
from comb_jellies.r2r_disagreement_head import load as load_head

def main():
    torch.set_num_threads(2)
    plan,split=run.contract()
    m=run.metrics([2,-1,3,-2],[1,1,0,0])
    assert (m['tp'],m['fp'],m['fn'],m['tn'])==(1,1,1,1)
    assert m['precision']==m['recall']==m['f1']==.5
    assert run.metrics([0.,-1.],[1,0])['f1']==1.
    assert run.metrics([-1.,-1.],[0,0])['f1']==0.
    assert run.metrics([1.,-1.],[1,0])['roc_auc']==1.
    parent,_=load_head(plan['base_checkpoint'])
    assert parent.config=={k:v for k,v in plan['base_identity']['config'].items() if k!='include_entropy'}
    assert parent.mean.shape==(2148,) and torch.isfinite(parent.std).all()
    # Sparse chunked extraction must agree with independently evaluated prefixes.
    torch.manual_seed(42)
    cfg=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128)
    model=Qwen3ForCausalLM(cfg).eval();ids=list(range(1,20));positions=[3,7,15]
    actual,candidates=selected_features(model,ids,positions,device='cpu',chunk_size=4,top_k=5)
    expected=[]
    with torch.inference_mode():
        for p in positions:
            h=model.model(torch.tensor([ids[:p]])).last_hidden_state[0,-1]
            z=model.get_output_embeddings()(h);t=z.argmax()
            expected.append(torch.cat([h,z.topk(5).values,model.get_input_embeddings()(t)]).half())
    assert torch.allclose(actual,torch.stack(expected),atol=.002,rtol=.002)
    mutated=ids.copy();mutated[positions[-1]:]=[63]*(len(ids)-positions[-1])
    alternate,_=selected_features(model,mutated,positions,device='cpu',chunk_size=4,top_k=5)
    assert torch.equal(actual,alternate),'Future output leaked into features'
    test=run.test_contract()
    run.audit_overlap()
    item=test['files'][0];source=Path(test['source_study'])
    cached=source/'scores'/(Path(item['rfilename']).stem+'.npz')
    assert run.file_hash(cached)==item['cached_scores_sha256']
    raw=Path(test['data_dir'])/item['rfilename']
    columns=['data_id','token_id','mask','divergent','mismatch','small_token','small_last_hidden_states','small_logits']
    batch=next(pq.ParquetFile(raw).iter_batches(batch_size=4096,columns=columns))
    fields={name:batch.column(i) for i,name in enumerate(batch.schema.names)}
    valid=(fields['mask'].to_numpy(zero_copy_only=False)==1)&np.isin(fields['divergent'].to_numpy(zero_copy_only=False),[0,1])
    n=int(valid.sum());assert n>0
    with np.load(cached,allow_pickle=False) as saved:
        for key in ['data_id','token_id','divergent','mismatch']:
            assert np.array_equal(fields[key].to_numpy(zero_copy_only=False)[valid],saved[key][:n])
        # Match the actual published parent on reconstructed official features.
        from safetensors import safe_open
        with safe_open(test['embedding_weights'],framework='pt',device='cpu') as f:
            weights=f.get_tensor('model.embed_tokens.weight')
            tokens=torch.from_numpy(fields['small_token'].to_numpy(zero_copy_only=False)[valid][:32].copy()).long()
            hidden=torch.from_numpy(run.vector(fields['small_last_hidden_states'],1024)[valid][:32].copy()).float()
            logits=torch.from_numpy(run.vector(fields['small_logits'],100)[valid][:32].copy()).float()
            features=torch.cat([hidden,logits,weights[tokens].bfloat16().float()],dim=-1).half()
        with torch.inference_mode():actual=parent(features).numpy()
        error=float(np.abs(actual-saved[test['parent_score_key']][:len(actual)]).max())
        assert error<.002, error
    # A real update must change the head but leave frozen normalization untouched.
    mean,std=parent.mean.clone(),parent.std.clone()
    before=next(parent.parameters()).detach().clone()
    optimizer=torch.optim.AdamW(parent.parameters(),lr=plan['training']['learning_rate'])
    parent.train();optimizer.zero_grad(set_to_none=True)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(parent(features),torch.arange(len(features)).remainder(2).float())
    loss.backward();optimizer.step()
    assert not torch.equal(before,next(parent.parameters()))
    assert torch.equal(parent.mean,mean) and torch.equal(parent.std,std)
    assert set(plan['variants'])=={'bespoken-e2e'} and len(split['train'])==60 and split['test']==[]
    assert run.question_fingerprint('X \n Y')==run.question_fingerprint('x y')
    root=HERE.parent
    checked=[HERE/n for n in ['run.py','check.py','plan.json','split.json','official_test_manifest.json','job.slurm','launch.py']]
    checked.extend(sorted((HERE/'code').rglob('*.py')))
    receipt=dict(passed=True,train_questions=60,test_questions=213,test_states=1476420,
        r2r_train_finetune_enabled=False,causal_prefix_test=True,parent_checkpoint_verified=True,
        official_first_batch_alignment=True,official_parent_reconstruction_max_logit_error=error,
        trainable_head_update_test=True,frozen_normalization_test=True,classification_metrics_test=True,
        test_labels_used_for_model_selection=False,gpu_inference_run=False,
        full_e2e_training_labels_required_at_runtime=True,
        new_train_test_exact_overlap=len(run.load(HERE/'overlap_audit.json')['matched_test_ids']),
        checksums={str(p.relative_to(root)):run.file_hash(p) for p in checked})
    run.save(HERE/'preflight.json',receipt);print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
