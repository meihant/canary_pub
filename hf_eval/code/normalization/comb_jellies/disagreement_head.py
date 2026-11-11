"""Hidden-only disagreement classifier. Positive label means SLM token != LLM token."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from .independent_agreement import AgreementNet
from .network import NetworkConfig
from .agreement_metrics import ranking_metrics

FORMAT='comb_jellies_disagreement_hidden_v1'
FEATURE_VERSION='small_last_hidden_only_v1'
PENULTIMATE_FEATURE_VERSION='small_hidden_states_minus2_only_v1'


def routing_probability(entropy,disagreement,weight,threshold,temperature=.25):
    from .entropy_pv import entropy_probability
    if not 0<=disagreement<=1 or weight<0:raise ValueError('Invalid disagreement score')
    return entropy_probability(entropy+weight*disagreement,threshold,temperature)


class DisagreementHead(AgreementNet):
    pass


def save(path,model,metadata,*,feature_version=FEATURE_VERSION):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    if feature_version not in (FEATURE_VERSION,PENULTIMATE_FEATURE_VERSION):raise ValueError('Unknown hidden representation')
    torch.save(dict(format=FORMAT,feature_version=feature_version,config=asdict(model.config),
        state_dict=model.state_dict(),metadata=metadata),temp);temp.replace(path)


def load(path,device='cpu',*,expected_feature_version=FEATURE_VERSION):
    item=torch.load(path,map_location='cpu',weights_only=True)
    if item['format']!=FORMAT or item['feature_version']!=expected_feature_version:raise ValueError('Expected disagreement-positive checkpoint with matching hidden representation')
    model=DisagreementHead(NetworkConfig(**item['config']));model.load_state_dict(item['state_dict'])
    return model.to(device).eval(),item['metadata']


def metrics(logits,labels,threshold=.5):
    z=np.asarray(logits,dtype=float);y=np.asarray(labels,dtype=bool)
    if z.ndim!=1 or z.shape!=y.shape or not len(z) or not np.isfinite(z).all():raise ValueError('Invalid classifier data')
    p=1/(1+np.exp(-np.clip(z,-700,700)));pred=p>=threshold
    tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum());tn=int((~pred&~y).sum())
    prevalence=float(y.mean());precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
    return dict(states=len(z),positive_class='different_token',disagreement_fraction=prevalence,
        accuracy=float((pred==y).mean()),always_agree_accuracy=1-prevalence,
        bce=float((np.logaddexp(0,z)-y*z).mean()),brier=float(((p-y)**2).mean()),
        precision=precision,recall=recall,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        threshold=float(threshold),tp=tp,fp=fp,fn=fn,tn=tn,
        balanced_accuracy=.5*(recall+(tn/(tn+fp) if tn+fp else 0.)),**ranking_metrics(z,y))


def f1_threshold(logits,labels):
    z=np.asarray(logits,dtype=float);y=np.asarray(labels,dtype=bool)
    p=1/(1+np.exp(-np.clip(z,-700,700)));order=np.argsort(-p,kind='stable');scores=p[order];truth=y[order]
    ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    tp=np.cumsum(truth)[ends];f1=2*tp/(ends+1+y.sum())
    return float(scores[ends[int(np.argmax(f1))]])


@torch.inference_mode()
def label_trajectory(env,row,record,*,saved_features=None,chunk_size=128):
    """Teacher force both models on identical realized prefixes, without regeneration.

    Chunked logits bound vocabulary memory. Training reuses saved online hidden
    features; development obtains replay hidden features and reports token-control
    mismatch so numerical differences are visible.
    """
    tokens=record['output_token_ids'];actions=record['actions'];n=len(tokens)
    if n!=len(actions) or not n:raise ValueError('Invalid trajectory')
    if saved_features is not None and len(saved_features)!=n:raise ValueError('Feature alignment mismatch')
    prompt=env.prompt(row);device=env.config.device;cache={};features=[];small=[];large=[];entropies=[]
    if len(prompt)>1:
        ids=torch.tensor([prompt[:-1]],device=device)
        for kind in ('small','large'):
            out=getattr(env,kind)(ids,use_cache=True,logits_to_keep=1)
            cache[kind]=out.past_key_values;del out
    else:cache={'small':None,'large':None}
    teacher_ids=[prompt[-1]]+tokens[:-1]
    for start in range(0,n,chunk_size):
        ids=torch.tensor([teacher_ids[start:start+chunk_size]],device=device);width=ids.shape[1]
        out=env.small(ids,past_key_values=cache['small'],use_cache=True,
            output_hidden_states=saved_features is None,logits_to_keep=width)
        cache['small']=out.past_key_values
        small.append(out.logits[0].argmax(-1).cpu())
        logp=out.logits[0].float().log_softmax(-1)
        entropies.append((-(logp.exp()*logp).sum(-1)).cpu())
        if saved_features is None:features.append(out.hidden_states[-1][0].to(dtype=torch.float16,device='cpu'))
        del logp,out
        out=env.large(ids,past_key_values=cache['large'],use_cache=True,logits_to_keep=width)
        cache['large']=out.past_key_values;large.append(out.logits[0].argmax(-1).cpu());del out
    s=torch.cat(small);l=torch.cat(large);a=torch.tensor(actions);actual=torch.tensor(tokens)
    chosen=torch.where(a==1,s,l);mismatch=chosen!=actual
    return dict(features=saved_features if saved_features is not None else torch.cat(features),
        disagree=s!=l,entropy=torch.cat(entropies),small_candidates=s,large_candidates=l,
        replay_selected_token_mismatches=int(mismatch.sum()),
        replay_slm_mismatches=int((mismatch&(a==1)).sum()),replay_llm_mismatches=int((mismatch&(a==0)).sum()),
        states=n,feature_source='saved_online_hidden' if saved_features is not None else 'teacher_forced_hidden')
