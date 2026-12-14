"""Full-answer PUCT with two actions at EVERY state; no candidate agreement oracle."""
from dataclasses import dataclass,field
import hashlib
import math
import random

from .core import Edge,RewardConfig,SLM,LLM


def question_seed(identity,seed):
    return int.from_bytes(hashlib.sha256(f'{seed}:{identity}'.encode()).digest(),'big')


@dataclass
class PolicyNode:
    features:tuple|None=None
    value:float|None=None
    terminal_value:float|None=None
    edges:dict=field(default_factory=dict)

    def expand(self,cursor,predictor):
        self.features=tuple(cursor.policy_features());p,self.value=predictor(self.features)
        if not (math.isfinite(p) and 0<=p<=1 and math.isfinite(self.value) and -1<=self.value<=1):
            raise ValueError('Invalid p/v')
        self.edges={SLM:Edge(p),LLM:Edge(1-p)}

    def select(self,c_puct):
        n=sum(e.visits for e in self.edges.values())
        return max(self.edges,key=lambda a:(self.edges[a].q+c_puct*self.edges[a].prior*math.sqrt(n)/(1+self.edges[a].visits),self.edges[a].prior,a))


class FullMCTS:
    def __init__(self,predictor,simulations=8,c_puct=1.,reward=RewardConfig(800.,.5)):
        if simulations<1 or not math.isfinite(c_puct) or c_puct<=0:raise ValueError('Invalid search settings')
        self.predictor=predictor;self.simulations=simulations;self.c_puct=c_puct;self.reward=reward
        self.leaf_evaluations=0;self.terminal_backups=0;self.simulation_depths=[]

    def simulate(self,root,cursor):
        node=root;path=[]
        while True:
            if cursor.done:
                if node.terminal_value is None:node.terminal_value=self.reward(cursor.grade()['status']=='correct',cursor.large_count)
                value=node.terminal_value;self.terminal_backups+=1;break
            if node.features is None:
                node.expand(cursor,self.predictor);value=node.value;self.leaf_evaluations+=1;break
            action=node.select(self.c_puct);edge=node.edges[action];path.append(edge);cursor.advance(action)
            if edge.child is None:edge.child=PolicyNode()
            node=edge.child
        for edge in path:edge.backup(value)
        self.simulation_depths.append(len(path));return value

    def search(self,cursor,root=None):
        if cursor.done:raise ValueError('Terminal cursor')
        root=root if root is not None else PolicyNode()
        if root.features is None:root.expand(cursor,self.predictor)
        for _ in range(self.simulations):self.simulate(root,cursor.clone())
        return root


def complete(cursor,samples,reward):
    grade=cursor.grade();value=reward(grade['status']=='correct',cursor.large_count)
    for sample in samples:sample['v_target']=value
    return dict(actions=list(cursor.actions),large_count=cursor.large_count,reward_large_count=cursor.large_count,
        small_count=len(cursor.actions)-cursor.large_count,grade=grade,reward=value,samples=samples)


def sample_policy(cursor,predictor,seed,*,collect=True,grade=True,reward=RewardConfig(800.,.5),progress=None):
    rng=random.Random(seed);samples=[]
    while not cursor.done:
        features=tuple(cursor.policy_features());p,v=predictor(features)
        if not math.isfinite(p) or not 0<=p<=1:raise ValueError('Invalid probability')
        action=SLM if rng.random()<p else LLM
        if collect:samples.append(dict(features=list(features),step=len(cursor.actions),p_target=p,p_prior=p,v_pred=v,action=action))
        cursor.advance(action)
        if progress and (len(cursor.actions)%256==0 or cursor.done):progress(len(cursor.actions),cursor.large_count)
    if not grade:return dict(llm_choices=cursor.large_count,routing_tokens=len(cursor.actions))
    return complete(cursor,samples,reward)


def search_episode(cursor,search,seed,progress=None):
    rng=random.Random(seed);node=None;samples=[]
    while not cursor.done:
        node=search.search(cursor,node);n=sum(e.visits for e in node.edges.values())
        p=node.edges[SLM].visits/n;action=SLM if rng.random()<p else LLM
        samples.append(dict(features=list(node.features),step=len(cursor.actions),p_target=p,
            p_prior=node.edges[SLM].prior,v_pred=node.value,action=action,
            visits={str(a):e.visits for a,e in node.edges.items()},q={str(a):e.q for a,e in node.edges.items()}))
        cursor.advance(action);node=node.edges[action].child
        if progress and (len(cursor.actions)%128==0 or cursor.done):progress(len(cursor.actions),cursor.large_count)
    result=complete(cursor,samples,search.reward)
    result.update(leaf_evaluations=search.leaf_evaluations,terminal_backups=search.terminal_backups,
        simulations=len(search.simulation_depths),mean_simulation_depth=sum(search.simulation_depths)/len(search.simulation_depths),
        max_simulation_depth=max(search.simulation_depths),agreement_check=False)
    return result
