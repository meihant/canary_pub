"""Cloneable lazy-LLM cursor for full-policy search; observes SLM features only."""
from .p_only import POnlyCursor
from .hf_env import fork_cache


class SearchPolicyCursor(POnlyCursor):
    def policy_features(self):
        if self.cursor.done:raise ValueError('Terminal cursor has no observation')
        return tuple(self.cursor.hidden.float().cpu().tolist())

    def clone(self):
        result=object.__new__(type(self));result.__dict__=self.__dict__.copy()
        result.cursor=self.cursor.clone()
        result.large_cache=fork_cache(self.large_cache) if self.large_cache is not None else None
        # compute and planning count actual forwards across every simulation.
        # Tensor outputs and prompt are immutable; token/actions and KV layers
        # belong to the forked cursors.
        return result
