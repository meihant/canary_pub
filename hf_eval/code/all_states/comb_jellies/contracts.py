"""Training/evaluation contract for bounded routing and complete SLM tails."""
from dataclasses import asdict
from .core import RewardConfig
from .network import ARCHITECTURE, FEATURE_VERSION
from .task_contract import grading_policy


def decoder_contract(decoder):
    config = asdict(decoder)
    config.pop('device')
    if getattr(decoder, 'repetition_penalty', 1.0) == 1.0:
        config.pop('repetition_penalty', None)
    if getattr(decoder, 'task', 'ot114') == 'ot114':
        config.pop('task', None)
    sampled = getattr(decoder, 'token_temperature', 0.) > 0
    # Preserve the exact old contract for explicitly selected legacy greedy runs.
    if not sampled and getattr(decoder, 'context_window', None) is None:
        for name in ('token_temperature', 'token_top_p', 'token_top_k', 'token_seed', 'context_window'):
            config.pop(name, None)
    return config


def contract_for(decoder, horizon, reward=RewardConfig()):
    config = decoder_contract(decoder)
    sampled = getattr(decoder, 'token_temperature', 0.) > 0
    return {'reward': asdict(reward), 'decoder': config,
            'feature_version': FEATURE_VERSION, 'architecture': ARCHITECTURE,
            'grading': grading_policy(getattr(decoder, 'task', 'ot114')), 'actions': {'SLM': 1, 'LLM': 0},
            'search_horizon': horizon, 'tail_policy': 'slm_sample_once_cached' if sampled else 'slm_greedy',
            **({'proposal_policy': 'sample_once_per_exact_prefix_and_model_v1',
                'sampling_rng': 'sha256_prefix_model_seed_inverse_cdf_v1',
                'agreement': 'equality_of_fixed_sampled_candidate_tokens'} if sampled else {}),
            'reward_llm_scope': 'first_search_horizon_generated_tokens',
            'correctness_scope': 'complete_generated_answer',
            'supervision': 'routing_window_states_with_terminal_reward'}
