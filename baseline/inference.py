"""Run a pure model or one of the vLLM-Duo routing baselines."""

from pathlib import Path
import sys

# Direct execution would otherwise shadow the standard library with baseline/random.py.
if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != directory]
    sys.path.insert(0, str(directory.parent))

from collections import Counter
from baseline.policies import RStitchRouter, RandomRouter
from tools.evaluation import DATA, inputs
from tools.canary import decoding
from tools.canary.decoding import CONTEXT, PENALTY, generated_penalty, prepare

LOCAL_POLICIES = ("rstitch", "random")
ROUTERS = (*LOCAL_POLICIES, "entropy", "r2r", "citer", "collm", "comb_jellies")
ALIASES = {"small": "slm", "large": "llm"}


def args(argv=None):
    p = decoding.parser(__doc__)
    p.add_argument(
        "--router", choices=(*ROUTERS, "slm", "llm", *ALIASES), required=True
    )
    a = p.parse_args(argv)
    a.router = ALIASES.get(a.router, a.router)
    if a.b128_optimized:
        if a.max_num_seqs != 128 or a.router in ROUTERS:
            p.error("--b128-optimized requires a single model at 128 sequences")
        a.incremental_penalty = True
    if a.router not in ROUTERS and (
        a.queued_flush_positions or a.queued_wait_rounds or a.large_batch_stats
    ):
        p.error("Private queue options require a dual-model router")
    if a.incremental_penalty and a.router in ROUTERS:
        p.error("Incremental penalties support only single-model baselines")
    if a.threshold is None:
        a.threshold = 0.2
    if a.checkpoint and a.router in ("slm", "llm", "collm", "entropy", *LOCAL_POLICIES):
        p.error(f"{a.router} does not use a router checkpoint")
    if a.router in ("r2r", "citer", "comb_jellies") and not a.checkpoint:
        p.error(f"{a.router} needs --checkpoint")
    if a.router == "comb_jellies" and not a.router_source:
        p.error("comb_jellies needs --router-source")
    return decoding.validate(p, a)


def engine_options(a):
    model = a.large_model if a.router == "llm" else a.small_model
    # Use v1.4's checkpoint-free token interface. Local policies replace
    # the initial policy in install_hooks before any prompts are submitted.
    router_type = "entropy" if a.router in LOCAL_POLICIES else a.router
    return decoding.engine_options(
        a,
        model,
        router_type=router_type if a.router in ROUTERS else None,
        span=a.router == "comb_jellies",
    )


def install_hooks(llm, a):
    dual = a.router in ROUTERS
    worker = decoding.worker_for(llm, dual)
    decoding.install_penalties(worker, a, generated_penalty, dual=dual)
    if not dual:
        return Counter()
    if a.router == "random":
        worker.grpo_router = RandomRouter(
            a.threshold, worker.dual_model_config.router_seed
        )
    elif a.router == "rstitch":
        worker.grpo_router = RStitchRouter(worker.model_runner, a.threshold)
        worker.grpo_router.attach(worker.large_model_runner)
    router = worker.grpo_router
    if getattr(a, "deciles", None) or (getattr(a, "calibrate_deciles", False) and a.router == "comb_jellies"):
        from tools.canary.deciles import install
        if a.calibrate_deciles:
            import math
            if not 0 < a.threshold < 1:
                raise ValueError("Span calibration requires an interior reference threshold")
            a.raw_cutoff = math.log(a.threshold) - math.log1p(-a.threshold)
        install(router, a)
    elif a.router == "comb_jellies" and a.threshold != 0.5:
        forward = router.policy.forward_from_features

        def thresholded(*args, **kwargs):
            logits, lengths, features = forward(*args, **kwargs)
            # Keep the original conditional length head and span state.
            probs = logits.softmax(-1)
            scores = probs.clone()
            scores[:, 0] = a.threshold
            return scores, lengths, features

        router.policy.forward_from_features = thresholded
    return decoding.count_routes(router)


def run(a, validation, test):
    return decoding.run(
        a,
        validation,
        test,
        engine_options,
        install_hooks,
        dual=a.router in ROUTERS,
        large_only=a.router == "llm",
    )


if __name__ == "__main__":
    a = args()
    if a.calibrate_deciles:
        from tools.canary.deciles import calibrate
        calibrate(a, engine_options, install_hooks)
    else:
        run(a, *inputs(a))
