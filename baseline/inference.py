"""Run pure models, speculative decoding or a vLLM-Duo router."""

import os
from pathlib import Path
import sys

# Direct execution would otherwise shadow the standard library with baseline/random.py.
if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != directory]
    sys.path.insert(0, str(directory.parent))

from collections import Counter
import inference as canary
from tools.evaluation import inputs
from tools.canary import decoding
from tools.canary.decoding import generated_penalty

SPECULATIVE = ("eagle3", "suffix")
LARGE_ONLY = ("llm", *SPECULATIVE)
ROUTERS = {
    "canary": "canary_native_three_margin",
    "r2r": "r2r",
    "citer": "citer",
    "collm": "collm",
    "entropy": "entropy",
    "random": "random",
    "force_slm": "force_slm",
    "force_llm": "force_llm",
    "grpo": "grpo",
}
ALIASES = {"small": "slm", "large": "llm"}


def args(argv=None):
    p = decoding.parser(__doc__, context_window=32768)
    p.add_argument("--router", choices=("slm", *LARGE_ONLY, *ROUTERS, *ALIASES), required=True)
    p.add_argument("--draft-model", type=Path)
    p.add_argument("--draft-tokens", type=int)
    p.add_argument("--split", choices=("validation", "test"), default="test")
    for name, help_text in canary.DUO_SWITCHES.items():
        p.add_argument("--" + name.replace("_", "-"), action="store_true", help=help_text)
    a = p.parse_args(argv)
    a.router = ALIASES.get(a.router, a.router)
    dual = a.router in ROUTERS
    spec = a.router in SPECULATIVE
    a.duo_switches = tuple(canary.DUO_SWITCHES) if dual else ()
    if a.split == "validation":
        if (
            not spec
            or a.grade_only
            or a.smoke
            or a.limit
            or a.num_shards != 1
            or a.dataset not in ("gsm8k", "bbh", "humanevalplus", "gpqa")
        ):
            p.error("Validation requires a complete four-task timing split for eagle3 or suffix")
        a.defer_grading = True
    if not spec and a.draft_tokens is not None:
        p.error("--draft-tokens requires eagle3 or suffix")
    if a.router != "eagle3" and a.draft_model:
        p.error("--draft-model requires eagle3")
    if spec:
        if a.draft_tokens is None:
            a.draft_tokens = 3 if a.router == "eagle3" else 8
        if a.draft_tokens < 1:
            p.error("--draft-tokens must be positive")
        if a.router == "eagle3" and not a.grade_only:
            if not a.draft_model or not (a.draft_model / "config.json").is_file():
                p.error("eagle3 requires --draft-model DIR containing config.json")
        if a.incremental_penalty or a.reuse_penalty_buffer:
            p.error("Speculative sampling requires draft-aware penalties")
    if not dual and (
        a.queued_flush_positions is not None
        or a.queued_wait_rounds is not None
        or (a.large_batch_stats and a.router != "llm")
        or a.threshold is not None
        or a.router_source
        or any(getattr(a, name) for name in canary.DUO_SWITCHES)
    ):
        p.error("Duo options and thresholds require a dual-model router")
    needs_head = ("r2r", "citer", "grpo")
    if a.checkpoint and a.router not in (*needs_head, "canary"):
        p.error(f"{a.router} does not use a router checkpoint")
    if a.router in needs_head and not a.checkpoint:
        p.error(f"{a.router} needs --checkpoint")
    if a.router == "canary":
        a.router_source = a.router_source or canary.ROOT / "tools/vllm_duo"
        a.checkpoint = a.checkpoint or canary.ROOT / "checkpoints/native_margin_three_0.6_8B.pt"
    canary.engine_defaults(a, dual)
    if a.threshold is None:
        a.threshold = 0.2
    decoding.validate(p, a)
    if not dual:
        a.threshold = None
    return a


def engine_options(a):
    model = a.large_model if a.router in LARGE_ONLY else a.small_model
    options = decoding.engine_options(a, model, router_type=ROUTERS.get(a.router))
    if a.router in SPECULATIVE:
        spec = {"method": a.router, "num_speculative_tokens": a.draft_tokens}
        if a.draft_model:
            spec["model"] = str(a.draft_model.resolve())
        options["speculative_config"] = spec
    return options


def speculative_penalties(runner):
    """Retain vLLM's draft prefixes for verification and bonus tokens, excluding prompts."""
    from dataclasses import replace
    from functools import wraps

    def output_only(apply):
        @wraps(apply)
        def wrapped(logits, sampling_metadata, *args, **kwargs):
            prompt = sampling_metadata.prompt_token_ids
            if prompt is not None:
                sampling_metadata = replace(sampling_metadata, prompt_token_ids=prompt[:, :0])
            return apply(logits, sampling_metadata, *args, **kwargs)

        return wrapped

    for sampler in (runner.sampler, runner.rejection_sampler):
        sampler.apply_penalties = output_only(sampler.apply_penalties)


def install_hooks(llm, a):
    if a.router in ROUTERS:
        return canary.install_hooks(llm, a)
    worker = decoding.worker_for(llm, dual=False)
    if a.router in SPECULATIVE:
        speculative_penalties(worker.model_runner)
    else:
        decoding.install_penalties(worker, a, generated_penalty, dual=False)
    return Counter()


def run(a, validation, test):
    # The pinned CUDA build ignores PYTORCH_ALLOC_CONF for expandable
    # segments. Use the CUDA key before torch loads, preserving overrides.
    if a.router in LARGE_ONLY and not a.grade_only:
        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF",
            os.environ.get("PYTORCH_ALLOC_CONF", "expandable_segments:True"),
        )
    if a.split == "validation":
        from baseline.validation import timing_inputs

        test = timing_inputs(a, validation, test)
    return decoding.run(
        a,
        validation,
        test,
        engine_options,
        install_hooks,
        dual=a.router in ROUTERS,
        large_only=a.router in LARGE_ONLY,
    )


if __name__ == "__main__":
    a = args()
    if a.calibrate_deciles:
        from tools.canary.deciles import calibrate

        calibrate(a, engine_options, install_hooks)
    else:
        run(a, *inputs(a))
