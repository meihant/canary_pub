"""Run Canary on the frozen validation and test splits."""

from pathlib import Path

from tools.evaluation import DATA, inputs
from tools.canary import decoding
from tools.canary.decoding import CONTEXT, PENALTY, generated_penalty, prepare

ROOT = Path(__file__).resolve().parent
CANARY_B128_DEFAULTS = {
    "max_cudagraph_capture_size": 1024,
    "queued_flush_positions": 1024,
    "queued_wait_rounds": 2,
}
DUO_SWITCHES = {
    "incremental_blocks": "Reuse private full-attention page IDs between allocations",
    "reuse_packed_history": "Reuse packed token prefixes on private batch re-entry",
    "adaptive_flush": "Scale queue thresholds down when draining the last requests",
    "reuse_topk": "Use the first sorted top-k index for the router embedding",
    "compact_steps": "Avoid copying immutable provisional metadata and flush inputs",
    "overlap_sampling": "Plan CPU steps while GPU sampling is in flight",
}


def args(argv=None):
    p = decoding.parser(__doc__)
    # Preserve existing Canary commands while keeping baselines separate.
    p.add_argument(
        "--router",
        choices=("canary", "native_margin"),
        default="canary",
        help="Canary (default)",
    )
    for name, help_text in DUO_SWITCHES.items():
        p.add_argument(
            "--" + name.replace("_", "-"), action="store_true", help=help_text
        )
    a = p.parse_args(argv)
    a.router = "canary"
    a.duo_switches = tuple(DUO_SWITCHES)
    if a.b128_optimized:
        if a.max_num_seqs != 128:
            p.error("--b128-optimized requires 128 sequences")
        a.incremental_penalty = True
        a.incremental_blocks = True
    if a.max_num_seqs == 128:
        for key, value in CANARY_B128_DEFAULTS.items():
            if key == "max_cudagraph_capture_size" and a.eager:
                continue
            if getattr(a, key) is None:
                setattr(a, key, value)
    if a.threshold is None:
        a.threshold = 0.2
    a.router_source = a.router_source or ROOT / "tools/vllm_duo"
    a.checkpoint = a.checkpoint or ROOT / "checkpoints/native_margin_three_0.6_8B.pt"
    return decoding.validate(p, a)


def engine_options(a):
    overrides = {name: True for name in DUO_SWITCHES if getattr(a, name, False)}
    if a.reuse_penalty_buffer:
        overrides["incremental_penalty"] = False
    return decoding.engine_options(
        a, a.small_model, router_type="canary_native_three_margin", overrides=overrides
    )


def install_hooks(llm, a):
    worker = decoding.worker_for(llm, dual=True)
    config = getattr(worker, "dual_model_config", None)
    for name in DUO_SWITCHES:
        if getattr(config, name, None) is True:
            setattr(a, name, True)
    native = (
        not a.reuse_penalty_buffer
        and getattr(config, "incremental_penalty", None) is True
    )
    decoding.install_penalties(
        worker, a, generated_penalty, dual=True, use_native=native
    )
    if getattr(a, "deciles", None):
        from tools.canary.deciles import install
        install(worker.grpo_router, a)
    return decoding.count_routes(worker.grpo_router)


def run(a, validation, test):
    return decoding.run(a, validation, test, engine_options, install_hooks)


if __name__ == "__main__":
    a = args()
    if a.calibrate_deciles:
        from tools.canary.deciles import calibrate
        calibrate(a, engine_options, install_hooks)
    else:
        run(a, *inputs(a))
