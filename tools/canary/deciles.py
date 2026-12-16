"""Validation-only empirical deciles and opt-in raw-score inference."""

import json
import math
import os
import sys
from pathlib import Path

from tools.canary.data import read_jsonl, sha256
from tools.canary.release_io import atomic_json
from tools.evaluation import DATA

SCORES = {
    "canary": "canary_logit",
    "r2r": "r2r_logit",
    "citer": "negative_confidence_logit",
    "collm": "defer_logit",
    "comb_jellies": "large_minus_small_logit",
    "rstitch": "normalized_entropy",
    "random": "uniform",
}
GRID = tuple(i / 10 for i in range(1, 10))


def signature(a):
    return dict(
        format="router_deciles_v1",
        router=a.router,
        score=SCORES[a.router],
        release_sha256=DATA["release_sha256"],
        checkpoint_sha256=sha256(a.checkpoint) if a.checkpoint else None,
        small_config=sha256(Path(a.small_model) / "config.json"),
        large_config=sha256(Path(a.large_model) / "config.json"),
    )


def validate(p, a):
    if not (a.calibrate_deciles or a.deciles):
        return
    if a.router not in SCORES:
        p.error("Deciles require a supported router")
    if a.calibrate_deciles:
        if (
            a.limit
            or a.num_shards != 1
            or a.smoke
            or a.grade_only
            or a.defer_grading
            or a.large_batch_stats
        ):
            p.error(
                "Calibration uses the full validation split without test or scoring flags"
            )
        return
    if a.threshold not in GRID:
        p.error("Use --threshold 0.1 through 0.9 with --deciles")
    data = json.loads(a.deciles.read_text())
    for key, expected in signature(a).items():
        if data.get(key) != expected:
            p.error(f"Decile configuration mismatch at {key}")
    values = data["cutoffs"]
    if (
        len(values) != 9
        or not all(math.isfinite(x) for x in values)
        or sorted(values) != values
    ):
        p.error("Invalid decile cutoffs")
    a.raw_cutoff = values[GRID.index(a.threshold)]
    a.decile_info = dict(
        score=SCORES[a.router],
        quantile=a.threshold,
        raw_cutoff=a.raw_cutoff,
        calibration_sha256=sha256(a.deciles),
    )


def validation_rows(root):
    if not root:
        raise ValueError("Calibration requires --benchmark-root")
    root = Path(root)
    f = root / "release.json"
    if sha256(f) != DATA["release_sha256"]:
        raise ValueError("Unexpected validation release")
    manifest = json.loads(f.read_text())
    rows = []
    for task, sizes in DATA["counts"].items():
        key = f"tasks/{task}/validation.jsonl"
        if sha256(root / key) != manifest["files"][key]:
            raise ValueError(f"Incorrect validation file for {task}")
        part = list(read_jsonl(root / key))
        if len(part) != sizes["validation"] or any(r["task"] != task for r in part):
            raise ValueError(f"Incorrect validation membership for {task}")
        rows.extend(dict(id=r["id"], problem=r["problem"]) for r in part)
    if len({r["id"] for r in rows}) != DATA["validation_records"]:
        raise ValueError("Validation IDs must be unique")
    return rows


def margin(logits):
    return logits[:, 1].float() - logits[:, 0].float()


def install(router, a):
    """Compare unsquashed scores without changing the scheduler or span lengths."""
    import torch

    k, cut = a.router, a.raw_cutoff
    if k == "comb_jellies":
        forward = router.policy.forward_from_features

        def thresholded(*args, **kwargs):
            logits, lengths, features = forward(*args, **kwargs)
            score = margin(logits)
            # SpanRouter chooses index 1 only for a strict win.
            return (
                torch.stack((torch.full_like(score, cut), score), dim=1),
                lengths,
                features,
            )

        router.policy.forward_from_features = thresholded
    elif k == "rstitch":
        router.threshold = cut
    elif k == "random":
        router.probability = round(1 - cut, 10)
    else:

        def select(hidden, logits):
            if k == "collm":
                score = logits[:, router.DEFER].to(hidden.dtype).float()
            elif k == "citer":
                head = router.head
                score = -head.linear(head.mlp(hidden.bfloat16())).flatten().float()
            else:
                embedding = router.runner.model.embed_input_ids(logits.argmax(-1))
                head = router.head
                if k == "canary":
                    top = logits.topk(head.config["top_k"], sorted=True).values
                    score = head(torch.cat((hidden, top, embedding), dim=-1).half())
                else:
                    top = logits.topk(
                        head.logits_projection.in_features, sorted=True
                    ).values
                    z = torch.cat(
                        (
                            hidden.float(),
                            embedding.float(),
                            head.logits_projection(top.float()),
                        ),
                        -1,
                    )
                    score = head.backbone(head.combined_projection(z)).flatten()
            return score > cut

        router.select_large = select


def attach_recorder(router, k, record):
    """Observe the unmodified reference trajectory, counting one score per free decision."""
    if k == "rstitch":
        from baseline.policies import normalized_entropy

        original = router.decide_device

        def collect(ids, hidden):
            score = normalized_entropy(router.small.execute_model_state.logits)
            if router.active:
                score = score[
                    [i for i, rid in enumerate(ids) if rid not in router.active]
                ]
            record(score)
            return original(ids, hidden)

        router.decide_device = collect
    elif k == "collm":
        original = router.select_large

        def collect(hidden, logits):
            record(logits[:, router.DEFER].to(hidden.dtype))
            return original(hidden, logits)

        router.select_large = collect
    else:
        if k == "comb_jellies":
            layer = router.policy.policy_head
        elif k == "r2r":
            layer = router.head.backbone.output_layer
        elif k == "canary":
            layer = router.head
        else:
            layer = router.head.linear

        def hook(module, inputs, out):
            record(
                margin(out) if k == "comb_jellies" else -out if k == "citer" else out
            )

        layer.register_forward_hook(hook)


def deciles(scores):
    import numpy as np

    scores = np.asarray(scores, dtype=np.float32).flatten()
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected finite routing scores")
    cuts = np.quantile(scores.astype(np.float64), GRID, method="linear").astype(
        np.float32
    )
    return dict(
        decisions=len(scores),
        cutoffs=cuts.tolist(),
        minimum=float(scores.min()),
        maximum=float(scores.max()),
        fraction_above=[float(np.mean(scores > x)) for x in cuts],
        ties=[int(np.sum(scores == x)) for x in cuts],
    )


def calibrate(a, engine_options, install_hooks):
    import numpy as np
    from tools.canary import decoding

    rows = validation_rows(a.benchmark_root)
    meta = signature(a)
    meta.update(
        reference_threshold=a.threshold,
        validation_questions=len(rows),
        grid=list(GRID),
        max_num_seqs=a.max_num_seqs,
    )
    if a.router == "random":
        meta.update(cutoffs=list(GRID), distribution="analytic_uniform")
    else:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        sys.path.insert(0, str(a.runtime.resolve()))
        import torch, vllm, vllm_dual
        from transformers import AutoTokenizer

        for module in (vllm, vllm_dual):
            if not Path(module.__file__).resolve().is_relative_to(a.runtime.resolve()):
                raise RuntimeError(f"Wrong runtime: {module.__file__}")
        tokenizer = AutoTokenizer.from_pretrained(a.small_model, local_files_only=True)
        meta["budget"] = decoding.resolve_budget(a)
        prompts, params = decoding.prepare(rows, tokenizer, context_window=a.context_window)
        llm = vllm.LLM(**engine_options(a))
        counts = install_hooks(llm, a)
        warm = llm.generate(
            *decoding.prepare(rows[: a.max_num_seqs], tokenizer, 64, context_window=a.context_window), use_tqdm=False
        )
        if (
            len(warm) != min(len(rows), a.max_num_seqs)
            or not all(r.outputs[0].token_ids for r in warm)
            or set(counts) != {r.request_id for r in warm}
        ):
            raise RuntimeError("Validation smoke failed")
        counts.clear()
        print("CALIBRATION_SMOKE_OK", a.router, len(warm), flush=True)
        scores = []

        def record(value):
            scores.append(value.detach().reshape(-1).float().clone())

        router = decoding.worker_for(llm, True).grpo_router
        attach_recorder(router, a.router, record)
        results = llm.generate(prompts, params, use_tqdm=True)
        if (
            len(results) != len(rows)
            or set(counts) != {r.request_id for r in results}
            or not all(
                r.outputs[0].token_ids
                and r.outputs[0].finish_reason in ("length", "stop")
                for r in results
            )
        ):
            raise RuntimeError("Incomplete calibration")
        n = sum(len(r.outputs[0].token_ids) for r in results)
        values = torch.cat(scores).cpu().numpy()
        if not 0 < len(values) <= n or (
            a.router not in ("rstitch", "comb_jellies") and len(values) != n
        ):
            raise RuntimeError(f"Unexpected decisions {len(values)} for {n} tokens")
        meta.update(deciles(values), output_tokens=n, large_tokens=sum(counts.values()))
        path = Path(str(a.output) + ".scores.npy")
        path.parent.mkdir(exist_ok=True, parents=True)
        np.save(path, values, allow_pickle=False)
        meta["scores_sha256"] = sha256(path)
    atomic_json(a.output, meta)
    print("DECILES_READY", a.router, meta["cutoffs"], flush=True)
