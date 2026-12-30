"""CPU tests for opt-in queue parameters and actual private graph counters."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import inference
from baseline import inference as baselines
from tools.canary.large_batch_stats import LargeBatchStats


def options(*args):
    router = args[args.index("--router") + 1] if "--router" in args else "canary"
    entry = inference if router in ("canary", "native_margin") else baselines
    return entry.args([
        "--runtime", ".", "--small-model", "small", "--large-model", "large",
        "--output", "unused.jsonl", "--max-num-seqs", "32", *args,
    ])


class TestDuoBatching(unittest.TestCase):
    def test_defaults_and_explicit_queue_options(self):
        class config(SimpleNamespace):
            __dataclass_fields__ = {"auto_split_kv_cache": None, "queued_flush_positions": None, "queued_wait_rounds": None}

            def to_dict(self):
                return vars(self)

        with patch.dict(sys.modules, {"vllm_dual.config": SimpleNamespace(DualModelConfig=config)}):
            default = inference.engine_options(options())
            self.assertEqual(default["max_cudagraph_capture_size"], 1024)
            self.assertEqual(default["additional_config"]["dual_model"]["queued_wait_rounds"], 4)
            b128 = inference.engine_options(options("--max-num-seqs", "128"))
            dual = b128["additional_config"]["dual_model"]
            self.assertEqual(b128["max_cudagraph_capture_size"], 1024)
            self.assertEqual((dual["queued_flush_positions"], dual["queued_wait_rounds"]), (256, 4))
            cfg = inference.engine_options(options(
                "--max-cudagraph-capture-size", "256", "--queued-flush-positions", "128",
                "--queued-wait-rounds", "3",
            ))
            self.assertEqual(cfg["max_cudagraph_capture_size"], 256)
            dual = cfg["additional_config"]["dual_model"]
            self.assertEqual((dual["queued_flush_positions"], dual["queued_wait_rounds"]), (128, 3))

    def test_b128_overrides_and_scope(self):
        def profile(*extra):
            a = options("--max_num_seq", "128", *extra)
            return a.max_cudagraph_capture_size, a.queued_flush_positions, a.queued_wait_rounds

        self.assertEqual(profile("--router", "native_margin"), (1024, 256, 4))
        self.assertEqual(profile("--queued-flush-positions", "64"), (1024, 64, 4))
        self.assertEqual(profile("--eager"), (None, 256, 4))
        self.assertEqual(profile("--max-cudagraph-capture-size", "512",
                                 "--queued-wait-rounds", "3"), (512, 256, 3))
        self.assertEqual(profile("--router", "entropy"), (1024, 256, 4))
        for router in ("slm", "llm"):
            self.assertEqual(profile("--router", router), (1024, None, None))

    def test_invalid_options(self):
        for args in (
            ("--queued-flush-positions", "0"), ("--queued-wait-rounds", "-1"),
            ("--eager", "--max-cudagraph-capture-size", "128"),
            ("--router", "slm", "--large-batch-stats"),
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(*args)

    def test_reused_penalty_buffer_matches_reference_when_rows_change(self):
        public = SimpleNamespace(requests={})
        batch = SimpleNamespace(req_ids=[], token_ids_cpu=np.zeros((3, 8192), dtype=np.int32))
        runner = SimpleNamespace(input_batch=batch, sampler=SimpleNamespace())
        inference.generated_penalty(runner, public)
        reference = runner.sampler.apply_penalties
        inference.generated_penalty(runner, public, capacity=3)
        packed = runner.sampler.apply_penalties
        for lengths in ((8189, 1, 0), (0, 0), (1, 0, 25), (0, 17)):
            batch.req_ids = list(reversed(range(len(lengths))))
            for row, (rid, n) in enumerate(zip(batch.req_ids, lengths)):
                prompt = [7] * (rid + 1)
                output = [i % 5 for i in range(n)]
                public.requests[rid] = SimpleNamespace(
                    prompt_token_ids=prompt, output_token_ids=output
                )
                batch.token_ids_cpu[row, len(prompt):len(prompt) + n] = output
            for dtype in (torch.float32, torch.bfloat16):
                logits = torch.randn(len(lengths), 9, dtype=dtype)
                self.assertTrue(torch.equal(
                    packed(logits.clone(), None, []), reference(logits.clone(), None, [])
                ))

    def test_private_batches_from_actual_forward_only(self):
        context = SimpleNamespace(
            batch_descriptor=SimpleNamespace(num_tokens=48),
            cudagraph_runtime_mode=SimpleNamespace(name="PIECEWISE"),
        )
        runner = SimpleNamespace(
            input_batch=SimpleNamespace(num_reqs=6),
            cudagraph_dispatcher=SimpleNamespace(
                compilation_config=SimpleNamespace(max_cudagraph_capture_size=128)
            ),
            _model_forward=lambda: 123,
            execute_model=lambda b: runner._model_forward() if b.total_num_scheduled_tokens else None,
        )
        module = SimpleNamespace(get_forward_context=lambda: context)
        with patch.dict(sys.modules, {"vllm.forward_context": module}):
            stats = LargeBatchStats(runner)
        runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=0))
        self.assertEqual(stats.summary(200)["forwards"], 0)
        self.assertEqual(runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=43)), 123)
        self.assertEqual(stats.summary(200)["forwards_per_1k_output"], 5)
        self.assertEqual(stats.summary(200)["mean_positions"], 43)
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder) / "stats.csv"
            stats.save(csv)
            self.assertEqual(csv.read_text().splitlines()[1:], ["6,43,48,PIECEWISE"])


class TestCanaryFastPaths(unittest.TestCase):
    def test_engine_defaults_preserve_output_only_penalties(self):
        from unittest.mock import Mock

        llm = Mock()
        core = llm.llm_engine.engine_core.engine_core
        core.scheduler.log_stats = False
        worker = core.model_executor.driver_worker.worker
        worker.dual_model_config = SimpleNamespace(
            incremental_penalty=True, incremental_blocks=True, overlap_sampling=True,
        )
        module = Mock()
        a = options()
        with patch.dict(sys.modules, {"vllm_dual.incremental_penalty": module}):
            inference.install_hooks(llm, a)
        module.IncrementalPenalty.assert_called_once_with(
            worker.model_runner, 32, include_prompt=False
        )
        self.assertEqual(module.IncrementalPenalty.return_value.install.call_count, 2)
        self.assertTrue(a.incremental_penalty and a.incremental_blocks and a.overlap_sampling)
        self.assertFalse(a.compact_steps)
        with patch.object(inference, "generated_penalty") as packed:
            inference.install_hooks(llm, options("--reuse-penalty-buffer"))
        self.assertEqual(packed.call_count, 2)

    def test_b128_optimized(self):
        for router in ("canary", "native_margin", "slm", "llm"):
            common = ("--max-num-seqs", "128", "--router", router)
            preset = options(*common, "--b128-optimized")
            flags = ["--incremental-penalty"]
            if preset.router == "canary":
                flags.append("--incremental-blocks")
            explicit = options(*common, *flags)
            self.assertEqual(vars(preset), dict(vars(explicit), b128_optimized=True))
        for extra in ((), ("--max-num-seqs", "128", "--router", "suffix"),
                      ("--max-num-seqs", "128", "--reuse-penalty-buffer")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(*extra, "--b128-optimized")

    def test_fast_paths_are_opt_in_and_independent(self):
        class Config(SimpleNamespace):
            __dataclass_fields__ = dict.fromkeys(["auto_split_kv_cache", "queued_flush_positions", "queued_wait_rounds", *inference.DUO_SWITCHES])

            def to_dict(self):
                return vars(self)

        stub = SimpleNamespace(DualModelConfig=Config)
        with patch.dict(sys.modules, {"vllm_dual.config": stub}):
            for key in inference.DUO_SWITCHES:
                flag = "--" + key.replace("_", "-")
                dual = inference.engine_options(options(flag))["additional_config"]["dual_model"]
                self.assertEqual(set(dual).intersection(inference.DUO_SWITCHES), {key})
                self.assertTrue(dual[key])
                self.assertEqual(dual["router_large_threshold"], 0.2)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    options(flag, "--router", "llm")
            Config.__dataclass_fields__ = {"auto_split_kv_cache": None}
            with self.assertRaisesRegex(ValueError, "compact_steps"):
                inference.engine_options(options("--compact-steps"))

    def test_incremental_penalty(self):
        for router in ("slm", "llm", "canary"):
            self.assertTrue(options("--router", router, "--incremental-penalty").incremental_penalty)
        for args in (("--reuse-penalty-buffer",), ("--router", "comb_jellies")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options("--incremental-penalty", *args)
