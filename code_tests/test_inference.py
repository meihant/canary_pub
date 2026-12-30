"""CPU checks for Canary's vLLM-only inference entry point."""

import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import torch

import inference
from baseline import inference as baselines


def options(*extra, entry=inference):
    return entry.args(
        [
            "--runtime",
            ".",
            "--small-model",
            "small",
            "--large-model",
            "large",
            "--output",
            "unused.jsonl",
            *extra,
        ]
    )


class InferenceTests(unittest.TestCase):
    def test_canary_checkpoint(self):
        self.assertEqual(
            options().checkpoint, inference.ROOT / "checkpoints/native_margin_three_0.6_8B.pt"
        )
        self.assertEqual(str(options("--checkpoint", "custom.pt").checkpoint), "custom.pt")

    def test_concurrency_and_thresholds(self):
        for task in inference.DATA["counts"]:
            for threshold in ("0", "0.2", "1"):
                a = options(
                    "--dataset",
                    task,
                    "--max_num_seq",
                    "32",
                    "--max_new_batch_token",
                    "16384",
                    "--threshold",
                    threshold,
                )
                self.assertEqual(
                    (a.max_num_seqs, a.max_num_batched_tokens), (32, 16384)
                )
                self.assertEqual(a.threshold, float(threshold))
        with contextlib.redirect_stderr(io.StringIO()):
            for invalid in ("-0.1", "1.1", "nan", "inf"):
                with self.assertRaises(SystemExit):
                    options("--threshold", invalid)
            with self.assertRaises(SystemExit):
                options("--max-new-batch-token", "4096")

    def test_shard_and_grade_options(self):
        for entry, flags in ((inference, []), (baselines, ["--router", "llm"])):
            a = options(*flags, "--num-shards", "4", "--shard-index", "3",
                        "--defer-grading", entry=entry)
            self.assertEqual((a.num_shards, a.shard_index, a.defer_grading), (4, 3, True))
            with contextlib.redirect_stderr(io.StringIO()):
                for bad in (["--shard-index", "1"], ["--num-shards", "0"],
                            ["--grade-only", "--defer-grading"], ["--grading-workers", "2"]):
                    with self.assertRaises(SystemExit):
                        options(*flags, *bad, entry=entry)

    def test_dual_kv_budget_is_split_by_the_engine(self):
        class Config(SimpleNamespace):
            __dataclass_fields__ = dict.fromkeys(("auto_split_kv_cache", "queued_flush_positions", "queued_wait_rounds"))

            def to_dict(self):
                return vars(self)

        module = SimpleNamespace(DualModelConfig=Config)
        with patch.dict(sys.modules, {"vllm_dual.config": module}):
            total = 23 << 30
            a = options("--kv-cache-memory-bytes", str(total), "--max-num-seqs", "8")
            kwargs = inference.engine_options(a)
            self.assertEqual(kwargs["kv_cache_memory_bytes"], total)
            dual = kwargs["additional_config"]["dual_model"]
            self.assertTrue(dual["auto_split_kv_cache"])
            self.assertNotIn("small_kv_cache_bytes", dual)
            self.assertNotIn("large_kv_cache_bytes", dual)
            Config.__dataclass_fields__ = {}
            with self.assertRaisesRegex(RuntimeError, "vLLM-Duo v1.4"):
                inference.engine_options(a)

    def test_shared_entry_point(self):
        self.assertEqual(options().router, "canary")
        with contextlib.redirect_stderr(io.StringIO()):
            for router in ("slm", "llm", "small", "large", *baselines.ROUTERS):
                if router != "canary":
                    with self.assertRaises(SystemExit):
                        options("--router", router)
            self.assertEqual(options("--router", "canary", entry=baselines).router, "canary")
            for extra in ((), ("--router", "native_margin")):
                with self.assertRaises(SystemExit):
                    options(*extra, entry=baselines)

    def test_pure_models_have_no_router(self):
        for mode, expected in (("slm", "small"), ("llm", "large")):
            config = baselines.engine_options(options("--router", mode, entry=baselines))
            self.assertEqual(config["model"], expected)
            self.assertNotIn("additional_config", config)
            self.assertEqual(config["dtype"], "bfloat16")
            self.assertEqual(config["max_model_len"], 32768)

    def test_decoding_budget(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [3, 2, 1]
        with patch.dict(
            sys.modules, {"vllm": SimpleNamespace(SamplingParams=SimpleNamespace)}
        ):
            prompts, params = inference.prepare([{"problem": "Q"}], tokenizer)
            self.assertEqual(prompts[0]["prompt_token_ids"], [3, 2, 1])
            self.assertTrue(
                tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"]
            )
            self.assertEqual(params[0].max_tokens, 8189)
            self.assertEqual(params[0].repetition_penalty, 1.15)
            self.assertEqual(params[0].temperature, 0)
            tokenizer.apply_chat_template.return_value = [1] * 8192
            with self.assertRaises(ValueError):
                inference.prepare([{"id": "test", "problem": "Q"}], tokenizer)

    def test_penalty_uses_accepted_history_only(self):
        public = SimpleNamespace(
            requests={
                "a": SimpleNamespace(
                    prompt_token_ids=[3, 0], output_token_ids=[1, 2, 1]
                ),
                "b": SimpleNamespace(prompt_token_ids=[1], output_token_ids=[]),
                "c": SimpleNamespace(prompt_token_ids=[2], output_token_ids=[0]),
            }
        )
        runner = SimpleNamespace(
            sampler=SimpleNamespace(),
            input_batch=SimpleNamespace(
                req_ids=["c", "a", "b"],
                token_ids_cpu=np.array(
                    [[2, 0, 0, 0, 0], [3, 0, 1, 2, 1], [1, 0, 0, 0, 0]]
                ),
            ),
        )
        inference.generated_penalty(runner, public)
        logits = torch.tensor([[1.15, 1, 2, 3], [1, -1, 1.15, 3], [1, 2, 3, 4]])
        result = runner.sampler.apply_penalties(logits, None, [[], [], []])
        expected = torch.tensor([[1.0, 1, 2, 3], [1, -1.15, 1.0, 3], [1, 2, 3, 4]])
        torch.testing.assert_close(result, expected)

    def test_canary_shares_incremental_output_only_penalty(self):
        llm = Mock()
        core = llm.llm_engine.engine_core.engine_core
        worker = core.model_executor.driver_worker.worker
        worker.dual_model_config = SimpleNamespace(incremental_penalty=True)
        module = Mock()
        with patch.dict(sys.modules, {"vllm_dual.incremental_penalty": module}), patch.object(
            inference, "generated_penalty"
        ) as fallback:
            counts = inference.install_hooks(llm, options("--max-num-seqs", "32"))
        fallback.assert_not_called()
        module.IncrementalPenalty.assert_called_once_with(
            worker.model_runner, 32, include_prompt=False
        )
        self.assertEqual(
            module.IncrementalPenalty.return_value.install.call_args_list,
            [call(worker.model_runner), call(worker.large_model_runner)],
        )
        worker.grpo_router.commit("r", 0, 1)
        self.assertEqual(counts["r"], 1)

    def test_legacy_and_disabled_penalties_keep_existing_sampler(self):
        for router, config, expected in (
            ("canary", SimpleNamespace(), 2),
            ("canary", SimpleNamespace(incremental_penalty=False), 2),
            ("entropy", SimpleNamespace(incremental_penalty=False), 2),
            ("slm", None, 1),
            ("llm", None, 1),
        ):
            with self.subTest(router=router, config=config):
                llm = Mock()
                core = llm.llm_engine.engine_core.engine_core
                worker = core.model_executor.driver_worker.worker
                worker.dual_model_config = config
                entry = inference if router == "canary" else baselines
                with patch.object(entry, "generated_penalty") as fallback:
                    entry.install_hooks(llm, options("--router", router, entry=entry))
                self.assertEqual(fallback.call_count, expected)

    def test_span_threshold_keeps_length_head(self):
        for threshold, expected in (("0", 1), ("0.2", 1), ("0.5", 0), ("1", 0)):
            llm = Mock()
            router = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.grpo_router
            lengths = torch.tensor([3])
            router.policy.forward_from_features.return_value = (
                torch.tensor([[1.0, 0.0]]),
                lengths,
                None,
            )
            a = options(
                "--router",
                "comb_jellies",
                "--router-source",
                ".",
                "--checkpoint",
                "router.pt",
                "--threshold",
                threshold, entry=baselines,
            )
            counts = baselines.install_hooks(llm, a)
            decision, actual, _ = router.policy.forward_from_features()
            self.assertEqual(decision.argmax().item(), expected)
            self.assertIs(actual, lengths)
            router.commit("r", 0, expected)
            self.assertEqual(counts["r"], expected)


if __name__ == "__main__":
    unittest.main()
