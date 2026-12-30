"""Test timing boundaries, optional NVML, task metrics and compact reports."""
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tools.canary.inference_metrics import generation_stats, measure_generation, save_summary


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.cuda = Mock()
        self.cuda.current_device.return_value = 0
        self.cuda.get_device_properties.return_value = NS(uuid="abc")
        self.cuda.max_memory_allocated.return_value = 2 << 30
        self.cuda.max_memory_reserved.return_value = 3 << 30

    def test_nvml_pid_and_cuda_boundaries(self):
        nvml = Mock()
        nvml.nvmlDeviceGetComputeRunningProcesses.return_value = [
            NS(pid=os.getpid()+1, usedGpuMemory=8 << 30),
            NS(pid=os.getpid(), usedGpuMemory=4 << 30),
        ]
        nvml.nvmlDeviceGetMemoryInfo.return_value.total = 12 << 30
        with patch.dict(sys.modules, {"pynvml": nvml}):
            with measure_generation(self.cuda) as data:
                self.cuda.reset_peak_memory_stats.assert_called_once_with(0)
        nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with("GPU-abc")
        nvml.nvmlShutdown.assert_called_once()
        self.assertEqual(self.cuda.synchronize.call_count, 2)
        self.assertGreaterEqual(data["nvml_samples"], 2)
        self.assertEqual(data["gpu_memory_peak_gib"], 4)
        self.assertEqual(data["torch_peak_allocated_gib"], 2)
        self.assertEqual(data["torch_peak_reserved_gib"], 3)

    def test_no_nvml_and_generation_failure(self):
        with patch.dict(sys.modules, {"pynvml": None}):
            with measure_generation(self.cuda) as data:
                pass
            self.assertIsNone(data["gpu_memory_peak_gib"])
            self.assertIn("nvml_error", data)
            self.assertEqual(data["torch_peak_reserved_gib"], 3)
        nvml = Mock()
        nvml.nvmlDeviceGetComputeRunningProcesses.return_value = []
        with patch.dict(sys.modules, {"pynvml": nvml}):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                with measure_generation(self.cuda):
                    raise RuntimeError("generation failed")
        nvml.nvmlShutdown.assert_called_once()

    def test_metrics_have_separate_denominators(self):
        prompts = [{"prompt_token_ids": [1, 2]}] * 2
        results = [NS(metrics=NS(first_token_latency=.25, first_token_ts=2., last_token_ts=2.5)),
                   NS(metrics=None)]
        records = [
            dict(output_token_ids=[1, 2, 3], large_tokens=1, finish_reason="length"),
            dict(output_token_ids=[4], large_tokens=0, finish_reason="stop"),
        ]
        m = generation_stats(prompts, results, records, {"seconds": 2})
        self.assertEqual(m["mean_output_tokens"], 2)
        self.assertEqual(m["p95_output_tokens"], 3)
        self.assertEqual(m["large_token_ratio"], .25)
        self.assertEqual(m["truncation_rate"], .5)
        self.assertEqual(m["mean_ttft_ms"], 250)
        self.assertEqual(m["p95_tpot_ms"], 250)
        self.assertEqual(m["tpot_requests"], 1)
        self.assertEqual(m["questions_per_second"], 1)
        self.assertEqual(m["output_tokens_per_second"], 2)
        self.assertEqual(m["total_tokens_per_second"], 4)
        records[1]["large_tokens"] = 2
        with self.assertRaises(ValueError):
            generation_stats(prompts, results, records, {"seconds": 2})

    def test_latency_report_includes_queue_and_handles_single_tokens(self):
        from gsm8k_b16 import performance

        prompts = [{"prompt_token_ids": [3, 1]}] * 2
        results = [NS(metrics=NS(queued_ts=1, scheduled_ts=1.25, first_token_ts=1.5,
                                 last_token_ts=2, first_token_latency=.5)),
                   NS(metrics=NS(first_token_latency=.25))]
        records = [dict(id="q1", output_token_ids=[1, 2, 3], large_tokens=1, finish_reason="stop"),
                   dict(id="q2", output_token_ids=[0], large_tokens=0, finish_reason="stop")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "latencies.csv"
            stats = generation_stats(prompts, results, records, {"seconds": 2}, latency_path=path)
            with path.open() as stream:
                a, b = list(csv.DictReader(stream))
        self.assertEqual(a["id"], "q1")
        self.assertAlmostEqual(float(a["ttpt_ms"]), 1000 / 3)
        self.assertEqual(b["tpot_ms"], "")
        report = performance(stats)
        self.assertEqual(report["p95_ttft_ms"], 500)
        self.assertEqual(report["mean_tpot_ms"], 250)
        self.assertEqual(report["tpot_requests"], 1)
        self.assertEqual(report["ttpt_requests"], 2)
        self.assertEqual(report["p99_e2e_ms"], 1000)
        self.assertEqual(report["mean_queue_ms"], 250)
        self.assertEqual(report["mean_prefill_per_input_token_ms"], 125)
        self.assertAlmostEqual(report["mean_ttpt_ms"], (1000 / 3 + 250) / 2, places=5)
        self.assertEqual(report["aggregate_ms_per_output_token"], 500)

    def test_csv_and_json_preserve_ifeval(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "rows.jsonl"
            summary = {"grading_complete": False, "gpu_memory_peak_gib": None, "engine": {"a": 1}}
            save_summary(path, summary)
            summary.update(grading_complete=True, metric="strict_instruction_accuracy",
                           score=.8, strict_prompt_accuracy=.7)
            save_summary(path, summary)
            self.assertEqual(json.loads(Path(str(path)+".summary.json").read_text()), summary)
            with Path(str(path)+".summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["score"], "0.8")
            self.assertEqual(rows[0]["gpu_memory_peak_gib"], "")
            self.assertNotIn("engine", rows[0])

    def test_duo_counter_matches_scheduler_without_enabling_prefix_cache(self):
        import inference

        cache = NS(log_stats=False, prefix_cache_stats=None, enable_caching=False)
        llm = Mock()
        core = llm.llm_engine.engine_core.engine_core
        core.scheduler = NS(log_stats=True, kv_cache_manager=cache)
        a = NS(router="canary", reuse_penalty_buffer=False, incremental_penalty=False)
        marker = object()
        stub = NS(PrefixCacheStats=lambda: marker)
        with patch.dict(sys.modules, {"vllm.v1.metrics.stats": stub}):
            inference.install_hooks(llm, a)
        self.assertTrue(cache.log_stats)
        self.assertFalse(cache.enable_caching)
        self.assertIs(cache.prefix_cache_stats, marker)

    def test_validation_stats(self):
        from tools.canary.inference_metrics import validation_stats

        sample = NS(token_ids=[2, 1, 0], finish_reason="stop")
        m = validation_stats([{"prompt_token_ids": [0]}], [NS(outputs=[sample], request_id="q")],
                             {"seconds": .5}, "canary", {"q": 1}, 1)
        self.assertEqual(m["accuracy"], 1)
        self.assertEqual(m["correct_per_second"], 2)
        self.assertEqual(m["large_token_ratio"], 1/3)
        self.assertEqual(m["mean_output_tokens"], 3)
        self.assertIsNone(m["mean_tpot_ms"])
