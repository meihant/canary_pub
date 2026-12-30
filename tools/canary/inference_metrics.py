"""Warm generation metrics for single-GPU, in-process vLLM runs."""
from __future__ import annotations

import csv
import math
import os
import statistics
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .release_io import atomic_json


def _process_bytes(nvml, handle, pid):
    for proc in nvml.nvmlDeviceGetComputeRunningProcesses(handle):
        if proc.pid == pid:
            size = proc.usedGpuMemory
            # NVML may return None or an unsigned sentinel on unsupported devices.
            if size and 0 < size <= nvml.nvmlDeviceGetMemoryInfo(handle).total:
                return int(size)
    return None


@contextmanager
def _monitor_process(cuda, device, stats, interval=0.1):
    """Measure only this process on this device. NVML is optional."""
    nvml = thread = None
    stop = threading.Event()
    pid = os.getpid()
    stats.update(gpu_memory_peak_gib=None, nvml_samples=0, nvml_interval_seconds=interval)
    try:
        import pynvml

        pynvml.nvmlInit()
        nvml = pynvml
        uuid = getattr(cuda.get_device_properties(device), "uuid", None)
        handle = None
        if uuid:
            key = str(uuid)
            if not key.startswith(("GPU-", "MIG-")):
                key = "GPU-" + key
            try:
                handle = nvml.nvmlDeviceGetHandleByUUID(key)
            except (nvml.NVMLError, ValueError):
                pass
        if handle is None:
            # CUDA_VISIBLE_DEVICES can remap device 0. A PID match is safe
            # only when a single GPU reports allocations for this process.
            candidates = []
            for i in range(nvml.nvmlDeviceGetCount()):
                try:
                    gpu = nvml.nvmlDeviceGetHandleByIndex(i)
                    if _process_bytes(nvml, gpu, pid):
                        candidates.append(gpu)
                except nvml.NVMLError:
                    continue
            if len(candidates) != 1:
                raise RuntimeError("Cannot identify a unique GPU for the inference PID")
            handle = candidates[0]

        def sample():
            try:
                size = _process_bytes(nvml, handle, pid)
                if size is None:
                    raise RuntimeError("NVML did not report process memory")
                stats["gpu_memory_peak_gib"] = max(
                    stats["gpu_memory_peak_gib"] or 0, size / 2**30
                )
                stats["nvml_samples"] += 1
            except Exception as exc:
                stats["nvml_error"] = str(exc)

        def poll():
            while not stop.wait(interval):
                sample()

        sample()
        if stats["nvml_samples"]:
            thread = threading.Thread(target=poll, daemon=True)
            thread.start()
    except Exception as exc:
        stats["nvml_error"] = str(exc)
    try:
        yield
    finally:
        if thread is not None and thread.is_alive():
            stop.set()
            thread.join()
            sample()
        if nvml is not None:
            try:
                nvml.nvmlShutdown()
            except Exception as exc:
                stats["nvml_error"] = str(exc)


@contextmanager
def measure_generation(cuda):
    """Time only the synchronized generate call, after GPU warm-up."""
    device = cuda.current_device()
    stats = {}
    cuda.synchronize(device)
    with _monitor_process(cuda, device, stats):
        cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        yield stats
        cuda.synchronize(device)
        stats["seconds"] = time.perf_counter() - start
        stats["torch_peak_allocated_gib"] = cuda.max_memory_allocated(device) / 2**30
        stats["torch_peak_reserved_gib"] = cuda.max_memory_reserved(device) / 2**30


def _p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1] if values else None


def _elapsed_ms(start, stop):
    if start and stop and 0 < start <= stop and math.isfinite(stop):
        return (stop - start) * 1000
    return None


def request_latencies(metrics, inputs, outputs):
    """Use durations only. Frontend arrival and engine timestamps use different clocks."""
    latency = getattr(metrics, "first_token_latency", None)
    ttft = 1000 * latency if latency and math.isfinite(latency) and latency > 0 else None
    queued = getattr(metrics, "queued_ts", None)
    scheduled = getattr(metrics, "scheduled_ts", None)
    first = getattr(metrics, "first_token_ts", None)
    last = getattr(metrics, "last_token_ts", None)
    prefill = _elapsed_ms(scheduled, first)
    decode = _elapsed_ms(first, last) if outputs > 1 else 0.0
    e2e = ttft + decode if ttft is not None and decode is not None else None
    return {
        "ttft": ttft,
        "tpot": decode / (outputs - 1) if outputs > 1 and decode is not None else None,
        "ttpt": e2e / outputs if e2e is not None else None,
        "e2e": e2e,
        "queue": _elapsed_ms(queued, scheduled),
        "prefill": prefill,
        "prefill_per_input_token": prefill / inputs if prefill is not None and inputs else None,
        "decode": decode,
    }


def generation_stats(prompts, results, records, timing, *, latency_path=None):
    lengths = [len(row["output_token_ids"]) for row in records]
    total, n, seconds = sum(lengths), len(lengths), timing["seconds"]
    inputs = sum(len(p["prompt_token_ids"]) for p in prompts)
    large = sum(row["large_tokens"] for row in records)
    if not n or n != len(prompts) or min(lengths) <= 0 or seconds <= 0:
        raise ValueError("Expected one nonempty completion per prompt and a positive duration")
    if any(not 0 <= r["large_tokens"] <= length for r, length in zip(records, lengths)):
        raise ValueError("Large-model tokens exceed generated output")
    truncated = sum(row["finish_reason"] == "length" for row in records)
    latencies = [
        request_latencies(getattr(result, "metrics", None), len(p["prompt_token_ids"]), length)
        for p, result, length in zip(prompts, results, lengths, strict=True)
    ]
    if latency_path is not None:
        with latency_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "input_tokens", "output_tokens", *[f"{k}_ms" for k in latencies[0]]])
            for p, record, length, row in zip(prompts, records, lengths, latencies, strict=True):
                writer.writerow([record["id"], len(p["prompt_token_ids"]), length, *row.values()])
    stats = {}
    for key in latencies[0]:
        values = [r[key] for r in latencies if r[key] is not None]
        stats[f"{key}_requests"] = len(values)
        stats[f"mean_{key}_ms"] = statistics.mean(values) if values else None
        stats[f"p50_{key}_ms"] = statistics.median(values) if values else None
        stats[f"p95_{key}_ms"] = _p95(values)
        stats[f"p99_{key}_ms"] = sorted(values)[math.ceil(len(values) * 0.99) - 1] if values else None
    return {
        **timing,
        "questions": n,
        "questions_per_second": n / seconds,
        "input_tokens": inputs,
        "mean_input_tokens": inputs / n,
        "output_tokens": total,
        "output_tokens_per_second": total / seconds,
        "total_tokens_per_second": (inputs + total) / seconds,
        "mean_output_tokens": total / n,
        "median_output_tokens": statistics.median(lengths),
        "p95_output_tokens": _p95(lengths),
        "max_output_tokens": max(lengths),
        "aggregate_ms_per_output_token": 1000 * seconds / total,
        **stats,
        "large_tokens": large,
        "large_token_ratio": large / total,
        "length_finishes": truncated,
        "truncation_rate": truncated / n,
    }


def save_summary(output, summary):
    """Keep the nested JSON and a single, headered CSV row with scalar fields."""
    atomic_json(Path(str(output) + ".summary.json"), summary)
    path = Path(str(output) + ".summary.csv")
    tmp = path.with_suffix(".csv.tmp")
    row = {k: v for k, v in summary.items() if not isinstance(v, (dict, list, tuple))}
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    tmp.replace(path)


def validation_stats(prompts, results, timing, router, counts, correct):
    """Use the same definitions for validation-only benchmark drivers."""
    records = []
    for result in results:
        sample = result.outputs[0]
        large = len(sample.token_ids) if router == "llm" else (
            0 if router == "slm" else counts[result.request_id]
        )
        records.append(dict(output_token_ids=sample.token_ids, large_tokens=large,
                            finish_reason=sample.finish_reason))
    stats = generation_stats(prompts, results, records, timing)
    stats.update(correct=correct, accuracy=correct / len(records),
                 correct_per_second=correct / timing["seconds"])
    return stats
