"""Batch one pending decode from each independent question, never tree siblings.

Question threads retain ordinary sequential PUCT. This single GPU executor
coalesces compatible one-token model calls using left-padded KV and masks.
Prefill remains unbatched to bound memory on long prompts.
"""
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
import queue
import threading
import time
from types import SimpleNamespace

import torch
from .hf_env import fork_cache, shareable_cache
from .attention import configure_sdpa


@dataclass
class Request:
    kind: str
    ids: torch.Tensor
    cache: object
    result: Future
    queued_at: float = 0.


def pack_kv_rows(tensors, lengths, maximum):
    """Own packed storage without allocating a padded full copy of every row."""
    if all(length == maximum for length in lengths):
        return torch.cat(tensors, dim=0)
    shape = list(tensors[0].shape)
    shape[0], shape[-2] = len(tensors), maximum
    packed = tensors[0].new_empty(shape)
    for row, (tensor, length) in enumerate(zip(tensors, lengths)):
        padding = maximum-length
        if padding:
            packed[row:row+1, :, :padding, :].zero_()
        packed[row:row+1, :, padding:, :].copy_(tensor)
    return packed


class DecodeBatcher:
    def __init__(self, small, large, max_batch=4, wait_ms=2):
        if max_batch < 1 or wait_ms < 0:
            raise ValueError('Invalid decode batch configuration')
        self.models = {'small': small, 'large': large}
        self.max_batch, self.wait_seconds = max_batch, wait_ms / 1000
        self.queue = queue.Queue()
        self.stopping = False
        self.metrics = {'forward_calls': 0, 'forward_rows': 0, 'batched_calls': 0,
                        'max_batch_seen': 0, 'prefill_calls': 0, 'oom_backoffs': 0}
        self.capacity = {}
        self.telemetry_lock = threading.Lock()
        self.telemetry_groups = {}
        self.thread = threading.Thread(target=self._run, name='gpu-decode-batcher', daemon=True)
        self.thread.start()

    def forward(self, kind, ids, cache=None):
        if self.stopping:
            raise RuntimeError('Batcher closed')
        request = Request(kind, ids, cache, Future(), time.monotonic())
        self.queue.put(request)
        return request.result.result()

    @staticmethod
    def compatible(first, other):
        return (first.kind == other.kind and first.ids.shape == (1, 1)
                and other.ids.shape == (1, 1) and shareable_cache(first.cache)
                and shareable_cache(other.cache))

    @torch.inference_mode()
    def _execute(self, requests):
        started = time.monotonic()
        lengths = [r.cache.get_seq_length() if r.cache is not None else 0 for r in requests]
        outputs = self._execute_raw(requests)
        # Only successful forwards contribute; failed OOM probes stay in the
        # existing attempt counters. Host wall time includes packing/copy launch,
        # and deliberately does not synchronize CUDA on every token.
        key = (requests[0].kind, 'prefill' if requests[0].cache is None else 'decode',
               max(lengths) // 1024, len(requests))
        with self.telemetry_lock:
            group = self.telemetry_groups.setdefault(key, dict(calls=0, rows=0,
                host_wall_seconds=0., queue_wait_seconds=0., kv_slots=0, padded_kv_slots=0))
            group['calls'] += 1
            group['rows'] += len(requests)
            group['host_wall_seconds'] += time.monotonic() - started
            group['queue_wait_seconds'] += sum(max(0., started-r.queued_at) for r in requests if r.queued_at)
            group['kv_slots'] += sum(lengths)
            group['padded_kv_slots'] += max(lengths)*len(requests)
        return outputs

    def telemetry_snapshot(self):
        with self.telemetry_lock:
            groups = [dict(model=k[0], operation=k[1], context_bucket_1024=k[2], batch=k[3], **v)
                      for k, v in self.telemetry_groups.items()]
        return {'successful_forwards': groups, 'attempt_counters': dict(self.metrics),
                'queue_depth': self.queue.qsize()}

    @torch.inference_mode()
    def _execute_raw(self, requests):
        model = self.models[requests[0].kind]
        hidden = requests[0].kind == 'small'
        self.metrics['forward_calls'] += 1
        self.metrics['forward_rows'] += len(requests)
        self.metrics['max_batch_seen'] = max(self.metrics['max_batch_seen'], len(requests))
        if len(requests) == 1:
            r = requests[0]
            self.metrics['prefill_calls'] += int(r.cache is None)
            return [model(r.ids, past_key_values=r.cache, use_cache=True,
                          output_hidden_states=hidden, logits_to_keep=1)]
        self.metrics['batched_calls'] += 1
        lengths = [r.cache.get_seq_length() for r in requests]
        maximum = max(lengths)
        merged = fork_cache(requests[0].cache)
        for index, layer in enumerate(merged.layers):
            layer.keys = pack_kv_rows([r.cache.layers[index].keys for r in requests], lengths, maximum)
            layer.values = pack_kv_rows([r.cache.layers[index].values for r in requests], lengths, maximum)
        ids = torch.cat([r.ids for r in requests], dim=0)
        positions = torch.tensor(lengths, device=ids.device)[:, None]
        slots = torch.arange(maximum + 1, device=ids.device)[None]
        mask = (slots >= (maximum - positions)).long()
        output = model(ids, past_key_values=merged, attention_mask=mask, position_ids=positions,
                       use_cache=True, output_hidden_states=hidden, logits_to_keep=1)
        results = []
        for row, (request, length) in enumerate(zip(requests, lengths)):
            cache = fork_cache(request.cache)
            for index, layer in enumerate(cache.layers):
                # Own storage avoids pinning the entire padded batch in one cursor.
                layer.keys = output.past_key_values.layers[index].keys[row:row+1, :, maximum-length:, :].clone()
                layer.values = output.past_key_values.layers[index].values[row:row+1, :, maximum-length:, :].clone()
            states = (output.hidden_states[-1][row:row+1].clone(),) if hidden else None
            results.append(SimpleNamespace(past_key_values=cache, logits=output.logits[row:row+1].clone(),
                                           hidden_states=states))
        return results

    def _run(self):
        configure_sdpa()
        pending = deque()
        while True:
            if not pending:
                item = self.queue.get()
                if item is None:
                    return
                pending.append(item)
            first = pending.popleft()
            requests = [first]
            deadline = time.monotonic() + self.wait_seconds
            # Check old unmatched requests before waiting for new arrivals.
            for _ in range(len(pending)):
                item = pending.popleft()
                if len(requests) < self.max_batch and self.compatible(first, item):
                    requests.append(item)
                else:
                    pending.append(item)
            while len(requests) < self.max_batch and first.cache is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = self.queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is None:
                    self.queue.put(None)
                    break
                if self.compatible(first, item):
                    requests.append(item)
                else:
                    pending.append(item)
            try:
                outputs = self._execute_fitting(requests)
            except BaseException as exc:
                exc.add_note('Decode requests: ' + str([
                    {'model': r.kind, 'ids_shape': tuple(r.ids.shape),
                     'prefix_length': r.cache.get_seq_length() if r.cache is not None else 0}
                    for r in requests]))
                for request in requests:
                    request.result.set_exception(exc)
            else:
                for request, output in zip(requests, outputs):
                    request.result.set_result(output)
            # Do not retain the preceding batch's full KV tensors while idle,
            # or while constructing the following (potentially long) batch.
            requests.clear()
            first = request = output = outputs = item = None

    def _execute_fitting(self, requests):
        # Actual forwards are the capacity probe. Failed merged forwards never
        # mutate the original cursors' caches, so retrying is safe. Remember a
        # measured cap by model/context bucket, and re-probe for longer contexts.
        if len(requests) == 1 or requests[0].ids.device.type != 'cuda':
            return self._execute(requests)
        bucket = max(r.cache.get_seq_length() for r in requests) // 1024
        key = (requests[0].kind, bucket)
        count = min(len(requests), self.capacity.get(key, self.max_batch))
        while True:
            failed = False
            try:
                outputs = self._execute(requests[:count])
            except torch.cuda.OutOfMemoryError:
                if count == 1:
                    raise
                failed = True
            if not failed:
                break
            # Exception traceback must be released before freeing cached blocks.
            torch.cuda.empty_cache()
            self.metrics['oom_backoffs'] += 1
            count -= 1
            self.capacity[key] = count
        if count < len(requests):
            outputs.extend(self._execute_fitting(requests[count:]))
        return outputs

    def close(self):
        self.stopping = True
        self.queue.put(None)
        self.thread.join()
