"""Deterministic token-round scheduler for synchronous generation functions.

Workers perform policy logic, but every GPU forward is dispatched centrally.
A wave waits until every live worker has requested a forward or reached the
token boundary. Refill happens only at the end of a complete token round.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import threading


V1_EXECUTION = 'packed_flash_fixed_slots_v1'
FIXED_EXECUTION = 'packed_flash_fixed_slots_v2'
LEGACY_EXECUTION = 'legacy_dynamic_sdpa'


def execution_for(plan):
    mode = plan.get('inference_execution', FIXED_EXECUTION)
    if mode not in (FIXED_EXECUTION, V1_EXECUTION, LEGACY_EXECUTION):
        raise ValueError(f'Unknown inference execution: {mode}')
    return dict(mode=mode, slots=plan['inference_batch'],
                refill='round_boundary_ascending_slot' if mode != LEGACY_EXECUTION else 'thread_arrival',
                model_order=['large', 'small'] if mode == FIXED_EXECUTION else ['small', 'large'],
                partial_resume='replay_full_order' if mode != LEGACY_EXECUTION else 'skip_completed')


@dataclass
class Forward:
    kind: str
    ids: object
    cache: object
    result: Future


class FixedSlotBroker:
    def __init__(self, execute, slots, *, is_decode=None, event_limit=128, defer_small_for_large=False):
        if slots < 1: raise ValueError('Need at least one fixed slot')
        self.execute = execute
        self.max_batch = slots
        self.is_decode = is_decode or (lambda r: r.cache is not None and tuple(r.ids.shape) == (1, 1))
        self.condition = threading.Condition()
        self.local = threading.local()
        self.running = False
        self.aborted = False
        self.slots = {}
        self.metrics = dict(forward_calls=0, forward_rows=0, batched_calls=0,
                            max_batch_seen=0, prefill_calls=0, oom_backoffs=0)
        self.event_limit = event_limit
        self.events = []
        self.digest = hashlib.sha256()
        self.round = 0
        self.defer_small_for_large = defer_small_for_large

    def event(self, **record):
        self.digest.update(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()+b'\n')
        if len(self.events) < self.event_limit: self.events.append(record)

    def _submit(self, state, request=None):
        slot = self.local.slot
        future = Future()
        with self.condition:
            if self.aborted: raise RuntimeError('Fixed-slot run aborted')
            item = self.slots[slot]
            if item['state'] != 'running': raise RuntimeError('Duplicate worker request')
            item.update(state=state, request=request, future=future)
            self.condition.notify_all()
        return future.result()

    def forward(self, kind, ids, cache=None):
        if kind not in ('small', 'large'): raise ValueError(kind)
        request = Forward(kind, ids, cache, Future())
        if not hasattr(self.local, 'slot'):
            if self.running: raise RuntimeError('Forward outside the scheduled workers')
            return self.execute([request])[0]
        return self._submit('request', request)

    def token_boundary(self):
        if hasattr(self.local, 'slot'): self._submit('boundary')

    def _worker(self, slot, row, function):
        self.local.slot = slot
        try:
            result = function(row)
            with self.condition:
                self.slots[slot].update(state='done', result=result)
                self.condition.notify_all()
        except BaseException as exc:
            with self.condition:
                self.slots[slot].update(state='failed', error=exc)
                self.condition.notify_all()
        finally:
            del self.local.slot

    def _abort(self):
        with self.condition:
            self.aborted = True
            for item in self.slots.values():
                f = item.get('future')
                if f is not None and not f.done(): f.set_exception(RuntimeError('Fixed-slot run aborted'))
            self.condition.notify_all()

    def parallel(self, rows, function, batch):
        if batch != self.max_batch or self.running:
            raise ValueError('Fixed slot count changed or nested run')
        rows = list(rows)
        self.running = True; self.aborted = False; self.slots = {}; self.round = 0
        self.events = []; self.digest = hashlib.sha256()
        self.event(type='start', slots=batch, ids=[r['id'] for r in rows])
        pool = ThreadPoolExecutor(batch)
        next_row = 0
        def refill():
            nonlocal next_row
            assigned = False
            for slot in range(batch):
                if slot not in self.slots and next_row < len(rows):
                    row = rows[next_row]; next_row += 1
                    self.slots[slot] = dict(state='running', row=row, assigned_round=self.round)
                    self.event(type='assign', round=self.round, slot=slot, id=row['id'])
                    pool.submit(self._worker, slot, row, function)
                    assigned = True
            return assigned
        try:
            refill()
            while self.slots:
                with self.condition:
                    self.condition.wait_for(lambda: any(s['state']=='failed' for s in self.slots.values())
                        or all(s['state']!='running' for s in self.slots.values()))
                    for item in self.slots.values():
                        if item['state']=='failed': raise item['error']
                    requested = [(i,s['request']) for i,s in sorted(self.slots.items()) if s['state']=='request']
                if requested:
                    # Routed cursors request LLM first when needed, then SLM
                    # for the next observation. Keep early SLM requests parked
                    # until the LLM cursors also reach SLM. All live workers
                    # still rendezvous before choosing each deterministic wave.
                    if self.defer_small_for_large and any(r.kind=='large' for _,r in requested):
                        requested = [(i,r) for i,r in requested if r.kind=='large']
                    # All requests in this wave are known before any GPU call.
                    responses = []
                    for kind in ('small', 'large'):
                        selected = [(i,r) for i,r in requested if r.kind==kind]
                        decode = [(i,r) for i,r in selected if self.is_decode(r)]
                        singles = [(i,r) for i,r in selected if not self.is_decode(r)]
                        groups = [[x] for x in singles] + ([decode] if decode else [])
                        for group in groups:
                            indices, requests = zip(*group)
                            self.event(type='forward', round=self.round, kind=kind, slots=list(indices),
                                lengths=[r.cache.get_seq_length() if r.cache is not None else 0 for r in requests],
                                input_lengths=[r.ids.shape[-1] for r in requests])
                            values = self.execute(list(requests))
                            if len(values)!=len(group): raise ValueError('Wrong output batch size')
                            responses.extend(zip(indices, values))
                    # No worker starts the next GPU wave before this wave finishes.
                    with self.condition:
                        for slot,value in responses:
                            item=self.slots[slot];item['state']='running';item['future'].set_result(value)
                    continue
                # Everyone has completed a token round (or initial prefill).
                completed=[]
                for slot,item in sorted(self.slots.items()):
                    if item['state']=='done':
                        value=item['result']
                        self.event(type='complete', round=self.round, slot=slot, id=item['row']['id'])
                        if isinstance(value,dict):
                            value['fixed_slot'] = dict(slot=slot,assigned_round=item['assigned_round'],completed_round=self.round)
                        completed.append((slot,value))
                for slot,_ in completed:del self.slots[slot]
                refilled = refill()
                for _,value in completed:yield value
                # A newly launched worker can already be waiting on a forward
                # when the consumer resumes after a yielded result. Re-enter
                # the wave dispatcher whenever slots were refilled, regardless
                # of how quickly those workers reached request/boundary/done.
                if refilled:continue
                if self.slots:
                    self.event(type='round', round=self.round,slots=sorted(self.slots))
                    self.round += 1
                    with self.condition:
                        for item in self.slots.values():
                            if item['state']!='boundary':raise RuntimeError('Invalid token barrier state')
                            item['state']='running';item['future'].set_result(None)
            self.metrics['schedule_sha256']=self.digest.hexdigest()
            self.metrics['token_rounds']=self.round
            self.metrics['schedule_events_preview']=self.events
        finally:
            self._abort();pool.shutdown(wait=True,cancel_futures=True);self.slots={};self.running=False

    def close(self):
        if self.running: raise RuntimeError('Close only after consuming or closing the run iterator')


def packed_fixed_broker(small, large, slots, *, packed_cache_views=False, defer_small_for_large=False):
    from .varlen_decode import PackedFlashDecodeBatcher
    from .hf_env import shareable_cache
    for model in (small,large):
        if model.config._attn_implementation!='flash_attention_2':
            raise ValueError('Fixed packed decode requires native FA2 prefill/catch-up')
    executor=object.__new__(PackedFlashDecodeBatcher)
    executor.models={'small':small,'large':large}
    executor.packed_cache_views=packed_cache_views
    broker=FixedSlotBroker(executor._execute_raw,slots,
        is_decode=lambda r:tuple(r.ids.shape)==(1,1) and shareable_cache(r.cache),
        defer_small_for_large=defer_small_for_large)
    executor.metrics=broker.metrics
    return broker
