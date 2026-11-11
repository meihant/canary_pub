"""Serial collection/DDP updates using persistent, explicitly isolated GPU workers."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import uuid

from scripts.run_comb_jellies_online import write_identical
from comb_jellies.decoding import add_sampling_args, sampling_kwargs, validate_sampling


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker_command(code, a, rank, mailbox, rendezvous):
    command = ['srun', '--exclusive', '--exact', '--nodes=1', '--ntasks=1',
            '--cpus-per-task=8', '--gpus-per-node=1', '--gpus-per-task=1', '--mem=80G',
            'bash', str(code / 'scripts/comb_jellies_gpu_job.sh'), 'persistent',
            '--rank', str(rank), '--world-size', str(a.workers), '--rendezvous', rendezvous,
            '--mailbox', str(mailbox), '--run', str(a.run),
            '--max-new-tokens', str(a.max_new_tokens), '--search-horizon', str(a.search_horizon),
            '--inference-batch', str(a.inference_batch), '--temperature', str(getattr(a, 'temperature', 1.))]
    for name, value in sampling_kwargs(a).items():
        if value is not None:
            command.extend(['--' + name.replace('_', '-'), str(value)])
    return command


class Workers:
    def __init__(self, a, code):
        self.processes, self.handles, self.mailboxes = [], [], []
        self.sequence = 0
        runtime = a.run / 'runtime' / f'{os.environ.get("SLURM_JOB_ID", "local")}-{uuid.uuid4().hex[:8]}'
        with socket.socket() as sock:
            sock.bind(('', 0))
            port = sock.getsockname()[1]
        rendezvous = f'tcp://{socket.gethostname()}:{port}'
        try:
            for rank in range(a.workers):
                mailbox = runtime / f'rank-{rank:03d}'
                mailbox.mkdir(parents=True)
                self.mailboxes.append(mailbox)
                out, err = (mailbox / 'worker.out').open('a'), (mailbox / 'worker.err').open('a')
                self.handles.extend([out, err])
                env = dict(os.environ, COMB_JELLIES_CODE_ROOT=str(code), OMP_NUM_THREADS='2',
                           COMB_JELLIES_WORKER_ID=f'{rank}-{runtime.name[-8:]}',
                           NCCL_P2P_DISABLE='1', NCCL_SHM_DISABLE='1', NCCL_CUMEM_ENABLE='0',
                           NCCL_NVLS_ENABLE='0', NCCL_IB_DISABLE='1', NCCL_DEBUG='WARN')
                self.processes.append(subprocess.Popen(worker_command(code, a, rank, mailbox, rendezvous),
                                                      stdout=out, stderr=err, env=env))
            self.ready = self.wait_files('ready.json', timeout=1200)
            atomic_json(runtime / 'workers.json', self.ready)
            print(json.dumps({'phase': 'persistent_workers_ready', 'runtime': str(runtime),
                              'workers': self.ready}), flush=True)
        except BaseException:
            self.close()
            raise

    def wait_files(self, name, timeout=47*3600):
        start, last_log = time.monotonic(), time.monotonic()
        while True:
            paths = [mailbox / name for mailbox in self.mailboxes]
            for path in paths:
                if path.exists():
                    row = json.loads(path.read_text())
                    if row.get('ok') is False:
                        raise RuntimeError(f'Worker failed: {path}\n{row["error"]}')
            if all(path.exists() for path in paths):
                return [json.loads(path.read_text()) for path in paths]
            statuses = [proc.poll() for proc in self.processes]
            if any(status is not None for status in statuses):
                raise RuntimeError(f'Worker exited before {name}: {statuses}; logs: {self.mailboxes}')
            now = time.monotonic()
            if now - start > timeout:
                raise TimeoutError(f'Waiting for {name}')
            if now - last_log > 300:
                print(json.dumps({'phase': 'waiting_workers', 'request': name,
                                  'seconds': round(now-start),
                                  'completed': sum(path.exists() for path in paths)}), flush=True)
                last_log = now
            time.sleep(1)

    def phase(self, commands):
        index = self.sequence
        for mailbox, command in zip(self.mailboxes, commands):
            atomic_json(mailbox / f'command-{index:05d}.json', command)
        result = self.wait_files(f'result-{index:05d}.json')
        self.sequence += 1
        return result

    def close(self):
        for proc in self.processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in self.processes:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
        for handle in self.handles:
            handle.close()


def run(a, code):
    a.data, a.run = a.data.resolve(), a.run.resolve()
    decoding = sampling_kwargs(a)
    action_temperature = getattr(a, 'temperature', 1.)
    if not math.isfinite(action_temperature) or action_temperature < 0:
        raise ValueError('Invalid MCTS action temperature')
    validate_sampling(decoding['token_temperature'], decoding['token_top_p'], decoding['token_top_k'])
    if decoding['context_window'] is not None and decoding['context_window'] < 1:
        raise ValueError('Context window must be positive')
    if min(a.workers, a.batch_questions, a.simulations, a.search_horizon,
           a.max_new_tokens, a.inference_batch) < 1 or a.global_batch_size < 0:
        raise ValueError('All numeric settings must be positive')
    rows = [json.loads(line) for line in a.data.read_text().splitlines()]
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Empty/duplicate input')
    schedule = {'engine': 'persistent_serial_ddp_v1', 'pipeline': False, 'max_sampling_version_lag': 0,
                'reward_llm_scope': 'first_search_horizon_generated_tokens',
                'cost_k': 100.0, 'cost_lambda': 0.5,
                'tail_policy': 'slm_sample_once_cached' if decoding['token_temperature'] > 0 else 'slm_greedy',
                'batch_questions': a.batch_questions, 'workers': a.workers, 'simulations': a.simulations,
                'search_horizon': a.search_horizon, 'max_new_tokens': a.max_new_tokens,
                'inference_batch': a.inference_batch, 'global_batch_size': a.global_batch_size,
                'data_sha256': digest(a.data)}
    if action_temperature != 1.:
        schedule['action_temperature'] = action_temperature
    if decoding.get('task') == 'gsm8k':
        from comb_jellies.task_contract import grading_policy
        schedule['task'] = 'gsm8k'
        schedule['grading'] = grading_policy('gsm8k')
        schedule['action_temperature'] = action_temperature
    if decoding['token_temperature'] > 0 or decoding['context_window'] is not None:
        schedule['token_decoding'] = decoding
        schedule['proposal_policy'] = 'sample_once_per_exact_prefix_and_model_v1'
    write_identical(a.run / 'schedule.json', json.dumps(schedule, indent=2)+'\n')
    batches = [rows[i:i+a.batch_questions] for i in range(0, len(rows), a.batch_questions)]
    folders = [a.run / 'batches' / f'batch-{i:03d}' for i in range(len(batches))]
    missing = False
    for folder in folders:
        exists = (folder / 'policy_value.pt').exists()
        if exists and missing:
            raise ValueError('Noncontiguous completed batches')
        missing |= not exists
    workers = None
    parent = a.run / 'initial_network.pt'
    metrics = []
    try:
        for index, (batch, folder) in enumerate(zip(batches, folders)):
            write_identical(folder / 'questions.jsonl', ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in batch))
            output = folder / 'policy_value.pt'
            if not parent.exists() and index == 0:
                workers = Workers(a, code)
            sampling = {'batch': index, 'checkpoint': str(parent), 'checkpoint_sha256': digest(parent),
                        'sampling_version': index, 'learner_input_version': index, 'learner_output_version': index+1}
            write_identical(folder / 'sampling.json', json.dumps(sampling, indent=2)+'\n')
            if output.exists():
                previous = json.loads(output.with_suffix('.metrics.json').read_text())
                if (previous['questions_sha256'] != digest(folder / 'questions.jsonl')
                        or previous['parent_checkpoint'] != str(parent) or previous['sampling'] != sampling):
                    raise ValueError('Completed batch provenance differs')
                metrics.append(previous['metrics']); parent = output
                continue
            if workers is None:
                workers = Workers(a, code)
            started = time.monotonic()
            commands = []
            for rank in range(a.workers):
                data = folder / f'questions-{rank:03d}.jsonl'
                write_identical(data, ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in batch[rank::a.workers]))
                commands.append({'operation': 'collect', 'batch': index, 'data': str(data),
                    'output': str(folder / 'selfplay' / f'shard-{rank:03d}'), 'checkpoint': str(parent),
                    'simulations': a.simulations, 'seed': 42+index*a.batch_questions+rank*100000})
            print(json.dumps({'phase': 'batch_search', 'batch': index, 'questions': len(batch),
                              'sampling_checkpoint': str(parent)}), flush=True)
            collection = workers.phase(commands)
            if sum(r['result']['episodes'] for r in collection) != len(batch):
                raise AssertionError('Incomplete collected batch')
            print(json.dumps({'phase': 'batch_train', 'batch': index, 'gpu_ranks': a.workers}), flush=True)
            command = {'operation': 'train', 'folder': str(folder), 'checkpoint': str(parent),
                       'output': str(output), 'global_batch_size': a.global_batch_size, 'seed': 42+index}
            trained = workers.phase([command]*a.workers)
            for rank in range(a.workers):
                if collection[rank]['pid'] != workers.ready[rank]['pid'] or trained[rank]['pid'] != workers.ready[rank]['pid']:
                    raise AssertionError('Worker changed process between phases')
            atomic_json(folder / 'phases.json', {'collect': collection, 'train': trained,
                                               'seconds': time.monotonic()-started})
            previous = json.loads(output.with_suffix('.metrics.json').read_text())
            metrics.append(previous['metrics']); parent = output
            print(json.dumps({'phase': 'batch_complete', 'batch': index,
                'questions_so_far': sum(m['questions'] for m in metrics),
                'seconds': time.monotonic()-started, 'checkpoint': str(output)}), flush=True)
        if workers is not None:
            workers.phase([{'operation': 'stop'}]*a.workers)
            for process in workers.processes:
                if process.wait(timeout=60) != 0:
                    raise RuntimeError('Worker failed during shutdown')
    finally:
        if workers is not None:
            workers.close()
    for suffix in ('.pt', '.metrics.json'):
        target = a.run / ('policy_value'+suffix)
        tmp = target.with_suffix(target.suffix+'.tmp')
        shutil.copy2(parent.with_suffix(suffix), tmp); tmp.replace(target)
    summary = {**schedule, 'questions': len(rows), 'batches': len(batches), 'epochs_per_batch': 1,
               'all_training_states_used': True, 'persistent_models': True,
               'states_seen': sum(m['states_seen'] for m in metrics),
               'updates': sum(m['steps'] for m in metrics), 'batch_metrics': metrics}
    atomic_json(a.run / 'online_training_summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--batch-questions', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--simulations', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=32768)
    p.add_argument('--search-horizon', type=int, default=512)
    p.add_argument('--inference-batch', type=int, default=16)
    p.add_argument('--temperature', type=float, default=1., help='MCTS played-action temperature')
    p.add_argument('--global-batch-size', type=int, default=0,
                   help='0 probes the largest local forward/backward batch that fits')
    add_sampling_args(p)
    run(p.parse_args(), Path.cwd())


if __name__ == '__main__':
    main()
