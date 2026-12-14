"""Largest-first dynamic claims with process-lifetime locks and durable completion."""
import fcntl
import json
from pathlib import Path
from contextlib import contextmanager
from tools.canary.release_io import atomic_json,object_sha


@contextmanager
def claim(root, task):
    """Never reclaim live work by timeout; OS releases the lock on worker death."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    key=object_sha(task);done=root/(key+'.json')
    with (root/(key+'.lock')).open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield None;return
        if done.exists():
            if json.loads(done.read_text())!=dict(status='complete',task=task):raise ValueError('Queue receipt changed')
            yield None;return
        yield lambda:atomic_json(done,dict(status='complete',task=task))


def complete(root,tasks):
    return all((Path(root)/(object_sha(task)+'.json')).exists() and
               json.loads((Path(root)/(object_sha(task)+'.json')).read_text())==dict(status='complete',task=task)
               for task in tasks)
