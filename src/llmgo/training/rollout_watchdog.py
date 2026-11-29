"""Record engine output and restart a stalled native training attempt."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def write_receipt(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value))
    temp.replace(path)


def install_engine_progress():
    from vllm.v1.engine.async_llm import AsyncLLM
    original = AsyncLLM.generate
    if getattr(original, '_llmgo_progress', False):
        return
    state = {'pid': os.getpid(), 'pending': 0, 'completed': 0, 'outputs': 0,
             'last_progress': time.time()}
    path = Path(os.environ['LLMGO_ROLLOUT_PROGRESS'])/f'{os.getpid()}.json'
    last_write = 0.

    async def generate(self, *args, **kwargs):
        nonlocal last_write
        if state['pending'] == 0:
            state['last_progress'] = time.time()
        state['pending'] += 1
        write_receipt(path, state)
        try:
            async for output in original(self, *args, **kwargs):
                state['last_progress'] = time.time()
                state['outputs'] += 1
                if time.time()-last_write >= 10:
                    write_receipt(path, state)
                    last_write = time.time()
                yield output
            state['completed'] += 1
        finally:
            state['pending'] -= 1
            write_receipt(path, state)

    generate._llmgo_progress = True
    AsyncLLM.generate = generate


def stalled_replicas(folder, now, timeout):
    stalled = []
    for path in Path(folder).glob('*.json'):
        row = json.loads(path.read_text())
        if row['pending'] and now-row['last_progress'] >= timeout:
            stalled.append(row)
    return stalled


def stop_tree(process):
    # Ray starts separate process groups. Capture only this child's descendants.
    parents = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            tail = path.read_text().rsplit(')', 1)[1].split()
            parents[int(path.parent.name)] = int(tail[1])
        except (OSError, ValueError, IndexError):
            continue
    owned = {process.pid}
    while True:
        children = {pid for pid, parent in parents.items() if parent in owned}
        if children <= owned:
            break
        owned.update(children)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in sorted(owned, reverse=True):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(5)
    process.wait()


def run_with_recovery(argv, *, output, env, cwd, log, timeout=900, retries=2):
    output = Path(output)
    for attempt in range(retries+1):
        folder = output/'rollout-recovery'/f'attempt-{time.time_ns()}'
        folder.mkdir(parents=True)
        child_env = dict(env, LLMGO_ROLLOUT_PROGRESS=str(folder/'replicas'))
        process = subprocess.Popen(argv, cwd=cwd, env=child_env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                stalled = stalled_replicas(folder/'replicas', time.time(), timeout)
                if stalled:
                    write_receipt(folder/'stall.json', {'time': time.time(), 'attempt': attempt,
                                  'replicas': stalled, 'action': 'restart_from_native_checkpoint'})
                    stop_tree(process)
                    break
                time.sleep(10)
            else:
                return process.returncode
        except BaseException:
            stop_tree(process)
            raise
        if attempt == retries:
            raise RuntimeError('Rollout remained stalled after two native-checkpoint retries')
    raise AssertionError('Unreachable recovery state')
