import asyncio
import json
import os
from pathlib import Path
import sys
import time
import types

from llmgo.training import rollout_watchdog as watchdog


def test_streaming_progress_and_completed_requests(tmp_path, monkeypatch):
    class Engine:
        async def generate(self):
            yield 'token'
            yield 'done'

    monkeypatch.setenv('LLMGO_ROLLOUT_PROGRESS', str(tmp_path))
    monkeypatch.setitem(sys.modules, 'vllm.v1.engine.async_llm', types.SimpleNamespace(AsyncLLM=Engine))
    watchdog.install_engine_progress()

    async def consume():
        return [value async for value in Engine().generate()]

    assert asyncio.run(consume()) == ['token', 'done']
    row = json.loads((tmp_path/f'{os.getpid()}.json').read_text())
    assert (row['pending'], row['completed'], row['outputs']) == (0, 1, 2)
    assert watchdog.stalled_replicas(tmp_path, time.time()+10000, 900) == []
    row.update(pending=1, last_progress=100)
    watchdog.write_receipt(tmp_path/'stalled.json', row)
    assert len(watchdog.stalled_replicas(tmp_path, 1001, 900)) == 1


def test_stall_restarts_real_child_and_preserves_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path/'checkpoint'
    checkpoint.write_text('optimizer state')
    script = tmp_path/'child.py'
    script.write_text('''import json, os, time
from pathlib import Path
folder = Path(os.environ['LLMGO_ROLLOUT_PROGRESS'])
folder.mkdir()
(folder/'1.json').write_text(json.dumps({'pending': 1, 'last_progress': 0}))
time.sleep(60)
''')
    real_sleep = time.sleep
    monkeypatch.setattr(watchdog.time, 'sleep', lambda seconds: real_sleep(min(seconds, .05)))
    with (tmp_path/'log').open('w') as log:
        try:
            watchdog.run_with_recovery([sys.executable, str(script)], output=tmp_path,
                                       env=os.environ.copy(), cwd=tmp_path, log=log,
                                       timeout=.1, retries=1)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Expected bounded recovery failure')
    assert len(list((tmp_path/'rollout-recovery').glob('*/stall.json'))) == 2
    assert checkpoint.read_text() == 'optimizer state'
