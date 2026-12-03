"""Real CLI error envelopes, durable intents and controller continuation."""
import json
import subprocess

import pytest

from llmgo.remote.cctl import CctlExecutor, SubmissionNotSent, SubmissionUncertain, pool_lookup_stream_error
from llmgo.rsi.contracts import read_json
from llmgo.rsi.controller import Controller
from llmgo.rsi.memory import MemoryStore


def failure(message):
    return json.dumps({'error': {'code': 'internal_error', 'message': message}, 'ok': False})


PREFLIGHT = 'lookup resource pool: read response: stream error: stream ID 1; INTERNAL_ERROR; received from peer'


@pytest.mark.parametrize('message,expected', [
    (PREFLIGHT, True),
    ('create task: stream error: INTERNAL_ERROR; received from peer', False),
    ('lookup resource pool: permission denied', False),
    ('stream error: INTERNAL_ERROR; received from peer', False),
])
def test_only_cli_pre_create_pool_stream_error_is_retryable(message, expected):
    assert pool_lookup_stream_error(failure(message)) is expected
    assert pool_lookup_stream_error('not JSON') is False


@pytest.mark.parametrize('found_existing', [False, True])
def test_failed_pool_lookup_is_reconciled_before_retry(tmp_path, monkeypatch, found_existing):
    calls = []; creates = 0
    def runner(argv, **kwargs):
        nonlocal creates
        calls.append(argv)
        if argv[1:3] == ['pool', 'list']:
            result = [{'name': 'model-autosft'}]
        elif argv[1:3] == ['job', 'list']:
            assert argv[argv.index('--entry')+1] == str(tmp_path/'manifest.json')
            result = {'tasks': ([{'id': 44, 'description': 'same', 'status': 'Queued'}]
                                if found_existing else []), 'total': int(found_existing)}
        else:
            assert argv[1:3] == ['job', 'create']; creates += 1
            if creates == 1:
                return subprocess.CompletedProcess(argv, 1, '', failure(PREFLIGHT))
            result = {'id': 44, 'status': 'Queued'}
        return subprocess.CompletedProcess(argv, 0, json.dumps(result), '')
    transport = CctlExecutor({'cctl_bin': 'cctl', 'project': 'rsi', 'resource_pool': 'model-autosft',
                              'priority': 'NORMAL'}, MemoryStore(tmp_path/'memory'), runner)
    monkeypatch.setattr(transport, 'request', lambda path: (['job', 'create', '--priority', 'NORMAL'], 'same'))
    path = tmp_path/'manifest.json'
    with pytest.raises(SubmissionNotSent):
        transport.submit(path)
    assert read_json(path.with_name('submission.json'))['status'] == 'NOT_SUBMITTED'
    assert transport.submit(path)['task_id'] == 44
    assert creates == (1 if found_existing else 2)
    assert transport.submit(path)['task_id'] == 44
    assert creates == (1 if found_existing else 2)


def test_generic_create_stream_error_does_not_allow_a_second_create(tmp_path, monkeypatch):
    creates = 0
    def runner(argv, **kwargs):
        nonlocal creates
        if argv[1:3] == ['pool', 'list']:
            result = [{'name': 'model-autosft'}]
        elif argv[1:3] == ['job', 'list']:
            result = {'tasks': [], 'total': 0}
        else:
            creates += 1
            return subprocess.CompletedProcess(argv, 1, '', failure('create task: stream error: INTERNAL_ERROR; received from peer'))
        return subprocess.CompletedProcess(argv, 0, json.dumps(result), '')
    transport = CctlExecutor({'cctl_bin': 'cctl', 'project': 'rsi', 'resource_pool': 'model-autosft',
                              'priority': 'NORMAL'}, MemoryStore(tmp_path/'memory'), runner)
    monkeypatch.setattr(transport, 'request', lambda path: (['job', 'create'], 'same'))
    path = tmp_path/'manifest.json'
    with pytest.raises(SubmissionUncertain):transport.submit(path)
    with pytest.raises(SubmissionUncertain):transport.submit(path)
    assert creates == 1 and read_json(path.with_name('submission.json'))['status'] == 'UNKNOWN'


def test_controller_stays_alive_when_executor_is_reconciling(tmp_path, monkeypatch):
    site = {'user_root': str(tmp_path), 'repo': str(tmp_path/'repo'),
            'campaign_root': str(tmp_path/'campaigns'), 'worktree_root': str(tmp_path/'workspaces'),
            'base_model': str(tmp_path/'model'), 'engine': 'fixture', 'gpu_count': 1}
    (tmp_path/'repo').mkdir()
    controller = Controller.create(site, 'keep-control')
    monkeypatch.setattr(controller, 'step', lambda: {'status': 'submission_uncertain'})
    sleeps = []
    monkeypatch.setattr('llmgo.rsi.controller.time.sleep', sleeps.append)
    result = controller.run(max_steps=2, poll_seconds=60)
    assert result['status'] == 'step_limit' and sleeps == [60, 60]


@pytest.mark.parametrize('listing', [{'total': 0}, {'tasks': [], 'total': 1}])
def test_incomplete_listing_cannot_authorize_retry(tmp_path, listing):
    path = tmp_path/'submission.json';path.write_text(json.dumps({'description': 'same', 'status': 'NOT_SUBMITTED'}))
    def runner(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, json.dumps(listing), '')
    transport = CctlExecutor({'cctl_bin': 'cctl', 'project': 'rsi'}, MemoryStore(tmp_path/'memory'), runner)
    with pytest.raises(SubmissionUncertain):transport.reconcile(path, allow_empty=True)
