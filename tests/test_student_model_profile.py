from pathlib import Path

import pytest

from llmgo.rsi.clean_start import DOCS, POOL, prepare
from llmgo.rsi.contracts import atomic_json, protocol, read_json, validate_protocol
from llmgo.rsi.ladder import opponent


def test_clean_source_uses_selected_student_and_full_feedback(tmp_path):
    repo = tmp_path/'repo'
    for name in ('src', 'scripts', 'tests', '.agents', 'docs', 'configs/grpo'):
        (repo/name).mkdir(parents=True)
    atomic_json(repo/'configs/grpo/default.json', {'model_path':'old', 'train_file':None})
    for name in DOCS:
        (repo/'docs'/name).write_text('Qwen3.5-4B documentation')
    pool = repo/POOL
    pool.mkdir(parents=True)
    for name in ('train.parquet', 'index.parquet', 'stats.json', 'invalid.jsonl'):
        (pool/name).write_text('fixture')
    atomic_json(pool/'manifest.json', {'source':{}, 'heldouts':[]})
    atomic_json(pool/'verification.json', {'status':'passed'})
    student = repo/'assets/models/Qwen3-8B'
    student.mkdir(parents=True)
    site = tmp_path/'site.json'
    atomic_json(site, {'base_model':str(student), 'meta_model':'deepseek-v4.1-flash',
                      'meta_execution':'api', 'feedback_mode':'full'})
    target = tmp_path/'fresh'
    prepare(repo, target, site)
    assert (target/'assets/models/Qwen3-8B').resolve() == student
    assert not (target/'assets/models/Qwen3.5-4B').exists()
    assert read_json(target/'configs/grpo/default.json')['model_path'] == str(student)
    assert 'Start from assets/models/Qwen3-8B.' in (target/'README.md').read_text()
    assert 'deepseek-v4.1-flash with thinking through api' in (target/'README.md').read_text()
    assert 'Read all moves of losing games' in (target/'README.md').read_text()
    assert not (target/'assets/datasets/chess-r1').exists()
    assert read_json(target/'configs/rsi/site.research.json')['feedback_mode'] == 'full'


def test_student_alias_is_pinned_by_site_for_validation():
    value = protocol(opponent(2), 'engine', games=40, model_name='Qwen3-8B')
    assert value['model_name'] == 'Qwen3-8B'
    validate_protocol(value, model_name='Qwen3-8B')
    with pytest.raises(ValueError, match='protocol'):
        validate_protocol(value)
    validate_protocol(protocol(opponent(2), 'engine', games=40))
