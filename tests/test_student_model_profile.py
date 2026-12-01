from pathlib import Path

import pytest

from llmgo.rsi.clean_start import DOCS, POOL, prepare
from llmgo.rsi.contracts import atomic_json, protocol, read_json, validate_protocol
from llmgo.rsi.ladder import opponent


@pytest.mark.parametrize('override', [None, 'Qwen3.5-4B', 'Qwen3-8B'])
def test_clean_source_uses_selected_student_and_full_feedback(tmp_path, override):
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
    (repo/'assets/models/Qwen3.5-4B').mkdir()
    selected = repo/'assets/models'/(override or 'Qwen3-8B')
    provider = tmp_path/'provider.toml'
    provider.write_text('model = "deepseek-v4.1-flash"\n')
    original_home = tmp_path/'original-home'
    if override:
        original_home.mkdir()
        (original_home/'old-session.json').write_text('{}')
    site = tmp_path/'site.json'
    atomic_json(site, {'base_model':str(student), 'meta_model':'deepseek-v4.1-flash',
                      'meta_execution':'api', 'feedback_mode':'full',
                      'codex_home':str(original_home), 'meta_config_source':str(provider)})
    target = tmp_path/'fresh'
    prepare(repo, target, site, student=override)
    assert (target/'assets/models'/selected.name).resolve() == selected
    other = 'Qwen3.5-4B' if selected.name == 'Qwen3-8B' else 'Qwen3-8B'
    assert not (target/'assets/models'/other).exists()
    assert read_json(target/'configs/grpo/default.json')['model_path'] == str(selected)
    assert f'Start from assets/models/{selected.name}.' in (target/'README.md').read_text()
    assert 'deepseek-v4.1-flash with thinking through api' in (target/'README.md').read_text()
    assert 'Read all moves of losing games' in (target/'README.md').read_text()
    assert not (target/'assets/datasets/chess-r1').exists()
    prepared = read_json(target/'configs/rsi/site.research.json')
    assert prepared['feedback_mode'] == 'full'
    assert prepared['meta_model'] == 'deepseek-v4.1-flash'
    home = Path(prepared['codex_home'])
    assert (home/'config.toml').read_text() == provider.read_text()
    assert not (home/'old-session.json').exists()
    if override:
        assert prepared['student_model_name'] == selected.name
        assert home == repo/'var/meta-homes/fresh'
        assert Path(prepared['runtime_root']).parent == repo/'var/runtime'
        assert (original_home/'old-session.json').exists()
    else:
        assert home == original_home
    assert read_json(site)['base_model'] == str(student)


def test_student_alias_is_pinned_by_site_for_validation():
    value = protocol(opponent(2), 'engine', games=40, model_name='Qwen3-8B')
    assert value['model_name'] == 'Qwen3-8B'
    validate_protocol(value, model_name='Qwen3-8B')
    with pytest.raises(ValueError, match='protocol'):
        validate_protocol(value)
    validate_protocol(protocol(opponent(2), 'engine', games=40))
