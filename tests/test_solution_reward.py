import json
from pathlib import Path

import chess
import pytest

from llmgo.rsi.clean_start import DOCS, POOL, prepare
from llmgo.rsi.contracts import atomic_json, read_json
from llmgo.training.chess_r1_oracle import score_answer
from llmgo.training.chess_r1_solution import oracle_command, score_solution


@pytest.mark.parametrize('response,correct,fmt,legal', [
    (r'\boxed{Nf3}', 1, 1, 1),
    (r'I choose \boxed{e4}, then \boxed{Nf3}.', 1, 1, 1),
    (r'\boxed{\mathrm{Nf3}} because it develops a piece.', 1, 1, 1),
    (r'\boxed{e4}', 0, 1, 1),
    (r'\boxed{Ng6}', 0, 1, 0),
    (r'\boxed{g1f3}', 0, 1, 0),
    ('Nf3', 0, 0, 0),
    (r'\boxed{Nf3} then \boxed{', 0, 0, 0),
])
@pytest.mark.parametrize('is_english', [False, True])
def test_sparse_replaces_only_q_and_preserves_bonuses(response, correct, fmt, legal, is_english):
    gt = {'id': 'puzzle', 'board_fen': chess.STARTING_FEN, 'next_move_san': 'Nf3'}
    result = score_solution(response, json.dumps(gt), lambda _: is_english)
    assert result['solution_correct'] == correct
    assert result['format'] == fmt and result['legal'] == legal
    assert result['score'] == pytest.approx(correct + .1*fmt + .1*fmt*is_english)
    dense = score_answer(response, gt, {'g1f3': .7, 'e2e4': .4}, lambda _: is_english)
    assert result['score'] - correct == pytest.approx(dense['score'] - dense['q'])
    assert set(result) == set(dense)


def test_truncation_never_earns_answer_or_bonuses():
    gt = {'id': 'p', 'board_fen': chess.STARTING_FEN, 'next_move_san': 'Nf3'}
    result = score_solution(r'\boxed{Nf3}', gt,
                            lambda _: pytest.fail('Truncated response reached language detector'),
                            finish_reason='length')
    assert result['score'] == 0 and result['parse_error'] == 'truncated'


def test_launcher_needs_no_model_or_upstream_in_solution_mode(tmp_path):
    command = oracle_command({'reward_mode': 'solution_match', 'teacher_python': 'teacher'}, tmp_path)
    assert '--checkpoint' not in command and '--upstream' not in command
    assert command[-2:] == ['--reward-mode', 'solution_match']
    dense = oracle_command({'teacher_python': 'teacher', 'teacher_checkpoint': 'model',
                            'teacher_upstream': 'vendor'}, tmp_path)
    assert dense[-4:] == ['--upstream', 'vendor', '--checkpoint', 'model']


def test_clean_ablation_is_normal_and_omits_chess_model_assets(tmp_path):
    repo = tmp_path/'repo'
    for folder in ('src', 'scripts', 'tests', '.agents/skills/rsi-training',
                   '.agents/skills/rsi-submit', 'docs', 'configs/grpo'):
        (repo/folder).mkdir(parents=True)
    for name in DOCS:
        (repo/'docs'/name).write_text('Generic model-autosft/HIGH Searchless Chess 270M instructions')
    for name in ('rsi-training', 'rsi-submit'):
        (repo/'.agents/skills'/name/'SKILL.md').write_text('model-autosft/HIGH')
    original = {'model_path': 'old', 'train_file': None, 'teacher_checkpoint': 'old',
                'teacher_upstream': 'old', 'teacher_python': 'teacher'}
    atomic_json(repo/'configs/grpo/default.json', original)
    for name in ('train.parquet', 'index.parquet', 'stats.json', 'invalid.jsonl'):
        path = repo/POOL/name;path.parent.mkdir(parents=True, exist_ok=True);path.write_text('fixture')
    atomic_json(repo/POOL/'manifest.json', {'source': {}})
    atomic_json(repo/POOL/'verification.json', {'status': 'passed'})
    site = tmp_path/'site.json'
    atomic_json(site, {'reward_mode': 'solution_match', 'resource_pool': 'model-autosft',
                      'priority': 'NORMAL', 'meta_model': 'deepseek-v4.1-flash'})
    target = tmp_path/'fresh'
    prepare(repo, target, site, student='Qwen3.5-4B')
    recipe = read_json(target/'configs/grpo/default.json')
    assert recipe['reward_mode'] == 'solution_match'
    assert recipe['execution_priority'] == 'NORMAL'
    assert recipe['reward'] == {'format': .1, 'english': .1, 'answer_reward': 1, 'qvalue_reward_scaler': 0}
    assert 'teacher_checkpoint' not in recipe and 'teacher_upstream' not in recipe
    assert not (target/'assets/models/searchless-270M').is_symlink()
    assert not (target/'assets/vendor/Chess-R1-830c0597').is_symlink()
    assert 'answer_match + 0.1*format + 0.1*English' in (target/'AGENTS.md').read_text()
    assert 'model-autosft/HIGH' not in (target/'README.md').read_text()
    assert read_json(repo/'configs/grpo/default.json') == original
