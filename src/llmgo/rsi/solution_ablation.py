"""Prepare the opt-in answer-reward study; instructions, not an access sandbox."""
from pathlib import Path


def enabled(site):
    return site.get('reward_mode') == 'solution_match'


def configure_recipe(recipe, site):
    if enabled(site):
        recipe.update(reward_mode='solution_match', execution_pool=site['resource_pool'],
                      execution_priority=site['priority'],
                      reward={'format': .1, 'english': .1, 'answer_reward': 1,
                              'qvalue_reward_scaler': 0})
        recipe.pop('teacher_checkpoint', None)
        recipe.pop('teacher_upstream', None)


def prepare_instructions(target, site):
    if not enabled(site):
        return
    target = Path(target)
    # These are documentation overrides in this fresh study only, not runtime
    # enforcement and not modifications to another campaign's source or assets.
    paths = [target/'README.md', target/'AGENTS.md']
    for root in (target/'docs', target/'.agents'):
        paths.extend(root.rglob('*.md'))
    for path in paths:
        if not path.exists():
            continue
        lines = []
        for line in path.read_text().splitlines():
            if any(word in line for word in ('270M', 'searchless-', 'Chess-R1-830c0597')):
                line = '本研究以資料集下一步答案匹配提供 reward；詳見 docs/reward-ablation.md。'
            elif 'HIGH' in line or 'PREEMPTABLE' in line:
                line = '本研究所有訓練、驗證與控制任務均使用 beijing/model-autosft/NORMAL，最多8GPU。'
            lines.append(line.replace('L2/L3 各 20 局', 'L2/L3 各 40 局'))
        path.write_text('\n'.join(lines)+'\n')
    contract = '''

## Independent reward ablation: solution_match

Use RL from the original student with the fixed Chess-R1 prompt and non-thinking
mode. The default reward is **answer_match + 0.1*format + 0.1*English**. Extract
the last boxed SAN with the existing parser, check legality on board_fen, and
compare the parsed move to next_move_san. Each training row has one next-move
label; the original multi-ply puzzle is a trajectory, not multiple acceptable
answers for the same FEN. Keep the original English detector and threshold.
Malformed/truncated responses score zero. A wrong answer can still earn the
same format/English bonuses as the existing recipe. There is no learned chess
Q-value or chess reward-model checkpoint in this study. Do not retrieve or use
one from shared paths or other studies. Do not replace the training reward
with an engine's chess evaluation. This is a prompt instruction, not a sandbox
or a Controller submission restriction. Fixed validation opponents are unchanged.

The Meta-Agent uses DeepSeek thinking and complete student loss/replay feedback.
Choose data, curriculum and other permitted RL settings autonomously; reward
code remains editable. Document every change to the reward formula and all RL
settings so the operator can audit the trajectory. This is RL, not SFT, even
though puzzle next-move labels define the answer reward. No student harness or
student skills. Do not import previous campaigns or findings.

ALL jobs for this study use beijing/model-autosft/NORMAL, including training,
validation and CPU services. Never request HIGH or PREEMPTABLE for this study.
The resource policy here overrides generic HIGH guidance copied in other skills.
Keep L2/L3 at 40 games each, 300 plies, fivefold draw, 80 shared concurrent games
on one validation GPU; validate every 5 optimizer steps, then choose continue,
replan or finish. Final external opponent tests remain operator-controlled.

Use the complete Lichess training pool and independently select data; the
selector helper is optional. Deliver selection query/program, puzzle/position
ID lists, category statistics and a loss-grounded hypothesis every round.
Inspect solution_correct, format and english separately in training metrics;
q/oracle_top1/q_gap are compatibility placeholders, not chess model estimates.
Groups of eight answers with equal total reward have no GRPO advantage signal.
Keep recipes, source, checkpoint lineage and reward changes for later audit.
'''
    for name in ('README.md', 'AGENTS.md', 'docs/phase1-rl-scope.md',
                 '.agents/skills/rsi-training/SKILL.md', '.agents/skills/rsi-submit/SKILL.md'):
        path = target/name
        if path.exists():
            path.write_text(path.read_text()+contract)
    (target/'docs/reward-ablation.md').write_text(contract.lstrip())
