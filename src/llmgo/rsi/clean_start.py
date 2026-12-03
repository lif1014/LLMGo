"""Build a new research source without old sessions, results, recipes or Git history."""
import shutil
from pathlib import Path

from .contracts import atomic_json,digest,file_hash,read_json

DOCS=('lichess-data.md','training-reviews.md','meta-execution.md','qwen38-meta.md',
      'meta-research-operations.md','clean-grpo-pipeline.md','meta-workspace-agents.md')
POOL=Path('assets/datasets/lichess/20261103/boxed-nonthinking-v2')


def prepare_assets(repo,target,site):
    """Expose initial models, reward dependencies and the training-only pool."""
    student=Path(site['base_model'])
    student_link=target/'assets/models'/student.name
    student_link.parent.mkdir(parents=True,exist_ok=True)
    student_link.symlink_to(student,target_is_directory=True)
    from .solution_ablation import enabled
    reward_assets = () if enabled(site) else ('assets/models/searchless-270M',
                                             'assets/vendor/Chess-R1-830c0597')
    for relative in ('assets/engines', *reward_assets):
        link=target/relative;link.parent.mkdir(parents=True,exist_ok=True)
        link.symlink_to(repo/relative,target_is_directory=True)
    if site.get('meta_model_path'):
        meta=Path(site['meta_model_path'])
        link=target/'assets/models'/meta.name
        if not link.is_symlink():link.symlink_to(meta,target_is_directory=True)
    source,pool=repo/POOL,target/POOL
    pool.mkdir(parents=True)
    for name in ('train.parquet','index.parquet','stats.json','invalid.jsonl'):
        (pool/name).symlink_to(source/name)
    # Keep the verified file identities without publishing historical dataset paths.
    manifest=read_json(source/'manifest.json')
    proof=read_json(source/'verification.json')
    public={k:v for k,v in manifest.items() if k not in ('reference','heldouts')}
    public['source']={k:v for k,v in manifest.get('source',{}).items() if k!='path'}
    atomic_json(pool/'manifest.json',public)
    atomic_json(pool/'verification.json',{k:v for k,v in proof.items() if k!='heldouts'})
    if site.get('dataset_access') == 'full_and_preselected':
        from .feedback import PRESELECTED
        selected = target/PRESELECTED
        selected.mkdir(parents=True)
        (selected/'train.parquet').symlink_to(repo/PRESELECTED/'train.parquet')
        atomic_json(selected/'availability.json', {'puzzles':43147,'positions':99571,
            'usage':'Optional historical preselected training split only; dev/test are not supplied.'})


def prepare_feedback_docs(target, site):
    """Only the opt-in study receives the scalar feedback contract and skills."""
    from .feedback import research_instructions
    contract = '# Phase 1 · win-rates-only ablation\n\n' + research_instructions(site) + '\n'
    contract += '''

This is an input/behavior contract, not a filesystem sandbox. Do not bypass it
through shared paths, job logs, Web APIs or direct student inference.
Read context.json and validation-feedback.json, and retain your own hypotheses.
Framework execution errors may be reported to repair a failed job; successful
training metrics, sample outputs and detailed game feedback are not research inputs.

Use the experiment copy of configs/grpo/default.json and set train_file explicitly.
The full-pool helper is optional: run scripts/select_lichess_data.py --help with
/user/lyh4170/venvs/llmgo-lichess-data-20261103/bin/python. Data selections and their
training-schema prompts/answers may be inspected. Record reused preselected data
with scripts/report_training_data.py --help. Keep train_file=null in the default.
Deliver query/code or reuse receipt, selected_ids.txt, selected_positions.txt,
stats.json and a hypothesis grounded in scalar validation feedback.

Example proposal (use an explicit experiment recipe through --template):
```json
{"hypothesis":"Explain the next intervention using validation win rates", "jobs":[{"argv":["{python}","scripts/run_grpo.py","--output","{output}","--model","{model}","--template","{candidate}/configs/grpo/experiment.json"]}],"evaluation":false,"recommend":false}
```
At a training review use context.training_review.request_id and its payload's
step/max_steps/available_steps. Submit proposal.json.training_review:
```json
{"request_id":"from context", "action":"continue", "reason":"Evidence-based hypothesis", "selected_step":5}
```
continue cannot change src/scripts/configs or select an earlier step; changes
require replan. finish selects an evaluated checkpoint. Use the supplied
finish_research.py command for the completion handshake; it does not submit jobs.
Full operator/Web evidence remains on disk; do not open it as the Meta-Agent.
'''
    for name in ('README.md','AGENTS.md','docs/phase1-rl-scope.md',
                 'docs/meta-workspace-agents.md','docs/meta-research-operations.md',
                 'docs/rsi-operations.md','docs/grpo-pipeline.md','docs/clean-grpo-pipeline.md',
                 'docs/training-reviews.md','docs/lichess-data.md','docs/meta-execution.md','docs/qwen38-meta.md'):
        (target/name).write_text(contract)
    for path in (target/'.agents/skills').glob('*/SKILL.md'):
        name = path.parent.name
        path.write_text(f'---\nname: {name}\ndescription: Follow this study-specific scalar-feedback RL contract.\n---\n\n'+contract)


def prepare_api_home(site):
    """A new API session home inherits provider configuration, never old sessions."""
    if not site.get('meta_config_source'):
        return
    import os
    home = Path(site['codex_home'])
    home.mkdir(parents=True,exist_ok=False,mode=0o700)
    config = home/'config.toml'
    # Provider config can contain an inline secret; keep it private, outside source/Git.
    config.write_bytes(Path(site['meta_config_source']).read_bytes())
    os.chmod(config,0o600)


def prepare(repo,target,site_path,*,student=None):
    repo,target=Path(repo),Path(target)
    if target.exists():raise FileExistsError('Clean start already exists; never overwrite a study')
    target.mkdir(parents=True)
    for name in ('src','scripts','tests','.agents'):
        shutil.copytree(repo/name,target/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    # Pool building and the old opponent reference runner are operator tools.
    for name in ('prepare_lichess_pool.py','run_deepseek_loose.py'):
        (target/'scripts'/name).unlink(missing_ok=True)
    for path in repo.glob('requirements*.txt'):shutil.copy2(path,target/path.name)
    (target/'configs/grpo').mkdir(parents=True);shutil.copy2(repo/'configs/grpo/default.json',target/'configs/grpo/default.json')
    site=read_json(site_path);site['repo']=str(target)
    site.setdefault('base_model',str(repo/'assets/models/Qwen3.5-4B'))
    if student is not None:
        site['base_model']=str(repo/'assets/models'/student)
        site['student_model_name']=student
        # A reusable site profile must not import another study's API sessions.
        site['codex_home']=str(repo/'var/meta-homes'/target.name)
        # Keep Codex's Unix-domain socket paths below the platform limit.
        site['runtime_root']=str(repo/'var/runtime'/('study-'+digest(str(target.resolve()))[:12]))
    recipe=read_json(target/'configs/grpo/default.json')
    recipe['model_path']=site['base_model']
    from .solution_ablation import configure_recipe, prepare_instructions
    configure_recipe(recipe,site)
    atomic_json(target/'configs/grpo/default.json',recipe)
    atomic_json(target/'configs/rsi/site.research.json',site)
    atomic_json(target/'configs/rsi/site.qwen-meta.json',site)
    atomic_json(target/'configs/rsi/site.qwen38-meta.json',site)
    # Launcher gating in the shared Codex wrapper recognizes the same workspace roots.
    atomic_json(target/'configs/rsi/site.beijing.json',site)
    docs=target/'docs';docs.mkdir()
    for name in DOCS:shutil.copy2(repo/'docs'/name,docs/name)
    student_name=Path(site['base_model']).name
    scope=f'''# Phase 1 research contract

Start from assets/models/{student_name}. This is a new study with no imported findings,
trained checkpoints, Memory, sessions, historical scores or teacher answers.
Use RL only; no SFT. You may change RL/reward/hyperparameters/data selection.
Student uses the fixed Chess-R1 prompt and non-thinking; harness absent, skills.json=[].
Meta uses {site.get('meta_model')} with thinking through {site.get('meta_execution','api')} and Codex tools.
Read all moves of losing games before forming the next hypothesis.
The only supplied data source is assets/datasets/lichess/20261103/boxed-nonthinking-v2.
Inspect verification.json and index.parquet, then independently select training data.
No training subset is preselected: set your experiment recipe's train_file to your selected parquet.
The selector helper is optional; your own query/program is also allowed. Do not read other datasets.
Deliver selection code/query, selected IDs, category statistics and a failure-grounded hypothesis.
Every5 GRPO steps save the full optimizer/RNG/dataloader checkpoint, export and validate L2/L3
40 games each. Decide continue/replan/finish only after the complete results.
Referee:300 plies, fivefold repetition and current standard draw rules; no inference request deadline.
Final DeepSeek non-thinking games remain outside development selection.
Student training uses {site.get('resource_pool','model-autosft')}/{site.get('priority','HIGH')}.
Meta inference and standalone validation use model-autosft/NORMAL; Meta may also use
model-new, model-claw-tool or model-codeagent2/PREEMPTABLE. The inference card is only for Meta. The framework selects available cards; never submit Meta cards yourself.
All artifacts stay in this study's campaign/workspace/run paths. Do not read other studies.
'''
    (docs/'phase1-rl-scope.md').write_text(scope)
    shutil.copy2(repo/'docs/clean-grpo-pipeline.md',docs/'grpo-pipeline.md')
    shutil.copy2(repo/'docs/meta-research-operations.md',docs/'rsi-operations.md')
    (target/'README.md').write_text(scope)
    shutil.copy2(repo/'docs/meta-workspace-agents.md',target/'AGENTS.md')
    prepare_assets(repo,target,site)
    from .feedback import win_rates_only
    if win_rates_only(site):
        prepare_feedback_docs(target,site)
    if student_name!='Qwen3.5-4B':
        for folder in (docs,target/'.agents'):
            for path in folder.rglob('*.md'):
                path.write_text(path.read_text().replace('Qwen3.5-4B',student_name))
        for path in (target/'README.md',target/'AGENTS.md'):
            path.write_text(path.read_text().replace('Qwen3.5-4B',student_name))
    prepare_instructions(target,site)
    prepare_api_home(site)
    # Keep artifact locations compatible with the existing dashboard and Executor.
    # This is routing, not a read-isolation boundary.
    (target/'var').symlink_to(repo/'var',target_is_directory=True)
    manifest={str(p.relative_to(target)):file_hash(p) for p in target.rglob('*') if p.is_file() and not p.is_relative_to(target/'assets') and not p.is_relative_to(target/'var')}
    atomic_json(target/'clean-start.json',{'schema_version':1,'source_files':manifest,'source_sha256':digest(manifest),
        'data_policy':{'source_pool':str(POOL),
            'preselected_training_data':site.get('dataset_access')=='full_and_preselected',
            'selection_required':site.get('dataset_access')!='full_and_preselected'},
        'excluded':['Git history','var/runs','campaign Memory','Codex sessions','historical benchmark configs','operator research conclusions','held-out parquet files','raw unpartitioned puzzles'] + ([] if site.get('dataset_access')=='full_and_preselected' else ['historical training subsets']),
        'isolation':'Clean input/source only; same-account shared-filesystem read access is not sandboxed'})
    return target/'configs/rsi/site.qwen38-meta.json'
