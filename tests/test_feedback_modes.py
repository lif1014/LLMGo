"""Scalar feedback is opt-in and does not change evaluation or review commits."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from llmgo.rsi.contracts import atomic_json, file_hash, read_json
from llmgo.rsi.controller import Controller
from llmgo.rsi.feedback import agent_context, research_instructions, turn_prompt
from llmgo.rsi.memory import MemoryStore
from llmgo.rsi.clean_start import prepare


DETAIL = 'PRIVATE_GAME_RESPONSE_FEN_AND_FAILURE_DIAGNOSIS'


def metric(root, name, level, wins):
    path=root/name/'metrics.json'
    atomic_json(path, {'protocol':{'opponent':{'level':level}},
        'statistics':{'wins':wins,'draws':10,'losses':30-wins,'games':40,'score':(wins+5)/40},
        'games':[{'raw_events':DETAIL,'response':DETAIL}], 'failure_analysis':DETAIL})
    return {'level':level,'ref':{'path':str(path),'sha256':file_hash(path)}}


def campaign(tmp_path, mode='win_rates_only'):
    repo=tmp_path/'repo';(repo/'scripts').mkdir(parents=True)
    (repo/'scripts/example.py').write_text('# fixture\n')
    (repo/'scripts/check_research_proposal.py').write_text("raise RuntimeError('Old checker must not run')\n")
    site={'user_root':str(tmp_path),'repo':str(repo),'campaign_root':str(tmp_path/'campaigns'),
          'worktree_root':str(tmp_path/'workspaces'),'base_model':str(tmp_path/'base'),
          'engine':'fixture','gpu_count':8,'resource_pool':'model-autosft','priority':'NORMAL',
          'control_python':sys.executable,
          'feedback_mode':mode,'dataset_access':'full_and_preselected'}
    c=Controller.create(site,'ablation');c.state['phase']='PLANNING'
    c.state['baseline']=[metric(tmp_path,'base2',2,0),metric(tmp_path,'base3',3,0)]
    c.memory.append('handoff',{'text':DETAIL})
    c.memory.append('experiment_failed',{'raw_error':DETAIL})
    c.save()
    return c


def curve(c, root, *, job_id='j000002'):
    points=[]
    for step,wins in [(0,0),(5,8),(10,6)]:
        points.append({'step':step,'lineage_step':step,'model_path':str(root/f'model-{step}'),
            'model_identity':{'sha256':f'model-{step}'}, 'score':.99,'training_metrics':DETAIL,
            'levels':[metric(root,f's{step}-L2',2,wins),metric(root,f's{step}-L3',3,step//5)]})
    path=root/'output/scaling/curve.json';atomic_json(path,{'points':points,'training_metrics':DETAIL})
    manifest=root/'manifest.json';atomic_json(manifest,{'payload':{'output':str(root/'output')}})
    c.state['jobs'][job_id]={'id':job_id,'kind':'research','manifest':str(manifest),'status':'Running'}
    c.save()
    return path,points


def test_context_only_delivers_official_win_rates_and_absolute_changes(tmp_path):
    c=campaign(tmp_path);_,points=curve(c,tmp_path/'train')
    context=c.research_context();encoded=json.dumps(context)
    assert DETAIL not in encoded
    for forbidden in ('metrics.json','curve.json','raw_events','score','draws','losses','pair_standard_error','evidence_root','report_path'):
        assert forbidden not in encoded
    history=context['validation_feedback']['history']
    assert history[0]['levels']['L2']=={'games':40,'win_rate':0.,'change_percentage_points':None}
    assert history[2]['levels']['L2']=={'games':40,'win_rate':.2,'change_percentage_points':20.}
    assert history[3]['levels']['L2']=={'games':40,'win_rate':.15,'change_percentage_points':-5.}
    assert context['datasets']['preselected'].endswith('chess-r1/boxed-nonthinking-v2')
    assert c.memory.context()==context
    ws=c.workspace()
    assert read_json(ws/'validation-feedback.json')==context['validation_feedback']
    # Saved operator data remains complete and unchanged.
    assert DETAIL in Path(points[0]['levels'][0]['ref']['path']).read_text()
    restarted=Controller(c.root)
    assert restarted.research_context()['validation_feedback']==context['validation_feedback']


def test_pinned_metric_changes_are_rejected_without_parsing_games(tmp_path):
    c=campaign(tmp_path)
    path=Path(c.state['baseline'][0]['ref']['path']);data=read_json(path)
    data['statistics']['wins']=20;atomic_json(path,data)
    with pytest.raises(ValueError,match='evidence changed'):c.research_context()


def test_full_context_keeps_legacy_behavior_and_does_not_publish_projection(tmp_path):
    c=campaign(tmp_path,'full')
    # The unmodified Memory view contains the operator's detailed history.
    c.site.pop('feedback_mode');c.state['site']=c.site;c.save()
    context=c.memory.context()
    assert 'feedback_mode' not in context and DETAIL in json.dumps(context)
    assert context['state']['evidence_root']==str(c.root)


def test_review_delivers_safe_identity_but_commits_against_original_request(tmp_path):
    from llmgo.rsi.training_review import publish, request, decision
    from llmgo.rsi.meta_protocol import ResearchHandshake
    c=campaign(tmp_path);path,points=curve(c,tmp_path/'train')
    source=c.state['working']['source']
    manifest=tmp_path/'train/manifest.json';output=tmp_path/'train/output'
    atomic_json(manifest,{'payload':{'output':str(output),'candidate_source':source}})
    receipt=tmp_path/'native-checkpoint.json';atomic_json(receipt,{'step':5,'debug':DETAIL})
    payload={'campaign_id':c.root.name,'job_id':'j000002','step':5,'max_steps':10,'available_steps':[0,5],
        'model_path':points[1]['model_path'],'candidate_source_sha256':source['sha256'],
        'checkpoint':{'path':str(receipt),'sha256':file_hash(receipt)},
        'evaluations':[r['ref'] for r in points[1]['levels']], 'curve_path':str(path)}
    review=publish(output/'scaling/reviews/step-00000005',payload)
    atomic_json(output/'scaling/pending-review.json',{'path':str(review)})
    c.state['active_job']='j000002';c.state['candidate']=c.state['working'];c.save()
    result=c.training_review(c.state['jobs']['j000002']);ws=Path(result['workspace'])
    context=read_json(ws/'context.json');encoded=json.dumps(context)
    assert DETAIL not in encoded and 'curve_path' not in encoded and 'evaluations' not in encoded
    assert context['training_review']['request_id']==request(review)['request_id']
    assert 'request.json' not in encoded and 'checkpoint' not in context['training_review']['payload']
    atomic_json(ws/'proposal.json',{'training_review':{'request_id':request(review)['request_id'],
        'action':'continue','selected_step':5,'reason':'L2 win rate increased'}})
    atomic_json(ws/'skills.json',[])
    check=context['proposal_check_command']
    assert Path(check[1])!=ws/'scripts/check_research_proposal.py'
    # Reproduce the real handoff, not only Controller's internal commit method.
    completed=subprocess.run(check,capture_output=True,text=True)
    assert completed.returncode==0,completed.stderr
    handshake=ResearchHandshake(c.root,ws,'f'*64);handshake.publish()
    answer={'status':'ready','summary':'Continue after L2 improvement','proposal_path':str(ws/'proposal.json')}
    handshake.commit(answer);assert handshake.read()==answer
    c.finish_training_review({'proposal_path':str(ws/'proposal.json')})
    assert decision(review)['action']=='continue'
    assert read_json(review)['payload']==payload
    assert read_json(ws/'validation-feedback.json')==context['validation_feedback']
    assert Path(check[1]).is_file()


def test_ablation_contract_and_prompts_have_no_instruction_to_read_games():
    site={'resource_pool':'model-autosft','priority':'NORMAL','dataset_access':'full_and_preselected'}
    text=research_instructions(site)
    assert '43,147' in text and 'NORMAL' in text
    assert 'HIGH' not in text and '沒有預選訓練集' not in text
    assert '基於勝率變化' in text and 'DeepSeek Meta 使用 API' in text
    assert 'request.json' not in turn_prompt(site,review=True)


def test_clean_prepare_exposes_train_only_and_keeps_legacy_default(tmp_path):
    source=Path(__file__).resolve().parents[1]
    repo=tmp_path/'repo'
    for name in ('src','scripts','tests','.agents','docs','configs'):
        shutil.copytree(source/name,repo/name)
    pool=repo/'assets/datasets/lichess/20261103/boxed-nonthinking-v2';pool.mkdir(parents=True)
    for name in ('train.parquet','index.parquet','stats.json','invalid.jsonl'):(pool/name).write_text('fixture')
    atomic_json(pool/'manifest.json',{'source':{'path':'private'},'heldouts':DETAIL})
    atomic_json(pool/'verification.json',{'status':'passed','heldouts':DETAIL})
    selected=repo/'assets/datasets/chess-r1/boxed-nonthinking-v2';selected.mkdir(parents=True)
    for name in ('train.parquet','dev.parquet','test.parquet'):(selected/name).write_text('fixture')
    base={'repo':str(repo),'user_root':str(tmp_path),'resource_pool':'model-autosft','priority':'NORMAL'}
    site=tmp_path/'site.json';atomic_json(site,base)
    legacy=tmp_path/'legacy';prepare(repo,legacy,site)
    assert not (legacy/'assets/datasets/chess-r1').exists()
    assert read_json(legacy/'clean-start.json')['data_policy']['preselected_training_data'] is False
    assert 'Student training uses model-autosft/NORMAL' in (legacy/'README.md').read_text()
    auth=tmp_path/'provider.toml';auth.write_text('model="deepseek-v4.1-flash"\n')
    profile={**base,'feedback_mode':'win_rates_only','dataset_access':'full_and_preselected',
        'codex_home':str(tmp_path/'fresh-api-home'),'meta_config_source':str(auth)}
    atomic_json(site,profile);target=tmp_path/'ablation';prepare(repo,target,site)
    selected=target/'assets/datasets/chess-r1/boxed-nonthinking-v2'
    assert (selected/'train.parquet').is_symlink()
    assert not (selected/'dev.parquet').exists() and not (selected/'test.parquet').exists()
    assert read_json(target/'configs/grpo/default.json')['train_file'] is None
    assert read_json(target/'clean-start.json')['data_policy']['preselected_training_data'] is True
    for p in [target/'AGENTS.md',*target.glob('.agents/skills/*/SKILL.md')]:
        text=p.read_text();assert 'win_rates_only' in text and 'model-autosft/NORMAL' in text
        assert '逐手检查输棋' not in text and '必须阅读学生败局' not in text
    assert (target/'docs/qwen38-meta.md').read_text()==(target/'README.md').read_text()
    assert list((tmp_path/'fresh-api-home').iterdir())==[tmp_path/'fresh-api-home/config.toml']
    assert (tmp_path/'fresh-api-home/config.toml').stat().st_mode & 0o777 == 0o600
