import json
from pathlib import Path
import pytest
from llmgo.rsi.proposal import validate_proposal
from llmgo.rsi.meta_protocol import ResearchHandshake


def valid():return {'hypothesis':'Agent-selected L2 hypothesis','jobs':[{'argv':['{python}','scripts/run_grpo.py','--output','{output}','--model','{model}']}],'evaluation':{'levels':[2,3],'tracks':['player']}}


def test_reject_observed_object_hypothesis_and_missing_executable_jobs():
    p={'hypothesis':{'description':'L2 hypothesis'},'training_config':{'script':'scripts/run_grpo.py'}}
    with pytest.raises(ValueError,match='hypothesis must be.*string'):validate_proposal(p)
    p['hypothesis']='L2 hypothesis'
    with pytest.raises(ValueError,match=r'jobs\[\].argv'):validate_proposal(p)
    assert validate_proposal(valid(),require_training=True)['jobs']
    with pytest.raises(ValueError,match='Training requires'):validate_proposal({'hypothesis':'evaluation only'},require_training=True)


def test_failed_handoff_stays_editable_and_corrected_proposal_commits(tmp_path):
    workspace=tmp_path/'workspace';workspace.mkdir();p=workspace/'proposal.json'
    h=ResearchHandshake(tmp_path/'campaign',workspace,'a'*64);h.publish()
    answer={'status':'ready','summary':'L2 training','proposal_path':str(p)}
    p.write_text(json.dumps({'hypothesis':{'description':'bad'},'training_config':{}}))
    with pytest.raises(ValueError,match='hypothesis'):h.commit(answer)
    assert not h.result_path.exists()
    p.write_text(json.dumps(valid()));h.commit(answer)
    assert h.read()==answer
    p.write_text(json.dumps({**valid(),'hypothesis':'edited'}))
    with pytest.raises(ValueError,match='changed after completion'):h.read()


def test_evaluation_only_and_checkpoint_review_remain_valid(tmp_path):
    validate_proposal({'hypothesis':'diagnostic','jobs':[],'evaluation':{'levels':[2.5],'tracks':['player']}})
    workspace=tmp_path/'workspace';workspace.mkdir();p=workspace/'proposal.json'
    from llmgo.rsi.contracts import atomic_json,digest
    payload={'step':5,'max_steps':150,'available_steps':[0,5]}
    review={'request_id':digest(payload),'payload':payload}
    atomic_json(workspace/'context.json',{'training_review':review})
    p.write_text(json.dumps({'training_review':{'action':'continue','request_id':review['request_id'],'reason':'Continue the unchanged recipe'}}))
    h=ResearchHandshake(tmp_path/'campaign',workspace,'b'*64);h.publish()
    h.commit({'status':'ready','summary':'review','proposal_path':str(p)})
    assert h.read()['status']=='ready'


@pytest.mark.parametrize('edit',[{'jobs':[{'argv':'python train.py'}]},{'jobs':[{'argv':['python'],'resources':{'gpu_count':9}}]}, {'evaluation_gpus':0}])
def test_invalid_argv_and_resource_requests_are_rejected(edit):
    with pytest.raises(ValueError):validate_proposal(valid()|edit)


def test_review_context_rejects_empty_or_wrong_decision_before_handoff(tmp_path):
    from llmgo.rsi.contracts import atomic_json,digest
    workspace=tmp_path/'review';workspace.mkdir();p=workspace/'proposal.json'
    payload={'step':5,'max_steps':150,'available_steps':[0,5]}
    review={'request_id':digest(payload),'payload':payload}
    atomic_json(workspace/'context.json',{'training_review':review})
    h=ResearchHandshake(tmp_path/'campaign',workspace,'c'*64);h.publish()
    answer={'status':'ready','summary':'review','proposal_path':str(p)}
    for bad in [{'hypothesis':'done','jobs':[]}, {'training_review':{'action':'continue','request_id':'wrong','reason':'go'}}]:
        atomic_json(p,bad)
        with pytest.raises(ValueError,match='Decision requires'):h.commit(answer)
        assert not h.result_path.exists()
    atomic_json(p,{'training_review':{'request_id':review['request_id'],'action':'continue','reason':'Valid review','selected_step':5}})
    h.commit(answer);assert h.read()==answer


def test_projected_review_handoff_is_opt_in_and_raw_commit_stays_pinned(tmp_path):
    from llmgo.rsi.contracts import atomic_json, file_hash, read_json
    from llmgo.rsi.feedback import review_view
    from llmgo.rsi.training_review import publish, request, commit
    receipt=tmp_path/'checkpoint.json';atomic_json(receipt,{'step':5})
    metrics=tmp_path/'metrics.json';atomic_json(metrics,{'private_games':'not supplied'})
    original=publish(tmp_path/'raw-review',{'campaign_id':'demo','job_id':'j000002',
        'step':5,'max_steps':150,'available_steps':[0,5],'model_path':'/model/step-5',
        'checkpoint':{'path':str(receipt),'sha256':file_hash(receipt)},
        'evaluations':[{'path':str(metrics),'sha256':file_hash(metrics)}]})
    projected=review_view(request(original))
    ws=tmp_path/'review';ws.mkdir();proposal=ws/'proposal.json'
    choice={'request_id':projected['request_id'],'action':'continue','reason':'L2 win rate improved','selected_step':5}
    atomic_json(proposal,{'training_review':choice})
    context={'training_review':projected}
    atomic_json(ws/'context.json',context)
    h=ResearchHandshake(tmp_path/'campaign',ws,'e'*64);h.publish()
    answer={'status':'ready','summary':'continue using scalar evidence','proposal_path':str(proposal)}
    # A normal/full request cannot silently bypass its original digest check.
    with pytest.raises(ValueError,match='Corrupt training review'):h.commit(answer)
    atomic_json(ws/'context.json',{**context,'feedback_mode':'win_rates_only'})
    h.commit(answer);assert h.read()==answer
    for bad in [dict(choice,request_id='wrong'),dict(choice,selected_step=6),dict(choice,action='bad')]:
        atomic_json(proposal,{'training_review':bad})
        with pytest.raises(ValueError):h.commit(answer)
    # Local checking needs no raw artifact; final Controller/Worker commit does.
    atomic_json(metrics,{'changed':True})
    with pytest.raises(ValueError,match='evidence changed'):commit(original,choice)
