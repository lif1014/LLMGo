from llmgo.rsi.artifacts import source_snapshot

def test_operator_baseline_code_is_not_in_ordinary_research_snapshot(tmp_path):
    repo=tmp_path/'repo';(repo/'src').mkdir(parents=True);(repo/'src/code.py').write_text('generic')
    operator=repo/'operator_baselines/l2_score_curriculum';operator.mkdir(parents=True)
    (operator/'policy.py').write_text('operator-only curriculum')
    snapshot=source_snapshot(repo,tmp_path/'frozen')
    assert snapshot['files']=={'src/code.py':snapshot['files']['src/code.py']}
    assert not (tmp_path/'frozen/operator_baselines').exists()
