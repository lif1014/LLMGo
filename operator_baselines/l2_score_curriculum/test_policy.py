import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('baseline_policy',Path(__file__).with_name('policy.py'))
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)

@pytest.mark.parametrize('rating,want',[(599,None),(600,1),(999,1),(1000,2),(1399,2),(1400,3),(1800,4),(2200,5),(4000,5)])
def test_partition_boundaries(rating,want):assert p.difficulty_for_rating(rating)==want

def point(step,half):
    wins=half//2;draws=half%2
    return {'step':step,'model_path':str(step),'levels':[{'level':2,'statistics':{'wins':wins,'draws':draws,'losses':40-wins-draws,'games':40,'score':half/80}}]}

def test_adjacent_scores_exact_ten_points_and_no_demotion():
    rows=p.decisions([point(0,16),point(5,24),point(10,31),point(15,20),point(20,28)])
    assert [r['next_difficulty'] for r in rows]==[1,2,2,2,3]
    assert [r['promote'] for r in rows]==[False,True,False,False,True]
    assert rows[-1]['training_difficulty']==2

def test_twenty_steps_only_train_four_bands_and_replay_is_idempotent():
    points=[point(s,8+8*i) for i,s in enumerate((0,5,10,15,20))]
    rows=p.decisions(points)
    assert [r['training_difficulty'] for r in rows[1:]]==[1,2,3,4]
    assert rows[-1]['next_difficulty']==5
    assert p.decisions(points)==rows
    assert p.decisions(points[:-1])[-1]['next_difficulty']==4

def test_incomplete_validation_cannot_promote():
    row=point(5,24);row['levels'][0]['statistics']['games']=39
    with pytest.raises(ValueError):p.decisions([point(0,16),row])
