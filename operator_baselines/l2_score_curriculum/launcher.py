"""Native launch adapter generated into the baseline's isolated source only."""
import json,runpy
from pathlib import Path
import llmgo.training.chess_r1_config as core
CORE_OVERRIDES=core.overrides


def baseline_overrides(recipe,output):
    return CORE_OVERRIDES(recipe,output)+[
        '++data.custom_cls.path='+json.dumps(str(Path(__file__).with_name('native.py'))),
        '++data.custom_cls.name=BandDataset',
        '++data.curriculum_state_path='+json.dumps(recipe['curriculum_state_path']),
        '++data.cache_dir='+json.dumps(str(Path(output)/'dataset-cache'))]


def main():
    source=Path(__file__).resolve().parents[3]
    core.overrides=baseline_overrides
    runpy.run_path(str(source/'scripts/_baseline_native_train.py'),run_name='__main__')
