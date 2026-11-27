"""Use the installed verl dataset and torchdata checkpoint machinery on CPU."""
import copy,json,sys,os
from pathlib import Path
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader
from verl.trainer.main_ppo import create_rl_sampler
from transformers import AutoTokenizer
from verl.utils.dataset.rl_dataset import collate_fn,get_dataset_class
from llmgo.training.chess_r1_verl import ReplacementDataLoader
from llmgo._operator_baseline.policy import RoutedLoader
from llmgo.rsi.contracts import atomic_json,read_json
from llmgo._operator_baseline.launcher import baseline_overrides

root=Path(sys.argv[1]);root.mkdir(parents=True)
source=Path(sys.argv[2])
actual=read_json('/user/lyh4170/LLMGo!/var/baselines/l2-score-curriculum-20261127/dataset-manifest.json')
bands={}
for d in (1,2):
    path=root/f'D{d}.parquet';batch=next(pq.ParquetFile(actual['bands'][str(d)]['train_file']).iter_batches(batch_size=256))
    pq.write_table(pa.Table.from_batches([batch]),path);bands[str(d)]={'train_file':str(path)}
manifest=root/'manifest.json';atomic_json(manifest,{'bands':bands})
state=root/'state.json'
cfg=OmegaConf.create({'curriculum_state_path':str(state),'cache_dir':str(root/'cache'),
    'max_prompt_length':1024,'filter_overlong_prompts':False,'prompt_key':'prompt',
    'return_raw_chat':True,'apply_chat_template_kwargs':{'enable_thinking':False},
    'shuffle':True,'seed':1,'sampler':None,'dataloader_num_workers':0,
    'custom_cls':{'path':str(source/'src/llmgo/_operator_baseline/native.py'),'name':'BandDataset'}})
tokenizer=AutoTokenizer.from_pretrained('/user/lyh4170/LLMGo!/assets/models/Qwen3.5-4B',local_files_only=True)
import verl
from hydra import compose,initialize_config_dir
recipe=read_json(source/'configs/grpo/default.json')
recipe.update(train_file=str(manifest),curriculum_state_path=str(state),training_review=True,
              steps=20,allocated_gpus=8)
with initialize_config_dir(config_dir=str(Path(verl.__file__).parent/'trainer/config'),version_base=None):
    resolved=compose(config_name='ppo_trainer',overrides=baseline_overrides(recipe,root/'grpo'))
assert resolved.trainer.total_training_steps==20 and resolved.trainer.test_freq==-1
assert resolved.trainer.val_before_train is False and resolved.data.custom_cls.name=='BandDataset'
cls=get_dataset_class(cfg)
def loader(d):
    atomic_json(state,{'difficulty':d});dataset=cls([str(manifest)],tokenizer,cfg)
    sampler=create_rl_sampler(cfg,dataset)
    native=StatefulDataLoader(dataset,batch_size=4,sampler=sampler,collate_fn=collate_fn,num_workers=0,drop_last=True)
    return RoutedLoader(ReplacementDataLoader(native),d)
def fens(batch):return [json.loads(r['ground_truth'])['board_fen'] for r in batch['reward_model']]
first=loader(1);next(iter(first));saved=copy.deepcopy(first.state_dict());expected=fens(next(first))
torch.save(saved,root/'data.pt');saved=torch.load(root/'data.pt',weights_only=False)
resume=loader(1);resume.load_state_dict(saved);assert fens(next(iter(resume)))==expected
assert resume.restoration=='exact_loader_resume'
change=loader(2);change.load_state_dict(saved)
assert torch.equal(change.sampler.generator.get_state(),saved['sampler_rng'])
assert change.restoration=='band_change_rng_preserved_cursor_reset'
batch=next(iter(change))
ratings=[json.loads(r['ground_truth'])['rating'] for r in batch['reward_model']]
assert all(1000<=r<1400 for r in ratings)
assert not set(fens(batch))&set(expected)
# Native overrides still receive a frozen recipe; the source/base model is unchanged.
import cloudpickle
from llmgo._operator_baseline.native import CurriculumTaskRunner
assert cloudpickle.loads(cloudpickle.dumps(CurriculumTaskRunner)).__name__=='CurriculumTaskRunner'
print(json.dumps({'same_band_exact_resume':True,'different_band_rng_preserved':True,
                  'different_band_cursor_reset':True,'actual_verl_custom_dataset':True,
                  'task_runner_serializable':True,'gpu_requests':0}))
