"""Only installed in this baseline's frozen source, never in normal Meta inputs."""
import json,os
from pathlib import Path
from verl.utils.dataset.rl_dataset import RLHFDataset
from llmgo.training.chess_r1_verl import ChessR1Trainer,ChessR1TaskRunner
from llmgo.rsi.contracts import read_json,atomic_json
from llmgo._operator_baseline.policy import RoutedLoader


class BandDataset(RLHFDataset):
    def __init__(self,data_files,tokenizer,config,processor=None,max_samples=-1):
        manifest=read_json(str(data_files[0] if not isinstance(data_files,str) else data_files))
        state=read_json(config.curriculum_state_path)
        self.difficulty=state['difficulty']
        source=manifest['bands'][str(self.difficulty)]['train_file']
        super().__init__(data_files=[source],tokenizer=tokenizer,config=config,
                         processor=processor,max_samples=max_samples)
    def __getitem__(self,index):
        row=super().__getitem__(index)
        output=os.environ.get('CHESS_R1_OUTPUT')
        if output:
            extra=row.get('extra_info') or {};gt=(row.get('reward_model') or {}).get('ground_truth',{})
            if isinstance(gt,str):gt=json.loads(gt)
            folder=Path(output).parent/'curriculum';folder.mkdir(exist_ok=True)
            record={'difficulty':self.difficulty,'row_index':int(index),'puzzle_id':gt.get('id'),
                    'solver_ply':extra.get('solver_ply'),'segment_target':os.environ.get('CHESS_R1_SEGMENT_TARGET'),
                    'scope':'sampled prompt; acceptance recorded by native GRPO tables'}
            with (folder/'sampled-positions.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        return row


class CurriculumTrainer(ChessR1Trainer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.train_dataloader=RoutedLoader(self.train_dataloader,self.train_dataset.difficulty)
    def _load_checkpoint(self):
        result=super()._load_checkpoint()
        atomic_json(Path(os.environ['CHESS_R1_OUTPUT'])/'data-route-restore.json',{
            'difficulty':self.train_dataset.difficulty,'restoration':self.train_dataloader.restoration,
            'global_step':self.global_steps})
        return result


class CurriculumTaskRunner(ChessR1TaskRunner):
    def run(self,config):
        import verl.trainer.main_ppo as native
        original=native.RayPPOTrainer;native.RayPPOTrainer=CurriculumTrainer
        try:return native.TaskRunner.run(self,config)
        finally:native.RayPPOTrainer=original
