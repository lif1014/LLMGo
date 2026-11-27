"""One8-H800 allocation:20 continuous GRPO steps, deterministic L2 score decisions."""
import json,os,sys,time
from pathlib import Path
from llmgo.rsi.contracts import atomic_json,read_json,model_identity,file_hash,digest,protocol,utc,worker_environment
from llmgo.rsi.training_loop import TrainingLoop
from llmgo.rsi.evaluator import evaluate,engine_identity
from llmgo.rsi.ladder import opponent,batch_stats
from llmgo.training.chess_r1_resume import latest_complete_checkpoint
from llmgo._operator_baseline.policy import decisions


class CurriculumLoop(TrainingLoop):
    def validation(self,step,model):
        if any(p['step']==step for p in self.history):return next(p for p in self.history if p['step']==step)
        self.progress('validating_games',step)
        spec=opponent(2);engine=engine_identity(self.site['engine'],spec)
        identity=model_identity(model);out=self.root/'evaluations'/f'step-{step:08d}'/'L2'
        out.mkdir(parents=True,exist_ok=True)
        p={**self.p,'kind':'evaluate','role':'training_validation','track':'player','model_path':model,
           'expected_model_sha256':identity['sha256'],'protocol':protocol(spec,self.site['engine'],games=40),
           'engine_identity':engine,'seed_schedule':[200000+i for i in range(20)],
           'comparison_id':f'curriculum:L2:step{step}','output':str(out),'reference_source':self.p['candidate_source'],
           'games_output':str(self.output),'game_id_prefix':f'curriculum-s{step:05d}-L2'}
        before=self.clock();path=evaluate(p);self.cost['evaluation_seconds']+=self.clock()-before
        metrics=read_json(path);stats=batch_stats(metrics,expected_games=40)
        assert metrics['model_identity']['sha256']==identity['sha256']
        assert metrics['protocol_identity']==digest(p['protocol']) and metrics['source_identity']==self.p['source']['sha256']
        point={'step':step,'lineage_step':step,'model_path':model,'model_identity':identity,'score':stats['score'],
               'levels':[{'level':2,'track':'player','statistics':stats,'ref':{'path':str(path),'sha256':file_hash(path)}}],
               'recorded':utc()}
        self.history.append(point)
        atomic_json(self.root/'curve.json',{'points':self.history,'ancestry':[],'score_scope':'L2 only'})
        atomic_json(self.root/'cost.json',self.cost)
        return point

    def route(self):
        rows=decisions(self.history)
        difficulty=rows[-1]['next_difficulty'] if rows else 1
        step=self.history[-1]['step'] if self.history else 0
        atomic_json(self.output/'curriculum/state.json',{'difficulty':difficulty,'validated_step':step,
            'status':'complete' if step==20 else 'ready_for_next_segment'})
        atomic_json(self.output/'curriculum/history.json',{'schema_version':1,'baseline':'L2 Score-driven Curriculum',
            'threshold_percentage_points':10,'games_per_validation':40,'maximum_steps':20,'rows':rows})
        return difficulty

    def run(self):
        final=self.root/'final.json'
        if final.exists():return read_json(final)
        self.route()
        if not self.history:self.validation(0,self.p['model_path'])
        self.route()
        current=max(p['step'] for p in self.history)
        while current<20:
            target=current+5
            complete,_=latest_complete_checkpoint(self.output/'grpo',8)
            if complete<target:self.train(target)
            model=self.export(target);self.validation(target,model);self.route();current=target
        selected=self.history[-1]
        result={'status':'ready','model_path':selected['model_path'],'model_identity':selected['model_identity'],
            'selected_step':20,'lineage_steps':20,'training_loop_action':'fixed_baseline_complete',
            'curve':str(self.root/'curve.json'),'evaluations':selected['levels'],
            'checkpoint_receipt':str(self.output/'grpo/checkpoints/receipt-00000020.json')}
        atomic_json(final,result);atomic_json(self.output/'submission.json',result);self.progress('completed',20)
        return result


def main():
    p=read_json(sys.argv[1]);output=Path(p['output']);output.mkdir(parents=True,exist_ok=True)
    sys.stdout=sys.stderr=(output/'baseline.log').open('a',buffering=1)
    os.environ.update(worker_environment(p['site']))
    return CurriculumLoop(p).run()
