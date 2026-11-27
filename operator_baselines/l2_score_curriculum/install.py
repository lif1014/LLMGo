"""Materialize the baseline plugin only inside its own frozen source."""
from pathlib import Path
import shutil


def install(source):
    source=Path(source);operator=source/'operator_baselines/l2_score_curriculum'
    package=source/'src/llmgo/_operator_baseline';package.mkdir(parents=True)
    (package/'__init__.py').write_text('')
    for name in ('policy.py','native.py','launcher.py','runner.py'):
        shutil.copy2(operator/name,package/name)
    train=source/'scripts/train_chess_r1.py';text=train.read_text()
    old='    from llmgo.training.chess_r1_verl import atomic, progress, ChessR1TaskRunner'
    new='    from llmgo.training.chess_r1_verl import atomic, progress\n    from llmgo._operator_baseline.native import CurriculumTaskRunner as ChessR1TaskRunner'
    if old not in text:raise ValueError('Native entrypoint changed; review before baseline installation')
    (source/'scripts/_baseline_native_train.py').write_text(text.replace(old,new))
    train.write_text('from pathlib import Path\nimport sys\nsys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))\nfrom llmgo._operator_baseline.launcher import main\nif __name__=="__main__": main()\n')
    (source/'scripts/run_l2_curriculum_baseline.py').write_text('from pathlib import Path\nimport sys\nsys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))\nfrom llmgo._operator_baseline.runner import main\nif __name__=="__main__": main()\n')
