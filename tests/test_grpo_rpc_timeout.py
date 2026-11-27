"""Check real interpreter startup and inheritance without requiring local vLLM."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_training_hook_inherits_to_child_and_preserves_normal_processes(tmp_path):
    package=tmp_path/'vllm';package.mkdir();(package/'__init__.py').write_text('')
    (package/'envs.py').write_text("import os\nenvironment_variables={'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS':lambda:int(os.getenv('VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS','300'))}\ndef __getattr__(name):return environment_variables[name]()\n")
    startup=Path(__file__).resolve().parents[1]/'src/llmgo/training/rpc_startup'
    env={**os.environ,'PYTHONPATH':os.pathsep.join([str(startup),str(tmp_path)]),
         'LLMGO_GRPO_UNLIMITED_RPC':'1','VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS':'1'}
    query='import vllm.envs,json;print(json.dumps(vllm.envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS))'
    parent='import subprocess,sys,vllm.envs;assert vllm.envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS is None;subprocess.run([sys.executable,"-c",'+repr(query)+'],check=True)'
    result=subprocess.run([sys.executable,'-c',parent],env=env,text=True,capture_output=True,check=True)
    assert json.loads(result.stdout) is None
    env.pop('LLMGO_GRPO_UNLIMITED_RPC')
    result=subprocess.run([sys.executable,'-c',query],env=env,text=True,capture_output=True,check=True)
    assert json.loads(result.stdout)==1
