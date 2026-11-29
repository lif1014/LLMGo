"""Training-only Python startup hook, inherited by Ray and spawned vLLM cores."""
import os

if os.environ.get('LLMGO_GRPO_UNLIMITED_RPC') == '1':
    import vllm.envs

    # vLLM 0.17 parses the environment as int: neither 0 nor an unset value
    # disables its deadline. Both execute_model and sample_tokens accept None.
    vllm.envs.environment_variables['VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS'] = lambda: None
    vllm.envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS = None

if os.environ.get('LLMGO_ROLLOUT_PROGRESS'):
    import importlib.util
    from pathlib import Path

    module_path = Path(os.environ['LLMGO_GRPO_FRAMEWORK'])/'src/llmgo/training/rollout_watchdog.py'
    spec = importlib.util.spec_from_file_location('llmgo_rollout_progress', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install_engine_progress()
