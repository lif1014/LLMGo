# DeepSeek Meta-Agent / Qwen3-8B student

This independent Phase 1 study starts from the official `Qwen/Qwen3-8B` checkpoint at `assets/models/Qwen3-8B`, downloaded through hf-mirror with a revision and file-hash receipt. DeepSeek-v4.1-flash uses thinking through the existing API provider. The student uses non-thinking and the fixed Chess-R1 prompt.

The Meta-Agent receives complete L2/L3 metrics, student responses and per-move game logs. It must review losing games before proposing RL changes. It selects training data from the verified full Lichess pool. RL, reward and hyperparameters may change. SFT, harness changes and skills are prohibited in this phase.

Use `configs/rsi/site.deepseek-qwen3-8b.json` with `scripts/prepare_research.py` to prepare an independent source, API home and memory. Start the prepared source with `scripts/start_rsi.sh`. Preparation does not initialize a campaign or submit training. The first startup measures L2/L3 before invoking the Meta-Agent.

Training defaults to 8 H800 cards in model-autosft/HIGH. After every five optimizer steps, save the native checkpoint and validate L2/L3 with 40 games each. One TP=1 vLLM replica serves the shared 80-game queue. The training allocation remains held through validation. The Meta-Agent chooses continue, replan or finish after both levels complete.

The experiment recipe inherits the existing Chess-R1 sampling settings: temperature 1, top-p 0.95, top-k 20, presence penalty 1.5, repetition penalty 1 and 16,384 response tokens. The reward uses the existing Searchless Chess 270M service. New selections and artifacts belong to the new campaign.

For the source prepared on 2026-12-01, start from the existing CPU devspace:

```bash
cd '/user/lyh4170/LLMGo!'
CLEAN='/user/lyh4170/LLMGo!/var/clean-starts/deepseek-qwen3-8b-20261201'
bash "$CLEAN/scripts/start_rsi.sh" \
  --site "$CLEAN/configs/rsi/site.research.json" \
  --campaign chess-grpo-deepseek-qwen3-8b-20261201
```

The existing dashboard lists the campaign after initialization. The shared asset model is read through the prepared source's `assets/models/Qwen3-8B` link.

## Select the student for a new study

The student is configurable independently of the Meta-Agent. `--student` accepts
`Qwen3.5-4B` or `Qwen3-8B`. Without it, preparation uses the site's `base_model`
and `student_model_name`, preserving existing launch commands. Both models are
already stored under `assets/models/` on the remote filesystem.

Run from the live repository, choose a new target and campaign name, and prepare:

```bash
cd '/user/lyh4170/LLMGo!'
CONTROL_PY='/user/lyh4170/venvs/llmgo-rsi-control-20261022/bin/python'
STUDENT='Qwen3.5-4B'  # Or Qwen3-8B
STUDY="deepseek-${STUDENT}-new-20261201"
CLEAN="/user/lyh4170/LLMGo!/var/clean-starts/$STUDY"

"$CONTROL_PY" scripts/prepare_research.py \
  --site configs/rsi/site.deepseek-qwen3-8b.json \
  --student "$STUDENT" \
  --target "$CLEAN"

bash "$CLEAN/scripts/start_rsi.sh" \
  --site "$CLEAN/configs/rsi/site.research.json" \
  --campaign "$STUDY"
```

Explicit student selection sets the model path, serving name, default recipe,
asset link and Meta-Agent instructions together. It also assigns a fresh
`var/meta-homes/<target-name>` and a short study-specific runtime path. The target
must be new; existing studies and their student checkpoint lineage are unchanged.
The Meta-Agent, full game feedback, training resources and evaluation protocol
remain those of the selected site profile. Switching students requires a new
study, rather than changing a running campaign's initial checkpoint.

## DeepSeek non-thinking final tests

The final-test API client sends both `thinking: {"type":"disabled"}` and
`reasoning_effort: "none"`. The current OpenAI-compatible provider can return
reasoning when only `thinking` is supplied. Live chess-prompt probes on
2026-12-03 confirmed that `reasoning_effort: "none"` returns zero reasoning
tokens. Evaluations still reject nonempty reasoning; it is never silently
discarded to make a thinking opponent count as non-thinking. New runs record
these request parameters in `final-test/protocol.json`. Existing frozen runs
keep their source and original evidence; retries use a new run directory.
