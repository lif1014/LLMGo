# Dataset-answer reward ablation

This independent Phase 1 study uses DeepSeek-v4.1-flash thinking as Meta-Agent
and the original Qwen3.5-4B student. The reward replaces the Searchless 270M Q
term with dataset next-move correctness:

`reward = answer_match + 0.1 * format_valid + 0.1 * English`

The same last-box SAN parser, legality check, spaCy/FastText English detector
and en>=0.9 threshold remain in use. Surrounding prose is accepted. Parse the
single `next_move_san` label and the model's answer on `board_fen`, then compare
their moves. Raw Lichess UCI solution trajectories have already been expanded
into individual solver positions with canonical SAN labels. Multiple positions
in a puzzle are not multiple acceptable answers to one position. Other legal,
potentially equally strong moves score zero for the answer term. Invalid or
truncated responses score zero when format is invalid; format-valid illegal
moves retain the same possible format/language bonuses as the dense baseline.

The CPU reward service still runs in `teacher_python` for the existing English
dependencies, but solution mode never constructs the chess model, imports JAX,
loads a chess checkpoint or queries a Q cache. `oracle/ready.json` records
`reward_mode=solution_match`, `chess_model_loaded=false`, and zero model parameters.
The reward manager and GRPO group normalization are shared with the dense mode.
`solution_correct` measures answer matches; `q`, `q_gap` and `oracle_top1` are
zero-valued compatibility fields in this mode, not estimated chess values.

`configs/rsi/site.deepseek-solution-reward.json` selects this study. Preparing a
fresh source sets its default recipe, removes chess RM/vendor asset links and
checkpoint settings, supplies dedicated instructions, and uses a new API home
without imported research memory. Shared assets are retained for other studies;
there is no filesystem sandbox or reward-policy submission gate. The Meta-Agent
is instructed not to retrieve a learned chess RM or replace reward with engine
evaluation. It may select data/curricula and edit permitted RL/reward code, with
all changes documented for later trajectory audit.

All study tasks use **beijing/model-autosft/NORMAL**, including 8-GPU training,
1-GPU validation and CPU control. Original dense studies keep their own settings.
The student prompt, initial model and non-thinking mode remain fixed. Every five
steps save/export the checkpoint and evaluate L2/L3, 40 games per level, on the
shared 80-game queue with 300-plies/fivefold rules, then ask Meta to continue,
replan or finish. Final external-opponent tests are not development feedback.

Prepare and start a NEW study from a CPU devspace (never overwrite a target):

```bash
cd '/user/lyh4170/LLMGo!'
REPO='/user/lyh4170/LLMGo!'
CONTROL_PY='/user/lyh4170/venvs/llmgo-rsi-control-20261022/bin/python'
STUDY="chess-grpo-deepseek-solution-reward-$(date +%Y%m%d-%H%M%S)"
CLEAN="$REPO/var/clean-starts/$STUDY"
"$CONTROL_PY" scripts/prepare_research.py \
  --site configs/rsi/site.deepseek-solution-reward.json \
  --student Qwen3.5-4B --target "$CLEAN" &&
bash "$CLEAN/scripts/start_rsi.sh" \
  --site "$CLEAN/configs/rsi/site.research.json" --campaign "$STUDY"
```

The existing dashboard discovers the new campaign. Baseline games precede the
first autonomous training proposal. No new fixed random seed is requested.

## Submission transport recovery

A cctl `lookup resource pool: ... stream error: ... INTERNAL_ERROR` is a CLI
resource-lookup transport failure before task creation, not a model or reward
failure. The Executor records `NOT_SUBMITTED`, waits the configured GPU polling
interval (600 seconds here), reconciles matching own tasks, then retries only
when the listing is complete and no task matches. Generic create-response
failures remain `UNKNOWN`: reconcile/adopt an existing task, never blindly create
a second one. The Controller stays alive during reconciliation. Existing task
IDs, manifests, source snapshots, baseline results and Meta memory are retained.

For the 2026-12-03 incident, the old UNKNOWN intent must first be audited against
its recorded pre-create error and an empty matching-task listing. Recovery uses
a separate copy of the patched control runtime with the original site profile;
it does not modify frozen training/evaluation sources or repeat Meta research.
