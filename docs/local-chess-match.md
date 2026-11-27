# Qwen3-8B-Chess independent match

The user-selected student is `chess-grpo-v1-j000010/scaling/models/step-00000005`, cumulative 20 GRPO steps, identity `538b9b66bb6a26c8ed0589e5521f1474df114334a287fe8bb2a1b15f65ed16d1`. It is independent of the original fixed-GRPO step-20 baseline.

The opponent is the ChessArena RL model [ljcnju/Qwen3-8B-Chess](https://huggingface.co/ljcnju/Qwen3-8B-Chess), pinned at `9bf822f4090b9704c16354d8c55d6239925608ae`. `scripts/download_chess_opponent.py` downloads through `https://hf-mirror.com` and the project's whitelist proxy. It resumes incomplete byte ranges, verifies the four upstream LFS SHA-256 hashes, and preserves a model-identity receipt beside `assets/models/Qwen3-8B-Chess`. A short successful HTTP body must not be accepted as a complete shard. Existing partial bytes are retained for resume.

`configs/evaluation/qwen3-chess-20261106.json` defines one model-new / PREEMPTABLE / 1-H800 job. It plays 40 games (20 White / 20 Black), with 40 concurrent games sharing two local TP=1 vLLM servers on the same GPU. Student / opponent GPU fractions are 0.35 / 0.55; startup profiling is serialized. Each service accepts at most 40 sequences, with at most 40 total in-flight game requests across both sides. No DeepSeek API is used for these games.

Both players use the unchanged Chess-R1 non-thinking FEN/legal-SAN prompt, `enable_thinking=false`, a 16,384-token response budget, temperature 1, top-p 0.95, top-k 20, presence penalty 1.5, repetition penalty 1, and the last-box SAN parser. This follows the existing experiment protocol rather than claiming the original ChessArena paper's prompt or sampling settings. Preserve the downloaded Qwen chat template; its non-thinking switch adds the empty think block before generation. The 300-ply cap, fivefold repetition, other current draw rules, and random-legal fallback are unchanged. Inference and service readiness have no time deadline.

`scripts/submit_local_chess_match.py` freezes the source, checks the requested student identity, performs a cctl dry run, and persists the unique submission intent and task ID. The GPU worker waits for the verified download receipt if necessary, then records the resolved opponent identity before loading either model. A failed download is reported rather than treating an incomplete model as playable.

Runtime roots use `var/runtime/lc-<10-character hash>` rather than the full run ID. Before submission, a real UUID-named AF_UNIX socket is bound below the chosen TMPDIR and its byte length is receipted. Task 1492703 failed before any game because its full-name TMPDIR made vLLM's IPC path 113 bytes, exceeding Linux's 107-byte limit; this was not an inference timeout. Retain that run and use `--run-id chess-j10-s5-vs-qwen3-8b-chess-20261106-retry1` for the independent retry. The four opponent shards finished downloading and passed their upstream SHA-256 checks; retries reuse those verified files.

All logs and JSON are remote under `LLMGo!/var/runs/chess-j10-s5-vs-qwen3-8b-chess-20261106/`, with model files under `assets/models`, temporary download parts under `assets/models/.Qwen3-8B-Chess-parts`, and frozen source / submission receipts under `var/benchmarks/chess-j10-s5-vs-qwen3-8b-chess-20261106/`. A live replay index exposes every game to the existing read-only Web process. Each player's raw answer, requested prompt, parse/fallback details and actual moves are retained. One failed future does not prevent collecting other completed games.

The dashboard adds a Qwen3-8B-Chess section with its own experiment selection, W/D/L, win and score rates, progress and replay buttons. Both opponent panels feed separate banks into “学生 · 对局与复盘”; opponent labels and random fallback counts follow the selected game. Do not assign this opponent DeepSeek's 1800 anchor or silently publish an Elo for this match. The Meta-Agent campaign remains paused; this independent test does not advance or tune the research campaign.

The mainline cumulative 15-step comparison uses `j000008/scaling/models/step-00000005`,
identity `0b6c00ed85d443a0932c2a00690401a0416bb2d3680c4119b4ff6e8059a63cec`.
This is the solid-line step-15 model, separate from the rolled-back `j000007/step-10` branch.
Submit its independent 40-game test with:

```bash
/user/lyh4170/venvs/llmgo-rsi-control-20261022/bin/python -B \
  '/user/lyh4170/LLMGo!/scripts/submit_local_chess_match.py' \
  --config configs/evaluation/qwen3-chess-meta15-20261108.json
```

Use `--run-id` for a separately receipted retry. The plan and protocol retain the configured
cumulative training steps, and game records identify their actual match run. The default
configuration continues to select the cumulative 20-step student. Existing tasks keep their
frozen source, models and results. Both comparisons appear in the same Qwen3-8B-Chess panel.

The independent Qwen Meta round2 cumulative20 match uses
`configs/evaluation/qwen38-r2-c20-vs-qwen38-27b-20261127.json`: the selected student is
j000003/local-step15 (`78aae83e...`), and the opponent is the existing local
Qwen3.8-27B asset. One NORMAL job allocates2 H800, one TP=1 service per model.
Each side uses its own installed inference environment, BF16 and32K model context;
both play non-thinking with the same16,384-token chess response budget and prompt.
The40 games,20 per color, share40 concurrent lanes. The opponent is pinned by the
complete local model identity. No Codex tools, RL or external opponent API is used.
The local-match Web panel displays the recorded opponent model name for both
Qwen3-8B-Chess historical matches and the new Qwen3.8-27B comparison.
