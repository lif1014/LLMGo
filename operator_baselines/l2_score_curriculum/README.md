# Operator-only L2 Score-driven Curriculum

One 8-H800 HIGH job starts from the original Qwen3.5-4B and performs20 native GRPO
steps, retaining optimizer/RNG/native checkpoints. Step0/5/10/15/20 use the existing
40-game L2 protocol. Start D1; promote one band when adjacent validation scores
increase by at least10 percentage points. Compare integer half-points (delta>=8).
No demotion. The last20-step checkpoint is always delivered. With four training
segments, D5 cannot be trained even if every comparison passes.

D1:[600,1000), D2:[1000,1400), D3:[1400,1800), D4:[1800,2200), D5:[2200,infinity).
Use only the verified training-only Lichess pool; retain every available solver
position for each rating-filtered puzzle. Runtime records source hashes, per-band
IDs/category statistics, sampled prompt IDs and every promotion decision. Sampled
prompts include proposals later rejected by native whole-group length filtering;
accepted training groups remain in the original GRPO diagnostic tables.

The immutable recipe points to a fixed manifest of all5 bands. A generated
operator-only dataset resolves the active band. Native loader checkpoints resume
exactly in-band; a band change keeps the saved sampler RNG and resets only its
cursor against the new dataset. Model/optimizer restoration and the KL reference
remain the original native GRPO implementations. No Meta calls or human review.

The operator_baselines directory is excluded from ordinary source snapshots and is
not packaged into future clean-start Meta inputs. `install.py` places its plugin
only in this baseline's independent frozen source. It never patches old campaign
snapshots, shared training defaults or Meta instructions.
