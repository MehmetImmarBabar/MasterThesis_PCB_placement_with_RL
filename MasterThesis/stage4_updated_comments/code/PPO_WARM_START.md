# PPO actor initialization comparison

Run `compare_ppo_warm_start.py` using the thesis Python environment.
This is the PPO initialization runner; `evaluate_frozen_placements.py` does not
train PPO. Outputs are separate under outputs_ppo_warm_start/run_....

Defaults: two encoders (no-message/GNN), three model seeds (7/17/27), two PPO
initialization conditions, 2,500 steps per model, 500-step rollouts and 100-step
batches. That is 12 training trials and 30,000 environment steps in total.
Each trial completes five rollouts and 50 optimizer epochs. No per-model timer
truncates training; the 30-minute total watchdog includes all stages. If the
machine cannot finish, the report is incomplete, not an equal-budget result.
`--timesteps 5000` requests a longer experiment; allow more total time if needed.

Conditions:

- Frozen scorer: no PPO updates, three shared starting layouts per seed.
- PPO warm: actor weights loaded from the validated supervised shared scorer.
- PPO random: same actor architecture and fixed heuristic prior, random neural
  weights. This is not a uniform or heuristic-free policy.

Both PPO variants have independently trainable actor and critic encoders.
Their critics are identically seeded and checked for equality before training;
both optimizer states start fresh. Only the actor receives supervised weights.
The policy directly uses the existing CandidateMoveRanker, preserving its raw
scores and legal deterministic decisions before training. The categorical
distribution uses scale 1 for both PPO conditions. Random sampling during
training is different from frozen deterministic inference; warm initialization
does not guarantee a near-deterministic rollout policy.

All actor and critic parameters belong to the optimizer. Legal masks apply in
rollout, PPO log-probability reevaluation and prediction. The value head is
separate from the actor; critic updates cannot silently overwrite the frozen
reference. Tests verify score transfer, masks, log-probability consistency,
actor updates and save/reload behavior.

PPO trains from the original valid greedy placement. Evaluation freezes each
resulting actor and runs two sweeps from the same original/perturbed starts
used in the frozen test. All model seeds are reported, with mean best/final
cost, validity and inference time. Actual training steps, optimizer epochs,
training time, actor weight change, completed checkpoints, best placements and
full move traces are saved. Completed models use atomic .zip replacement.

The report explicitly verifies equal training budgets. No winner is selected
from the best seed. All results are same-board local refinement, not tests of
new converter generalization. A gain over the frozen scorer would support
added value from PPO; executing updates alone does not establish that gain.

Files: `report.md`, `experiment.json`, `starts.json`, PPO `.zip` models,
completed rollout checkpoints and per-start best-state JSON snapshots.
The default experiment does not overwrite or automatically install a winner.

Quick execution check:
`compare_ppo_warm_start.py --seeds 7 --timesteps 100 --max-minutes 5`.
This checks both encoders and initialization conditions; it is not an efficacy test.
