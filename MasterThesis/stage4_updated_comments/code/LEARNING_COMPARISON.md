# Controlled learning comparison

Current policy version: `legal_refinement_v1`. Both neural variants exclude
illegal moves from their categorical distributions during rollout, optimization
and prediction, using candidate validity flags already present in observations.
The no-op remains legal. Older saved models retain their original unmasked
behavior when loaded; do not label old results as masked-policy results.

The comparison now defaults to `--move-set fine` (0.25/0.5/1 mm) for all
controls and both neural methods. `--move-set coarse` restores 1/2/4 mm.
These are experimental translation distances, not universal board-size rules;
rotations remain 90/180/270 degrees. Move radii are saved in model metadata
and results. Evaluating a model with different radii is rejected, even though
both move sets have 28 actions. Existing refinement runners retain coarse moves.
Every comparison evaluation saves a per-step trace, objective-term changes and
terminal deterioration from its best visited layout. The best state is already
preserved separately; terminal regressions remain visible for assessing learning.

`trace_refinement.py RUN_DIRECTORY` replays saved models with their original
move meanings and compares coarse/fine greedy searches without retraining.
Output: `trajectory_diagnostics.json`. This tests the same circuit only.

`diagnose_refinement.py RUN_DIRECTORY` probes saved models on the same unchanged
baseline states, scoring every legal action for each movable component. It
writes `move_diagnostics.json` with illegal/no-op/improving action probabilities
and available reward improvements. These probes are not full trajectory scores.

Run `compare_learning.py` using the thesis Python environment. Default: seeds
7, 17, 27, exactly 5,000 target steps per model and no per-model time cap.
Every rollout divides the step target exactly. The report verifies actual
steps and optimizer epochs for all six trials before marking the budgets equal.
Untrained evaluation RNG use is reset before training each seeded model.
The supervisor enforces `--max-minutes 30` across imports, all training trials,
and evaluation. It stops only its own worker and preserves completed models
and saved evaluations. `run_status.json` distinguishes completion, timeout,
failure and interruption. Per-model caps are checked at environment
steps when explicitly enabled with `--train-seconds`; optimization may overrun
those soft caps. Actual steps and updates are recorded. If a
cap truncates a rollout, its partial data may not receive an optimizer update.
For equal-step comparison leave `--train-seconds 0`. A run finishing all trials
with unequal steps/updates is marked `completed_unequal_budgets`. A total timeout
is incomplete, even if some trials completed; partial aggregates are diagnostic
only and must not be presented as a balanced comparison.

Methods share a single saved valid greedy start, objective, moves, constraints,
PPO hyperparameters and evaluation seeds. Each learning method is evaluated
before and after training, deterministically and with one sampled trajectory
per seed. No-op, random valid moves and exact greedy local search are controls.
Terminal and best-visited costs are both retained: best-visited includes the
starting layout, so it cannot alone prove learning. Random exploration may also
find an improvement. Greedy search scores many candidate states per step; its
wall time is reported, and equal episode length is not equal computational work.

The no-message ablation replaces adjacency by identity in the existing encoder.
It is a per-node MLP with identical trainable parameter count, initialization,
pooling, observations and actor/critic heads. Graph-derived input features and
heuristic candidate scores remain shared. This isolates message passing, not
the contribution of every graph-derived feature or heuristic.

Outputs: timestamped `comparison.json`, baseline positions and six models.
Compare paired seed-level terminal/best costs and physical metrics, validity,
training/evaluation time and parameter counts. Do not select the best seed as
the headline result. Three seeds are an initial diagnostic, not strong evidence.
The same board is used for training and evaluation, so this tests optimization
on that board only. Repeat on separate converters with a compatible transfer
protocol before claiming generalization across circuits or board sizes.

Smoke check: `compare_learning.py --seeds 7 --timesteps 20 --train-seconds 30`.
Short smoke runs check execution, serialization and evaluation, not efficacy.
The console prints TRIAL 1/6 through TRIAL 6/6 for the default configuration;
the PPO step counter starts again for each trial. A timeout leaves a partial
comparison and must not be described as a completed balanced experiment.
