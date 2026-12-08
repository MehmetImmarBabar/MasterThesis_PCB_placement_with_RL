# Supervised action-scoring diagnostic

Run `supervised_move_ranking.py` in the thesis Python environment. This separate
experiment does not overwrite PPO checkpoints, placement outputs or objectives.
Default source: the completed equal-budget comparison `run_20261029_145105_763225`.
Use `--source-run PATH` for a different completed comparison with baseline.json.
The source schematic and PCB must still match that baseline; this is a local
experiment, not an archival reconstruction of files modified since that run.

Three mixed greedy/random legal trajectories provide training states; two
different trajectories provide test states. Every legal action is scored with
the exact electrical objective. The diagnostic removes duplicate observations
within each split and excludes any training observation from the test split.
It records fingerprints, trajectory seeds and step indices in split_manifest.json.
This prevents exact observation leakage, but the states remain related and
belong to the same board. It is not an independent-circuit generalization test.

Both models use the existing feature extractors and a matched 256/128 scoring
head, trained for 100 epochs at each of three seeds. Targets combine a tie-aware
best-action imitation loss with a smaller Huber regression term on gain*1000.
Scaling affects the supervised regression only, not the placement objective.
Illegal actions are excluded from the loss and evaluation. No-op is always legal.
The test split is evaluated after the fixed training budget; it is not used for
checkpoint selection. Training accuracy is reported to distinguish failure to
fit from failure on new trajectory states.

Metrics: oracle match allowing ties, improving choice rate when an improvement
exists, harmful choice rate, mean selected gain and regret versus the best move.
No-op and the existing heuristic candidate score are controls. Oracle match
alone is insufficient: many states may have no useful move or multiple ties.
Small improvements can count as hits; regret retains their actual cost scale.

Interpretation: high training and test scores support learnable immediate move
scoring, suggesting PPO exploration/credit assignment deserves attention. Low
training scores suggest representation, optimization, model or label issues;
high train/low test suggests overfitting. This experiment alone cannot identify
a single cause, show good multi-step placement, or establish a GNN advantage.
No supervised models are automatically installed into PPO.

Outputs under outputs_move_ranking/run_...: report.md, ranking.json, dataset.npz,
split_manifest.json and diagnostic .pt models. These are not SB3 PPO checkpoints.
The lightweight supervisor enforces a ten-minute total limit by default.
