# Shared candidate-scoring experiment

Run `improve_move_ranking.py`. Default ten-minute total watchdog. Outputs are
separate in outputs_candidate_ranking/run_...; existing PPO models are unchanged.

The scorer applies the same small network to every candidate. It receives
current/global encoder embeddings, component features, candidate pose and score,
changes relative to no-op, current position and a connectivity-weighted neighbour
position summary. The output is a correction to four times the existing
heuristic candidate score; a zero-initialized last layer starts exactly at the
heuristic ranking. The head does not flatten the complete candidate/position
arrays, reducing dependence on action slots and component count. This does not
make the existing PPO policy transferable across arbitrary boards.

Both message-passing and no-message variants share the same head and encoder
parameter counts within an architecture. The neighbour summary still uses
connectivity in both variants, as do other domain features; this ablation tests
message passing, not all use of graph information. The shared and original flat
architectures have different parameter counts and initialization. The experiment
tests weight sharing plus the heuristic prior as a package, not either alone.

The original saved training trajectories are divided by trajectory seed: the
largest seed is validation, the others training. All models receive the same
training states, 100 epochs, optimizer and supervised loss. Checkpoints are
selected by validation regret, including epoch zero. If zero is selected for a
shared scorer, its reported behavior is the original heuristic, not learned
improvement. The source experiment's old test states are excluded from the new
test observations and are not used for checkpoint selection.

After every checkpoint is frozen, two new trajectories (231/241 by default)
are collected and scored. Exact observations from the prior experiment are
excluded. Test labels do not guide checkpoint selection. Results still concern
related placement states on a single converter, not new-converter generalization.

`ranking.json` records train/validation/test metrics, selected epochs and parameter
counts. `report.md` compares all seeds and the heuristic. `test_dataset.npz` and
`test_manifest.json` preserve the fresh evaluation cases. Diagnostic `.pt` models
are not installed into PPO automatically. Even improved single-step ranking
must be checked in full placement trajectories before claiming better layouts.
