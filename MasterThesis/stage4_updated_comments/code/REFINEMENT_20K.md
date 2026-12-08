# Greedy-start PPO refinement

Run `main_gnn_ppo_refine_20k.py` in the existing environment. It reuses the
supervised 30-minute budget and 20k target, writing timestamped results under
`outputs_gnn_ppo_refine_20k`. The older placement-from-scratch runner is preserved.

1. Build and validate a greedy placement. Save it immediately as JSON, PNG and
   `greedy_baseline.kicad_pcb`. If no valid greedy start exists, stop explicitly;
   no exhaustive repair is started.
2. Train a fresh GNN/PPO policy from that complete layout. Every episode starts
   from the same baseline. Connectors are fixed; other components receive two
   passes by default (`--sweeps`). Action space: no-op, 8 translation directions
   at 1/2/4 mm, and in-place rotations of 90/180/270 degrees (28 operators).
3. Reject geometry-invalid proposals without moving anything. Their candidate
   validity flag is zero and reward penalty is 0.01; no-op always exists. Valid
   moves may temporarily worsen electrical cost to permit exploration. Reward is
   `10 * (cost_before - cost_after)` minus rejection penalties. No episode
   completion bonus is used in refinement. Best valid visited states are retained.
4. Compare initial greedy, exact greedy coordinate descent, deterministic PPO
   refinement and sampled PPO refinement. Evaluate their best visited valid
   states using the same electrical objective. Label the selected method and
   record improvements relative to initial greedy. PPO is not credited for
   greedy local improvements.
5. Select/export only a valid result whose cost is no worse than initial greedy.
   This safeguard preserves baseline quality but is not an electrical sign-off.

The saved refinement policy is `gnn_ppo_refinement_model.zip`. Its action space
differs from end-to-end placement models; those old policies cannot initialize
this stage. `--load-model` accepts a refinement model for evaluation only.
Checkpoints are saved at completed update boundaries, as in the 20k runner.

The watchdog still includes startup through export; 20k steps are not guaranteed
if time expires. The greedy baseline is saved before training so an interrupted
run retains a valid starting artifact. Partial evaluations are explicitly marked.

This remains a local search: it does not move connectors or swap components,
and cannot reach positions requiring an intermediate invalid move. Do not claim
PPO improvement unless it beats both initial greedy and the greedy local baseline
on comparable seeds/budgets. Use the new test before a longer training run.
