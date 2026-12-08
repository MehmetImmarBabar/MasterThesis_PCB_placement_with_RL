# Run the original buck converter

Open and run `run_buck_ppo.py` in the existing thesis Python environment.
It defaults to test_circuit/Buck_converterjlcpcb.kicad_sch and the matching PCB
(11 placeable components, LM2596). `test.kicad_sch` is a different TPS54331 circuit.

Current encoder version: `dynamic_nodes_v2`. Each node receives 11 static
component attributes plus current normalized x/y, placed flag, and sin/cos
rotation before graph message passing. The `node_feats` observation key still
stores only the cached static attributes; the encoder joins the live geometry
on every forward pass. Unplaced-node geometry is zeroed. The electrical netlist
adjacency remains cached, but each batch item uses its own matrix.

The no-message encoder has the same dynamic inputs, parameters and initialization
with identity adjacency. Both variants use the same environment, candidate moves,
objective and PPO settings. Version 2 disables the manually biased GCN initialization.
Both actors still share the explicit heuristic prior; this compares message
passing, not the use of all domain knowledge. Gamma remains 1 for finite-horizon
cost-delta rewards; their telescoping identity does not require identical lengths.
The refinement horizon is fixed within each circuit/run.

The buck runner prepares fresh version-2 models and records their version in
the manifest, scorer checkpoints, PPO models and experiment report. It rejects
an incompatible prepared scorer version. Legacy static model classes remain
available to inspect prior runs; old results are not version-2 results.
The legacy train_gnn_ppo entry point now prints its exact encoder version and
an explicit LEGACY STATIC TRAINING notice. It validates that environment and
encoder modes match and saves the encoder version on the PPO model.

The single runner performs:

1. Extract the buck, report functional roles and build a valid greedy start.
2. Generate fresh buck labels on two training trajectories and a separate
   validation trajectory, removing exact observation overlap.
3. Prepare buck-only shared scorers for both encoders at seeds 7/17/27.
4. Compare exact greedy, heuristic, frozen scorer, warm-initialized PPO and
   random-neural-initialized PPO. Both PPO conditions retain the heuristic prior.
5. Save per-move results, models, checkpoints, plots and representative PCBs.

Default PPO budget: 2,500 steps per model, 12 trials, both encoders, three seeds.
All trials must finish matching step/update budgets. The 30-minute total
supervisor includes preparation, training, evaluation and exports. A timeout
preserves completed artifacts and is not a completed balanced experiment.

No saved boost model is loaded. No source schematic or PCB is edited. The buck's
external input net `VDC` is explicitly annotated because it precedes protection
diode D1; its protected regulator input rail is still detected separately.
The output annotation is `V_out`. These reviewed run-level annotations are
stored in buck_configuration.json and reused in all training/evaluation graphs.
Source SHA-256 checks prevent using prepared scorers after circuit files change.

Results are under outputs_buck_ppo_dynamic/run_... (separate from old buck runs):

- `report.md`: comparison table, equal-budget status and greedy/heuristic controls.
- `experiment.json`: detailed costs, seeds, training budgets and trajectories.
- `run_status.json`: completion/timeout/failure and total runtime.
- `preparation.json`, `roles.json`, `functional_relationships.json`: diagnostics.
- `buck_preparation/`: buck scorer checkpoints, labels, annotations and splits.
- `buck_*.png`, `buck_*.kicad_pcb`: original-start best-state previews/exports.
- PPO `.zip` models, rollout checkpoints and per-start best-placement JSON.

Representative exports use seed 17, declared before evaluation. They are
best-visited states; terminal results are also retained. Geometry validity
does not establish routed electrical performance. These are development tests
on the buck, not cross-converter generalization results.

Share `report.md` and `experiment.json` from the newest completed run. For a
failure, share the final terminal lines and `run_status.json` instead.

Optional execution check:
`run_buck_ppo.py --seeds 7 --timesteps 100 --epochs 5 --max-minutes 5`.
That verifies execution, not placement-learning quality.

For another buck source, pass `--sch PATH --pcb PATH` and review `--input-nets`
and `--output-nets`. Unknown configured net names fail early. The workflow
prepares new models for those files rather than reusing incompatible models.

Legacy reporting repair: main_comparison.py now reports pure final `Electrical
cost`, not a reconstructed `Reward`. It never invokes the stateful delta-reward
function on a completed layout. That older multi-algorithm runner retains its
own training setups; use run_buck_ppo.py for the matched neural comparison.
