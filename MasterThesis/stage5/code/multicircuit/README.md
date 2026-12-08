# multicircuit: GNN-PPO placement for many circuits (paper code)

One placement policy is trained on 11 boards and applied to boards it has never seen. The
repository README (`../../../README.md`) explains the method, the commands and the results; this
file lists how the code is organised. Run everything from `stage5/code/`.

## Pipeline

| Step | File | What it does |
|---|---|---|
| 1. Data extraction | `schematic_extraction.py`, `pcb_extraction.py`, `extraction.py` | Read components, footprints, courtyards, pads, nets, board outline and switching-loop labels from KiCad (KiCad python) |
| | `circuits.py` | Circuit registry, train/validation/test split, cache in `circuit_cache/*.json`, designer layouts |
| 2. Graph | `graph.py` | Weighted circuit graph (nodes = components, edges = shared nets) |
| | `placement_rules.py` | Clearance constants, connector/IC detection, placement order, input/output net detection |
| 3. Placement problem | `core.py` | Geometry, hard constraints, objective J, candidate positions and their features |
| | `env.py` | Gymnasium environment for all circuits (padded to 136 nodes, 128 candidates) |
| 4. Agent | `policy.py` | GCN encoder + candidate encoder + actor + critic (`encoder="mlp"`: same network without message passing) |
| | `train.py` | PPO or A2C training (`--algo`), logging, checkpoints |
| | `evaluate.py` | Single deterministic layout and best of k sampled layouts |
| 5. Baselines | `baselines.py` | Designer layouts, greedy, random, simulated annealing (1k/5k/20k evaluations) |
| 6. Reward weights | `rules.py` | Derives the rules and weights of J from designer layouts → `results/rules/` |
| 7. Experiments | `run_experiments.py` | Suites `gnn_ppo`, `a2c`, `baselines` |
| | `final_report.py` | Tables and figures → `results/report_final/` |
| 8. Export | `export_kicad.py` | Writes a layout into a `.kicad_pcb` (placement only, KiCad python) |
| Figures | `make_workflow_fig.py`, `make_graph_fig.py` | Workflow and circuit-graph figures of the paper |
| Check | `smoke_test.py` | Designer and greedy layout of every cached circuit |

## Data and results

| Folder | Content |
|---|---|
| `circuit_cache/` | Extracted circuits (rebuild: `"C:/Program Files/KiCad/9.0/bin/python.exe" multicircuit/circuits.py --build`) |
| `runs/final/gcn_hints_s{0,1,2}/` | Trained GNN-PPO models (`final_model.zip`), training logs |
| `runs/final/a2c_mlp_hints_s{0,1,2}/` | Trained A2C models |
| `results/final/final.jsonl`, `a2c.jsonl`, `baselines.jsonl` | One row per method/board/seed (J, all terms, placement, time) |
| `results/rules/` | Rule derivation and the weights of J (`derived_weights_balanced.json`) |
| `results/report_final/` | Paper tables (`results.md`, `tables.tex`) and figures |
| `results/kicad/final/` | Exported KiCad boards |
| `log.md` | Experiment log with every setting, bug fix and caveat |

`final.jsonl` and `a2c.jsonl` also hold rows of variants that are not in the paper (no-graph PPO,
GNN-A2C, no-hints), and `final_report.py` still lists them in `results.md`; the paper uses only
the GNN-PPO, A2C, SA and designer rows. The models of those variants and the earlier experiments
were moved out of the repository (see `log.md`, section 12).

## Weights of J

The paper's J needs `PCB_J_WEIGHTS=multicircuit/results/rules/derived_weights_balanced.json`.
`run_experiments.py` and `smoke_test.py` set it automatically, and `final_report.py` reads the
file itself; set it yourself before calling `train.py`, `evaluate.py` or `baselines.py` directly.
Without it, `core.py` uses its default weights, which give different J values.
