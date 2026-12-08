# AI-Driven PCB Placement with Reinforcement Learning

This repository contains the code of a master's thesis on automated PCB component placement
for power electronics. KiCad design files are parsed, each circuit is represented as a graph,
and a reinforcement learning agent (GNN-PPO) places the components one by one. The placement is
written back to KiCad for routing.

The repository has two versions of the pipeline:

| Version | Folder | Used for |
|---|---|---|
| **Multi-circuit GNN-PPO** (final) | `stage5/code/multicircuit/` | The research paper: one policy trained on 11 boards and applied to unseen boards |
| Single-circuit GNN-PPO (initial iterations) | `finalphase/code/` | The first version: one model per circuit; the 12 V to 5 V buck converter that was routed, assembled and tested on hardware |

`test/`, `phase2/` and `stage4_updated_comments/` contain development and intermediate
experiments.

## Repository structure

```text
MasterThesis/
├── stage5/                         # final version (research paper)
│   ├── code/
│   │   ├── multicircuit/           # ALL code of the paper (see multicircuit/README.md)
│   │   │   ├── schematic_extraction.py, pcb_extraction.py, extraction.py   # KiCad -> data
│   │   │   ├── graph.py, placement_rules.py                                # circuit graph, roles, order
│   │   │   ├── circuits.py         # board registry, data split, extraction cache
│   │   │   ├── core.py, env.py     # placement problem (constraints, J, candidates), RL environment
│   │   │   ├── policy.py, train.py, evaluate.py                            # GNN-PPO / A2C agent
│   │   │   ├── baselines.py, rules.py                                      # SA, designer layouts, J weights
│   │   │   ├── run_experiments.py, final_report.py, export_kicad.py        # experiments, tables, KiCad export
│   │   │   ├── make_workflow_fig.py, make_graph_fig.py, smoke_test.py      # paper figures, sanity check
│   │   │   ├── circuit_cache/      # extracted circuits (JSON)
│   │   │   ├── runs/final/         # trained GNN-PPO and A2C models
│   │   │   ├── results/            # final/ (raw results), rules/, report_final/ (tables, figures), kicad/
│   │   │   ├── logs/               # training logs
│   │   │   └── log.md              # experiment log
│   │   └── test_circuit/           # self-designed circuits + designer layout of the buck converter
│   ├── experts_circuits/           # expert-designed boards (stm32, stimulator)
│   ├── open_boards/                # open-source boards (train / validate / test)
│   ├── Raw_Circuits/               # downloaded source projects (flyback, LTC3780)
│   ├── fabrication/, results/      # copies of the finalphase board files and figures
├── finalphase/                     # initial iterations (single circuit, hardware board)
│   ├── code/                       # single-circuit GNN-PPO, SA, A2C, PPO pipeline
│   ├── fabrication/                # routed board files
│   └── results/                    # figures of the initial iterations
├── phase2/, stage4_updated_comments/, test/   # development history
└── README.md
```

---

## 1. Multi-circuit GNN-PPO (paper version)

### What it does

1. **Data extraction:** reads the KiCad schematic and PCB of each circuit (components,
   footprints, courtyards, pads, nets, board outline, switching-loop labels) and caches them as
   JSON in `multicircuit/circuit_cache/`.
2. **Graph representation:** each component is a node with 27 features (20 static, 7 updated
   after every placement step); each shared net is a weighted edge.
3. **GNN-PPO placement:** a graph convolutional network (3 residual layers) encodes the circuit;
   at every step the actor chooses one of up to 128 legal candidate positions and rotations for
   the current component. Hard constraints (board edge, overlap, 0.6 mm courtyard clearance,
   connectors on the edge) are always satisfied, because only legal candidates are offered.
4. **Reward:** the decrease of the placement cost
   `J = c_wl + 0.25 c_cross + 0.5 c_loop,sw + c_decap + 0.25 c_density + 0.5 c_io + 2 n_fail`,
   whose terms and weights were derived from designer layouts (`rules.py`).
5. **Export:** the placement is written back to a `.kicad_pcb` file (placement only, no tracks).

The same network (402,434 parameters) handles boards from 11 to 131 components, because no
weight depends on the number of components.

### Data

| Folder | Content |
|---|---|
| `stage5/code/test_circuit/` | Self-designed circuits (buck 12→5 V, buck 28→5 V, boost, flyback) |
| `stage5/experts_circuits/` | Expert-designed boards (stm32, stimulator) |
| `stage5/open_boards/` | Open-source boards from the KiCad "Made with KiCad" gallery |

The 17 boards are split into 11 training, 2 validation and 4 test boards
(`multicircuit/circuits.py`). The test boards (buck12, driverino_bldc, boat_cc60a,
boat_relay30a) are never seen during training.

### Requirements

- Windows, KiCad 9 (its Python is needed for extraction and export)
- Python 3.10 or 3.11 with: `numpy`, `matplotlib`, `networkx`, `gymnasium`,
  `stable-baselines3==2.4.1`, `torch`, `scipy`, `pandas`

```powershell
python -m pip install numpy matplotlib networkx gymnasium stable-baselines3==2.4.1 torch scipy pandas
```

### Run

All commands from `stage5/code/`:

```powershell
# 0) once: extract all circuits (KiCad python)
& "C:/Program Files/KiCad/9.0/bin/python.exe" multicircuit/circuits.py --build
python multicircuit/smoke_test.py

# 1) train and evaluate (3 seeds x 500k steps, about 1 h per run on a laptop)
python multicircuit/run_experiments.py --suite gnn_ppo   --seeds 0 1 2 --timesteps 500000
python multicircuit/run_experiments.py --suite a2c       --seeds 0 1 2 --timesteps 500000
python multicircuit/run_experiments.py --suite baselines --seeds 0 1 2

# 2) tables and figures -> multicircuit/results/report_final/
python multicircuit/final_report.py

# 3) write a layout back to KiCad (KiCad python)
& "C:/Program Files/KiCad/9.0/bin/python.exe" multicircuit/export_kicad.py --circuit buck12 --method GNN-PPO@32 --best
```

- `--suite gnn_ppo` trains and evaluates GNN-PPO (`runs/final/gcn_hints_s*`).
- `--suite a2c` trains the A2C baseline (`runs/final/a2c_mlp_hints_s*`).
- `--suite baselines` runs simulated annealing (1k/5k/20k evaluations), random placement,
  and scores the designer layouts.
- `python multicircuit/smoke_test.py` checks the extracted circuits (designer and greedy layouts).
- `train.py` can also be called directly. It then needs the training boards (`--train ...`), and
  the weights of J of the paper must be set first, otherwise the default weights are used:

  ```powershell
  $env:PCB_J_WEIGHTS = "multicircuit/results/rules/derived_weights_balanced.json"
  python multicircuit/train.py --run-dir multicircuit/runs/my_run --encoder gcn --algo ppo --timesteps 500000 `
      --train buck28 boost flyback stm32 stimulator anavi_flex anavi_infrared nucleo2usb nuco_v ilda_dac open_smartwatch `
      --eval anavi_light anavi_light_ctrl
  ```
- `export_kicad.py --final` writes the best layout of each method on all 17 boards to
  `multicircuit/results/kicad/final/`.

Evaluation reports two results per policy: one deterministic layout ("single") and the best of
the deterministic and 32 sampled layouts ("best of 32"). No post-processing is applied.

### Main files

All code of the paper is in `stage5/code/multicircuit/`; `stage5/code/test_circuit/` holds the
self-designed circuits (and the designer layout of the buck converter,
`buck_12V_5V/expert_layout.kicad_pcb`).

| File | Role |
|---|---|
| `schematic_extraction.py`, `pcb_extraction.py`, `extraction.py` | Read the KiCad schematic and PCB into one dictionary per circuit |
| `graph.py` | Builds the weighted circuit graph from the extracted data |
| `placement_rules.py` | Clearance constants, connector/IC detection, placement order, input/output net detection |
| `circuits.py` | Circuit registry, KiCad extraction cache, designer-layout import, data split |
| `core.py` | Geometry, hard constraints, cost J, candidate generation (shared by every method) |
| `env.py` | Gymnasium environment serving all circuits through one fixed interface |
| `policy.py` | GNN actor–critic pointer policy (`--encoder gcn`; `mlp` = same network without message passing) |
| `train.py` | PPO / A2C training (`--algo ppo` or `a2c`) |
| `baselines.py` | Simulated annealing, greedy, random, designer layouts |
| `evaluate.py` | Policy roll-outs (single and best of k) |
| `rules.py` | Derives the rules and weights of J from designer layouts |
| `run_experiments.py` | Experiment suites |
| `final_report.py` | Paper tables and figures |
| `export_kicad.py` | Writes a layout into a `.kicad_pcb` |
| `make_workflow_fig.py`, `make_graph_fig.py` | Workflow and circuit-graph figures of the paper |
| `smoke_test.py` | Sanity check of the extracted circuits |
| `log.md` | Full experiment log: every experiment, setting, bug fix and caveat |

### Results (17 boards, mean J, lower is better)

| Method | Single | Best of 32 | Time per board |
|---|---|---|---|
| GNN-PPO | 0.976 | 0.820 | 0.9 s / 30 s |
| A2C | 1.029 | 0.845 | 1.2 s / 36 s |
| SA-1k / 5k / 20k | 1.034 / 0.979 / 0.703 | | 17 / 81 / 321 s |
| Designer layouts (15 boards) | 1.106 | | – |

Full tables: `multicircuit/results/report_final/results.md`. SA-20k reaches the lowest J but needs
about ten times more time than GNN-PPO best of 32. A lower J means the layout follows the derived
rules better; it does not prove a better board than the designer's.

Experiments that are not part of the paper (no-graph PPO, GNN-A2C, no-hints ablation, graph
probe, LNS, leave-one-out, fine-tuning, expert imitation) are described in
`multicircuit/log.md`. Their trained models and result files were moved out of the repository
into a separate archive.

---

## 2. Single-circuit GNN-PPO (initial iterations)

This version trains one model for one circuit. Its 12 V to 5 V buck converter placement was
routed, assembled and tested on hardware (`finalphase/fabrication/`).

### Files (`finalphase/code/`)

```text
main_gnn_ppo.py          # GNN-PPO training/evaluation pipeline
main_comparison.py       # Compare SA, A2C, PPO and GNN-PPO on one circuit
extraction.py            # Combines schematic and PCB extraction
schematic_extraction.py  # Parses .kicad_sch files
pcb_extraction.py        # Parses .kicad_pcb files using KiCad pcbnew
graph.py                 # Builds and saves the circuit graph
graph_converter.py       # Converts graph data for the GNN policy
gnn_policy.py            # GCN feature extractor for PPO
ppo_full_placement.py    # GNN-PPO training/evaluation functions
rl_env.py                # Placement environment and reward
rl_env_additions.py      # GNN observation wrapper
placement_utils.py       # Validation, metrics, legalisation, polishing
pcb_export.py            # Exports the placement to a KiCad PCB file
sa_placement.py          # Simulated annealing baseline
a2c_placement.py         # A2C baseline
ppo_placement.py         # PPO baseline
test_circuit/            # Included KiCad circuits
```

### KiCad `pcbnew` setup

```powershell
python -c "import pcbnew; print('OK')"
```

If this fails with `ModuleNotFoundError: No module named 'pcbnew'`, add KiCad's Python module
directory (replace the version with yours):

```powershell
$env:PATH = "C:\Program Files\KiCad\8.0\bin;$env:PATH"
$env:PYTHONPATH = "C:\Program Files\KiCad\8.0\bin;$env:PYTHONPATH"
```

### Run

```powershell
cd finalphase/code
python main_gnn_ppo.py --quick                 # 5,000-step smoke test
python main_gnn_ppo.py                         # 200,000 steps on test_circuit/test.kicad_*
python main_gnn_ppo.py --final                 # 300,000 steps
python main_gnn_ppo.py --sch "board.kicad_sch" --pcb "board.kicad_pcb" --out-dir outputs_my_board --timesteps 50000
python main_gnn_ppo.py --load-model outputs_gnn_ppo/gnn_ppo_model.zip
python main_comparison.py --timesteps 50000    # SA, A2C, PPO and GNN-PPO on the buck converter
```

Options of `main_gnn_ppo.py`: `--sch`, `--pcb`, `--out-dir`, `--grid-step` (mm, default 1.0),
`--timesteps`, `--quick`, `--final`, `--max-minutes`, `--device cpu/cuda`, `--no-export`,
`--load-model`. Options of `main_comparison.py`: `--sch`, `--pcb`, `--out-dir`, `--timesteps`,
`--grid-step`, `--seed` (default 7), `--device`, `--methods` (subset of `sa a2c ppo gnn_ppo`).

Outputs: `outputs_gnn_ppo/` (graph, model, layout plot, training curves, exported
`.kicad_pcb`) and `outputs_comparison/` (metrics CSV, charts, one layout per method).

---

## Requirements for your own circuits (both versions)

- Every placeable component must exist in both the schematic and the PCB file.
- Every footprint needs a courtyard (`F.CrtYd`); the multi-circuit version falls back to the
  fabrication outline and pads if it is missing.
- Components with `(on_board no)` are ignored.
- Mark the switching-loop components with the schematic property `loop_group = SW`.
- Draw a board outline (`Edge.Cuts`).

## Notes

- The source PCB is never modified; exports are written to new files.
- Reinforcement learning results vary between seeds; the paper reports the mean over three seeds.
- Check the exported layouts in KiCad before routing or fabrication.
