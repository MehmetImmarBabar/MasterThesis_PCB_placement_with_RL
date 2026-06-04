# AI-Driven PCB Placement with Reinforcement Learning

This repository contains the code for a master's thesis on automated PCB component
placement for power electronics. The final implementation uses KiCad design files,
extracts component and netlist information, builds a circuit graph, and trains a
reinforcement learning placement agent.

The main final code is in:

```text
finalphase/code/
```

The earlier `test/` and `phase2/` folders contain development and intermediate
experiments. Use `finalphase/code/` to run the final thesis pipeline.

## What the Code Does

The final pipeline performs these steps:

1. Reads KiCad schematic and PCB files.
2. Extracts component values, footprints, courtyards, pads, nets, and board size.
3. Builds a weighted circuit graph from the extracted connectivity.
4. Trains or loads a GNN-PPO placement model.
5. Evaluates the trained policy and legalizes/polishes the final placement.
6. Exports the optimized placement back into a KiCad `.kicad_pcb` file.
7. Saves layout plots, training curves, model files, and comparison metrics.

## Repository Structure

```text
finalphase/
  code/
    main_gnn_ppo.py          # Main final GNN-PPO training/evaluation pipeline
    main_comparison.py       # Compare SA, A2C, PPO, and GNN-PPO
    extraction.py            # Combines schematic and PCB extraction
    schematic_extraction.py  # Parses .kicad_sch files
    pcb_extraction.py        # Parses .kicad_pcb files using KiCad pcbnew
    graph.py                 # Builds and saves the circuit graph
    graph_converter.py       # Converts graph data for the GNN policy
    gnn_policy.py            # GCN feature extractor for PPO
    ppo_full_placement.py    # GNN-PPO training/evaluation functions
    rl_env.py                # PCB placement environment and reward logic
    rl_env_additions.py      # GNN observation wrapper/environment extension
    placement_utils.py       # Validation, metrics, legalization, polishing
    pcb_export.py            # Exports optimized placement to KiCad PCB file
    sa_placement.py          # Simulated Annealing baseline
    a2c_placement.py         # A2C baseline
    ppo_placement.py         # PPO baseline
    test_circuit/            # Included KiCad circuits for running the code
    outputs_gnn_ppo/         # Generated GNN-PPO outputs
    outputs_comparison/      # Generated comparison outputs

  results/                   # Figures used in the thesis/report
  fabrication/               # Final PCB/fabrication-related files
```

## Requirements

The code was developed for Windows with KiCad installed.

Required software:

- Python 3.10 or 3.11
- KiCad with the Python `pcbnew` module available
- A working C/C++ runtime for PyTorch, if required by your Python installation

Required Python packages:

```text
numpy
matplotlib
networkx
gymnasium
stable-baselines3
torch
```

Install the Python packages with:

```powershell
python -m pip install --upgrade pip
python -m pip install numpy matplotlib networkx gymnasium stable-baselines3 torch
```

## KiCad `pcbnew` Setup

The PCB extraction and export code uses KiCad's `pcbnew` Python module. If this
works, the following command should print `OK`:

```powershell
python -c "import pcbnew; print('OK')"
```

If it fails with `ModuleNotFoundError: No module named 'pcbnew'`, add KiCad's
Python module directory to your environment. On Windows this is usually inside
the KiCad installation folder, for example:

```powershell
$env:PATH = "C:\Program Files\KiCad\8.0\bin;$env:PATH"
$env:PYTHONPATH = "C:\Program Files\KiCad\8.0\bin;$env:PYTHONPATH"
python -c "import pcbnew; print('OK')"
```

If you use another KiCad version, replace `8.0` with your installed version.

## Quick Start

Open PowerShell in the repository root and move into the final code folder:

```powershell
cd "finalphase/code"
```

Run a short smoke test:

```powershell
python main_gnn_ppo.py --quick
```

This trains for 5,000 timesteps and writes outputs to:

```text
finalphase/code/outputs_gnn_ppo/
```

Expected outputs include:

```text
graph.pkl
gnn_ppo_model.zip
layout_gnn_ppo.png
training_curves.png
gnn_ppo_placement.kicad_pcb
```

## Run the Final GNN-PPO Pipeline

Standard run:

```powershell
python main_gnn_ppo.py
```

This uses the default included test circuit:

```text
test_circuit/test.kicad_sch
test_circuit/test.kicad_pcb
```

By default, the standard run trains for 200,000 timesteps.

Full run:

```powershell
python main_gnn_ppo.py --final
```

This trains for 300,000 timesteps.

Custom timestep run:

```powershell
python main_gnn_ppo.py --timesteps 50000
```

Run with a maximum wall-clock time:

```powershell
python main_gnn_ppo.py --timesteps 200000 
```

Run on CUDA, if PyTorch and your GPU support it:

```powershell
python main_gnn_ppo.py --device cuda
```

Skip PCB export:

```powershell
python main_gnn_ppo.py --quick --no-export
```

Load an existing trained model instead of training again:

```powershell
python main_gnn_ppo.py --load-model outputs_gnn_ppo/gnn_ppo_model.zip
```

## Run on a Different KiCad Circuit

Provide both a schematic and PCB file:

```powershell
python main_gnn_ppo.py `
  --sch "path/to/your_board.kicad_sch" `
  --pcb "path/to/your_board.kicad_pcb" `
  --out-dir "outputs_my_board" `
  --timesteps 50000
```

Important requirements for custom circuits:

- Each placeable component must exist in both the schematic and PCB file.
- Each footprint must have a valid `F.CrtYd` courtyard.
- Components with `(on_board no)` are ignored.
- Schematic symbols without normal reference designators are ignored.
- The optional schematic property `loop_group = SW` marks switching-loop
  components for the switching-loop reward.

If a footprint is missing a courtyard, the extraction step will stop and print the
component reference that must be fixed in KiCad.

## Compare Placement Methods

To compare Simulated Annealing, A2C, PPO, and GNN-PPO on the same circuit:

```powershell
python main_comparison.py --timesteps 50000
```

By default, this uses:

```text
test_circuit/Buck_converterjlcpcb.kicad_sch
test_circuit/Buck_converterjlcpcb.kicad_pcb
```

Outputs are written to:

```text
finalphase/code/outputs_comparison/
```

Expected outputs include:

```text
comparison_metrics.csv
comparison_results.txt
charts/
sa/layout_sa.png
a2c/layout_a2c.png
ppo/layout_ppo.png
gnn_ppo/layout_gnn_ppo.png
```

Run only selected methods:

```powershell
python main_comparison.py --methods sa gnn_ppo --timesteps 50000
```

## Main Command-Line Options

For `main_gnn_ppo.py`:

```text
--sch PATH          Path to input .kicad_sch file
--pcb PATH          Path to input .kicad_pcb file
--out-dir PATH      Output directory
--grid-step FLOAT   Placement grid resolution in mm, default 1.0
--timesteps INT     Training timestep budget
--quick             5,000 timestep smoke test
--final             300,000 timestep full run
--max-minutes N     Stop training after N minutes
--device cpu/cuda   Training device
--no-export         Do not write a KiCad PCB output file
--load-model PATH   Load a saved model instead of training
```

For `main_comparison.py`:

```text
--sch PATH          Path to input .kicad_sch file
--pcb PATH          Path to input .kicad_pcb file
--out-dir PATH      Output directory
--timesteps INT     Training timestep budget for RL methods
--grid-step FLOAT   Placement grid resolution in mm, default 1.0
--seed INT          Random seed, default 7
--device cpu/cuda   Training device
--methods ...       Subset of: sa, a2c, ppo, gnn_ppo
```

## Troubleshooting

### `ModuleNotFoundError: No module named 'pcbnew'`

KiCad's Python module is not visible to Python. Add KiCad's `bin` directory to
`PATH` and `PYTHONPATH`, or run the script with a Python environment that can
import `pcbnew`.

### `No F_CrtYd courtyard found`

Open the PCB in KiCad and add a courtyard to the listed footprint on the
`F.CrtYd` layer. The environment uses courtyards for collision checking.

### Training is slow

Use a smoke test first:

```powershell
python main_gnn_ppo.py --quick
```

Then increase the timestep budget gradually:

```powershell
python main_gnn_ppo.py --timesteps 50000
python main_gnn_ppo.py --timesteps 200000
```

### Exported connector orientation is wrong

Open `pcb_export.py` and adjust:

```python
CONNECTOR_BASE_ROTATION
CONNECTOR_ROTATION_OVERRIDE
COMPONENT_ROTATION_OVERRIDE
```

These settings control footprint rotations when writing the optimized placement
back to KiCad.

## Notes

- The source PCB file is not modified directly. Export writes a new `.kicad_pcb`
  file into the selected output directory.
- Training results can vary because reinforcement learning is stochastic.
- Use the generated layout PNGs and exported KiCad PCB files to inspect results
  before using them for routing or fabrication.
