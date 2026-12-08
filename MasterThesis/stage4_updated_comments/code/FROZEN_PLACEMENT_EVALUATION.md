# Frozen full-trajectory evaluation

Run `evaluate_frozen_placements.py`. It loads the improved shared-residual
checkpoints; it does not train, update weights or change PPO. Default total
watchdog: ten minutes. Outputs: outputs_frozen_placements/run_....

Methods: exact greedy electrical-cost search; existing candidate heuristic;
frozen learned no-message scorer; frozen learned GNN scorer. Every method starts
from the same complete layout and uses the same legal 0.25/0.5/1 mm translations
and rotations for two sweeps. Tests use the original greedy layout plus two
reproducible legal perturbations (331/341). Perturbations are related same-board
stress tests, not independent circuits. Neural methods include all three saved
model seeds (7/17/27); controls are deterministic and run once per start.

Metrics include final/best electrical quality, physical proxy metrics, validity,
improving/worsening move counts, best-state step, lost improvement and full move
traces. Inference trajectories use masks for legal actions. Exact objective
evaluation monitors every method; the greedy comparator additionally scores
every legal candidate. Runtime includes environment setup, inference/search
and monitoring, but excludes model loading, plots and PCB export. Timings are
single local measurements, not a hardware-independent speed benchmark.

Representative plots and KiCad files use the original start and model seed 17,
declared before evaluation. All four exports show best visited states, with
final scores retained separately. Sources and previous experiment outputs are
preserved. Model choice is not based on the best scoring test seed.

The plotted rectangles represent enclosing courtyards; they verify placement
geometry, not routed copper or electrical performance. Local two-sweep moves
retain most of the original macro arrangement. A frozen scorer competitive
with greedy search is a candidate for PPO initialization, not evidence that PPO
or graph message passing improves placement.
