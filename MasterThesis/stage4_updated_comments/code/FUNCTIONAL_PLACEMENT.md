# Functional placement objectives

Startup builds relationships from the pin-role report and exact net membership.
There are no converter-specific reference numbers in the inference rules.

| Relationship | Detection | Initial soft distance target |
| --- | --- | --- |
| Decoupling | Capacitor from an IC bias supply to a recognized ground | 2 mm |
| Gate drive | Gate-drive pin to local resistors and an external switch | 4 mm |
| Current sense | Sense pin to its local resistor/capacitor network | 3 mm |
| Compensation | Compensation pin to local RC components | 3 mm |
| Feedback | Feedback pin to local resistor/capacitor components | 4 mm |
| Power path | Shared non-ground nets within the annotated SW group | 5 mm |

These targets/weights are tunable optimization heuristics, not universal design
rules or hard limits. Actual achievable distances depend on footprints and board
size. The builder does not guess ground return paths or infer a complete physical
commutation loop. It follows at most two resistors and stops at ground and power
rails to avoid sweeping the whole circuit into a controller group. Test points
are not considered controller support components. Unknown circuits remain partial.
Bulk input/output capacitors are not all assumed to be local bias decoupling.

Distances use the closest pair of matching pad centres with rotation and local
offsets, including different endpoint nets on a path through a series resistor.
Missing pads are skipped rather than substituted by component centres.
Candidate ranking and training use the same soft penalty:
`weight * log1p(max(distance - target, 0) / target)`.
The training reward applies this when the second endpoint is placed, avoiding
repeated charging for the same relationship at every subsequent step.

Mechanical connectors are placed first, followed by annotated power-stage parts
and inductors, then ICs and local supporting components. This lets controller
placement respond to already placed gate/sense targets. All four IC orientations
are considered. Generic IC edge/corner preference and IC thermal clearance
penalties are removed; courtyard clearance and board boundaries remain hard
constraints. Thermal behavior needs explicit device dissipation and copper data.

Relationships are built once, indexed by endpoint, with rotated pad offsets
cached and candidate costs evaluated in NumPy batches. There is no schematic
traversal in the per-step candidate loop.
Candidate hint observations use `score / (1 + abs(score))` so larger functional
costs remain distinguishable instead of tanh rounding them all to -1.

The 20k runner keeps its 30-minute supervisor limit and saves
`functional_relationships.json`. `summary.json` includes functional cost and mean
pad distances/target counts per category for the selected layout. The saved graph
also includes every relationship. `--inspect-roles` prints inferred relationships
without starting training. Full-run polishing uses functional costs as well.

Use a fresh 20k experiment to compare with the earlier result: objectives,
placement order and available IC rotations have changed. Previous rewards and
learned policies are not directly comparable. Completing a short smoke test is
not evidence that 20k training will improve electrical layout quality.

## Local candidate search and support space

For a supporting component with an already placed controller, candidate selection
now allocates up to 112 of the 128 action slots to a pin-local neighbourhood and
up to 16 to board-wide escape options. Start at the soft distance target and
expand when crowded; fill a sparse neighbourhood with the next nearest legal
positions rather than duplicate actions. The scored local pool is capped at 384,
and global alternatives are sampled across all four rotations. Every returned
position still passes the full clearance and boundary checks. This changes the
search distribution; it does not guarantee that every local target can be met.

Controller candidates also receive a free-space penalty based on the total
unplaced support footprint area, estimated packing allowance and current board
occupancy. This is a soft reservation heuristic, not a guarantee that specific
future footprints can be packed. Supporting parts are placed immediately after
controllers, before unrelated small components.

Crossing penalties now use exact NumPy batches with bounded temporary memory.
Shared endpoints, short segments, proper-crossing tolerances and crossing counts
are unchanged. The previous scalar predicate remains as a test oracle.
