# Stage 1: electrical role detection

Run `python main_gnn_ppo.py --inspect-roles` to inspect roles and evidence without
training, overwriting the saved graph/model, or rebuilding a layout.

Roles are inferred once during graph construction, using symbol pin names,
connector values, net labels and conservative connectivity patterns. Each result
includes evidence and a heuristic confidence score (not a probability).
Only unambiguous net roles scoring at least 0.8 affect input/output side rewards.
Switching-only components are not automatically classified as output components.
VCC alone is not assumed to be converter input; an Input connector can identify it.

Add optional custom properties to a placed symbol in the KiCad schematic:

| Property | Example | Meaning |
| --- | --- | --- |
| placement_role | controller | Explicit component role |
| placement_role | input | Identify an input connector (non-ground connected nets) |
| placement_input_nets | VCC | Exact input rail names, comma-separated |
| placement_output_nets | /V_out | Exact output rail names, comma-separated |
| placement_switching_nets | /SW | Exact switching rail names, comma-separated |

Supported component roles: input, output, controller, integrated_regulator,
switch, inductor, diode, capacitor, resistor, connector, ic, unknown,
linear_regulator, regulator.
Explicit net annotations override automatic inference. Conflicting explicit
annotations remain ambiguous. Unknown net names and invalid roles raise errors.
Ground rails are excluded. For multi-terminal connectors, prefer exact net
annotations over input/output connector roles.

Embedded symbol pin names are used, with Sim.Pins taking precedence where present.
Unknown pin names/topologies remain unresolved; this is not a universal topology
recognizer. Device-specific functional grouping, thermal placement objectives,
action masking and layout repair are separate future stages.

The saved policy can be loaded, but new side classifications change reward
semantics. Compare evaluation results before deciding whether to retrain. Existing
training curves were produced with the previous classification logic.

## Extensible pin library

`pin_roles.json` defines functional pin groups, exact aliases, anchored numbered
channel patterns and device profiles. `pin_role_library.py` loads and validates
the library once per process. No file access or role detection happens per
training step. Re-run `--inspect-roles` after editing the library.

The initial vocabulary contains 25 pin groups. Generic aliases are conservative
heuristics, not a guarantee that every device uses the name in that way. Specific
profiles include manufacturer datasheet links and override generic aliases.
The report records the profile, original pin names, resolved functional roles,
and unresolved pins. Exact device value matching includes documented family and
package naming patterns; unsupported names fall back to generic inference.

Important distinctions:

- VCC/VDD/BIAS are bias supplies, not automatic converter input rails.
- Generic OUT remains ambiguous. An inductor connection supplies switching-node
  evidence; a reviewed profile can identify gate drive or regulated output.
- Feedback/sense pins are not automatically interpreted as output power rails.
- Bootstrap, power-good and gate-drive pins do not seed converter power rails.
- Numbered SW1/SW2 and HDRV1/HDRV2 are recognized, without assuming a topology.
- Differential sense polarity is preserved during name normalization.
- This vocabulary is not universal converter support: transformers, isolation
  barriers, multiple independent rails, charge pumps and unusual controllers
  require additional reviewed connectivity rules and profiles.

To extend: add exact aliases only when their meaning is sufficiently consistent.
For ambiguous names, add a profile with `id`, a full-match `value_pattern`,
`component_role`, `pins` (pin name to existing role), and a primary `source` URL.
Do not add package pin numbers unless package matching and validation are also
implemented. Unknown names should remain visible until checked against a datasheet.

Tests: `python -m unittest discover -s code -p "test_*role*.py"` from the stage folder.
