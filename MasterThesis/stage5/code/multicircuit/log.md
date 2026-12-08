# Project log: multi-circuit GNN-PPO PCB placement (stage 5)

The log covers what was done, how it was done, what came out, and the caveats found along the way.
Code lives in `stage5/code/multicircuit/` and the expert boards in `stage5/experts_circuits/`.

**Status (22 Nov 2026):** all experiments are finished and nothing is running.
The next step is writing the paper. Optionally, add a routing check (see section 8).

---

## 0. Setup

| What | Value |
|---|---|
| Python (training) | `C:/Users/ekung/AppData/Local/Programs/Python/Python311/python.exe`: torch CUDA, Stable-Baselines3 2.4.1, gymnasium |
| Python (KiCad) | `C:/Program Files/KiCad/9.0/bin/python.exe`: pcbnew, used for board extraction |
| GPU | RTX 4060 laptop |
| Speed | about 85 steps/s, so 1M steps takes about 3.3 h per run |

**Method in one paragraph.** Parts are placed one at a time. At each step the policy chooses one of
K = 128 legal candidate positions and rotations (a pointer network). The encoder is either a GCN
over the netlist graph ("GNN-PPO") or no graph ("PPO": the same network without message passing; code name `mlp`). The reward is
potential-based, −5·ΔJ, where J is a weighted sum of:
- `wl`: wirelength;
- `loop`: switching / critical-loop hull area divided by courtyard area;
- `cross`: ratsnest crossings;
- `therm`: thermal spacing;
- `io`: connector side;
- plus 2 per unplaced (failed) part.

**Evaluation modes:**
- argmax: a single greedy layout from the policy;
- `@32`: the best of argmax plus 32 samples;
- `@32+SA-1k`: the `@32` layout polished with 1,000 SA steps.

---

## 1. Main suite: 4 converters, 3 seeds × 300k steps (default weights)

**How it was run.** `run_experiments.py`. Training used buck12, buck28, boost and flyback, with
GNN-PPO vs PPO, compared against the SA-1k/5k/20k, greedy, random and human baselines.
Analysis: `analyze.py` (reads `results/*.jsonl`).

**Results:**
- **GNN-PPO vs PPO:** not significant. With argmax the GNN is slightly better on average (p 0.17–0.89); at `@32` they are about equal.
- **Hybrid vs SA:** the hybrid (`@32+SA-1k`) beats SA at equal time. SA-20k, with 4–20× the time, wins on 3 of 4 circuits.

## 2. LNS: start from SA or the policy, then destroy and repair

**Idea (user):** get an initial layout from SA, then improve it with the policy.

**How it was done.** `lns.py` uses destroy operators (random, window, graph and hot-loop, each
removing 10–30% of the parts). The repair step uses the policy (argmax + 4 samples), followed by
an SA-300 polish. Controls:
- heuristic LNS (greedy repair);
- GNN-PPO + long SA;
- plain SA with the same time budget (= the mean SA-20k time).

`env.py` gained a repair mode (`reset_repair`, a queue of the parts to place).
Output: `results/lns.jsonl`.

**Results:**
- At the full budget, all methods are within noise.
- GNN-PPO LNS is best on buck12 (0.82 vs SA 0.88) and ties SA on boost. SA is best on flyback (0.12).
- With half the budget, LNS gets to a good layout faster.

## 3. Leave-one-out (generalisation to an unseen circuit)

**How it was run.** Train on 3 converters and test on the held-out one (boost, buck12).

**Results (`@32` on the held-out circuit):**
- Boost: GNN 1.34±0.06 vs PPO 1.42±0.13 (p 0.39).
- buck12: 1.20 vs 1.21.
- Zero-shot on boost (1.38) matches a model that was trained on boost.

## 4. Fine-tune vs scratch

**How it was run.** The pretrained model plus 30k steps on the new circuit, against training from scratch for 30k steps.

**Results:**
- Boost: pretrained 1.38 vs scratch 1.65 (GNN). Zero-shot is already as good as fine-tuning.
- buck12: scratch for 30k steps is better (1.08).

**Conclusion after sections 1–4:** GNN superiority is not proven. The paper is publishable if reframed around:
- multi-topology generalisation;
- the hybrid beating SA at equal time;
- an honest ablation.

---

## 5. Expert-layout experiment: learn from good human designs (1M steps)

### 5.1 Boards added (`circuits.py`)

**`stm32`** (MCU board, `experts_circuits/Stm32/Stm32.kicad_pcb`)
- 41 movable parts.
- Fixed: mounting holes H1–H4 and fiducials FM1–FM3.
- J3 (Tag-Connect) and J4 (U.FL) are **not** treated as edge connectors.
- Critical loops:
  - SW_SMPS = U1, L1, L2, C14, C10
  - XTAL_HSE = U1, X2
  - XTAL_LSE = U1, X1, C17, C18
  - RF = U1, C15, L3, C16, FLT1, J4
  - LDO = U3, C1, C2
  - USB_ESD = J1, U2
  - 8 decoupling loops, U1 with each of C4–C9, C11 and C12
- The user said this layout is good and should not be changed.

**`stimulator`** (T-type stimulator, `experts_circuits/Yuqian_TType_Stimulator/PCB1.kicad_pcb`)
- **Top side only.** The code generates `PCB1_toponly.kicad_pcb`; the original file is untouched.
- 42 movable parts.
- Fixed: 6 unnamed pads, renamed MH1–MH6.
- J2 and P5 are not connectors. R5 is an extra heat source.
- Loops:
  - SW_UPPER = Q1, Q3, Q4, C28, C29, C32–C35
  - SW_LOWER = Q2, Q3, Q4, C30, C31, C36–C39

**buck12** is kept as a **clean held-out test circuit**: it is never trained on.

### 5.2 Code changes and how they work

**`core.py`**
- **Multiple critical loops.** The loop cost is the mean over loops of hull area divided by the
  courtyard area of that loop's parts. With a single loop it gives exactly the old value.
  Names starting with `SW` count as power loops (used for heat and switching nets).
- **Fixed parts** are placed at reset and are never moved. SA only moves movable parts.
- **Per-circuit design rules.** Expert boards use courtyard clearance 0, min gap 0.2 mm and edge
  clearance 0.3 mm: courtyards may touch but not overlap, which is the KiCad rule the designers
  used. The 4 converters keep their old rules.
- **Connectors** take their rotation and edge overhang from the expert layout.
- **Weights from a file.** If the `PCB_J_WEIGHTS` env var points to a JSON file, J's weights are taken from it.

**`pcb_extraction.py`**
- Any layer whose name contains "courtyard" counts as courtyard (needed for the Altium "Top Courtyard" user layer).
- The fallback also uses the assembly and 3D-body layers.
- The cached converter circuits were verified to be identical after the rebuild.

**`calibrate.py`** (justifies the reward weights)
- For each expert board, builds a pool of alternative layouts: greedy, 6 random, and SA 1k/5k × 3 seeds.
- Grid search over {0.25, 0.5, 1, 2, 4}⁴, with w_wl = 1.
- Picks the weights under which the expert layout beats the most pool layouts on its worst board.
- Result:

| Term | Default | Calibrated |
|---|---|---|
| wl | 1 | 1 |
| loop | 1 | **0.25** |
| cross | 0.2 | 0.25 |
| therm | – | 0.5 |
| io | – | 0.5 |

  Expert win rate on the stimulator rose from 0.77 to 1.0; on the stm32 it stayed at 0.77.
  Output: `results/calibration.json`.

**`demos.py`** (imitation data)
- Replays each expert layout in the environment, at every step choosing the candidate nearest the designer's position.
- Uses 10 board stretches, giving **830 (state, action) pairs** in `demos/expert_demos.npz`.

**`train.py`**
- Behaviour-cloning pretraining (`--bc-epochs 200`): expert-action accuracy rose from 3.5% to about 36%.
- An auxiliary BC loss during PPO (`--bc-coef 0.5`), decaying to 0 at 50% of training (`--bc-until 0.5`).

### 5.3 Run

```
python multicircuit/run_experiments.py --suite expert --seeds 0 1 2 --timesteps 1000000
python multicircuit/run_experiments.py --suite expert_baselines --seeds 0 1 2 3 4
python multicircuit/analyze_expert.py
```

- Training set: buck28, boost, flyback, stm32 and stimulator. Evaluation: those plus **buck12 (held out)**.
- 3 variants × 3 seeds × 1M steps: GNN-PPO+expert, PPO+expert, GNN-PPO without experts. Plus the baselines.
- About 32 h in total.
- Outputs: models in `runs/expert/`, results in `results/expert/`, log in `logs/expert.log`.
- The calibrated weights are set automatically for the `expert*` suites.

### 5.4 Results (J, lower is better; mean of 3 seeds, SA 5 seeds)

| Method | buck12 (unseen) | buck28 | boost | flyback | stm32 | stimulator |
|---|---|---|---|---|---|---|
| GNN-PPO+expert @32+SA-1k | 0.58 | 0.40 | 0.51 | 0.23 | 0.37 | 0.28 |
| PPO+expert @32+SA-1k | 0.58 | 0.42 | 0.49 | 0.23 | 0.36 | 0.27 |
| GNN-PPO (no expert) @32+SA-1k | 0.64 | 0.43 | 0.52 | 0.25 | 0.39 | 0.29 |
| GNN-PPO+expert @32 (no polish) | 0.73 | 0.45 | 0.60 | 0.33 | 0.40 | 0.28 |
| SA-5k (similar time) | 0.58 | 0.54 | 0.84 | 0.65 | 0.50 | 0.53 |
| SA-20k (5–10× time) | 0.48 | 0.41 | 0.51 | 0.14 | 0.33 | 0.34 |
| Human | 0.89 | 1.52 | 2.20 | 3.42 | 0.58 | 0.41 |

Times: hybrids take about 15–150 s per board, SA-5k 27–87 s and SA-20k 105–345 s.

**Takeaways:**
1. **Expert imitation** helps a little, mainly on the expert boards.
   - Single layout: stimulator 0.30 vs 0.45 (p = 0.04); stm32 0.41 vs 0.49 (p = 0.09).
   - `@32`: stm32 0.40 vs 0.43 (p = 0.05).
   - After the SA polish it is ahead on all 6 boards, but not significantly.
2. **GNN-PPO vs PPO is a tie again** (all p > 0.09). GNN superiority is still not proven.
3. **The policy alone (`@32`) beats SA-5k on 5 of 6 boards**; SA wins only on buck12. The polish adds another 0.05–0.15.
4. **SA-20k (5–10× time) still wins** on buck12, flyback and stm32. The hybrid beats it on the stimulator.
5. **Every method beats the human layouts under J.** This is only meaningful for stm32 and the stimulator; see caveats.

---

## 5b. Graph probe: does the GNN use the circuit graph? (23 Nov 2026)

**How it was run.** `graph_probe.py`, using the 9 expert-suite models with no retraining. Each
model was evaluated on 6 circuits under perturbed observations, with argmax + 8 samples per
condition:
- **shuffle:** permute the adjacency;
- **random:** a random graph with the same number of edges;
- **identity:** no edges;
- **no_hints:** zero the netlist-derived candidate features: heuristic score, d_wl, d_loop, d_therm, d_io;
- **shuffle+no_hints:** both.

Results are in `results/graph_probe.jsonl` and the report comes from `--report`.

**Results:**
- **GNN-PPO (no expert):** shuffle, random and identity change **nothing**; J is identical to 3
  decimals on every board. The message-passing branches are alive (about 15% active units, norm
  comparable to h), but the actor ignores them.
- **GNN-PPO+expert:** a small graph dependence, single layout +0.11 J (p = 0.03). This is mostly
  flyback, and best-of-8 is not significant.
- **Removing the candidate hints** makes every model 35–55% worse (p < 0.003), GNN-PPO and PPO alike.

**Conclusion:** the policy relies on the hand-crafted, netlist-derived candidate features, not on
the graph. This explains GNN-PPO ≈ PPO.

**Next:** train GNN-PPO vs PPO **without** those hints (or with reduced ones), so the netlist
information can only come through the graph.

## 5c. No-hints training: GNN-PPO vs PPO (started 27 Nov 2026)

**Setup:** the env var `PCB_NO_HINTS=1` (`env.py`) zeroes candidate columns 5–10: the heuristic
score, the score rank (the candidates are score-sorted, so the index leaked it), d_wl, d_loop,
d_therm and d_io.

**Run:**

```
python multicircuit/run_experiments.py --suite nohints --seeds 0 1 2 --timesteps 300000
```

- GNN-PPO and PPO (`gcn`, `mlp`), 3 seeds × 300k steps, about 6 h.
- No demos. Calibrated weights. Same train/eval circuits as the expert suite; buck12 is held out.
- Runs in `runs/nohints/`, results in `results/nohints/nohints.jsonl`, log in `logs/nohints.log`.
- Baselines: reuse `results/expert/baselines.jsonl`, which uses the same weights.
- Backups: `env.py.bak_prehints`, `run_experiments.py.bak_prehints`.

**Caveats:**
- The K = 128 candidate *set* is still pre-selected by the heuristic: half are the top scores,
  half are spatially spread. The policy just isn't told which ones are which.
- 300k steps vs 1M for the expert suite, so compare GNN-PPO vs PPO within this suite only.

**Results (finished 28 Nov 2026, 6.1 h).** GNN-PPO vs PPO, mean of 3 seeds:

| Mode | Pooled over 18 seed-circuit pairs | Per circuit |
|---|---|---|
| argmax | **PPO better** (GNN wins 5/18, Wilcoxon p = 0.04) | – |
| @32 | tie (GNN wins 8/18, p = 0.33) | PPO better on stm32 (0.59 vs 0.64, p = 0.02) and stimulator (0.76 vs 0.86, p = 0.05); GNN slightly better on the unseen buck12 (0.86 vs 0.92, n.s.) |
| @32+SA-1k | tie (GNN wins 7/18, p = 0.67) | – |

- Both models are much worse than with the hints; for example boost @32 is 1.14, against 0.60 with hints.

**Conclusion:** even when the netlist is only available through the graph, the current GCN gives no
advantage. A likely cause is architectural: the actor scores each candidate from
[candidate features, a pooled query], so it cannot directly relate a candidate position to the
positions of *connected* placed parts.

**Fix to try:** candidate ↔ connected-neighbour attention, or edge features with relative positions.

## 6. Bugs found and fixed (important for trusting the results)

| Bug | Effect | Fix |
|---|---|---|
| The connector placement order iterated a Python set | The same rollout gave a different J depending on PYTHONHASHSEED | Sort the connectors (`core.py`). Side effect: the buck28 greedy J changed from 0.967 to 0.845; this was not explicitly verified. |
| `set_from_dict` silently dropped missing parts | Unplaced parts lost their +2 penalty, so the **first LNS "wins" were fake** | Missing parts are now marked failed. LNS was re-run; the invalid file is archived as `results/lns_invalid_missing_parts.jsonl`. The main results were checked: only 2 argmax rows were affected, and they were already penalised correctly. |
| Fine-tune callback counted from 300k | Evaluated every step | Offset in `LogCallback`; the suite was re-run. |
| KiCad `board.Remove` | Left dangling SWIG objects | Use `board.Delete`. |
| Altium courtyards on a user layer | Stimulator courtyards were not found | Match on the layer name. |
| J3/J4 and J2/P5 classed as connectors by their reference prefix | Forced to the board edge | Override the class to "other". |
| The expert layouts violated the strict spacing rules | Experts looked "illegal" | Per-circuit EXPERT_RULES, plus connector clipping and rotation. |

Backups of the pre-change files: `core.py.bak_premulti`, `env.py.bak`, `train.py.bak`,
`circuits.py.bak`, and `circuit_cache_backup/`.

---

## 7. Caveats (keep in mind when writing)

- **Two weight settings.** Sections 1–4 use the **default** weights; section 5 uses the
  **calibrated** weights. The numbers are **not comparable** across the two. The paper must use
  one setting, or state this clearly.
- **The calibrated loop weight is only 0.25**, which de-emphasises the switching loop, the metric
  the paper and the reviewers focus on. A possible alternative run: keep the default weights and
  use the experts only for imitation (about 32 h).
- **"Beats human" holds only under J.** There is no routing or hardware evidence yet.
  - The converter human layouts are older or weaker, so that comparison is weak.
  - stm32 and the stimulator are the fair human comparisons.
- **The stimulator expert layout is not fully legal under our rules.**
  - It has 5 deliberate overlaps: Q1–Q4 by up to about 0.8 mm (for a tight loop), and filter resistors by 0.19 mm.
  - J1 is 1.9 mm from the edge.
  - The demos use the nearest legal version.
- **Demo snapping.** The replayed expert positions are 2–3 mm off the true positions on average
  (stm32 about 1.8 mm, max 5.5; stimulator about 3 mm, max 10.9). This is because the policy
  chooses from a candidate grid. The replayed J is stm32 ≈ 0.50 and stimulator ≈ 0.55–0.69.
- **BC accuracy is only about 36%** (top-1 out of 128 candidates); with 400 epochs it overfits.
- **buck12 single-layout failures.** The expert-trained GNN often leaves 1–2 parts unplaced
  (argmax J 3.35). Report `@32`, or add a fallback.
- **Small benchmark:** 6 boards, 3 seeds (5 for SA).
- **The `analyze.py` script** only covers sections 1–4 (`results/*.jsonl`); section 5 is analysed by `analyze_expert.py`.

---

## 8. Paper position and next steps

**Can claim:**
- One model generalises across 6 topologies, including an unseen one.
- The policy alone beats SA at comparable time on 5 of 6 boards; the SA polish adds more.
- Expert imitation gives a small gain on those boards.
- Honest ablations with statistics.

**Cannot claim:**
- GNN-PPO > PPO.
- "Better than human" beyond J.

**Next steps:**
1. **Routing check (highest value):** route 1–2 of our layouts and the human one (KiCad
   autorouter or by hand), then compare track length, vias and the routed loop area. About 1–2 days.
2. Choose one weight setting for the paper.
3. Fix or report the buck12 argmax failures.
4. Write the paper tables and figures.

---

## Naming (28 Nov 2026)

From now on the no-graph ablation is called **PPO**; it was earlier called "MLP-PPO". The code and
result files still use `mlp` / "MLP-PPO". Both variants are trained with PPO. "PPO" means exactly
the same network with the graph message passing switched off (adjacency = identity).

## 9. Open-source boards (28 Nov 2026)

- Downloaded 19 repos from the "Made with KiCad" gallery into `stage5/open_boards/downloads/`.
- Selected 12 boards, each with at most 136 parts, a board outline, and readable by KiCad 9:
  - **train (6):** anavi_flex, anavi_infrared, nucleo2usb, nuco_v, ilda_dac, open_smartwatch
  - **validate (3):** anavi_light, anavi_light_ctrl, memtype
  - **test (3, power-related, held out):** driverino_bldc, boat_cc60a, boat_relay30a
- Details, sources, licenses and the rejected repos are in `stage5/open_boards/README.md`.
- **Not yet done:** building the circuits (automatic loops / fixed parts / connectors), the J check
  on the human layouts, and the 500k GNN-PPO vs PPO run with the original weights and hints on.
- **28 Nov 2026: boards set up** in `circuits.py` (`OPEN_BOARDS`, `OPEN_SPLIT`), as 11 boards
  (memtype dropped). The details are in `open_boards/README.md`.
- **Human vs greedy J** (default weights): the human layout scores **worse than greedy on 6 of 11**
  boards: anavi_flex, anavi_infrared, nucleo2usb, ilda_dac, anavi_light_ctrl, driverino_bldc.
  It scores better on nuco_v, smartwatch, anavi_light, boat_cc60a and boat_relay30a.
  → This is evidence for the J-validity question: J misses some designer priorities.

## 10. Deriving the scoring rules from expert layouts (started 28 Nov 2026)

**Why.** Under the default J, the human layout lost to greedy on 6 of 11 open boards. Almost all
of the loss came from the **loop** term.

**Loop definitions fixed** (`circuits.py`):
- **Removed loops that designers clearly do not keep compact:**
  - IR TX/RX and buzzer loops (low-speed);
  - the ilda DC-DC "input loop": the TVS sits at the input connector, which is correct practice;
  - LED loops spanning the supply jack and the output terminal, which are on opposite edges for
    mechanical reasons.
- **Added:**
  - IR emitters/receivers as **edge parts**, because designers put them on the edge;
  - LED boards: `SW_OUT` = output terminal + the 3 MOSFETs.
- Backups: `circuits.py.bak_preopen`, `circuits.py.bak_loops1`.

**Candidate rules** (`rules.py`, all "lower is better"):

| Rule | Meaning |
|---|---|
| wl, cross, therm, io | the existing J terms |
| loop_area | current loop formula, non-decap loops |
| loop_sqrt | square root of loop_area, less extreme |
| decap_pin | cap power pad → nearest IC pin on the same net, divided by L_ref |
| misalign | share of parts not on a common row/column/edge line with another part (0.25 mm) |
| rot_mixed | share of same-footprint parts not at the group's majority rotation |
| congestion | RUDY: top-5% routing demand / mean |
| density_cv | unevenness of part area over a 4×4 grid |
| bbox_frac | movable parts' bounding box / board area |

**Method:**
- For each board, the expert's **win rate** per rule = the fraction of alternative layouts that
  are worse on that rule. Alternatives: greedy, 6 random, SA 1k/5k × 3 seeds.
- **Fit boards** (10): stm32, stimulator, 6 open-train, 2 open-validate.
- **Check boards** (4): driverino, boat_cc60a, boat_relay30a, buck12. These are not used for fitting.

**Fit result** (`rules.py fit`, `results/rules/fit.json`):

| Rule | Designer win rate | Boards won | Verdict |
|---|---|---|---|
| decap_pin | 0.95 | 8/8 | keep (new) |
| cross | 0.83 | 9/10 | keep |
| wl | 0.74 | 7/10 | keep |
| density_cv | 0.69 | 9/10 | keep (new) |
| loop | 0.49 | – | wins on power boards only |
| therm | 0.25 | – | drop |
| congestion | 0.17 | – | drop |
| misalign | ≈0.55 | – | drop (weak; grid artefact) |
| rot_mixed | ≈0.55 | – | drop (weak; grid artefact) |

- **Grid-search weights:** wl 1, cross 0.25, loop_sw 0.5, loop_other 0, decap 4, density 4, therm 0, io 0.5.
- **Designer win rate, fit boards:** 0.56 → 0.93; leave-one-board-out **0.85**.
- **Check boards (power):** 0.62 → 0.50, i.e. no gain. The rules come mostly from digital boards.
- **Chosen weights**, `results/rules/derived_weights.json`: loop_sw raised to **1**, which is
  physically motivated (EMI). Fit 0.86, check 0.56.
  - wl 1, cross 0.25, loop 0, **loop_sw 1**, **decap 4**, **density 4**, therm 0, io 0.5.

**Implemented in `core.py`** (backup `core.py.bak_prerules`):
- New terms: `loop_sw`, `decap`, `density`. Their weights default to 0, so the old J is unchanged
  (verified: stm32 human J = 1.017425).
- Greedy / candidate scores gained the deltas d_loop_sw, d_decap and d_density.
- Use the new J via `PCB_J_WEIGHTS=results/rules/derived_weights.json`.
- Verified that the core terms equal the `rules.py` features exactly.

**Round 2 (loophole check):** `rules.py pool_newJ` generates SA/greedy layouts under the new J,
then `rules.py loophole` compares them with the experts.

**Round 2.** SA optimised under the round-1 J (density weight 4) found a **loophole**: it spread
parts to lower density and paid for it in wl, cross and loop. The loop on boat_relay30a, for
example, went 0.09 → 0.70.
- Refitting on the combined pool left only wl + 0.1·cross + io.
- **Conclusion: no simple J makes the designers optimal.** An optimiser can always beat them on
  the measured proxies, because designers balance things J does not measure.
- New criterion (**no loophole**): SA under J should match or beat the designer on *every* rule.

**Round 3.** Balanced J (`results/rules/derived_weights_balanced.json`):
- Weights: wl 1, cross 0.25, loop_sw 0.5, decap 1, density 0.25, io 0.5, therm 0, loop 0.
- Boards where SA's best layout is better or equal to the designer, per rule:

| J | wl | cross | loop_sw | decap | density |
|---|---|---|---|---|---|
| old J | 7/14 | 9/13 | 6/9 | **1/9** | 7/14 |
| round-1 J | **4/14** | 8/13 | 8/9 | 7/9 | 14/14 |
| **balanced J** | 7/14 | 10/13 | 7/9 | 8/9 | 13/14 |

- **The balanced J is chosen as the final J.** It adds the decap and spread rules without
  sacrificing the others.
- Pools: `results/rules/pool.pkl`, `pool_newJ.pkl`, `pool_balanced.pkl`, `pool_round2.pkl`.
  Commands: `rules.py report | fit | loophole | nosacrifice <pool>`.

## 11. FINAL STAGE (started 28 Nov 2026)

```
python multicircuit/run_experiments.py --suite final --seeds 0 1 2 --timesteps 500000
python multicircuit/run_experiments.py --suite final_baselines --seeds 0 1 2
```

- **J:** the balanced expert-derived J. It is set automatically for the `final*` suites.
- **Boards:**
  - **Train (11):** buck28, boost, flyback, stm32, stimulator + the 6 open-train boards.
  - **Validate (2):** anavi_light, anavi_light_ctrl. Used only for the training curve.
  - **Test (4):** buck12, driverino_bldc, boat_cc60a, boat_relay30a.
- **Design:** 2×2, GNN-PPO vs PPO, with and without hints (`PCB_NO_HINTS`, now read at run time
  in `env.py`). 3 seeds × 500k steps = 12 runs.
- **Evaluation:** policy only, argmax + best-of-32, no SA polish, on all 17 boards.
- **Baselines:** human, SA 1k/5k/20k, random, seeds 0–2. No greedy.
- **Outputs:** runs in `runs/final/`, results in `results/final/{final,baselines}.jsonl`, log in
  `logs/final.log`.
- Checked first: no placement failures under the new J (greedy, random, augmented boards).

### 11a. FINAL RESULTS (finished 28 Nov 2026, 23:30)

Training took 12 runs × about 58 min (145 steps/s); the baselines took 4.6 h. Everything is
complete. **Paper material is in `results/report_final/`:**
- `results.md` has all tables ready to paste; `tables.tex` has the same as LaTeX.
- fig1–fig5 PNGs; `all_rows.csv` holds the raw rows.
- Made by `python multicircuit/final_report.py`.

**KiCad boards:** `results/kicad/final/<board>/<board>_{Human,GNN-PPO_bestof32,PPO_bestof32,SA-20k}.kicad_pcb`.
These are 68 files, the best seed per method. They are made by
`"C:/Program Files/KiCad/9.0/bin/python.exe" multicircuit/export_kicad.py --final`. Placement only;
routing is out of scope (the user's decision).

**Definitions:**
- "Single" = the deterministic (argmax) layout.
- "Best of 32" = the best of {argmax, 32 sampled layouts}; its time counts all 33 roll-outs.

Mean J (lower is better); mean ± std over 3 seeds:

| Method | Test (4 unseen) | All 17 | Time per board |
|---|---|---|---|
| GNN-PPO, single | 1.159 ± 0.046 | 0.976 | 0.9 s |
| PPO, single | 1.226 ± 0.101 | 1.017 | 1.2 s |
| GNN-PPO, best of 32 | 0.971 ± 0.014 | 0.820 | 30 s |
| PPO, best of 32 | 0.971 ± 0.050 | 0.822 | 41 s |
| GNN-PPO (no hints), single / best of 32 | 2.031 / 1.198 | 1.986 / 1.244 | |
| PPO (no hints), single / best of 32 | 1.933 / 1.215 | 1.901 / 1.206 | |
| SA-1k / 5k / 20k | 1.062 / 1.018 / 0.868 | 1.034 / 0.979 / 0.703 | 17 / 81 / 321 s |
| Human | 1.380 | 1.418 | |
| Random | 2.015 | 2.461 | |

**Conclusions** (paired Wilcoxon test over 51 board × seed pairs):
1. **The hints dominate.** With hints, J is about 40% lower, for GNN-PPO (51/51 pairs, p = 5e-10)
   and for PPO (49/51 pairs, p = 7e-10).
2. **GNN-PPO vs PPO: no significant difference.**
   - Single layout: GNN-PPO wins 30/51 pairs, J 2.3% lower, p = 0.15. On the test boards, 7/12 pairs.
   - Best of 32: tied (−0.1%, p = 0.39).
   - Without hints: tied, or PPO slightly better.
   - An interim look after seeds 0–1 seemed to favour the GNN; with 3 seeds it does not hold.
     **Write "no significant gain from the graph encoder".**
3. **Against SA, at equal time:**
   - Best of 32 (30 s) beats SA-5k (81 s): 45/51 pairs, −15%, p = 3e-8. On test boards it is
     8/12, not significant.
   - Single (1 s) vs SA-1k (17 s): wins 31/51 overall (p = 0.016) but **loses on test boards**
     (1/12 pairs).
   - SA-20k (5 min) is the best overall (about 19% lower J than best of 32).
   - The claim is speed and quality per unit time, not beating SA.
4. **Against the human layout:** best of 32 has a lower J on 13/17 (GNN-PPO) and 14/17 (PPO) boards,
   and on all 4 test boards. But SA-20k beats the human on 17/17, so a lower J ≠ a better design.
   The human layout still has the lower J on nuco_v, ilda_dac and open_smartwatch (dense digital
   boards).
5. **Learning curves (fig 1):** a hinted policy already starts near its final J; training adds a
   modest gain. The no-hints policy barely learns in 500k steps.

**Caveats:**
- Human J on buck28, boost and flyback is inflated by rule penalties (overlaps, connectors 1–3 mm
  from the edge).
- The test boards are power-related, but only buck12 is a DC-DC converter.
- ilda_dac has no license; cite every repo.

### 11b. A2C comparison (started 29 Nov 2026)

**Why:** the conference paper had an A2C baseline (reviewer 2 lists it). Final stage reruns it fairly.

**Setup:**
- Same network (GNN + hints), same J, boards, 500k steps, 3 seeds, same evaluation (single + best of 32).
- Only the RL algorithm differs.
- A2C settings (`train.py --algo a2c`, `A2C_DEFAULTS`):
  - 8 envs × 32 steps = 256 transitions per update (PPO uses 2048 transitions and 4 epochs).
  - Adam with the same LR schedule; gamma 1, GAE 0.95, entropy 0.01, advantage normalisation.
- Smoke test ran at about 180 steps/s.

**Run:**
```
python multicircuit/run_experiments.py --suite final_a2c --seeds 0 1 2 --timesteps 500000
```
- Runs in `runs/final/a2c_gcn_hints_s*`, results in `results/final/a2c.jsonl`, log in `logs/final_a2c.log`.
- Label: "GNN-A2C".
- `final_report.py` already includes it: tables, stats (GNN-PPO vs GNN-A2C) and figures. Rerun it, then
  `make_final_pdf.py`; the PDF text still needs an A2C paragraph.
- Backups: `train.py.bak_prea2c`, `run_experiments.py.bak_prea2c`, `final_report.py.bak_prea2c`.

### 11b results (A2C finished, 5.0 h for 3 seeds; wall time inflated by CPU contention)
- GNN-A2C (hints) mean J: single 0.998/0.961/1.165 (train/val/test), all 1.033; best of 32 0.794/0.828/0.965, all 0.838.
- GNN-PPO vs GNN-A2C (Wilcoxon, board x seed): single all 33/18 +4.1% p=0.03, test 5/7 -0.6% p=0.73;
  best of 32 all 33/18 +1.8% p=0.004, test 7/5 -1.4% p=0.73.
- A2C best of 32 below designer on 13/17 (4/4 test). Conclusion: PPO small but significant gain, tied on unseen boards.
- PDF updated (sec 2, 6.1, 6.3, 6.4, 6.6 pt 6, 6.7, sec 7: Covered 14). Backup make_final_pdf.py.bak_prea2c.

### 11c Plain A2C (no graph, = "PPO" network + hints, trained with A2C) - started 2026-11-30
- Suite `final_a2c_plain` in run_experiments.py (backup .bak_prea2cplain); runs runs/final/a2c_mlp_hints_s{0,1,2};
  rows appended to results/final/a2c.jsonl with method "A2C"; log logs/final_a2c_plain.log.
- final_report.py now includes A2C and tests PPO vs A2C and GNN-A2C vs A2C (backup .bak_prea2cplain).
- After finish: rerun final_report.py, add A2C rows/paragraph to make_final_pdf.py, rebuild PDF.

### 11d Human excluded on boost/flyback (2026-11-30)
- User: boost and flyback KiCad files are only the initial state, not designer layouts. final_report.py drops Human rows
  for NO_HUMAN={boost, flyback} (backup .bak_prenohuman). Human now 15 boards: mean J 1.106 (train 0.994).
- Best of 32 below designer: GNN-PPO 11/15, PPO 12/15, GNN-A2C 11/15, SA-20k 15/15 (test 4/4 for all).
- Human per-term (15 boards): cross 0.547, loop_sw 0.594, density 1.057; loop hull 1223 mm2 (smallest; GNN-PPO@32 1590,
  SA-20k 1992, PPO@32 2193 on the same 15). PDF updated (backup make_final_pdf.py.bak_prenohuman).
- results/kicad/final/{boost,flyback}/*_Human.kicad_pcb are the initial state, not designer layouts.
- Renamed them to *_InitialState.kicad_{pcb,pro,prl}.

### 11e KiCad export is placement-only (2026-11-30)
- Bug: export_kicad.py copied the source designer PCB and only moved footprints, so all exports kept the designer's
  tracks/vias/copper pours (e.g. open_smartwatch 900 tracks, driverino 102 zones). Fixed: tracks, vias and copper zones
  are deleted (board.Delete; board.Remove segfaults in KiCad 9 python); keep-out/rule areas and outline kept.
  Backup export_kicad.py.bak_prestrip. All 68 files re-exported to results/kicad/final/ (boost/flyback -> *_InitialState).
- Scores were never affected: J is computed from the placement only, not from the KiCad file.

### 11c results: plain A2C (no graph + hints) finished, 3.7 h
- A2C mean J: single 0.974/0.970/1.208 (train/val/test), all 1.029; best of 32 0.799/0.808/0.990, all 0.845.
- GNN-PPO vs A2C: single 30/51 +4.1% p=0.033 (test 8/12 p=0.30); best of 32 36/51 +2.8% p=0.0027 (test 8/12 p=0.73).
- PPO vs A2C: single 31/51 +0.4% p=0.30; best of 32 35/51 +2.6% p=0.015 (test 7/12 p=0.68).
- GNN-A2C vs A2C: p=0.99 single, 0.68 best of 32 (graph does not help under A2C either).
- A2C best of 32 below designer 11/15 (4/4 test). Report + PDF updated (backup make_final_pdf.py.bak_prea2cplain).

### 11f Cleanup (2026-11-30)
- Deleted junk: all __pycache__, fp-info-cache files (KiCad regenerates them), circuit_cache_backup, and all
  *.bak / *.bak_* script backups in multicircuit/ (backups mentioned in earlier sections no longer exist).
- Kept the designers' own .bak files inside experts_circuits/ and open_boards/ (part of the source data).

## 12. Code restructure (8 Dec 2026)

**Restructure.** Everything the paper needs is now inside `multicircuit/`; `stage5/code/` only holds
`multicircuit/` and `test_circuit/`.
- Moved in: `schematic_extraction.py`, `pcb_extraction.py`, `extraction.py`, `graph.py` (unchanged
  apart from package imports). The parts of the old `rl_env.py` that `core.py` used (clearance
  constants, connector/IC detection, placement order, input/output net detection) are copied
  unchanged into `placement_rules.py`; `auto_detect_io_by_topology` is now a plain function.
- buck12 designer layout moved from `comparison with expert/expert.kicad_pcb` to
  `test_circuit/buck_12V_5V/expert_layout.kicad_pcb` (path updated in `circuits.py` and the cache).
- Removed (copies in `Research Paper/Unused_in_final_paper/code_before_cleanup/`, list in
  `MANIFEST.csv`): the 13 single-circuit scripts of the initial iterations (identical copies are in
  `finalphase/code/`), `rl_env.py`, the old outputs (`50k/`, `outputs_*`, `comparison with expert/`),
  and `analyze.py`, `analyze_expert.py`, `calibrate.py`, `demos.py` (+ `demos/`), `graph_probe.py`,
  `lns.py`, `make_final_pdf.py`, `results/calibration.json`.
- `train.py`: behaviour-cloning code removed. `env.py`: `reset_repair` (LNS only) removed.
- `run_experiments.py`: only the paper suites, renamed `gnn_ppo` (was `final`, now GNN-PPO only),
  `a2c` (was `final_a2c_plain`), `baselines` (was `final_baselines`). Run folders and result files
  unchanged.
- `export_kicad.py`: reads `results/final/`; `--final` exports Human, GNN-PPO@32, A2C@32, SA-20k.
- `smoke_test.py`: uses the paper's J weights.
- `baselines.py`: unchanged (SA as used for the paper).

**Tests after the restructure.**
- Regression on all 17 boards: designer, greedy, GNN-PPO (s0, single) and A2C (s0, single) J,
  GNN-PPO best of 32 on buck12: 157 values identical before and after, and identical to the stored
  paper results.
- KiCad rebuild of all 17 caches with the moved extraction code: component data, courtyards and
  designer layouts identical; the 6 older caches only lack the `split` / `auto_loops` fields.
- KiCad export of buck12 GNN-PPO@32: identical footprint positions/rotations to the earlier export.
- Short training (GNN-PPO 6k steps, A2C 4k steps) + evaluation: runs, no failed parts, no violations.
- `final_report.py`: `tables.tex` identical; `results.md` differs only in the training-time line
  (61 min over the 6 remaining GNN-PPO/A2C runs instead of 71 min over 18).
