# 20,000-step test before a full run

Run `main_gnn_ppo_20k.py` directly in your existing Python environment. Defaults:

- 20,000 target training steps on CPU; 30 minutes for the entire worker run.
- One Torch thread (configurable with `--torch-threads`). This avoids excessive
  threading overhead for the small network; actual throughput depends on the CPU.
- PPO rollout length 1000, batch size 100, 10 epochs. The default 20k target is
  exactly divisible by the rollout. Custom targets can round up to a full rollout.
- Training stops early to reserve up to 3 minutes for evaluation/output. A time
  stop can discard the current incomplete rollout; actual steps and optimizer
  updates are recorded. Reaching 20k and a valid layout within 30 minutes are
  objectives, not guaranteed outcomes.
- Checkpoints every 5000 steps at completed optimizer-update boundaries. Final
  model saved separately. The supervisor can stop the worker during any operation;
  completed checkpoint files remain available. `.partial` files are incomplete.
- Evaluate a greedy baseline, deterministic PPO placement and three sampled
  PPO episodes; select the valid result with lowest explicit electrical cost.
  Selection is labelled as greedy or PPO. Raw validity includes completeness, spacing,
  boundary/edge and connector constraints.
- If none is valid, try randomized repair for at most 60 seconds (checked between
  candidate calls). No repeated exhaustive rebuild, no clearance relaxation,
  no full polishing. The outer supervisor enforces the total time limit even
  when a neural-network update or other individual operation runs long.

Each run has a timestamped folder under `outputs_gnn_ppo_20k`, so the previous
400k model and PCB are preserved. Files include `summary.json`, `run_status.json`,
role evidence, model/checkpoints, and available placement/training plots. Export
happens only for valid geometry. Raw evaluations are reported separately from
randomized repair. `layout_raw_invalid.png` preserves the final failed raw attempt
when repair is tried. This does not validate routability or electrical performance.

The 30-minute watchdog covers worker imports through export. Directory setup and
process cleanup can add a small overhead. On timeout, inspect completed
checkpoints and `run_status.json`; the final plots/PCB may be absent.

To evaluate an existing model without training:

```
python main_gnn_ppo_20k.py --load-model outputs_gnn_ppo/gnn_ppo_model.zip
```

This is evaluation, not resume-training. Comparing an old policy with newly
detected roles changes the environment's rewards; interpret comparisons carefully.
The original `main_gnn_ppo.py` training step defaults are unchanged. This test preset
uses a different rollout/batch configuration and should not be treated as an
identical reproduction of the previous 400k run.

The shared learning objective has since changed to `electrical_delta_v1`, with
gamma=1 and entropy coefficient 0.001. See `PLACEMENT_OBJECTIVES.md`. Training
step defaults are preserved, but old rewards are not comparable to new rewards.
