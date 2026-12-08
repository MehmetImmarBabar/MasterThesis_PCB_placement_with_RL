"""
main_gnn_ppo.py
===============
End-to-end PCB placement: single PPO agent with GCN policy.

This replaces the old cascaded pipeline (GNNPlacementInitializer → PPOLocalRefinementEnv)
with a unified agent:

  OLD (cascaded):
    PCBPlacementEnv(anchor_only=True) → GNNPlacementInitializer.initialise()
    PPOLocalRefinementEnv(warm_positions=...) → PPO.learn()

  NEW (end-to-end, this file):
    FullPCBPlacementEnv() → PPO(MultiInputPolicy + PCBGNNExtractor).learn()

The GCN is trained jointly with the PPO actor/critic heads through policy
gradient — there is no pre-training, no hand-crafted scoring, and no
separate initialiser stage.

Run
---
    python main_gnn_ppo.py                       # standard run (200k steps)
    python main_gnn_ppo.py --final               # full run  (300k steps)
    python main_gnn_ppo.py --timesteps 500000    # custom budget
    python main_gnn_ppo.py --load-model outputs_gnn_ppo/gnn_ppo_model.zip
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from extraction import extract_all
from graph import build_graph, graph_summary, save_graph
from pcb_export import compare_layouts, export_to_kicad
from ppo_full_placement import evaluate_gnn_ppo, load_model, train_gnn_ppo, GNNPPOCallback
from rl_env import PCBPlacementEnv
from rl_env_additions import FullPCBPlacementEnv

# Reuse placement utilities from the shared helper module.
from placement_utils import (
    deterministic_metrics,
    ensure_valid_layout,
    layout_is_valid,
    polish_layout,
    print_deterministic_metrics,
    verify_geometry,
)


# ═════════════════════════════════════════════════════════════════════════════
#  PLOTTING
# ═════════════════════════════════════════════════════════════════════════════

def plot_layout(
    env:           PCBPlacementEnv,
    placement_log: list,
    path:          Path,
    title:         str,
) -> None:
    """Render component courtyards on the board outline and save as PNG."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_facecolor("#f7f8fb")
    ax.add_patch(mpatches.Rectangle(
        (0, 0), env.board_w, env.board_h,
        linewidth=1.5, edgecolor="#1f2937", facecolor="none",
    ))
    for ref, x, y, rot, _ in placement_log:
        w, h = env.sizes.get(ref, (1.0, 1.0))
        x_min, y_min, x_max, y_max = env._get_rect(ref, x, y, w, h, rot)
        color = (
            "#ef4444" if ref in env.connector_refs else
            "#f59e0b" if ref in env.ic_refs else
            "#22c55e" if ref in env.sw_loop else
            "#3b82f6"
        )
        ax.add_patch(mpatches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=1, edgecolor=color, facecolor=color, alpha=0.35,
        ))
        ax.text((x_min + x_max) / 2, (y_min + y_max) / 2, ref,
                ha="center", va="center", fontsize=7)

    # Ratsnest overlay
    for u, v in env.G.edges():
        if u in env.positions and v in env.positions:
            ux, uy = env.positions[u]
            vx, vy = env.positions[v]
            ax.plot([ux, vx], [uy, vy], "k-", lw=0.3, alpha=0.2)

    ax.set_xlim(-2, env.board_w + 2)
    ax.set_ylim(-2, env.board_h + 2)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")

    # Legend
    legend_items = [
        mpatches.Patch(color="#ef4444", label="Connectors"),
        mpatches.Patch(color="#f59e0b", label="ICs"),
        mpatches.Patch(color="#22c55e", label="SW loop"),
        mpatches.Patch(color="#3b82f6", label="Other"),
    ]
    ax.legend(handles=legend_items, loc="upper right", fontsize=7)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] saved → {path}")


def plot_training_curve(callback: GNNPPOCallback, path: Path) -> None:
    """Plot episode reward and valid-rate curves saved during training."""
    if not callback.episode_rewards:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("GNN-PPO Training Curves")

    # Smooth helper
    def smooth(xs, w=20):
        if len(xs) < w:
            return xs
        kernel = np.ones(w) / w
        return list(np.convolve(xs, kernel, mode="valid"))

    ax0 = axes[0, 0]
    ax0.plot(callback.episode_rewards, alpha=0.3, color="#3b82f6")
    sm = smooth(callback.episode_rewards)
    ax0.plot(range(len(callback.episode_rewards) - len(sm), len(callback.episode_rewards)),
             sm, color="#1d4ed8", lw=1.5)
    ax0.set_title("Episode reward")
    ax0.set_xlabel("Episode")
    ax0.set_ylabel("Total reward")

    ax1 = axes[0, 1]
    valid_pct = [float(v) * 100 for v in callback.valid_episodes]
    ax1.plot(valid_pct, alpha=0.3, color="#22c55e")
    sm = smooth(valid_pct)
    ax1.plot(range(len(valid_pct) - len(sm), len(valid_pct)), sm,
             color="#15803d", lw=1.5)
    ax1.set_title("Valid-layout rate (%)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("%")
    ax1.set_ylim(-5, 105)

    ax2 = axes[1, 0]
    ax2.plot(callback.sw_areas, alpha=0.3, color="#f59e0b")
    sm = smooth(callback.sw_areas)
    ax2.plot(range(len(callback.sw_areas) - len(sm), len(callback.sw_areas)), sm,
             color="#b45309", lw=1.5)
    ax2.set_title("SW-loop area (mm²)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Area (mm²)")

    ax3 = axes[1, 1]
    ax3.plot(callback.ratsnests, alpha=0.3, color="#a855f7")
    sm = smooth(callback.ratsnests)
    ax3.plot(range(len(callback.ratsnests) - len(sm), len(callback.ratsnests)), sm,
             color="#7e22ce", lw=1.5)
    ax3.set_title("Weighted ratsnest (mm)")
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Wirelength (mm)")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] training curves → {path}")


# ═════════════════════════════════════════════════════════════════════════════
#  ARGUMENT PARSING
# ═════════════════════════════════════════════════════════════════════════════

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="End-to-end GNN+PPO PCB placement (no separate initialiser)"
    )
    p.add_argument("--sch", type=Path,
                   default=BASE / "test_circuit" / "boost_schematic.kicad_sch")
    p.add_argument("--pcb", type=Path,
                   default=BASE / "test_circuit" / "boost_schematic.kicad_pcb")
    p.add_argument("--out-dir",     type=Path,  default=BASE / "outputs_gnn_ppo")
    p.add_argument("--grid-step",   type=float, default=1.0)
    p.add_argument("--timesteps",   type=int,   default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--final",  action="store_true", help="300k timestep full run")
    p.add_argument("--quick",  action="store_true", help="5k timestep smoke test")
    p.add_argument("--device",      type=str,   default="cpu")
    p.add_argument("--no-export",   action="store_true")
    p.add_argument("--inspect-roles", action="store_true",
                   help="Print role evidence and confidence, then exit without training or export")
    p.add_argument("--load-model",  type=str,   default=None,
                   help="Skip training and load saved model (.zip path)")
    return p.parse_args()


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    t_total = time.time()
    args = _parse_args()

    # Resolve timestep budget
    if args.timesteps:
        total_ts = args.timesteps
    elif args.final:
        total_ts = 300_000
    elif args.quick:
        total_ts = 5_000
    else:
        total_ts = 400_000

    max_sec = args.max_minutes * 60 if args.max_minutes else None

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  GNN + PPO  —  End-to-End PCB Component Placement")
    print("  Architecture: FullPCBPlacementEnv + PCBGNNExtractor")
    print("  Policy: MultiInputPolicy (3-layer GCN + MLP actor/critic)")
    print("=" * 70)
    print(f"  Schematic : {args.sch}")
    print(f"  PCB       : {args.pcb}")
    print(f"  Output    : {args.out_dir}")
    print(f"  Timesteps : {total_ts:,}")
    print(f"  Device    : {args.device}")
    print()

    # ── Data loading ─────────────────────────────────────────────────────────
    t_data = time.time()
    print("[main] Extracting KiCad data ...")
    component_data = extract_all(args.sch, args.pcb)
    G = build_graph(component_data)
    if args.inspect_roles:
        print(json.dumps(G.graph["role_detection"], indent=2))
        print(f"[main] Role inspection completed in {time.time() - t_data:.2f}s; no training run.")
        return
    graph_summary(G)
    save_graph(G, args.out_dir / "graph.pkl")
    print(f"[main] Data loaded in {time.time() - t_data:.1f}s")

    # ── Train or load ─────────────────────────────────────────────────────────
    model_path = args.out_dir / "gnn_ppo_model.zip"
    callback   = None

    if args.load_model:
        print(f"[main] Loading pre-trained model: {args.load_model}")
        model = load_model(args.load_model, G, component_data, args.grid_step)
    else:
        model, callback = train_gnn_ppo(
            G,
            component_data,
            grid_step_mm    = args.grid_step,
            total_timesteps = total_ts,
            max_seconds     = max_sec,
            model_save_path = model_path,
            device          = args.device,
        )
        if callback and callback.episode_rewards:
            plot_training_curve(callback, args.out_dir / "training_curves.png")

    # ── Deterministic evaluation ──────────────────────────────────────────────
    print("\n[main] Running deterministic evaluation ...")
    t_eval = time.time()
    env, placement_log = evaluate_gnn_ppo(model, G, component_data, args.grid_step)
    (args.out_dir / "evaluation.json").write_text(json.dumps(
        {"selected_method": env.evaluation_method, "evaluations": env.evaluation_records}, indent=2), encoding="utf-8")
    print(f"[main] Deterministic evaluation time: {time.time() - t_eval:.1f}s")

    print("\n[main] Raw placement:")
    for ref, x, y, rot, rew in placement_log:
        role = (
            "CONN" if ref in env.connector_refs else
            "IC"   if ref in env.ic_refs        else
            "SW"   if ref in env.sw_loop        else ""
        )
        print(f"  {ref:<6} ({x:6.2f}, {y:6.2f}) mm  rot={rot:3d}°  "
              f"reward={rew:7.2f}  {role}")

    # ── Legalization ──────────────────────────────────────────────────────────
    print("\n[main] Legalizing layout ...")
    t_legalize = time.time()
    ensure_valid_layout(env, "GNN-PPO final")
    print(f"[main] Legalization time: {time.time() - t_legalize:.1f}s")

    print("\n[main] Polishing layout ...")
    t_polish = time.time()
    polish_summary = polish_layout(env)
    print(f"[main] Polish time: {time.time() - t_polish:.1f}s")
    print(
        "[main] Polish summary: "
        f"cost {polish_summary['start_cost']} -> {polish_summary['final_cost']}, "
        f"rotations={polish_summary['rotations']}, swaps={polish_summary['swaps']}"
    )

    placement_log = list(env.placement_log)
    ok = verify_geometry(env, "GNN-PPO")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_layout(
        env, placement_log,
        args.out_dir / "layout_gnn_ppo.png",
        f"Placement: {env.evaluation_method} ({total_ts:,} steps; after repair/polish)",
    )

    # ── Metrics ───────────────────────────────────────────────────────────────
    metrics = deterministic_metrics(env, "GNN-PPO")
    from placement_objectives import electrical_quality
    (args.out_dir / "final_quality.json").write_text(
        json.dumps(electrical_quality(env), indent=2), encoding="utf-8")
    print("\n[main] Layout quality metrics:")
    for k, v in metrics.items():
        print(f"  {k:<22}: {v}")

    if callback:
        print("\n[main] Training summary:")
        for k, v in callback.summary().items():
            print(f"  {k:<22}: {v}")

    # ── KiCad export ──────────────────────────────────────────────────────────
    if not args.no_export and ok:
        t_export = time.time()
        out_pcb = args.out_dir / "gnn_ppo_placement.kicad_pcb"
        report  = export_to_kicad(env, args.pcb, out_pcb)
        compare_layouts(report, env.sw_loop)
        print(f"\n[main] KiCad PCB exported → {out_pcb}")
        print(f"[main] Export time: {time.time() - t_export:.1f}s")
    elif not ok:
        print("\n[main] Geometry violations present — skipping KiCad export")

    print(f"\n[main] Total wall time: {time.time() - t_total:.1f}s")
    print("\n[main] Done.")


if __name__ == "__main__":
    main()
