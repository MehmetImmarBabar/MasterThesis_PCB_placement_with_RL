"""
plot_results.py
===============
Publication-quality result figures from a run_buck_ppo.py output directory.

Usage
-----
    python plot_results.py                              # uses most recent run
    python plot_results.py --run-dir outputs_buck_ppo_dynamic/run_20261030_…

Produces (in the run directory):
    fig_cost_comparison.png  — bar chart: best cost per encoder/method + controls
    fig_placement_trace.png  — cost per placement step for selected trajectories
    fig_training_curves.png  — cost vs PPO step (only if cost_history was recorded)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent

# ── consistent style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

COLORS = {
    "frozen":       "#94A3B8",   # slate
    "ppo_warm":     "#2563EB",   # blue
    "ppo_random":   "#60A5FA",   # light blue
    "greedy_exact": "#F59E0B",   # amber
    "heuristic":    "#D1D9E0",   # light gray
    "gnn":          "#2563EB",
    "no_message":   "#7C3AED",   # violet — distinguishable from blue in B&W too
}

METHOD_LABELS = {
    "frozen":       "Frozen scorer",
    "ppo_warm":     "PPO warm-start",
    "ppo_random":   "PPO random-init",
    "greedy_exact": "Greedy (control)",
    "heuristic":    "Heuristic (control)",
}

ENCODER_LABELS = {
    "gnn":        "GNN (message passing)",
    "no_message": "No-message (ablation)",
}


def load_run(run_dir: Path) -> tuple[dict, dict]:
    exp = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    controls_path = run_dir / "controls.json"
    controls = json.loads(controls_path.read_text(encoding="utf-8")) if controls_path.exists() else []
    return exp, controls


def _best_cost(rows: list[dict]) -> float:
    return float(np.mean([r["best_quality"]["cost"] for r in rows]))


def _best_cost_std(rows: list[dict]) -> float:
    return float(np.std([r["best_quality"]["cost"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0


# ── Figure 1: bar chart ───────────────────────────────────────────────────────

def fig_cost_comparison(exp: dict, controls: list[dict], out: Path) -> None:
    """Bar chart comparing best costs across encoders, methods, and controls."""
    evals = exp["evaluations"]
    encoders = sorted({e["encoder"] for e in evals})
    methods  = ["frozen", "ppo_warm", "ppo_random"]

    fig, ax = plt.subplots(figsize=(11, 6))

    n_encoders = len(encoders)
    n_methods  = len(methods)
    group_w    = 0.7
    bar_w      = group_w / n_methods
    x_base     = np.arange(n_encoders)

    for mi, method in enumerate(methods):
        offset = (mi - (n_methods - 1) / 2) * bar_w
        means, stds = [], []
        for enc in encoders:
            rows = [e for e in evals if e["encoder"] == enc and e["condition"] == method]
            means.append(_best_cost(rows))
            stds.append(_best_cost_std(rows))
        bars = ax.bar(
            x_base + offset, means, bar_w * 0.9,
            yerr=stds, capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#374151"},
            color=COLORS[method], label=METHOD_LABELS[method], zorder=3,
        )
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.001,
                    f"{mean:.4f}", ha="center", va="bottom", fontsize=8.5, color="#1F2937")

    # control baselines as horizontal dashed lines
    ctrl_methods = sorted({c["method"] for c in controls})
    ctrl_style   = {"greedy_exact": ("--", COLORS["greedy_exact"]),
                    "heuristic":    (":",  COLORS["heuristic"])}
    for method in ctrl_methods:
        rows = [c for c in controls if c["method"] == method]
        mean = float(np.mean([r["best_quality"]["cost"] for r in rows]))
        ls, color = ctrl_style.get(method, (":", "#888"))
        ax.axhline(mean, linestyle=ls, color=color, linewidth=1.8, zorder=2,
                   label=f"{METHOD_LABELS.get(method, method)} ({mean:.4f})")

    ax.set_xticks(x_base)
    ax.set_xticklabels([ENCODER_LABELS.get(enc, enc) for enc in encoders], fontsize=11)
    ax.set_ylabel("Best electrical cost  (lower = better)", fontsize=11)
    ax.set_title("PCB Placement: best cost by encoder and training method\n"
                 f"Buck converter · dynamic_nodes_v2 · {len({e['seed'] for e in evals})} seeds",
                 fontsize=12)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.9)
    ymin = min(r["best_quality"]["cost"] for r in controls + evals) * 0.995
    ymax = max(r["best_quality"]["cost"] for r in controls + evals) * 1.005
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.4f}"))

    path = out / "fig_cost_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] Saved {path}")


# ── Figure 2: placement trace ─────────────────────────────────────────────────

def fig_placement_trace(exp: dict, controls: list[dict], out: Path) -> None:
    """Cost per placement step for the best trajectory of each condition."""
    evals = exp["evaluations"]

    # Select original-start, seed 17 (or first available) for each encoder/method
    seed = 17 if any(e["seed"] == 17 for e in evals) else sorted({e["seed"] for e in evals})[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    encoders = sorted({e["encoder"] for e in evals})

    for ax, enc in zip(axes, encoders):
        for method in ["frozen", "ppo_warm", "ppo_random"]:
            rows = [e for e in evals
                    if e["encoder"] == enc and e["condition"] == method
                    and e["seed"] == seed and e["start"] == "original"]
            if not rows:
                continue
            trace = rows[0]["trace"]
            steps  = [t["step"] for t in trace]
            costs  = [t["after"] for t in trace]
            ax.plot(steps, costs, marker="o", markersize=4,
                    color=COLORS[method], label=METHOD_LABELS[method], linewidth=1.8)

        # greedy control trace
        ctrl_rows = [c for c in controls
                     if c["method"] == "greedy_exact" and c.get("start") == "original"]
        if ctrl_rows and "trace" in ctrl_rows[0]:
            trace = ctrl_rows[0]["trace"]
            ax.plot([t["step"] for t in trace], [t["after"] for t in trace],
                    linestyle="--", color=COLORS["greedy_exact"],
                    label=METHOD_LABELS["greedy_exact"], linewidth=1.8)

        ax.set_title(ENCODER_LABELS.get(enc, enc), fontsize=11)
        ax.set_xlabel("Component placement step", fontsize=10)
        ax.set_ylabel("Electrical cost" if ax is axes[0] else "", fontsize=10)
        ax.legend(fontsize=9)

    fig.suptitle(f"Cost evolution during placement — seed {seed}, original start", fontsize=12)
    path = out / "fig_placement_trace.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] Saved {path}")


# ── Figure 3: training curves (if history exists) ────────────────────────────

def fig_training_curves(exp: dict, out: Path) -> None:
    """Smoothed electrical cost vs PPO training step for each encoder/condition."""
    trials = [t for t in exp.get("trials", [])
              if "step_history" in t.get("training", {})
              and t["training"]["step_history"]]
    if not trials:
        print("[plot] No per-step cost history in this run; skipping training curves.")
        print("[plot]   Re-run with updated ppo_full_placement.py to generate this figure.")
        return

    fig, ax = plt.subplots(figsize=(11, 5))
    encoder_colors = {"gnn": COLORS["gnn"], "no_message": COLORS["no_message"]}

    for enc in sorted({t["encoder"] for t in trials}):
        enc_trials = [t for t in trials if t["encoder"] == enc]
        # Interpolate all seeds onto a common step grid
        all_steps   = sorted({s for t in enc_trials for s in t["training"]["step_history"]})
        if len(all_steps) < 2:
            continue
        grid = np.linspace(all_steps[0], all_steps[-1], 200)
        interp_costs = []
        for t in enc_trials:
            steps = np.array(t["training"]["step_history"], dtype=float)
            costs = np.array(t["training"]["cost_history"], dtype=float)
            if len(steps) > 1:
                interp_costs.append(np.interp(grid, steps, costs))
        if not interp_costs:
            continue
        mean_c = np.mean(interp_costs, axis=0)
        std_c  = np.std(interp_costs,  axis=0, ddof=1) if len(interp_costs) > 1 else np.zeros_like(mean_c)
        color  = encoder_colors.get(enc, "#888")
        ax.plot(grid, mean_c, color=color, linewidth=2, label=ENCODER_LABELS.get(enc, enc))
        ax.fill_between(grid, mean_c - std_c, mean_c + std_c, color=color, alpha=0.15)

    ax.set_xlabel("PPO training steps", fontsize=11)
    ax.set_ylabel("Mean episode electrical cost", fontsize=11)
    ax.set_title("Training curve: electrical cost vs PPO steps\n(mean ± std across seeds, smoothed)", fontsize=12)
    ax.legend(fontsize=10)
    path = out / "fig_training_curves.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] Saved {path}")


# ── Figure 4: summary table image ────────────────────────────────────────────

def fig_summary_table(exp: dict, controls: list[dict], out: Path) -> None:
    """Render the results table as a clean PNG for inclusion in thesis/slides."""
    evals  = exp["evaluations"]
    rows   = []

    for enc in sorted({e["encoder"] for e in evals}):
        for method in ["frozen", "ppo_warm", "ppo_random"]:
            grp = [e for e in evals if e["encoder"] == enc and e["condition"] == method]
            if not grp:
                continue
            best  = _best_cost(grp)
            std   = _best_cost_std(grp)
            valid = float(np.mean([e["best_valid"] for e in grp]))
            rows.append((ENCODER_LABELS.get(enc, enc), METHOD_LABELS.get(method, method),
                         f"{best:.4f}", f"±{std:.4f}", f"{valid:.0%}"))

    for ctrl in ["greedy_exact", "heuristic"]:
        grp = [c for c in controls if c["method"] == ctrl]
        if grp:
            best = float(np.mean([c["best_quality"]["cost"] for c in grp]))
            rows.append(("Control", METHOD_LABELS.get(ctrl, ctrl), f"{best:.4f}", "—", "100%"))

    headers = ["Encoder", "Method", "Best cost ↓", "±std", "Valid"]
    col_w   = [3.0, 1.8, 1.2, 1.0, 0.8]
    fig_w   = sum(col_w) + 0.5
    fig_h   = 0.45 * (len(rows) + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    def _row_y(i):
        return fig_h - 0.45 * (i + 1.2)

    def _col_x(j):
        return sum(col_w[:j]) + 0.25

    # header
    for j, h in enumerate(headers):
        ax.text(_col_x(j), _row_y(0), h, fontsize=10, fontweight="bold",
                va="center", ha="left", color="#1F2937")
    ax.axhline(_row_y(0) - 0.18, color="#1F2937", linewidth=1.2,
               xmin=0.02, xmax=0.98)

    for i, row in enumerate(rows):
        bg = "#EBF3FF" if i % 2 == 0 else "#F5F7FA"
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.05, _row_y(i + 1) - 0.15), fig_w - 0.1, 0.38,
            boxstyle="round,pad=0.02", linewidth=0, facecolor=bg))
        for j, val in enumerate(row):
            ax.text(_col_x(j), _row_y(i + 1), val, fontsize=9.5,
                    va="center", ha="left", color="#1F2937")

    path = out / "fig_summary_table.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"[plot] Saved {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=None,
                   help="Output directory from run_buck_ppo.py (default: most recent)")
    p.add_argument("--base-dir", type=Path,
                   default=BASE / "outputs_buck_ppo_dynamic",
                   help="Parent of all run directories")
    args = p.parse_args(argv)

    if args.run_dir:
        run_dir = args.run_dir
    else:
        runs = sorted(args.base_dir.glob("run_*"))
        if not runs:
            p.error(f"No run_* directories found in {args.base_dir}")
        run_dir = runs[-1]
        print(f"[plot] Using most recent run: {run_dir}")

    if not (run_dir / "experiment.json").exists():
        p.error(f"experiment.json not found in {run_dir}")

    exp, controls = load_run(run_dir)

    fig_cost_comparison(exp, controls, run_dir)
    fig_placement_trace(exp, controls, run_dir)
    fig_training_curves(exp, run_dir)
    fig_summary_table(exp, controls, run_dir)

    print(f"\n[plot] All figures saved to {run_dir}")
    print("[plot] To generate training curves, run a new experiment with updated ppo_full_placement.py")


if __name__ == "__main__":
    main()
