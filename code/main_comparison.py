"""
main_comparison.py
==================
Run four PCB placement methods on the same KiCad circuit:

1. Simulated Annealing
2. A2C with MLP policy
3. PPO with MLP policy
4. Existing GNN-PPO implementation

Each method uses the same extracted graph/component data and the same
PCBPlacementEnv constraints/rewards. Results are saved as CSV, layout PNGs, and
bar-chart comparisons.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import a2c_placement
import gnn_ppo_placement
import ppo_placement
import sa_placement
from extraction import extract_all
from graph import build_graph, graph_summary, save_graph
from main_gnn_ppo import plot_layout
from pcb_export import compare_layouts, export_to_kicad
from placement_utils import deterministic_metrics, ensure_valid_layout, verify_geometry


METHODS = [
    ("sa", "Simulated Annealing", sa_placement.run),
    ("a2c", "A2C MLP", a2c_placement.run),
    ("ppo", "PPO MLP", ppo_placement.run),
    ("gnn_ppo", "GNN-PPO", gnn_ppo_placement.run),
]


BAR_METRICS = [
    ("Reward", "Final reward"),
    ("SW area (mm2)", "SW area (mm2)"),
    ("Ratsnest (mm)", "Ratsnest (mm)"),
    ("Rats crossings", "Rats crossings"),
    ("IO side (%)", "IO side (%)"),
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare SA, A2C, PPO, and GNN-PPO placement")
    p.add_argument(
        "--sch",
        type=Path,
        default=BASE / "test_circuit" / "Buck_converterjlcpcb.kicad_sch",
    )
    p.add_argument(
        "--pcb",
        type=Path,
        default=BASE / "test_circuit" / "Buck_converterjlcpcb.kicad_pcb",
    )
    p.add_argument("--out-dir", type=Path, default=BASE / "outputs_comparison")
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--grid-step", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument(
        "--methods",
        nargs="+",
        choices=[m[0] for m in METHODS],
        default=[m[0] for m in METHODS],
        help="Subset of methods to run",
    )
    return p.parse_args()


def _final_reward(env) -> float:
    total = 0.0
    for ref in env.components:
        if ref not in env.positions:
            continue
        x, y = env.positions[ref]
        w, h = env.sizes.get(ref, (1.0, 1.0))
        rot = env.rotations.get(ref, 0)
        total += env._compute_reward(ref, x, y, w, h, rot)
    return round(float(total), 3)


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[comparison] CSV saved -> {path}")


def _write_results_report(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("PCB Placement Method Comparison\n")
        f.write("=" * 32 + "\n\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for row in rows:
            f.write(f"{row.get('Method', '')}\n")
            f.write("-" * len(str(row.get("Method", ""))) + "\n")
            for key, value in row.items():
                if key == "Method":
                    continue
                f.write(f"{key}: {value}\n")
            f.write("\n")
    print(f"[comparison] Results report saved -> {path}")


def _print_table(rows: list[dict]) -> None:
    if not rows:
        return
    cols = [
        "Method",
        "Reward",
        "SW area (mm2)",
        "Ratsnest (mm)",
        "Pad ratsnest (mm)",
        "Rats crossings",
        "IO side (%)",
        "Training time (s)",
    ]
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print("\nComparison summary")
    print(" | ".join(c.ljust(widths[c]) for c in cols))
    print("-+-".join("-" * widths[c] for c in cols))
    for row in rows:
        print(" | ".join(str(row.get(c, "")).ljust(widths[c]) for c in cols))


def _plot_bar(rows: list[dict], metric: str, ylabel: str, path: Path) -> None:
    names = [r["Method"] for r in rows]
    values = [float(r.get(metric, 0.0)) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(names, values, color=["#64748b", "#2563eb", "#7c3aed", "#16a34a"][: len(rows)])
    ax.set_ylabel(ylabel)
    ax.set_title(f"Comparison: {ylabel}")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[comparison] Chart saved -> {path}")


def _run_method(key: str, label: str, fn, G, component_data: dict, args) -> dict:
    method_dir = args.out_dir / key
    method_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print(f"[comparison] Running {label} for {args.timesteps:,} steps")
    print("=" * 72)

    t0 = time.time()
    env, info = fn(
        G,
        component_data,
        grid_step_mm=args.grid_step,
        total_timesteps=args.timesteps,
        seed=args.seed,
        device=args.device,
        out_dir=method_dir,
    )
    wall_time = time.time() - t0

    ensure_valid_layout(env, f"{label} comparison layout")
    verify_geometry(env, label)

    layout_path = method_dir / f"layout_{key}.png"
    plot_layout(env, list(env.placement_log), layout_path, f"{label} ({args.timesteps:,} steps)")

    pcb_path = method_dir / f"{key}_placement.kicad_pcb"
    report = export_to_kicad(env, args.pcb, pcb_path)
    compare_layouts(report, getattr(env, "sw_loop", []))

    metrics = deterministic_metrics(env, label)
    row = {
        "Method": label,
        "Reward": _final_reward(env),
        "Training time (s)": round(float(info.get("training_time_s", wall_time)), 2),
        "Wall time (s)": round(wall_time, 2),
        "Steps": args.timesteps,
        "PCB file": str(pcb_path),
        "Layout image": str(layout_path),
    }
    row.update({k: v for k, v in metrics.items() if k != "Layout"})
    return row


def main() -> None:
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[comparison] Loading circuit")
    print(f"  schematic: {args.sch}")
    print(f"  pcb      : {args.pcb}")
    component_data = extract_all(args.sch, args.pcb)
    G = build_graph(component_data)
    graph_summary(G)
    save_graph(G, args.out_dir / "graph.pkl")

    selected = {m for m in args.methods}
    rows = []
    t_all = time.time()
    for key, label, fn in METHODS:
        if key not in selected:
            continue
        rows.append(_run_method(key, label, fn, G, component_data, args))
        _write_csv(rows, args.out_dir / "comparison_metrics_partial.csv")
        _write_results_report(rows, args.out_dir / "comparison_results_partial.txt")

    _print_table(rows)
    _write_csv(rows, args.out_dir / "comparison_metrics.csv")
    _write_results_report(rows, args.out_dir / "comparison_results.txt")

    chart_dir = args.out_dir / "charts"
    for metric, ylabel in BAR_METRICS:
        _plot_bar(rows, metric, ylabel, chart_dir / f"{metric.lower().replace(' ', '_').replace('%', 'pct').replace('(', '').replace(')', '')}.png")

    print(f"\n[comparison] Done in {time.time() - t_all:.1f}s")
    print(f"[comparison] Outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
