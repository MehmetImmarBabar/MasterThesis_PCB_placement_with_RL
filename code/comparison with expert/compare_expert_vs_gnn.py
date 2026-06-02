"""
compare_expert_vs_gnn.py
========================
Compare an expert KiCad PCB placement against the GNN-PPO placement using the
same deterministic metrics/reward used by the RL environment.

This script does not train or run a placement episode. It only:
  1. loads the circuit graph once,
  2. reads footprint positions/rotations from each .kicad_pcb,
  3. injects those placements into PCBPlacementEnv,
  4. computes deterministic metrics and total environment reward.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import pcbnew
except ImportError as exc:
    raise SystemExit(
        "pcbnew is not available. Run this with the KiCad-enabled Python "
        "environment you use for PCB export."
    ) from exc


THIS_DIR = Path(__file__).resolve().parent
CODE_DIR = THIS_DIR.parent
sys.path.insert(0, str(CODE_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from extraction import extract_all
from graph import build_graph
from placement_utils import deterministic_metrics, verify_geometry
from rl_env import PCBPlacementEnv


EXPERT_PCB = THIS_DIR / "expert.kicad_pcb"
GNN_PCB = THIS_DIR / "gnn_ppo_placement.kicad_pcb"
SCH_PATH = CODE_DIR / "test_circuit" / "Buck_converterjlcpcb.kicad_sch"

OUT_CSV = THIS_DIR / "expert_vs_gnn_metrics.csv"
OUT_TXT = THIS_DIR / "expert_vs_gnn_report.txt"
OUT_BAR = THIS_DIR / "expert_vs_gnn_bars.png"


def _board_origin(board) -> tuple[float, float]:
    bbox = board.GetBoardEdgesBoundingBox()
    return pcbnew.ToMM(bbox.GetX()), pcbnew.ToMM(bbox.GetY())


def _read_pcb_placement(pcb_path: Path) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    if not pcb_path.exists():
        raise FileNotFoundError(pcb_path)

    board = pcbnew.LoadBoard(str(pcb_path))
    origin_x, origin_y = _board_origin(board)
    positions: dict[str, tuple[float, float]] = {}
    rotations: dict[str, float] = {}

    for fp in board.GetFootprints():
        ref = fp.GetReference()
        pos = fp.GetPosition()
        x = pcbnew.ToMM(pos.x) - origin_x
        y = pcbnew.ToMM(pos.y) - origin_y
        positions[ref] = (float(x), float(y))
        rotations[ref] = float(fp.GetOrientationDegrees()) % 360.0

    return positions, rotations


def _env_from_pcb(label: str, pcb_path: Path, G, component_data: dict) -> PCBPlacementEnv:
    env = PCBPlacementEnv(G, component_data, grid_step_mm=1.0)
    positions, rotations = _read_pcb_placement(pcb_path)

    env.positions = {
        ref: positions[ref]
        for ref in env.components
        if ref in positions
    }
    env.rotations = {
        ref: rotations.get(ref, 0.0)
        for ref in env.components
        if ref in env.positions
    }
    env._connector_edge = {
        ref: env._nearest_edge(*env.positions[ref])
        for ref in env.connector_refs
        if ref in env.positions
    }
    env.placement_log = [
        (ref, env.positions[ref][0], env.positions[ref][1], env.rotations.get(ref, 0.0), 0.0)
        for ref in env.components
        if ref in env.positions
    ]
    print(f"\n[compare] Loaded {label} placement from {pcb_path.name}")
    verify_geometry(env, label)
    return env


def _total_reward(env: PCBPlacementEnv) -> float:
    total = 0.0
    for ref in env.components:
        if ref not in env.positions:
            continue
        x, y = env.positions[ref]
        w, h = env.sizes.get(ref, (1.0, 1.0))
        rot = env.rotations.get(ref, 0.0)
        total += env._compute_reward(ref, x, y, w, h, rot)
    return round(float(total), 3)


def _selected_row(label: str, env: PCBPlacementEnv) -> dict:
    metrics = deterministic_metrics(env, label)
    return {
        "Layout": label,
        "Reward": _total_reward(env),
        "SW area (mm2)": metrics["SW area (mm2)"],
        "Rats crossings": metrics["Rats crossings"],
        "Pad ratsnest (mm)": metrics["Pad ratsnest (mm)"],
        "Ratsnest (mm)": metrics["Ratsnest (mm)"],
        "Min comp gap (mm)": metrics["Min comp gap (mm)"],
        "IO side (%)": metrics["IO side (%)"],
    }


def _write_csv(rows: list[dict]) -> None:
    keys = list(rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[compare] CSV saved -> {OUT_CSV}")


def _write_txt(rows: list[dict]) -> None:
    keys = list(rows[0].keys())
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in keys}
    lines = []
    header = " | ".join(k.ljust(widths[k]) for k in keys)
    lines.append(header)
    lines.append("-+-".join("-" * widths[k] for k in keys))
    for row in rows:
        lines.append(" | ".join(str(row[k]).ljust(widths[k]) for k in keys))

    if len(rows) == 2:
        expert, gnn = rows
        lines.append("")
        lines.append("Delta: GNN-PPO minus Expert")
        for key in keys[1:]:
            try:
                lines.append(f"{key}: {float(gnn[key]) - float(expert[key]):+.3f}")
            except (TypeError, ValueError):
                pass

    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[compare] Report saved -> {OUT_TXT}")
    print("\n" + "\n".join(lines))


def _plot_bars(rows: list[dict]) -> None:
    metrics = [
        "Reward",
        "SW area (mm2)",
        "Rats crossings",
        "Pad ratsnest (mm)",
        "Ratsnest (mm)",
    ]
    labels = [r["Layout"] for r in rows]

    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.2))
    for ax, metric in zip(axes, metrics):
        values = [float(r[metric]) for r in rows]
        ax.bar(labels, values, color=["#64748b", "#16a34a"])
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_BAR, dpi=160)
    plt.close(fig)
    print(f"[compare] Bar chart saved -> {OUT_BAR}")


def main() -> None:
    print("[compare] Building shared circuit graph")
    component_data = extract_all(SCH_PATH, EXPERT_PCB)
    G = build_graph(component_data)

    expert_env = _env_from_pcb("Expert", EXPERT_PCB, G, component_data)
    gnn_env = _env_from_pcb("GNN-PPO", GNN_PCB, G, component_data)

    rows = [
        _selected_row("Expert", expert_env),
        _selected_row("GNN-PPO", gnn_env),
    ]
    _write_csv(rows)
    _write_txt(rows)
    _plot_bars(rows)


if __name__ == "__main__":
    main()
