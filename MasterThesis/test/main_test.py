"""
main_test.py
============
Generalised PCB placement pipeline using A2C reinforcement learning.

Works with any small-to-medium power electronics circuit.
Point SCH_PATH / PCB_PATH at your circuit files and run.

Pipeline:
  1. Extract from schematic + PCB
  2. Build connectivity graph (2% courtyard buffer, weighted nets)
  3. Visualise graph
  4. Train A2C agent (stable-baselines3)
  5. Run one deterministic episode with the trained model
  6. Verify coordinates (overlap + boundary check)
  7. Save layout PNG and RL-optimised .kicad_pcb

Outputs (all written to OUT_DIR):
  graph_visualisation.png   — component connectivity graph
  training_rewards.png      — episode reward curve
  final_layout.png          — placement visualisation
  a2c_model.zip             — trained A2C model
  <circuit>_RL.kicad_pcb   — RL-optimised PCB file
"""

import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

CODE_DIR = Path(__file__).parent
sys.path.insert(0, str(CODE_DIR))

from extraction import extract_all
from graph      import build_graph, get_switching_loop, graph_summary, save_graph
from rl_env     import PCBPlacementEnv
from pcb_export import export_to_kicad, compare_layouts

from stable_baselines3 import A2C
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks   import BaseCallback


# ── PATHS ─────────────────────────────────────────────────────────────────────

BASE = Path(r"C:\Users\ekung\Desktop\KU Lueven\Master Thesis\Buck_converter\RL-code\test")

#SCH_PATH   = BASE / "test_circuit" / "test.kicad_sch"
#PCB_PATH   = BASE / "test_circuit" / "test.kicad_pcb"
SCH_PATH   = BASE / "test_circuit" / "Buck_converter.kicad_sch"
PCB_PATH   = BASE / "test_circuit" / "Buck_converter.kicad_pcb"

GRAPH_PATH = BASE / "outputs" / "test_graph.pkl"
OUT_DIR    = BASE / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Output PCB name — change to match your circuit
RL_PCB_NAME = "Immarcircuit1test_RL.kicad_pcb"

# ── TRAINING CONFIG ───────────────────────────────────────────────────────────
TOTAL_TIMESTEPS = 200_000
GRID_STEP_MM    = 1.0


# ═════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _tensorboard_available() -> bool:
    try:
        import tensorboard  # noqa
        return True
    except ImportError:
        print("[main] tensorboard not installed — skipping TB logging.")
        return False


def _rich_available() -> bool:
    try:
        import rich  # noqa
        return True
    except ImportError:
        print("[main] rich not installed — progress bar disabled.")
        return False


# ═════════════════════════════════════════════════════════════════════════════
#  GRAPH VISUALISATION
# ═════════════════════════════════════════════════════════════════════════════

def plot_graph(G, save_path: Path):
    import networkx as nx

    print("\n[main] Rendering graph...")
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    pos = nx.spring_layout(G, seed=42, k=2.5)

    # Colour by role: SW loop = red, connector = green, IC = yellow, other = blue
    def _node_colour(ref, data):
        if data.get("loop_group") == "SW":
            return "#f38ba8"
        fp_lib = data.get("footprint_lib", "").lower()
        fp     = data.get("footprint",     "").lower()
        if fp_lib.startswith("connector") or (ref and ref[0].upper() in ("J", "P")):
            return "#a6e3a1"
        if ref and ref[0].upper() == "U":
            return "#f9e2af"
        return "#89b4fa"

    node_colours = [_node_colour(n, G.nodes[n]) for n in G.nodes()]

    weights      = [G[u][v]["weight"] for u, v in G.edges()]
    max_weight   = max(weights) if weights else 1
    edge_widths  = [1.0 + 3.0 * (w / max_weight) for w in weights]
    edge_colours = ["#f38ba8" if G[u][v].get("sw_boosted") else "#585b70"
                    for u, v in G.edges()]

    nx.draw_networkx_nodes(G, pos, node_color=node_colours,
                           node_size=900, ax=ax)
    nx.draw_networkx_labels(G, pos, font_color="white",
                            font_size=8, font_weight="bold", ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_widths,
                           edge_color=edge_colours, ax=ax, alpha=0.8)

    edge_labels = {(u, v): d["weight"] for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                 font_color="#cdd6f4", font_size=7, ax=ax)

    legend_elements = [
        mpatches.Patch(facecolor="#f38ba8", label="SW loop"),
        mpatches.Patch(facecolor="#a6e3a1", label="Connector"),
        mpatches.Patch(facecolor="#f9e2af", label="IC (U-prefix)"),
        mpatches.Patch(facecolor="#89b4fa", label="Other"),
        mpatches.Patch(facecolor="#f38ba8", label="SW-boosted edge"),
        mpatches.Patch(facecolor="#585b70", label="Net edge"),
    ]
    ax.legend(handles=legend_elements, loc="upper left",
              facecolor="#313244", labelcolor="white", fontsize=9)

    ax.set_title("PCB Component Graph (Generalised)",
                 color="white", fontsize=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[main] Graph saved → {save_path}")


# ═════════════════════════════════════════════════════════════════════════════
#  REWARD LOGGING
# ═════════════════════════════════════════════════════════════════════════════

class RewardLoggerCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards  = []
        self._current_rewards = []

    def _on_step(self) -> bool:
        reward = self.locals.get("rewards", [0])[0]
        self._current_rewards.append(reward)

        dones = self.locals.get("dones", [False])
        if dones[0]:
            self.episode_rewards.append(sum(self._current_rewards))
            self._current_rewards = []

        return True


def plot_training_rewards(episode_rewards: list, save_path: Path):
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    episodes = np.arange(len(episode_rewards))
    ax.plot(episodes, episode_rewards,
            color="#585b70", alpha=0.4, linewidth=0.8, label="Episode reward")

    window = max(10, min(50, len(episode_rewards) // 20))
    if len(episode_rewards) >= window:
        rolling = np.convolve(episode_rewards,
                              np.ones(window) / window, mode="valid")
        ax.plot(np.arange(len(rolling)) + window // 2, rolling,
                color="#f38ba8", linewidth=2.0,
                label=f"Rolling avg (window={window})")

    ax.set_xlabel("Episode",       color="#cdd6f4")
    ax.set_ylabel("Total reward",  color="#cdd6f4")
    ax.set_title("A2C Training — Episode Rewards", color="white", fontsize=12)
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#585b70")
    ax.legend(facecolor="#313244", labelcolor="white")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[main] Training plot saved → {save_path}")


# ═════════════════════════════════════════════════════════════════════════════
#  LAYOUT VISUALISATION
# ═════════════════════════════════════════════════════════════════════════════

def plot_layout(env, episode_info: list, save_path: Path):
    from scipy.spatial import ConvexHull

    fig, ax = plt.subplots(figsize=(9, 11))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    bw, bh = env.board_w, env.board_h
    ax.add_patch(mpatches.Rectangle((0, 0), bw, bh,
                                     linewidth=2, edgecolor="#a6e3a1",
                                     facecolor="none"))

    def _colour(ref):
        if ref in env.connector_refs:
            return "#a6e3a1"
        if env.G.nodes[ref].get("loop_group") == "SW":
            return "#f38ba8"
        if ref in env.ic_refs:
            return "#f9e2af"
        return "#89b4fa"

    for ref, (x, y) in env.positions.items():
        w, h  = env.sizes.get(ref, (1.0, 1.0))
        rot   = env.rotations.get(ref, 0)
        x_min, y_min, x_max, y_max = env._get_rect(ref, x, y, w, h, rot)

        rect = mpatches.FancyBboxPatch(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            boxstyle="round,pad=0.1",
            linewidth=1.5,
            edgecolor="white",
            facecolor=_colour(ref),
            alpha=0.85,
        )
        ax.add_patch(rect)
        ax.text((x_min + x_max) / 2, (y_min + y_max) / 2, ref,
                ha="center", va="center",
                fontsize=7, fontweight="bold", color="white")

    # Convex hull over SW loop (if ≥ 3 members)
    sw_pts = np.array([env.positions[r] for r in env.sw_loop
                       if r in env.positions])
    if len(sw_pts) >= 3:
        try:
            hull     = ConvexHull(sw_pts)
            hull_pts = sw_pts[hull.vertices]
            hull_pts = np.vstack([hull_pts, hull_pts[0]])
            ax.plot(hull_pts[:, 0], hull_pts[:, 1],
                    color="#f38ba8", linestyle="--", linewidth=1.5, alpha=0.7)
            ax.text(np.mean(sw_pts[:, 0]), np.min(sw_pts[:, 1]) - 1.5,
                    f"SW area: {hull.volume:.1f} mm²",
                    color="#f38ba8", fontsize=8, ha="center")
        except Exception:
            pass

    # Ratsnest
    max_w = max((d["weight"] for _, _, d in env.G.edges(data=True)), default=1)
    for u, v, data in env.G.edges(data=True):
        if u in env.positions and v in env.positions:
            x1, y1 = env.positions[u]
            x2, y2 = env.positions[v]
            alpha  = 0.15 + 0.35 * (data["weight"] / max_w)
            ax.plot([x1, x2], [y1, y2],
                    color="#cdd6f4", alpha=alpha, linewidth=0.8)

    ax.set_xlim(-2, bw + 2)
    ax.set_ylim(-2, bh + 2)
    ax.set_aspect("equal")
    ax.set_xlabel("X (mm)", color="#cdd6f4")
    ax.set_ylabel("Y (mm)", color="#cdd6f4")
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#585b70")

    legend_elements = [
        mpatches.Patch(facecolor="#f38ba8", label="SW loop"),
        mpatches.Patch(facecolor="#a6e3a1", label="Connector"),
        mpatches.Patch(facecolor="#f9e2af", label="IC"),
        mpatches.Patch(facecolor="#89b4fa", label="Other"),
    ]
    ax.legend(handles=legend_elements, loc="upper right",
              facecolor="#313244", labelcolor="white", fontsize=9)

    total_r = sum(r for _, _, _, _, r in episode_info)
    ax.set_title(f"RL PCB Placement — Best Layout\nTotal reward: {total_r:.2f}",
                 color="white", fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[main] Layout saved → {save_path}")


# ═════════════════════════════════════════════════════════════════════════════
#  COORDINATE VERIFICATION
# ═════════════════════════════════════════════════════════════════════════════

def verify_geometry(env):
    """Print exact courtyard rectangles and check for real overlaps/OOB."""
    print("\n" + "=" * 90)
    print("  COORDINATE VERIFICATION — env geometry")
    print("=" * 90)
    print(f"  Board: {env.board_w} × {env.board_h} mm\n")
    print(f"  {'Ref':<6} {'origin x,y':<15} {'w×h':<14} "
          f"{'offset':<15} {'courtyard bbox (xmin,ymin) → (xmax,ymax)'}")
    print("  " + "-" * 88)

    rects = {}
    for ref, (x, y) in env.positions.items():
        w, h   = env.sizes.get(ref, (1.0, 1.0))
        rot    = env.rotations.get(ref, 0)
        xo, yo = env.offsets.get(ref, (0.0, 0.0))
        x_min, y_min, x_max, y_max = env._get_rect(ref, x, y, w, h, rot)
        rects[ref] = (x_min, y_min, x_max, y_max)
        print(f"  {ref:<6} ({x:5.2f},{y:5.2f})   "
              f"{w:5.2f}×{h:5.2f}    "
              f"({xo:5.2f},{yo:5.2f})    "
              f"({x_min:5.2f},{y_min:5.2f}) → ({x_max:5.2f},{y_max:5.2f})")

    # Pairwise overlap check
    print(f"\n  Pairwise overlap check:")
    refs = list(rects.keys())
    found_overlap = False
    for i in range(len(refs)):
        for j in range(i+1, len(refs)):
            r1, r2 = rects[refs[i]], rects[refs[j]]
            if not (r1[2] <= r2[0] or r2[2] <= r1[0] or
                    r1[3] <= r2[1] or r2[3] <= r1[1]):
                found_overlap = True
                ow = min(r1[2], r2[2]) - max(r1[0], r2[0])
                oh = min(r1[3], r2[3]) - max(r1[1], r2[1])
                print(f"    OVERLAP: {refs[i]:<5} ↔ {refs[j]:<5}  "
                      f"overlap = {ow:.2f} × {oh:.2f} mm")
    if not found_overlap:
        print("    ✓ No overlaps detected in env geometry")

    # Boundary check
    print(f"\n  Boundary check (0 → {env.board_w} × 0 → {env.board_h}):")
    found_oob = False
    for ref, (x_min, y_min, x_max, y_max) in rects.items():
        if x_min < 0 or y_min < 0 or x_max > env.board_w or y_max > env.board_h:
            found_oob = True
            print(f"    OUTSIDE: {ref:<5}  bbox=({x_min:.2f},{y_min:.2f}) → "
                  f"({x_max:.2f},{y_max:.2f})")
    if not found_oob:
        print("    ✓ All components within board boundary")

    print("=" * 90)


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 75)
    print("  RL PCB Placement — Generalised Pipeline (A2C)")
    print("=" * 75)

    # ── 1. Extract + graph ─────────────────────────────────────────────────
    print("\n[main] Running full extraction + graph build...")
    component_data = extract_all(SCH_PATH, PCB_PATH)
    G = build_graph(component_data)
    save_graph(G, GRAPH_PATH)

    graph_summary(G)
    plot_graph(G, OUT_DIR / "graph_visualisation.png")

    # ── 2. Environment ─────────────────────────────────────────────────────
    print("\n[main] Creating environment...")
    env = PCBPlacementEnv(G, component_data, grid_step_mm=GRID_STEP_MM)

    print("\n[main] Running environment check...")
    check_env(env, warn=True)
    print("[main] Environment check passed ✓")

    # ── 3. Training ────────────────────────────────────────────────────────
    print(f"\n[main] Training A2C for {TOTAL_TIMESTEPS:,} timesteps...")
    callback = RewardLoggerCallback()

    model = A2C(
        policy          = "MlpPolicy",
        env             = env,
        learning_rate   = 3e-3,
        n_steps         = 11,
        gamma           = 0.99,
        ent_coef        = 0.01,
        vf_coef         = 0.5,
        max_grad_norm   = 0.5,
        verbose         = 1,
        tensorboard_log = str(OUT_DIR / "tensorboard") if _tensorboard_available() else None,
    )

    model.learn(
        total_timesteps = TOTAL_TIMESTEPS,
        callback        = callback,
        progress_bar    = _rich_available(),
    )

    model_path = OUT_DIR / "a2c_model"
    model.save(str(model_path))
    print(f"\n[main] Model saved → {model_path}.zip")

    if callback.episode_rewards:
        plot_training_rewards(callback.episode_rewards,
                              OUT_DIR / "training_rewards.png")
        print(f"[main] Final 10 episode rewards: "
              f"{[round(r,1) for r in callback.episode_rewards[-10:]]}")

    # ── 4. Deterministic episode ───────────────────────────────────────────
    print("\n[main] Running final episode with trained model...")
    obs, _ = env.reset()
    done   = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(int(action))

    env.render()

    # ── 5. Verification ────────────────────────────────────────────────────
    verify_geometry(env)

    # ── 6. Visualisation ───────────────────────────────────────────────────
    plot_layout(env, env.placement_log, OUT_DIR / "final_layout.png")

    # ── 7. PCB export ──────────────────────────────────────────────────────
    rl_pcb_path = OUT_DIR / RL_PCB_NAME
    report = export_to_kicad(env, PCB_PATH, rl_pcb_path)
    compare_layouts(report, env.sw_loop)

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("  Training Complete — Output Summary")
    print("=" * 75)
    print(f"  Graph visualisation  → {OUT_DIR / 'graph_visualisation.png'}")
    print(f"  Training rewards     → {OUT_DIR / 'training_rewards.png'}")
    print(f"  Final layout         → {OUT_DIR / 'final_layout.png'}")
    print(f"  Trained model        → {model_path}.zip")
    print(f"  RL PCB file          → {rl_pcb_path}")
    print("=" * 75)


if __name__ == "__main__":
    main()
