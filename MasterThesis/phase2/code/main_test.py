"""
main_test.py
============
Phase 2 — Full pipeline:
  1. Load extraction data + graph
  2. Display graph (node colours by loop_group)
  3. Train A2C agent
  4. Plot training rewards
  5. Run one final episode and visualise best layout
  6. Save all outputs to the outputs directory

Usage:
  python main_test.py
"""

import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works without a display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── Project imports ───────────────────────────────────────────────────────────
# Add code directory to path so imports work regardless of working directory
CODE_DIR = Path(__file__).parent
sys.path.insert(0, str(CODE_DIR))

from extraction import extract_all
from graph import build_graph, get_switching_loop, graph_summary, save_graph
from rl_env import PCBPlacementEnv
from pcb_export import export_to_kicad, compare_layouts

# stable-baselines3
from stable_baselines3 import A2C
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = Path(r"C:\Users\ekung\Desktop\KU Lueven\Master Thesis\Buck_converter\RL-code\phase2")

SCH_PATH   = BASE / "pcb_circuit_file" / "Buck_converter.kicad_sch"
PCB_PATH   = BASE / "pcb_circuit_file" / "Buck_converter.kicad_pcb"
GRAPH_PATH = BASE / "outputs" / "phase2_graph.pkl"
OUT_DIR    = BASE / "outputs"

OUT_DIR.mkdir(exist_ok=True)

# ── Training config ───────────────────────────────────────────────────────────
TOTAL_TIMESTEPS = 200_000
GRID_STEP_MM    = 1.0


# ═════════════════════════════════════════════════════════════════════════════
#  1. GRAPH VISUALISATION
# ═════════════════════════════════════════════════════════════════════════════

def plot_graph(G, save_path: Path):
    """
    Display NetworkX graph before training starts.
    Nodes coloured by loop_group; edge thickness by weight.
    """
    import networkx as nx

    print("\n[main] Rendering graph...")

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    pos = nx.spring_layout(G, seed=42, k=2.5)

    # Node colours
    colour_map = {
        "SW":   "#f38ba8",   # pink  — switching loop
        None:   "#89b4fa",   # blue  — unlabelled
    }
    node_colours = [
        colour_map.get(G.nodes[n].get("loop_group"), "#a6e3a1")
        for n in G.nodes()
    ]

    # Edge widths scaled by weight
    weights     = [G[u][v]["weight"] for u, v in G.edges()]
    max_weight  = max(weights) if weights else 1
    edge_widths = [1.0 + 3.0 * (w / max_weight) for w in weights]
    edge_colours = [
        "#f38ba8" if G[u][v].get("sw_boosted") else "#585b70"
        for u, v in G.edges()
    ]

    # Draw
    nx.draw_networkx_nodes(G, pos, node_color=node_colours,
                           node_size=900, ax=ax)
    nx.draw_networkx_labels(G, pos, font_color="white",
                            font_size=8, font_weight="bold", ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_widths,
                           edge_color=edge_colours, ax=ax, alpha=0.8)

    # Edge weight labels
    edge_labels = {(u, v): d["weight"] for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                 font_color="#cdd6f4", font_size=7, ax=ax)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#f38ba8", label="Switching loop (SW)"),
        mpatches.Patch(facecolor="#89b4fa", label="Unlabelled"),
        mpatches.Patch(facecolor="#585b70", label="Net edge"),
        mpatches.Patch(facecolor="#f38ba8", label="SW-boosted edge"),
    ]
    ax.legend(handles=legend_elements, loc="upper left",
              facecolor="#313244", labelcolor="white", fontsize=9)

    ax.set_title("Phase 2 PCB Component Graph\n"
                 "Node colour = loop_group   |   Edge width = weight",
                 color="white", fontsize=12)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[main] Graph saved → {save_path}")


# ═════════════════════════════════════════════════════════════════════════════
#  2. REWARD LOGGING CALLBACK
# ═════════════════════════════════════════════════════════════════════════════

class RewardLoggerCallback(BaseCallback):
    """Logs episode rewards during training for plotting."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self._current_rewards = []

    def _on_step(self) -> bool:
        reward = self.locals.get("rewards", [0])[0]
        self._current_rewards.append(reward)

        dones = self.locals.get("dones", [False])
        if dones[0]:
            self.episode_rewards.append(sum(self._current_rewards))
            self._current_rewards = []

        return True


# ═════════════════════════════════════════════════════════════════════════════
#  3. TRAINING PLOT
# ═════════════════════════════════════════════════════════════════════════════

def plot_training_rewards(episode_rewards: list, save_path: Path):
    """Plot episode rewards with a rolling average."""

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    episodes = np.arange(len(episode_rewards))
    ax.plot(episodes, episode_rewards,
            color="#585b70", alpha=0.4, linewidth=0.8, label="Episode reward")

    # Rolling average (window = 5% of episodes or 50, whichever smaller)
    window = max(10, min(50, len(episode_rewards) // 20))
    if len(episode_rewards) >= window:
        rolling = np.convolve(episode_rewards,
                              np.ones(window) / window, mode='valid')
        ax.plot(np.arange(len(rolling)) + window // 2, rolling,
                color="#f38ba8", linewidth=2.0,
                label=f"Rolling avg (window={window})")

    ax.set_xlabel("Episode", color="#cdd6f4")
    ax.set_ylabel("Total reward", color="#cdd6f4")
    ax.set_title("A2C Training — Episode Rewards (Phase 2)",
                 color="white", fontsize=12)
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#585b70")
    ax.legend(facecolor="#313244", labelcolor="white")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[main] Training plot saved → {save_path}")


# ═════════════════════════════════════════════════════════════════════════════
#  4. LAYOUT VISUALISATION
# ═════════════════════════════════════════════════════════════════════════════

def plot_layout(env, episode_info: list, save_path: Path):
    """
    Visualise final component placement on the board.
    SW loop components highlighted; connectors marked with orientation arrow.
    """
    from scipy.spatial import ConvexHull

    fig, ax = plt.subplots(figsize=(9, 11))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    bw, bh = env.board_w, env.board_h

    # Board outline
    board_rect = mpatches.Rectangle((0, 0), bw, bh,
                                     linewidth=2, edgecolor="#a6e3a1",
                                     facecolor="none")
    ax.add_patch(board_rect)

    colour_by_group = {
        "SW":   "#f38ba8",
        None:   "#89b4fa",
    }

    for ref, (x, y) in env.positions.items():
        w, h   = env.sizes.get(ref, (1.0, 1.0))
        rot    = env.rotations.get(ref, 0)
        group  = env.G.nodes[ref].get("loop_group")
        colour = colour_by_group.get(group, "#a6e3a1")

        if rot in (90, 270):
            w, h = h, w

        rect = mpatches.FancyBboxPatch(
            (x - w/2, y - h/2), w, h,
            boxstyle="round,pad=0.1",
            linewidth=1.5,
            edgecolor="white",
            facecolor=colour,
            alpha=0.85,
        )
        ax.add_patch(rect)
        ax.text(x, y, ref, ha="center", va="center",
                fontsize=7, fontweight="bold", color="white")

    # Draw convex hull over SW loop
    sw_pts = np.array([env.positions[r] for r in env.sw_loop
                       if r in env.positions])
    if len(sw_pts) >= 3:
        try:
            hull = ConvexHull(sw_pts)
            hull_pts = sw_pts[hull.vertices]
            hull_pts = np.vstack([hull_pts, hull_pts[0]])   # close polygon
            ax.plot(hull_pts[:, 0], hull_pts[:, 1],
                    color="#f38ba8", linestyle="--", linewidth=1.5,
                    alpha=0.7, label="SW loop boundary")
            area = hull.volume
            ax.text(np.mean(sw_pts[:,0]), np.min(sw_pts[:,1]) - 1.5,
                    f"SW area: {area:.1f} mm²",
                    color="#f38ba8", fontsize=8, ha="center")
        except Exception:
            pass

    # Draw ratsnest lines (faint, weighted)
    max_w = max((d["weight"] for _, _, d in env.G.edges(data=True)), default=1)
    for u, v, data in env.G.edges(data=True):
        if u in env.positions and v in env.positions:
            x1, y1 = env.positions[u]
            x2, y2 = env.positions[v]
            alpha  = 0.15 + 0.35 * (data["weight"] / max_w)
            ax.plot([x1, x2], [y1, y2],
                    color="#cdd6f4", alpha=alpha, linewidth=0.8)

    # Axes
    ax.set_xlim(-2, bw + 2)
    ax.set_ylim(-2, bh + 2)
    ax.set_aspect("equal")
    ax.set_xlabel("X (mm)", color="#cdd6f4")
    ax.set_ylabel("Y (mm)", color="#cdd6f4")
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#585b70")

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#f38ba8", label="Switching loop (SW)"),
        mpatches.Patch(facecolor="#89b4fa", label="Unlabelled"),
        mpatches.Patch(facecolor="#a6e3a1", edgecolor="white", label="Board edge"),
    ]
    ax.legend(handles=legend_elements, loc="upper right",
              facecolor="#313244", labelcolor="white", fontsize=9)

    total_r = sum(r for _, _, _, _, r in episode_info)
    ax.set_title(f"Phase 2 — Best Layout\nTotal reward: {total_r:.2f}",
                 color="white", fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[main] Layout saved → {save_path}")


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  Phase 2 — PCB Placement with A2C")
    print("=" * 65)

    # ── Step 1: Extract + Build graph ─────────────────────────────────────
    if GRAPH_PATH.exists():
        print(f"\n[main] Loading cached graph ← {GRAPH_PATH}")
        with open(GRAPH_PATH, "rb") as f:
            G = pickle.load(f)
        # Still need component_data for env initialisation
        component_data = extract_all(SCH_PATH, PCB_PATH)
    else:
        print("\n[main] No cached graph found — running full extraction...")
        component_data = extract_all(SCH_PATH, PCB_PATH)
        G = build_graph(component_data)
        save_graph(G, GRAPH_PATH)

    graph_summary(G)

    # ── Step 2: Display graph ─────────────────────────────────────────────
    plot_graph(G, OUT_DIR / "graph_visualisation.png")

    # ── Step 3: Create environment ────────────────────────────────────────
    print("\n[main] Creating environment...")
    env = PCBPlacementEnv(G, component_data, grid_step_mm=GRID_STEP_MM)

    print("\n[main] Running environment check (stable-baselines3)...")
    check_env(env, warn=True)
    print("[main] Environment check passed ✓")

    # ── Step 4: Train A2C ─────────────────────────────────────────────────
    print(f"\n[main] Training A2C for {TOTAL_TIMESTEPS:,} timesteps...")

    callback = RewardLoggerCallback()

    model = A2C(
        policy        = "MlpPolicy",
        env           = env,
        learning_rate = 7e-4,
        n_steps       = 11,          # one full episode before update
        gamma         = 0.99,
        ent_coef      = 0.01,        # exploration entropy bonus
        vf_coef       = 0.5,
        max_grad_norm = 0.5,
        verbose       = 1,
        tensorboard_log = str(OUT_DIR / "tensorboard"),
    )

    model.learn(
        total_timesteps = TOTAL_TIMESTEPS,
        callback        = callback,
        progress_bar    = True,
    )

    # ── Step 5: Save model ────────────────────────────────────────────────
    model_path = OUT_DIR / "a2c_phase2"
    model.save(str(model_path))
    print(f"\n[main] Model saved → {model_path}.zip")

    # ── Step 6: Plot training rewards ─────────────────────────────────────
    if callback.episode_rewards:
        plot_training_rewards(callback.episode_rewards,
                              OUT_DIR / "training_rewards.png")
        print(f"[main] Final 10 episode rewards: "
              f"{[round(r,1) for r in callback.episode_rewards[-10:]]}")
    else:
        print("[main] No episode rewards logged (episodes may be longer than "
              "n_steps — normal for A2C).")

    # ── Step 7: Run best episode with trained model ───────────────────────
    print("\n[main] Running final episode with trained model...")
    obs, _ = env.reset()
    done   = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(int(action))

    env.render()

    # ── Step 8: Save final layout visualisation ───────────────────────────
    plot_layout(env, env.placement_log, OUT_DIR / "final_layout.png")

    # ── Step 9: Export to KiCad PCB ──────────────────────────────────────
    rl_pcb_path = OUT_DIR / "Buck_converter_RL.kicad_pcb"
    report = export_to_kicad(env, PCB_PATH, rl_pcb_path)
    compare_layouts(report, env.sw_loop)

    # ── Step 10: Print summary ─────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  Training Complete — Output Summary")
    print("=" * 65)
    print(f"  Graph visualisation  → {OUT_DIR / 'graph_visualisation.png'}")
    print(f"  Training rewards     → {OUT_DIR / 'training_rewards.png'}")
    print(f"  Final layout         → {OUT_DIR / 'final_layout.png'}")
    print(f"  Trained model        → {model_path}.zip")
    print(f"  Tensorboard logs     → {OUT_DIR / 'tensorboard'}")
    print(f"  RL PCB file          → {rl_pcb_path}")
    print(f"\n  Run tensorboard with:")
    print(f"  tensorboard --logdir \"{OUT_DIR / 'tensorboard'}\"")
    print("=" * 65)


if __name__ == "__main__":
    main()
