"""
ppo_full_placement.py
=====================
Training script for end-to-end PCB placement using PPO with a GCN policy.

The GCN (PlacementGCN inside PCBGNNExtractor) is trained jointly with the
PPO actor/critic MLP heads through standard policy gradient.  No separate
GNN pre-training or heuristic initialiser is used.

Usage
-----
    from ppo_full_placement import train_gnn_ppo, evaluate_gnn_ppo
    model = train_gnn_ppo(G, component_data, total_timesteps=200_000)
    env, log = evaluate_gnn_ppo(model, G, component_data)

Or standalone:
    python ppo_full_placement.py --timesteps 500000
    python ppo_full_placement.py --final          # 300k steps

Hyperparameters
---------------
All hyperparameters are kept at their SB3 PPO defaults except:
  - ent_coef = 0.01   (mild exploration bonus for discrete PCB actions)
  - net_arch  = [256, 128]  (compact heads; the GCN does the heavy lifting)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from gnn_policy import LATENT_DIM, PCBGNNExtractor
from rl_env_additions import FullPCBPlacementEnv


# ── PPO hyperparameters ────────────────────────────────────────────────────

PPO_HYPERPARAMS: dict = dict(
    learning_rate   = 3e-4,
    n_steps         = 2048,
    batch_size      = 64,
    n_epochs        = 10,
    gamma           = 0.99,
    gae_lambda      = 0.95,
    clip_range      = 0.2,
    ent_coef        = 0.01,
    vf_coef         = 0.5,
    max_grad_norm   = 0.5,
    verbose         = 1,
)

NET_ARCH: dict = dict(pi=[256, 128], vf=[256, 128])


# ═════════════════════════════════════════════════════════════════════════════
#  TRAINING CALLBACK
# ═════════════════════════════════════════════════════════════════════════════

class GNNPPOCallback(BaseCallback):
    """
    Log per-episode metrics during training and enforce a wall-clock limit.

    Tracks:
      - episode reward
      - overlap rate (fraction of episodes with any overlap)
      - valid rate   (no overlap AND all components in bounds)
      - switching-loop bounding-box area
      - weighted ratsnest length
    """

    def __init__(
        self,
        env:         FullPCBPlacementEnv,
        total_timesteps: int | None = None,
        max_seconds: float | None = None,
        verbose:     int = 0,
    ):
        super().__init__(verbose)
        self.env             = env
        self.total_timesteps = max(int(total_timesteps or 0), 0)
        self.print_every     = max(self.total_timesteps // 10, 1) if self.total_timesteps else 0
        self.next_print      = self.print_every
        self.max_seconds     = max_seconds
        self._start          = time.time()
        self._step_rewards:   list[float] = []
        self.episode_rewards: list[float] = []
        self.valid_episodes:  list[bool]  = []
        self.overlap_episodes:list[bool]  = []
        self.sw_areas:        list[float] = []
        self.ratsnests:       list[float] = []
        self.training_time_s: float = 0.0

    def _on_step(self) -> bool:
        reward = float(self.locals.get("rewards", [0.0])[0])
        self._step_rewards.append(reward)

        if bool(self.locals.get("dones", [False])[0]):
            self._record_episode()
            self._step_rewards = []

        if self.total_timesteps and self.num_timesteps >= self.next_print:
            elapsed = time.time() - self._start
            pct = 100.0 * min(self.num_timesteps, self.total_timesteps) / self.total_timesteps
            fps = self.num_timesteps / max(elapsed, 1e-6)
            print(
                f"[gnn-ppo] step {self.num_timesteps:>7,}/{self.total_timesteps:,} "
                f"({pct:5.1f}%)  elapsed={elapsed:.1f}s  fps={fps:.1f}"
            )
            while self.next_print <= self.num_timesteps:
                self.next_print += self.print_every

        if self.max_seconds and time.time() - self._start > self.max_seconds:
            print(f"[gnn-ppo] stopping: time limit reached")
            return False
        return True

    def _on_training_end(self) -> None:
        self.training_time_s = time.time() - self._start

    def _record_episode(self) -> None:
        env  = self.env
        # Read last completed episode positions (before auto-reset clears them)
        pos  = dict(getattr(env, "last_positions", {}))
        rots = dict(getattr(env, "last_rotations",  {}))
        if not pos:
            return

        self.episode_rewards.append(sum(self._step_rewards))

        # Overlap / validity
        has_overlap = any(
            env._has_overlap(ref, x, y,
                             *env.sizes.get(ref, (1, 1)),
                             rots.get(ref, 0))
            for ref, (x, y) in pos.items()
        )
        in_bounds = all(
            env._within_boundary(ref, x, y,
                                 *env.sizes.get(ref, (1, 1)),
                                 rots.get(ref, 0))
            for ref, (x, y) in pos.items()
        )
        self.overlap_episodes.append(has_overlap)
        self.valid_episodes.append((not has_overlap) and in_bounds)

        # SW-loop bounding-box area
        sw_pts = [pos[r] for r in env.sw_loop if r in pos]
        if len(sw_pts) >= 2:
            xs = [p[0] for p in sw_pts]
            ys = [p[1] for p in sw_pts]
            self.sw_areas.append((max(xs) - min(xs)) * (max(ys) - min(ys)))
        else:
            self.sw_areas.append(0.0)

        # Weighted ratsnest
        ratsnest = sum(
            d.get("weight", 1) * float(np.hypot(
                pos[u][0] - pos[v][0], pos[u][1] - pos[v][1]
            ))
            for u, v, d in env.G.edges(data=True)
            if u in pos and v in pos
        )
        self.ratsnests.append(ratsnest)

    def summary(self) -> dict:
        rews = self.episode_rewards or [0.0]
        return {
            "Episodes":          len(rews),
            "Training time (s)": round(self.training_time_s, 1),
            "Avg reward":        round(float(np.mean(rews)), 2),
            "Best reward":       round(float(np.max(rews)),  2),
            "Valid rate (%)":    round(100 * float(np.mean(self.valid_episodes   or [False])), 1),
            "Overlap rate (%)":  round(100 * float(np.mean(self.overlap_episodes or [False])), 1),
            "Avg SW area (mm²)": round(float(np.mean(self.sw_areas   or [0.0])), 2),
            "Avg ratsnest (mm)": round(float(np.mean(self.ratsnests  or [0.0])), 2),
        }


# ═════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ═════════════════════════════════════════════════════════════════════════════

def make_env_fn(G, component_data: dict, grid_step_mm: float = 1.0):
    """Return a factory function for DummyVecEnv."""
    def _init() -> FullPCBPlacementEnv:
        return FullPCBPlacementEnv(G, component_data, grid_step_mm=grid_step_mm)
    return _init


def train_gnn_ppo(
    G,
    component_data:   dict,
    grid_step_mm:     float = 1.0,
    total_timesteps:  int   = 200_000,
    max_seconds:      float | None = None,
    model_save_path:  Path  | None = None,
    device:           str   = "cpu",
) -> tuple[PPO, GNNPPOCallback]:
    """
    Train PPO with GCN policy for end-to-end PCB placement.

    Parameters
    ----------
    G               : networkx.Graph       circuit netlist graph
    component_data  : dict                 from extraction.extract_all()
    grid_step_mm    : float                placement grid resolution
    total_timesteps : int                  PPO training budget
    max_seconds     : float | None         optional wall-clock limit
    model_save_path : Path | None          if set, save model weights here
    device          : str                  "cpu" or "cuda"

    Returns
    -------
    (model, callback) — trained PPO model and metrics callback
    """
    # Probe env to get n_components (needed for feature extractor init)
    probe = FullPCBPlacementEnv(G, component_data, grid_step_mm=grid_step_mm)
    n_components = probe.n_components
    del probe

    vec_env = DummyVecEnv([make_env_fn(G, component_data, grid_step_mm)])

    policy_kwargs = dict(
        features_extractor_class  = PCBGNNExtractor,
        features_extractor_kwargs = dict(
            n_components = n_components,
            latent_dim   = LATENT_DIM,
        ),
        net_arch = NET_ARCH,
    )

    model = PPO(
        policy        = "MultiInputPolicy",
        env           = vec_env,
        policy_kwargs = policy_kwargs,
        device        = device,
        **PPO_HYPERPARAMS,
    )

    # Callback for metrics and optional time limit
    # DummyVecEnv wraps the env; grab the inner env for the callback
    inner_env = vec_env.envs[0]
    callback = GNNPPOCallback(
        inner_env,
        total_timesteps=total_timesteps,
        max_seconds=max_seconds,
    )

    print(f"\n[gnn-ppo] Starting end-to-end GCN+PPO training")
    print(f"[gnn-ppo] Components     : {n_components}")
    print(f"[gnn-ppo] Policy         : MultiInputPolicy + PCBGNNExtractor")
    print(f"[gnn-ppo] Features dim   : {model.policy.features_extractor.features_dim}")
    print(f"[gnn-ppo] Total timesteps: {total_timesteps:,}")
    print(f"[gnn-ppo] Device         : {device}\n")

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    elapsed = time.time() - t0
    print(f"\n[gnn-ppo] Training complete in {elapsed:.0f} s")

    for k, v in callback.summary().items():
        print(f"  {k:<22}: {v}")

    if model_save_path is not None:
        model.save(str(model_save_path))
        print(f"[gnn-ppo] Model saved → {model_save_path}")

    return model, callback


def evaluate_gnn_ppo(
    model:          PPO,
    G,
    component_data: dict,
    grid_step_mm:   float = 1.0,
) -> tuple[FullPCBPlacementEnv, list]:
    """
    Run one deterministic evaluation episode.

    Returns
    -------
    (env, placement_log)
      env           : FullPCBPlacementEnv with final positions set
      placement_log : list of (ref, x, y, rotation, step_reward) tuples
    """
    env = FullPCBPlacementEnv(G, component_data, grid_step_mm=grid_step_mm)
    obs, _ = env.reset()
    done   = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(action))
    return env, list(env.placement_log)


def load_model(
    path:           str | Path,
    G,
    component_data: dict,
    grid_step_mm:   float = 1.0,
) -> PPO:
    """Load a previously saved GNN-PPO model."""
    probe   = FullPCBPlacementEnv(G, component_data, grid_step_mm=grid_step_mm)
    vec_env = DummyVecEnv([make_env_fn(G, component_data, grid_step_mm)])
    model   = PPO.load(str(path), env=vec_env)
    print(f"[gnn-ppo] Loaded model ← {path}")
    del probe
    return model


# ═════════════════════════════════════════════════════════════════════════════
#  STANDALONE ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNN-PPO end-to-end PCB placement")
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--final",     action="store_true", help="300k timesteps")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--device",    type=str, default="cpu")
    p.add_argument("--sch", type=Path,
                   default=BASE / "test_circuit" / "Buck_converterjlcpcb.kicad_sch")
    p.add_argument("--pcb", type=Path,
                   default=BASE / "test_circuit" / "Buck_converterjlcpcb.kicad_pcb")
    p.add_argument("--out-dir", type=Path, default=BASE / "outputs_gnn_ppo")
    p.add_argument("--grid-step", type=float, default=1.0)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from extraction import extract_all
    from graph import build_graph

    total_ts = args.timesteps or (300_000 if args.final else 200_000)
    max_sec  = args.max_minutes * 60 if args.max_minutes else None

    component_data = extract_all(args.sch, args.pcb)
    G = build_graph(component_data)

    model, cb = train_gnn_ppo(
        G, component_data,
        grid_step_mm    = args.grid_step,
        total_timesteps = total_ts,
        max_seconds     = max_sec,
        model_save_path = args.out_dir / "gnn_ppo_model.zip",
        device          = args.device,
    )

    env, log = evaluate_gnn_ppo(model, G, component_data, args.grid_step)
    print("\n[eval] Final placement:")
    for ref, x, y, rot, rew in log:
        print(f"  {ref:<6} ({x:6.2f}, {y:6.2f}) mm  rot={rot:3d}°  reward={rew:.2f}")
