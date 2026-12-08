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
    gamma           = 1.0,   # finite placement episode; aligns delta sum with final cost
    gae_lambda      = 0.95,
    clip_range      = 0.2,
    ent_coef        = 0.001,
    vf_coef         = 0.5,
    max_grad_norm   = 0.5,
    verbose         = 1,
)

NET_ARCH: dict = dict(pi=[256, 128], vf=[256, 128])


def log_encoder_mode(env,extractor):
    """Fail on inconsistent mode and make legacy training unmistakable."""
    dynamic=bool(getattr(extractor,'dynamic_nodes',False))
    if dynamic!=bool(getattr(env,'include_node_state',False)):
        raise ValueError('Encoder/environment dynamic mode mismatch; select matching versioned classes')
    version=extractor.encoder_version
    print(f'[gnn-ppo] Encoder version: {version}; dynamic message-passing inputs={dynamic}',flush=True)
    if not dynamic:
        print('[gnn-ppo] LEGACY STATIC TRAINING: this entry point does not enable dynamic node geometry. '
              'Use run_buck_ppo.py for the controlled dynamic buck experiment.',flush=True)
    return version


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
        checkpoint_dir: Path | None = None,
        checkpoint_every: int = 5000,
        log_label: str = 'gnn-ppo',
    ):
        super().__init__(verbose)
        self.env             = env
        self.total_timesteps = max(int(total_timesteps or 0), 0)
        self.print_every     = min(max(self.total_timesteps // 10, 1), 1000) if self.total_timesteps else 0
        self.next_print      = self.print_every
        self.max_seconds     = max_seconds
        self.log_label       = log_label
        self._start          = time.time()
        self._last_print     = self._start
        self._step_rewards:   list[float] = []
        self.episode_rewards: list[float] = []
        self.valid_episodes:  list[bool]  = []
        self.overlap_episodes:list[bool]  = []
        self.sw_areas:        list[float] = []
        self.ratsnests:       list[float] = []
        self.training_time_s: float = 0.0
        self.electrical_costs: list[float] = []
        self._cost_steps:     list[int]   = []  # PPO step at which each episode cost was recorded
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_every = max(1, checkpoint_every)
        self._next_checkpoint = self.checkpoint_every

    def _on_training_start(self) -> None:
        # Snapshot initial parameters so we can measure drift at the end.
        fe = self.model.policy.features_extractor
        if hasattr(fe, 'gcn'):
            self._enc_init = {n: p.detach().clone() for n, p in fe.gcn.named_parameters()}
        mlp = getattr(self.model.policy, 'mlp_extractor', None)
        if mlp is not None:
            self._mlp_init = {n: p.detach().clone() for n, p in mlp.named_parameters()}

    def _on_rollout_start(self) -> None:
        # At this boundary the preceding PPO update is complete.
        if self.checkpoint_dir is not None and self.num_timesteps >= self._next_checkpoint:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            path = self.checkpoint_dir / f"checkpoint_{self.num_timesteps}.zip"
            temporary = path.with_name(path.stem + ".partial.zip")
            self.model.save(str(temporary))
            temporary.replace(path)
            print(f"[checkpoint] Saved {path}", flush=True)
            self._next_checkpoint = (self.num_timesteps // self.checkpoint_every + 1) * self.checkpoint_every

    def _on_step(self) -> bool:
        reward = float(self.locals.get("rewards", [0.0])[0])
        self._step_rewards.append(reward)

        if bool(self.locals.get("dones", [False])[0]):
            self._record_episode()
            self._step_rewards = []

        if self.total_timesteps and (self.num_timesteps == 1
                                    or self.num_timesteps >= self.next_print
                                    or time.time() - self._last_print >= 30):
            elapsed = time.time() - self._start
            pct = 100.0 * min(self.num_timesteps, self.total_timesteps) / self.total_timesteps
            fps = self.num_timesteps / max(elapsed, 1e-6)
            budget = (f"  training_time={elapsed:.1f}/{self.max_seconds:g}s"
                      if self.max_seconds else f"  elapsed={elapsed:.1f}s")
            print(
                f"[{self.log_label}] step {self.num_timesteps:>7,}/{self.total_timesteps:,} "
                f"({pct:5.1f}% of step target){budget}  fps={fps:.2f} "
                f"episodes={len(self.episode_rewards)}",
                flush=True,
            )
            profile = getattr(self.env, "candidate_profile", {})
            calls = sum(s["calls"] for s in profile.values())
            seconds = sum(s["seconds"] for s in profile.values())
            if calls:
                slowest = max(profile, key=lambda ref: profile[ref]["seconds"])
                print(f"[{self.log_label} | profile] candidate generation: {seconds:.1f}s / {calls} calls "
                      f"(mean={seconds / calls:.3f}s); "
                      f"largest total={slowest} ({profile[slowest]['seconds']:.1f}s)",
                      flush=True)
            self._last_print = time.time()
            if self.electrical_costs:
                print(f"[{self.log_label} | quality] recent mean electrical cost={np.mean(self.electrical_costs[-20:]):.4f} "
                      f"recent mean episode reward={np.mean(self.episode_rewards[-20:]):.3f}", flush=True)
            while self.next_print <= self.num_timesteps:
                self.next_print += self.print_every

        if self.max_seconds and time.time() - self._start > self.max_seconds:
            print(f"[{self.log_label}] training stopped: per-model time limit reached; evaluation follows.",flush=True)
            return False
        return True

    def _on_training_end(self) -> None:
        self.training_time_s = time.time() - self._start
        # Measure how much the encoder and MLP weights moved during training.
        fe = self.model.policy.features_extractor
        self.encoder_weight_delta: float | None = None
        self.mlp_weight_delta: float | None = None
        if hasattr(fe, 'gcn') and hasattr(self, '_enc_init'):
            enc_delta = sum(
                (p - self._enc_init[n]).norm().item() ** 2
                for n, p in fe.gcn.named_parameters()
            ) ** 0.5
            self.encoder_weight_delta = round(float(enc_delta), 6)
        mlp = getattr(self.model.policy, 'mlp_extractor', None)
        if mlp is not None and hasattr(self, '_mlp_init'):
            mlp_delta = sum(
                (p - self._mlp_init[n]).norm().item() ** 2
                for n, p in mlp.named_parameters()
            ) ** 0.5
            self.mlp_weight_delta = round(float(mlp_delta), 6)
        if self.encoder_weight_delta is not None and self.mlp_weight_delta is not None:
            print(
                f"[{self.log_label}] Weight drift — encoder: {self.encoder_weight_delta:.4f}  "
                f"MLP: {self.mlp_weight_delta:.4f}",
                flush=True,
            )

    def _record_episode(self) -> None:
        env  = self.env
        # Read last completed episode positions (before auto-reset clears them)
        pos  = dict(getattr(env, "last_positions", {}))
        rots = dict(getattr(env, "last_rotations",  {}))
        if not pos:
            return

        self.episode_rewards.append(sum(self._step_rewards))
        terminal_quality = getattr(env, "last_episode_quality", None) or getattr(env, "last_quality", None)
        if terminal_quality is not None:
            self.electrical_costs.append(float(terminal_quality["cost"]))
            self._cost_steps.append(self.num_timesteps)

        # DummyVecEnv has already reset env.positions. Geometry helpers must
        # inspect the completed episode, then restore the new episode's state.
        active_positions, active_rotations = env.positions, env.rotations
        try:
            env.positions, env.rotations = pos, rots
            has_overlap = any(
                env._has_overlap(ref, x, y, *env.sizes.get(ref, (1, 1)), rots.get(ref, 0))
                for ref, (x, y) in pos.items())
            valid = set(env.components) <= pos.keys() and all(
                env._valid_resolved_position(ref, *pos[ref],
                                             *env.sizes.get(ref, (1, 1)), rots.get(ref, 0))
                for ref in env.components)
        finally:
            env.positions, env.rotations = active_positions, active_rotations
        self.overlap_episodes.append(has_overlap)
        self.valid_episodes.append(valid)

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
            "Mean electrical cost": round(float(np.mean(self.electrical_costs)), 4) if self.electrical_costs else None,
            "Best reward":       round(float(np.max(rews)),  2),
            "Valid rate (%)":    round(100 * float(np.mean(self.valid_episodes   or [False])), 1),
            "Overlap rate (%)":  round(100 * float(np.mean(self.overlap_episodes or [False])), 1),
            "Avg SW area (mm²)": round(float(np.mean(self.sw_areas   or [0.0])), 2),
            "Avg ratsnest (mm)": round(float(np.mean(self.ratsnests  or [0.0])), 2),
            # Per-episode history for training curves (empty on pre-history runs)
            "cost_history":      [round(c, 6) for c in self.electrical_costs],
            "step_history":      list(self._cost_steps),
            # Weight drift: how much did encoder vs MLP move during PPO training?
            "encoder_weight_delta": getattr(self, 'encoder_weight_delta', None),
            "mlp_weight_delta":     getattr(self, 'mlp_weight_delta', None),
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
    ppo_overrides:     dict | None = None,
    checkpoint_dir:   Path | None = None,
    checkpoint_every: int = 5000,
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

    hyperparams = dict(PPO_HYPERPARAMS)
    hyperparams.update(ppo_overrides or {})
    model = PPO(
        policy        = "MultiInputPolicy",
        env           = vec_env,
        policy_kwargs = policy_kwargs,
        device        = device,
        **hyperparams,
    )
    from placement_objectives import OBJECTIVE_VERSION
    model.placement_objective_version = OBJECTIVE_VERSION

    # Callback for metrics and optional time limit
    # DummyVecEnv wraps the env; grab the inner env for the callback
    inner_env = vec_env.envs[0]
    model.placement_encoder_version=log_encoder_mode(inner_env,model.policy.features_extractor)
    callback = GNNPPOCallback(
        inner_env,
        total_timesteps=total_timesteps,
        max_seconds=max_seconds,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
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
    attempts: int = 4,
) -> tuple[FullPCBPlacementEnv, list]:
    """
    Compare a greedy baseline and PPO episodes using final electrical cost.

    Returns
    -------
    (env, placement_log)
      env           : FullPCBPlacementEnv with final positions set
      placement_log : list of (ref, x, y, rotation, step_reward) tuples
    """
    from placement_objectives import electrical_quality
    from placement_utils import layout_is_valid
    if attempts < 1:
        raise ValueError("At least one PPO evaluation is required")
    records, best, fallback = [], None, None
    for attempt in range(attempts + 1):
        env = FullPCBPlacementEnv(G, component_data, grid_step_mm=grid_step_mm)
        obs, _ = env.reset(seed=7 + attempt)
        method = "greedy_baseline" if attempt == 0 else "ppo_deterministic" if attempt == 1 else "ppo_sampled"
        done = False
        while not done:
            if method == "greedy_baseline":
                action = max(range(len(env.candidates)), key=lambda i: env.candidates[i][3]) if env.candidates else 0
            else:
                action, _ = model.predict(obs, deterministic=method == "ppo_deterministic")
            obs, _, terminated, truncated, _ = env.step(int(action))
            done = terminated or truncated
        valid, quality = layout_is_valid(env), electrical_quality(env)
        records.append(dict(method=method, valid=valid, electrical_quality=quality))
        print(f"[eval] {method}: valid={valid}, electrical cost={quality['cost']:.4f}")
        if valid and (best is None or quality["cost"] < best[0]):
            best = quality["cost"], env, method
        if fallback is None or quality["cost"] < fallback[0]:
            fallback = quality["cost"], env, method
    _, env, method = best if best is not None else fallback
    env.evaluation_method = method
    env.evaluation_records = records
    print(f"[eval] Selected {method}; valid={best is not None}")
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
    from placement_objectives import OBJECTIVE_VERSION
    if getattr(model, "placement_objective_version", None) != OBJECTIVE_VERSION:
        print("[gnn-ppo] WARNING: model used an older objective; evaluate as a legacy baseline, "
              "not evidence of learning under the current rewards.")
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
