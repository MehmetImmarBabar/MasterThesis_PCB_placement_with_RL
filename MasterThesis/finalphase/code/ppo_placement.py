"""
ppo_placement.py
================
PPO baseline with an MLP policy on the flat PCBPlacementEnv observation.
"""

from __future__ import annotations

import time
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from comparison_callbacks import TrainingProgressCallback
from placement_utils import ensure_valid_layout, polish_layout
from rl_env import PCBPlacementEnv


def _make_env(G, component_data: dict, grid_step_mm: float):
    def _init():
        return PCBPlacementEnv(G, component_data, grid_step_mm=grid_step_mm)
    return _init


def _evaluate(model: PPO, G, component_data: dict, grid_step_mm: float) -> PCBPlacementEnv:
    env = PCBPlacementEnv(G, component_data, grid_step_mm=grid_step_mm)
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(action))
    return env


def run(
    G,
    component_data: dict,
    grid_step_mm: float = 1.0,
    total_timesteps: int = 50_000,
    seed: int = 7,
    device: str = "cpu",
    out_dir=None,
) -> tuple[PCBPlacementEnv, dict[str, Any]]:
    del out_dir
    vec_env = DummyVecEnv([_make_env(G, component_data, grid_step_mm)])
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=4,
        gamma=0.98,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        seed=seed,
        device=device,
        verbose=0,
    )

    t0 = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=TrainingProgressCallback("ppo", total_timesteps),
    )
    elapsed = time.time() - t0

    env = _evaluate(model, G, component_data, grid_step_mm)
    ensure_valid_layout(env, "PPO final placement")
    polish_summary = polish_layout(env)
    ensure_valid_layout(env, "PPO polished placement")

    return env, {
        "method": "PPO MLP",
        "training_time_s": round(elapsed, 2),
        "episodes": "n/a",
        "steps": total_timesteps,
        "polish": polish_summary,
    }
