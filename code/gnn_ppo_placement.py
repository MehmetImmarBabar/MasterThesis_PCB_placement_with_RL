"""
gnn_ppo_placement.py
====================
Adapter for the existing end-to-end GNN-PPO implementation.

This module intentionally imports the existing training/evaluation functions
instead of re-implementing the GNN-PPO method.
"""

from __future__ import annotations

import time
from typing import Any

from placement_utils import ensure_valid_layout, polish_layout
from ppo_full_placement import evaluate_gnn_ppo, train_gnn_ppo
from rl_env_additions import FullPCBPlacementEnv


def run(
    G,
    component_data: dict,
    grid_step_mm: float = 1.0,
    total_timesteps: int = 50_000,
    seed: int = 7,
    device: str = "cpu",
    out_dir=None,
) -> tuple[FullPCBPlacementEnv, dict[str, Any]]:
    del seed
    model_path = None if out_dir is None else out_dir / "gnn_ppo_model.zip"

    t0 = time.time()
    model, callback = train_gnn_ppo(
        G,
        component_data,
        grid_step_mm=grid_step_mm,
        total_timesteps=total_timesteps,
        model_save_path=model_path,
        device=device,
    )
    env, _ = evaluate_gnn_ppo(model, G, component_data, grid_step_mm=grid_step_mm)
    ensure_valid_layout(env, "GNN-PPO final placement")
    polish_summary = polish_layout(env)
    ensure_valid_layout(env, "GNN-PPO polished placement")
    elapsed = time.time() - t0

    info = {
        "method": "GNN-PPO",
        "training_time_s": round(elapsed, 2),
        "steps": total_timesteps,
        "polish": polish_summary,
    }
    info.update(callback.summary())
    return env, info
