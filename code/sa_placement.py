"""
sa_placement.py
===============
Simulated annealing baseline for PCB component placement.

The baseline uses the same PCBPlacementEnv candidate generator and geometry
checks as the RL methods, then accepts/rejects local component moves with a
temperature schedule.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any

from placement_utils import _layout_polish_cost, ensure_valid_layout, polish_layout
from rl_env import PCBPlacementEnv


def _restore_layout(env: PCBPlacementEnv, positions: dict, rotations: dict, edges: dict) -> None:
    env.positions = dict(positions)
    env.rotations = dict(rotations)
    env._connector_edge = dict(edges)
    env.placement_log = [
        (ref, *env.positions[ref], env.rotations.get(ref, 0), 0.0)
        for ref in env.components
        if ref in env.positions
    ]


def _greedy_initial_layout(env: PCBPlacementEnv) -> None:
    obs, _ = env.reset()
    done = False
    while not done:
        action = 0 if env.candidates else 0
        obs, _, done, _, _ = env.step(action)
    ensure_valid_layout(env, "SA initial placement")


def _candidate_move(env: PCBPlacementEnv, ref: str, max_tries: int = 80):
    old_pos = dict(env.positions)
    old_rot = dict(env.rotations)
    old_edges = dict(getattr(env, "_connector_edge", {}))

    env.positions.pop(ref, None)
    env.rotations.pop(ref, None)
    env._connector_edge.pop(ref, None)

    w, h = env.sizes.get(ref, (1.0, 1.0))
    rotations = [0, 90, 180, 270]

    for _ in range(max_tries):
        x = (random.randrange(max(env.grid_cols, 1)) + 0.5) * env.grid_step
        y = (random.randrange(max(env.grid_rows, 1)) + 0.5) * env.grid_step

        if ref in env.connector_refs:
            x, y, rot = env._snap_connector_to_edge(ref, x, y, w, h)
            edge = env._connector_edge.get(ref, env._nearest_edge(x, y))
        elif ref in env.ic_refs:
            edge = env._nearest_preferred_ic_edge(x, y)
            rot = env._ic_thermal_rotation(ref, edge)
            x, y = env._clamp_interior(ref, x, y, w, h, rot)
        else:
            rot = random.choice(rotations)
            x, y = env._clamp_interior(ref, x, y, w, h, rot)
            edge = None

        if env._valid_resolved_position(ref, x, y, w, h, rot):
            env.positions[ref] = (x, y)
            env.rotations[ref] = rot
            if ref in env.connector_refs and edge is not None:
                env._connector_edge[ref] = edge
            return old_pos, old_rot, old_edges

    _restore_layout(env, old_pos, old_rot, old_edges)
    return None


def run(
    G,
    component_data: dict,
    grid_step_mm: float = 1.0,
    total_timesteps: int = 50_000,
    seed: int = 7,
    device: str = "cpu",
    out_dir=None,
) -> tuple[PCBPlacementEnv, dict[str, Any]]:
    del device, out_dir
    random.seed(seed)

    t0 = time.time()
    env = PCBPlacementEnv(G, component_data, grid_step_mm=grid_step_mm)
    _greedy_initial_layout(env)
    print("[sa] Initial legal layout ready; starting annealing")

    current_cost = _layout_polish_cost(env)
    best_cost = current_cost
    best_positions = dict(env.positions)
    best_rotations = dict(env.rotations)
    best_edges = dict(getattr(env, "_connector_edge", {}))

    accepted = 0
    refs = list(env.components)
    t_start = 1.0
    t_end = 0.02

    progress_every = max(1, total_timesteps // 10)
    for step in range(max(total_timesteps, 1)):
        ref = random.choice(refs)
        old_state = _candidate_move(env, ref)
        if old_state is None:
            continue

        new_cost = _layout_polish_cost(env)
        frac = step / max(total_timesteps - 1, 1)
        temp = t_start * ((t_end / t_start) ** frac)
        accept = new_cost <= current_cost
        if not accept and temp > 0:
            accept = random.random() < math.exp(-(new_cost - current_cost) / temp)

        if accept:
            current_cost = new_cost
            accepted += 1
            if new_cost < best_cost:
                best_cost = new_cost
                best_positions = dict(env.positions)
                best_rotations = dict(env.rotations)
                best_edges = dict(getattr(env, "_connector_edge", {}))
        else:
            _restore_layout(env, *old_state)

        if (step + 1) % progress_every == 0 or step == total_timesteps - 1:
            print(
                f"[sa] step {step + 1:>6}/{total_timesteps}  "
                f"cost={current_cost:.2f}  best={best_cost:.2f}  "
                f"accepted={100.0 * accepted / max(step + 1, 1):.1f}%"
            )

    _restore_layout(env, best_positions, best_rotations, best_edges)
    polish_summary = polish_layout(env)
    ensure_valid_layout(env, "SA final placement")

    elapsed = time.time() - t0
    return env, {
        "method": "Simulated Annealing",
        "training_time_s": round(elapsed, 2),
        "episodes": 1,
        "steps": total_timesteps,
        "best_objective": round(float(best_cost), 3),
        "acceptance_rate_pct": round(100.0 * accepted / max(total_timesteps, 1), 2),
        "polish": polish_summary,
    }
