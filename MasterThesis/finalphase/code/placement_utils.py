"""
placement_utils.py
==================
Shared utilities for the GNN+PPO end-to-end PCB placement pipeline.

The main entry point is main_gnn_ppo.py. This module provides legalization,
geometry verification, polishing, and deterministic metric helpers.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from graph import COURTYARD_CLEARANCE_MM
from rl_env import (
    BOARD_EDGE_CLEARANCE_DEFAULT_MM,
    BOARD_EDGE_CLEARANCE_MIN_MM,
    BOARD_EDGE_CLEARANCE_MM,
    COMPONENT_MIN_GAP_MM,
    IC_CONNECTOR_GAP_MM,
    PCBPlacementEnv,
)


LEGALIZER_MAX_BRANCHES = 60
LEGALIZER_MAX_NODES = 5000
LEGALIZER_MAX_SECONDS = 30.0


def component_is_valid(env: PCBPlacementEnv, ref: str) -> bool:
    if ref not in env.positions:
        return False
    x, y = env.positions[ref]
    w, h = env.sizes.get(ref, (1.0, 1.0))
    rot = env.rotations.get(ref, 0)
    return env._valid_resolved_position(ref, x, y, w, h, rot)


def fixed_anchor_refs(env: PCBPlacementEnv) -> set:
    """Mechanical GNN anchors that stay fixed during PPO/legalization."""
    warm_refs = set(getattr(env, "_warm_positions", {}).keys())
    return {ref for ref in warm_refs if ref in getattr(env, "connector_refs", set())}


def find_nearest_valid_position(env: PCBPlacementEnv, ref: str):
    old_x, old_y = env.positions[ref]
    old_rot = env.rotations.get(ref, 0)
    old_connector_edge = dict(getattr(env, "_connector_edge", {}))
    w, h = env.sizes.get(ref, (1.0, 1.0))

    env.positions.pop(ref, None)
    env.rotations.pop(ref, None)

    candidates = []
    for ci in range(env.grid_cols):
        for ri in range(env.grid_rows):
            x = (ci + 0.5) * env.grid_step
            y = (ri + 0.5) * env.grid_step
            if ref in env.connector_refs:
                x, y, rot = env._snap_connector_to_edge(ref, x, y, w, h)
                edge = env._connector_edge.get(ref)
            else:
                rot = (
                    env._ic_thermal_rotation(ref, env._nearest_preferred_ic_edge(x, y))
                    if ref in env.ic_refs else old_rot
                )
                edge = None
                x, y = env._clamp_interior(ref, x, y, w, h, rot)
            if env._valid_resolved_position(ref, x, y, w, h, rot):
                dist = float(np.hypot(x - old_x, y - old_y))
                candidates.append((dist, x, y, rot, edge))

    env.positions[ref] = (old_x, old_y)
    env.rotations[ref] = old_rot
    env._connector_edge = old_connector_edge
    if not candidates:
        return None
    _, x, y, rot, edge = min(candidates, key=lambda item: item[0])
    return x, y, rot, edge


def legalize_layout(env: PCBPlacementEnv, label: str) -> None:
    env.was_legalized = False
    moved = []
    fixed_refs = fixed_anchor_refs(env)
    for _ in range(max(1, env.n_components)):
        bad_refs = [
            ref for ref in env.components
            if ref not in fixed_refs and not component_is_valid(env, ref)
        ]
        if not bad_refs:
            break
        changed = False
        for ref in bad_refs:
            candidate = find_nearest_valid_position(env, ref)
            if candidate is None:
                continue
            x, y, rot, edge = candidate
            old_x, old_y = env.positions[ref]
            if np.hypot(x - old_x, y - old_y) > 1e-6 or rot != env.rotations.get(ref, 0):
                moved.append(ref)
                changed = True
                env.was_legalized = True
            env.positions[ref] = (x, y)
            env.rotations[ref] = rot
            if edge is not None:
                env._connector_edge[ref] = edge
        if not changed:
            break

    env.placement_log = [
        (ref, env.positions[ref][0], env.positions[ref][1],
         env.rotations.get(ref, 0), 0.0)
        for ref in env.components
        if ref in env.positions
    ]
    if moved:
        print(f"[legalize] {label}: adjusted {sorted(set(moved))}")


def layout_is_valid(env: PCBPlacementEnv) -> bool:
    return all(component_is_valid(env, ref) for ref in env.components)


def _layout_polish_cost(env: PCBPlacementEnv) -> float:
    if not layout_is_valid(env):
        return 1e12

    sw_pts = [env.positions[r] for r in env.sw_loop if r in env.positions]
    sw_area = 0.0
    if len(sw_pts) >= 2:
        xs = [p[0] for p in sw_pts]
        ys = [p[1] for p in sw_pts]
        sw_area = (max(xs) - min(xs)) * (max(ys) - min(ys))

    ratsnest = 0.0
    pad_ratsnest = 0.0
    for u, v, data in env.G.edges(data=True):
        if u not in env.positions or v not in env.positions:
            continue
        ux, uy = env.positions[u]
        vx, vy = env.positions[v]
        weight = data.get("weight", 1)
        ratsnest += weight * float(np.hypot(ux - vx, uy - vy))
        for net in data.get("nets", []):
            if net == "_sw_proximity":
                continue
            pad_dist = env._pad_distance_for_net(u, v, net)
            if pad_dist is not None:
                pad_ratsnest += weight * pad_dist

    io_score = _io_side_fraction(env)
    io_penalty = 600.0 * (1.0 - io_score)

    min_ic_conn_gap = _min_ic_connector_gap(env)
    ic_conn_penalty = 0.0
    target_gap = IC_CONNECTOR_GAP_MM
    if min_ic_conn_gap < target_gap:
        ic_conn_penalty = 500.0 * ((target_gap - min_ic_conn_gap) / target_gap) ** 2

    ic_edge_penalty = _ic_edge_corner_penalty(env)

    return (
        pad_ratsnest
        + 0.35 * ratsnest
        + 8.0 * sw_area
        + 35.0 * env._ratsnest_crossing_count()
        + io_penalty
        + ic_conn_penalty
        + ic_edge_penalty
        + 30.0 * max(-env._power_flow_reward(), 0.0)
    )


def _io_side_fraction(env: PCBPlacementEnv) -> float:
    side_scores = []
    ic_ref = next((r for r in env.ic_refs if r in env.positions), None)
    if ic_ref is None:
        return 0.0

    ix, iy = env.positions[ic_ref]
    inputs = [r for r in env.input_refs if r in env.positions]
    outputs = [r for r in env.output_refs if r in env.positions]
    if not inputs or not outputs:
        return 0.0

    input_cx = np.mean([env.positions[r][0] for r in inputs])
    output_cx = np.mean([env.positions[r][0] for r in outputs])
    input_cy = np.mean([env.positions[r][1] for r in inputs])
    output_cy = np.mean([env.positions[r][1] for r in outputs])
    use_x = abs(output_cx - input_cx) >= abs(output_cy - input_cy)
    axis_delta = (output_cx - input_cx) if use_x else (output_cy - input_cy)
    if abs(axis_delta) <= 1e-6:
        return 0.0

    for ref in inputs + outputs:
        offset = (env.positions[ref][0] - ix) if use_x else (env.positions[ref][1] - iy)
        expected = -np.sign(axis_delta) if ref in inputs else np.sign(axis_delta)
        side_scores.append(np.sign(offset) == expected)

    return float(np.mean(side_scores or [False]))


def _min_ic_connector_gap(env: PCBPlacementEnv) -> float:
    gaps = []
    for ic_ref in env.ic_refs:
        if ic_ref not in env.positions:
            continue
        ix, iy = env.positions[ic_ref]
        iw, ih = env.sizes.get(ic_ref, (1.0, 1.0))
        irot = env.rotations.get(ic_ref, 0)
        irect = env._get_rect(ic_ref, ix, iy, iw, ih, irot)
        for conn_ref in env.connector_refs:
            if conn_ref not in env.positions:
                continue
            cx, cy = env.positions[conn_ref]
            cw, ch = env.sizes.get(conn_ref, (1.0, 1.0))
            crot = env.rotations.get(conn_ref, 0)
            gaps.append(env._rect_gap(
                irect,
                env._get_rect(conn_ref, cx, cy, cw, ch, crot),
            ))
    return float(min(gaps) if gaps else 999.0)


def _ic_edge_corner_penalty(env: PCBPlacementEnv) -> float:
    penalty = 0.0
    for ref in env.ic_refs:
        if ref not in env.positions:
            continue
        x, y = env.positions[ref]
        w, h = env.sizes.get(ref, (1.0, 1.0))
        rot = env.rotations.get(ref, 0)
        x_min, y_min, x_max, y_max = env._get_rect(ref, x, y, w, h, rot)
        edge_dist = min(x_min, y_min, env.board_w - x_max, env.board_h - y_max)
        target_edge = max(BOARD_EDGE_CLEARANCE_DEFAULT_MM, 0.5)
        if edge_dist > target_edge:
            penalty += 120.0 * ((edge_dist - target_edge) / max(env.board_w, env.board_h)) ** 2

        corners = (
            (0.0, 0.0),
            (env.board_w, 0.0),
            (0.0, env.board_h),
            (env.board_w, env.board_h),
        )
        corner_dist = min(float(np.hypot(x - cx, y - cy)) for cx, cy in corners)
        corner_target = max(min(env.board_w, env.board_h) * 0.45, 1e-6)
        if corner_dist > corner_target:
            penalty += 80.0 * ((corner_dist - corner_target) / corner_target) ** 2
    return penalty


def _small_swappable_refs(env: PCBPlacementEnv) -> list[str]:
    refs = []
    for ref in env.components:
        if ref not in env.positions:
            continue
        if ref in env.connector_refs or ref in env.ic_refs:
            continue
        w, h = env.sizes.get(ref, (1.0, 1.0))
        if max(w, h) <= 8.0:
            refs.append(ref)
    return refs


def polish_layout(env: PCBPlacementEnv, max_passes: int = 3) -> dict:
    """Deterministically polish PPO output with safe rotations and small swaps."""
    start_cost = _layout_polish_cost(env)
    best_cost = start_cost
    rotations_changed = 0
    swaps_accepted = 0

    rot_refs = [
        ref for ref in env.components
        if ref in env.positions
        and ref not in env.connector_refs
        and ref not in env.ic_refs
    ]

    for _ in range(max_passes):
        changed = False

        for ref in rot_refs:
            old_rot = env.rotations.get(ref, 0)
            local_best_rot = old_rot
            local_best_cost = best_cost
            for rot in (0, 90, 180, 270):
                if rot == old_rot:
                    continue
                env.rotations[ref] = rot
                cost = _layout_polish_cost(env)
                if cost + 1e-6 < local_best_cost:
                    local_best_cost = cost
                    local_best_rot = rot
            env.rotations[ref] = local_best_rot
            if local_best_rot != old_rot:
                best_cost = local_best_cost
                rotations_changed += 1
                changed = True

        swap_refs = _small_swappable_refs(env)
        for i, a in enumerate(swap_refs):
            aw, ah = env.sizes.get(a, (1.0, 1.0))
            for b in swap_refs[i + 1:]:
                bw, bh = env.sizes.get(b, (1.0, 1.0))
                if abs(aw - bw) + abs(ah - bh) > 3.0:
                    continue

                crosses_io_sides = (
                    (a in env.input_refs and b in env.output_refs)
                    or (a in env.output_refs and b in env.input_refs)
                )
                old_io_score = _io_side_fraction(env)
                old_a = env.positions[a]
                old_b = env.positions[b]
                env.positions[a], env.positions[b] = old_b, old_a
                cost = _layout_polish_cost(env)
                new_io_score = _io_side_fraction(env)
                io_allowed = (not crosses_io_sides) or (new_io_score + 1e-6 >= old_io_score)
                if io_allowed and cost + 1e-6 < best_cost:
                    best_cost = cost
                    swaps_accepted += 1
                    changed = True
                else:
                    env.positions[a], env.positions[b] = old_a, old_b

        if not changed:
            break

    env.placement_log = [
        (ref, env.positions[ref][0], env.positions[ref][1],
         env.rotations.get(ref, 0), 0.0)
        for ref in env.components
        if ref in env.positions
    ]

    return {
        "start_cost": round(float(start_cost), 2),
        "final_cost": round(float(best_cost), 2),
        "rotations": rotations_changed,
        "swaps": swaps_accepted,
    }


def candidate_cost(env: PCBPlacementEnv, ref: str, x: float, y: float,
                   target_positions: dict) -> float:
    tx, ty = target_positions.get(ref, (x, y))
    cost = 0.05 * float(np.hypot(x - tx, y - ty))

    for other, (ox, oy) in env.positions.items():
        if env.G.has_edge(ref, other):
            cost += env.G[ref][other].get("weight", 1) * float(np.hypot(x - ox, y - oy))
        if ref in env.sw_loop and other in env.sw_loop:
            cost += 2.0 * float(np.hypot(x - ox, y - oy))

    if ref in env.connector_keepaway_refs:
        for conn_ref in env.connector_refs:
            if conn_ref in env.positions:
                cx, cy = env.positions[conn_ref]
                dist = float(np.hypot(x - cx, y - cy))
                if dist < 8.0:
                    cost += 50.0 * (8.0 - dist)
    if ref in env.ic_refs:
        w, h = env.sizes.get(ref, (1.0, 1.0))
        rot = env._ic_thermal_rotation(ref, env._nearest_preferred_ic_edge(x, y))
        x_min, y_min, x_max, y_max = env._get_rect(ref, x, y, w, h, rot)
        edge_dist = min(x_min, y_min, env.board_w - x_max, env.board_h - y_max)
        cost += 8.0 * edge_dist
        cost -= env._ic_thermal_pad_reward(ref, x, y, rot)
    return cost


def rebuild_valid_layout(
    env: PCBPlacementEnv,
    label: str,
    clearance_relax_mm: float = 0.0,
    verbose: bool = True,
) -> list[str]:
    env.was_legalized = True
    target_positions = dict(env.positions)
    target_rotations = dict(env.rotations)
    old_edges = dict(getattr(env, "_connector_edge", {}))
    fixed_refs = fixed_anchor_refs(env)
    original_sizes = dict(env.sizes)
    if clearance_relax_mm > 0:
        env.sizes = {
            ref: (max(0.5, w - clearance_relax_mm),
                  max(0.5, h - clearance_relax_mm))
            for ref, (w, h) in env.sizes.items()
        }

    env.positions = {}
    env.rotations = {}
    env._connector_edge = {}

    for ref in env.components:
        if ref not in fixed_refs or ref not in target_positions:
            continue
        env.positions[ref] = target_positions[ref]
        env.rotations[ref] = target_rotations.get(ref, 0)
        if ref in old_edges:
            env._connector_edge[ref] = old_edges[ref]

    connectors = [
        r for r in env.components
        if r in env.connector_refs and r not in fixed_refs
    ]
    rest = [
        r for r in env.components
        if r not in env.connector_refs and r not in fixed_refs
    ]
    rest.sort(key=lambda r: env.sizes.get(r, (1.0, 1.0))[0] *
                        env.sizes.get(r, (1.0, 1.0))[1],
              reverse=True)
    order = connectors + rest

    def candidates_for(ref: str):
        w, h = env.sizes.get(ref, (1.0, 1.0))
        candidates = []
        for ci in range(env.grid_cols):
            for ri in range(env.grid_rows):
                x = (ci + 0.5) * env.grid_step
                y = (ri + 0.5) * env.grid_step
                if ref in env.connector_refs:
                    x, y, rot = env._snap_connector_to_edge(ref, x, y, w, h)
                    edge = env._connector_edge.get(ref)
                else:
                    rot = (
                        env._ic_thermal_rotation(ref, env._nearest_preferred_ic_edge(x, y))
                        if ref in env.ic_refs else target_rotations.get(ref, 0)
                    )
                    edge = None
                    x, y = env._clamp_interior(ref, x, y, w, h, rot)

                if env._valid_resolved_position(ref, x, y, w, h, rot):
                    candidates.append((candidate_cost(env, ref, x, y, target_positions),
                                       x, y, rot, edge))
        candidates.sort(key=lambda item: item[0])
        return candidates

    blocker_refs = []
    search_started = time.monotonic()
    search_nodes = 0
    search_timed_out = False

    def place_remaining(unplaced: list[str]) -> bool:
        nonlocal blocker_refs, search_nodes, search_timed_out
        search_nodes += 1
        if (
            search_nodes > LEGALIZER_MAX_NODES
            or time.monotonic() - search_started > LEGALIZER_MAX_SECONDS
        ):
            search_timed_out = True
            blocker_refs = list(unplaced)
            return False
        if not unplaced:
            return True
        ranked = []
        for ref in unplaced:
            candidates = candidates_for(ref)
            ranked.append((len(candidates), ref, candidates))

        def hard_part_priority(ref: str) -> int:
            if ref.upper().startswith("L"):
                return 0
            if ref in env.ic_refs:
                return 1
            return 2

        ranked.sort(key=lambda item: (
            hard_part_priority(item[1]),
            item[0],
            -env.sizes.get(item[1], (1.0, 1.0))[0] *
            env.sizes.get(item[1], (1.0, 1.0))[1],
        ))
        count, ref, candidates = ranked[0]
        if count == 0:
            blocker_refs = [ref]
            return False

        checked_candidates = []
        for cost, x, y, rot, edge in candidates:
            env.positions[ref] = (x, y)
            env.rotations[ref] = rot
            if edge is not None:
                env._connector_edge[ref] = edge

            remaining = [r for r in unplaced if r != ref]
            min_future = None
            future_ok = True
            for future_ref in remaining:
                future_count = len(candidates_for(future_ref))
                min_future = future_count if min_future is None else min(min_future, future_count)
                if future_count == 0:
                    future_ok = False
                    break

            env.positions.pop(ref, None)
            env.rotations.pop(ref, None)
            if edge is not None:
                env._connector_edge.pop(ref, None)

            if future_ok:
                checked_candidates.append((cost - 0.01 * (min_future or 0), x, y, rot, edge))

        if checked_candidates:
            candidates = sorted(checked_candidates, key=lambda item: item[0])

        for _, x, y, rot, edge in candidates[:LEGALIZER_MAX_BRANCHES]:
            env.positions[ref] = (x, y)
            env.rotations[ref] = rot
            if edge is not None:
                env._connector_edge[ref] = edge
            remaining = [r for r in unplaced if r != ref]
            if place_remaining(remaining):
                return True
            env.positions.pop(ref, None)
            env.rotations.pop(ref, None)
            if edge is not None:
                env._connector_edge.pop(ref, None)
        return False

    success = place_remaining(order)
    failed = [] if success else (blocker_refs or [ref for ref in order if ref not in env.positions])

    env.placement_log = [
        (ref, env.positions[ref][0], env.positions[ref][1],
         env.rotations.get(ref, 0), 0.0)
        for ref in env.components
        if ref in env.positions
    ]
    if failed:
        env.sizes = original_sizes
        env.positions = target_positions
        env.rotations = target_rotations
        env._connector_edge = old_edges
        env.placement_log = [
            (ref, env.positions[ref][0], env.positions[ref][1],
             env.rotations.get(ref, 0), 0.0)
            for ref in env.components
            if ref in env.positions
        ]
        if verbose:
            if search_timed_out:
                print(
                    f"[legalize] {label}: rebuild search budget reached "
                    f"({search_nodes} nodes); blocked by {failed}"
                )
            else:
                print(f"[legalize] {label}: no valid slot found for {failed}")
    else:
        if verbose:
            if clearance_relax_mm > 0:
                print(
                    f"[legalize] {label}: rebuilt valid layout with "
                    f"{clearance_relax_mm:.1f} mm relaxed spacing"
                )
            else:
                print(f"[legalize] {label}: rebuilt valid no-overlap layout")
    return failed


def randomized_valid_layout(
    env: PCBPlacementEnv,
    label: str,
    attempts: int = 300,
    verbose: bool = True,
) -> bool:
    """Fast complete-layout fallback using legal candidate sampling."""
    rng = np.random.default_rng(7)
    target_positions = dict(env.positions)
    target_rotations = dict(env.rotations)
    old_edges = dict(getattr(env, "_connector_edge", {}))
    fixed_refs = fixed_anchor_refs(env)

    fixed_positions = {
        ref: target_positions[ref]
        for ref in fixed_refs
        if ref in target_positions
    }
    fixed_rotations = {
        ref: target_rotations.get(ref, 0)
        for ref in fixed_positions
    }
    fixed_edges = {
        ref: old_edges[ref]
        for ref in fixed_positions
        if ref in old_edges
    }

    def priority(ref: str) -> tuple:
        w, h = env.sizes.get(ref, (1.0, 1.0))
        if ref.upper().startswith("L"):
            group = 0
        elif ref in env.ic_refs:
            group = 1
        elif w * h > 80:
            group = 2
        else:
            group = 3
        return (group, -(w * h), ref)

    order = sorted(
        [ref for ref in env.components if ref not in fixed_positions],
        key=priority,
    )
    best = None

    for _ in range(attempts):
        env.positions = dict(fixed_positions)
        env.rotations = dict(fixed_rotations)
        env._connector_edge = dict(fixed_edges)
        failed = False

        for ref in order:
            candidates = env._generate_candidates(ref)
            if not candidates:
                failed = True
                break

            ranked = sorted(
                candidates,
                key=lambda item: candidate_cost(env, ref, item[0], item[1], target_positions),
            )
            pool = ranked[:min(len(ranked), 32)]
            if rng.random() < 0.65:
                x, y, rot, _ = pool[0]
            else:
                x, y, rot, _ = pool[int(rng.integers(0, len(pool)))]
            env.positions[ref] = (x, y)
            env.rotations[ref] = rot

        if failed or not layout_is_valid(env):
            continue

        score = 0.0
        for ref, (x, y) in env.positions.items():
            score += candidate_cost(env, ref, x, y, target_positions)
        if best is None or score < best[0]:
            best = (
                score,
                dict(env.positions),
                dict(env.rotations),
                dict(env._connector_edge),
            )

    if best is None:
        env.positions = target_positions
        env.rotations = target_rotations
        env._connector_edge = old_edges
        if verbose:
            print(f"[legalize] {label}: randomized fallback found no complete layout")
        return False

    _, env.positions, env.rotations, env._connector_edge = best
    env.placement_log = [
        (ref, env.positions[ref][0], env.positions[ref][1],
         env.rotations.get(ref, 0), 0.0)
        for ref in env.components
        if ref in env.positions
    ]
    env.was_legalized = True
    if verbose:
        print(f"[legalize] {label}: randomized fallback rebuilt valid layout")
    return True


def ensure_valid_layout(env: PCBPlacementEnv, label: str) -> None:
    legalize_layout(env, label)
    if not layout_is_valid(env):
        print(f"[legalize] {label}: local legalization failed, rebuilding layout")
        failed = rebuild_valid_layout(env, label)
        for relax_mm in (0.5, 1.0, 1.5, COURTYARD_CLEARANCE_MM):
            if not failed or layout_is_valid(env):
                break
            print(
                f"[legalize] {label}: retrying with "
                f"{max(0.0, COURTYARD_CLEARANCE_MM - relax_mm):.1f} mm effective spacing"
            )
            failed = rebuild_valid_layout(env, label, clearance_relax_mm=relax_mm)
        # Training default is 3 mm; relax progressively if still infeasible.
        for edge_clearance in (2.0, BOARD_EDGE_CLEARANCE_MIN_MM):
            if not failed or layout_is_valid(env):
                break
            env.edge_clearance_mm = edge_clearance
            print(
                f"[legalize] {label}: 3.0 mm edge clearance infeasible; "
                f"retrying with {edge_clearance:.1f} mm emergency edge clearance"
            )
            failed = rebuild_valid_layout(
                env,
                label,
                clearance_relax_mm=COURTYARD_CLEARANCE_MM,
            )
        if failed and not layout_is_valid(env):
            randomized_valid_layout(env, label)
    if not layout_is_valid(env):
        missing = [ref for ref in env.components if ref not in env.positions]
        raise RuntimeError(
            f"{label} is still invalid after legalization. Missing/unplaced: {missing}"
        )
    if getattr(env, "edge_clearance_mm", BOARD_EDGE_CLEARANCE_DEFAULT_MM) < BOARD_EDGE_CLEARANCE_DEFAULT_MM:
        print(
            f"[legalize] {label}: final layout used "
            f"{env.edge_clearance_mm:.1f} mm hard edge clearance "
            f"(target {BOARD_EDGE_CLEARANCE_DEFAULT_MM:.0f} mm; preferred {BOARD_EDGE_CLEARANCE_MM:.0f} mm)"
        )
    if not getattr(env, "was_legalized", False):
        print(f"[legalize] {label}: raw RL layout already valid")


def verify_geometry(env: PCBPlacementEnv, label: str) -> bool:
    print(f"\n[verify] {label}")
    ok = True
    missing = [ref for ref in env.components if ref not in env.positions]
    if missing:
        print(f"  missing components: {missing}")
        ok = False
    for ref, (x, y) in env.positions.items():
        w, h = env.sizes.get(ref, (1.0, 1.0))
        rot = env.rotations.get(ref, 0)
        if env._has_overlap(ref, x, y, w, h, rot):
            print(f"  overlap: {ref} at ({x:.2f}, {y:.2f})")
            ok = False
        if env._has_spacing_violation(ref, x, y, w, h, rot):
            print(f"  spacing violation: {ref} is closer than {COMPONENT_MIN_GAP_MM:.1f} mm")
            ok = False
        if not env._within_boundary(ref, x, y, w, h, rot):
            print(f"  out of bounds: {ref} at ({x:.2f}, {y:.2f})")
            ok = False
    print("  geometry ok" if ok else "  geometry has violations")
    return ok


def deterministic_metrics(env: PCBPlacementEnv, label: str) -> dict:
    sw_pts = [env.positions[r] for r in env.sw_loop if r in env.positions]
    if len(sw_pts) >= 2:
        xs = [p[0] for p in sw_pts]
        ys = [p[1] for p in sw_pts]
        sw_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
    else:
        sw_area = 0.0

    ratsnest = 0.0
    pad_ratsnest = 0.0
    for u, v, data in env.G.edges(data=True):
        if u in env.positions and v in env.positions:
            ux, uy = env.positions[u]
            vx, vy = env.positions[v]
            ratsnest += data.get("weight", 1) * float(np.hypot(ux - vx, uy - vy))
            for net in data.get("nets", []):
                if net == "_sw_proximity":
                    continue
                pad_dist = env._pad_distance_for_net(u, v, net)
                if pad_dist is not None:
                    pad_ratsnest += data.get("weight", 1) * pad_dist

    min_component_gap = 999.0
    placed_refs = [ref for ref in env.components if ref in env.positions]
    for i, a in enumerate(placed_refs):
        ax, ay = env.positions[a]
        aw, ah = env.sizes.get(a, (1.0, 1.0))
        ar = env.rotations.get(a, 0)
        arect = env._get_rect(a, ax, ay, aw, ah, ar)
        for b in placed_refs[i + 1:]:
            bx, by = env.positions[b]
            bw, bh = env.sizes.get(b, (1.0, 1.0))
            br = env.rotations.get(b, 0)
            gap = env._rect_gap(arect, env._get_rect(b, bx, by, bw, bh, br))
            min_component_gap = min(min_component_gap, gap)

    ic_edge_dist = 0.0
    ic_pad_alignment = 0.0
    ic_count = 0
    ic_connector_gaps = []
    for ref in env.ic_refs:
        if ref not in env.positions:
            continue
        x, y = env.positions[ref]
        w, h = env.sizes.get(ref, (1.0, 1.0))
        rot = env.rotations.get(ref, 0)
        x_min, y_min, x_max, y_max = env._get_rect(ref, x, y, w, h, rot)
        ic_edge_dist += min(x_min, env.board_w - x_max)
        vx, vy = env._largest_pad_vector(ref, rot)
        mag = float(np.hypot(vx, vy))
        if mag > 0.1:
            ex, ey = env._edge_vector(env._nearest_preferred_ic_edge(x, y))
            ic_pad_alignment += (vx * ex + vy * ey) / mag
        for conn_ref in env.connector_refs:
            if conn_ref not in env.positions:
                continue
            cx, cy = env.positions[conn_ref]
            cw, ch = env.sizes.get(conn_ref, (1.0, 1.0))
            crot = env.rotations.get(conn_ref, 0)
            ic_connector_gaps.append(
                env._rect_gap(
                    env._get_rect(ref, x, y, w, h, rot),
                    env._get_rect(conn_ref, cx, cy, cw, ch, crot),
                )
            )
        ic_count += 1
    if ic_count:
        ic_edge_dist /= ic_count
        ic_pad_alignment /= ic_count

    side_scores = []
    ic_ref = next((r for r in env.ic_refs if r in env.positions), None)
    if ic_ref is not None:
        ix, iy = env.positions[ic_ref]
        inputs = [r for r in env.input_refs if r in env.positions]
        outputs = [r for r in env.output_refs if r in env.positions]
        if inputs and outputs:
            input_cx = np.mean([env.positions[r][0] for r in inputs])
            output_cx = np.mean([env.positions[r][0] for r in outputs])
            input_cy = np.mean([env.positions[r][1] for r in inputs])
            output_cy = np.mean([env.positions[r][1] for r in outputs])
            use_x = abs(output_cx - input_cx) >= abs(output_cy - input_cy)
            axis_delta = (output_cx - input_cx) if use_x else (output_cy - input_cy)
            if abs(axis_delta) > 1e-6:
                for ref in inputs + outputs:
                    offset = (env.positions[ref][0] - ix) if use_x else (env.positions[ref][1] - iy)
                    expected = -np.sign(axis_delta) if ref in inputs else np.sign(axis_delta)
                    side_scores.append(np.sign(offset) == expected)

    return {
        "Layout": label,
        "SW area (mm2)": round(float(sw_area), 2),
        "Ratsnest (mm)": round(float(ratsnest), 2),
        "Pad ratsnest (mm)": round(float(pad_ratsnest), 2),
        "Rats crossings": int(env._ratsnest_crossing_count()),
        "Min comp gap (mm)": round(float(min_component_gap), 2),
        "IC edge dist (mm)": round(float(ic_edge_dist), 2),
        "IC-conn gap (mm)": round(float(min(ic_connector_gaps) if ic_connector_gaps else 999.0), 2),
        "IC pad outward": round(float(ic_pad_alignment), 2),
        "IO side (%)": round(100 * float(np.mean(side_scores or [False])), 1),
    }


def print_deterministic_metrics(rows: list[dict]) -> None:
    print("\nFinal deterministic layout metrics")
    keys = list(rows[0].keys())
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in keys}
    header = "  ".join(k.ljust(widths[k]) for k in keys)
    print(header)
    print("-" * len(header))
    for row in rows:
        print("  ".join(str(row[k]).ljust(widths[k]) for k in keys))
    if len(rows) >= 2:
        initial, ppo = rows[0], rows[1]
        print("\nPPO delta vs GNN")
        for key in keys[1:]:
            print(f"  {key:<18}: {float(ppo[key]) - float(initial[key]):+.2f}")
