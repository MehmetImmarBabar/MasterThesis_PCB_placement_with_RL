"""Read-only model diagnostics: no training, repair, or PCB export."""
import argparse
from collections import Counter, defaultdict
import contextlib
from datetime import datetime
import io
import json
from pathlib import Path
import time

import numpy as np
import torch

from extraction import extract_all
from graph import build_graph
from placement_utils import deterministic_metrics, layout_is_valid
from ppo_full_placement import load_model
from rl_env import COMPONENT_MIN_GAP_MM, EPSILON
from placement_objectives import QUALITY_REWARD_SCALE
from rl_env_additions import FullPCBPlacementEnv

BASE = Path(__file__).resolve().parent


def all_legal_geometry(env, ref):
    geometry, rects = env._candidate_geometry(ref)
    mask = np.ones(len(geometry), dtype=bool)
    for other, (x, y) in env.positions.items():
        if other == ref:
            continue
        left, top, right, bottom = env._get_rect(other, x, y, *env.sizes[other], env.rotations.get(other, 0))
        overlap = (rects[:, 2] > left) & (right > rects[:, 0]) & (rects[:, 3] > top) & (bottom > rects[:, 1])
        dx = np.maximum(np.maximum(rects[:, 0] - right, left - rects[:, 2]), 0)
        dy = np.maximum(np.maximum(rects[:, 1] - bottom, top - rects[:, 3]), 0)
        mask &= ~overlap & (np.hypot(dx, dy) + EPSILON >= COMPONENT_MIN_GAP_MM)
    return geometry[mask]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with contextlib.redirect_stdout(io.StringIO()):
        data = extract_all(BASE / "test_circuit/boost_schematic.kicad_sch", BASE / "test_circuit/boost_schematic.kicad_pcb")
        graph = build_graph(data)
        model = load_model(args.model, graph, data)
    output = BASE / "diagnostics" / datetime.now().strftime("placement_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    results = []
    started = time.perf_counter()
    for method in ("greedy", "random", "ppo_deterministic", "ppo_sampled"):
        for seed in (args.seeds[:1] if method in {"greedy", "ppo_deterministic"} else args.seeds):
            rng = np.random.default_rng(seed)
            model.set_random_seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                env = FullPCBPlacementEnv(graph, data)
                obs, _ = env.reset(seed=seed)
            reward_sum = 0.0
            components = defaultdict(float)
            previous_terms = {}
            diagnostics, action_indices, probabilities = [], [], []
            invalid_actions = 0
            t = time.perf_counter()
            for _ in range(env.n_components):
                ref = env.components[env.current_step]
                offered = np.asarray([c[:3] for c in env.candidates], dtype=float).reshape(-1, 3)
                if method.startswith("ppo"):
                    with torch.no_grad():
                        tensor, _ = model.policy.obs_to_tensor(obs)
                        dist = model.policy.get_distribution(tensor).distribution
                        probs = dist.probs[0].cpu().numpy()
                        entropy = float(dist.entropy()[0].cpu())
                    probabilities.append(dict(effective_actions=float(np.exp(entropy)),
                                              max_probability=float(probs.max()),
                                              greedy_probability=float(probs[0])))
                    action, _ = model.predict(obs, deterministic=method == "ppo_deterministic")
                    action = int(action)
                elif method == "greedy":
                    action = int(np.argmax([c[3] for c in env.candidates])) if env.candidates else 0
                else:
                    action = int(rng.integers(env.action_space.n))
                action_indices.append(action)
                selected = offered[action if action < len(offered) else 0:][:1] if len(offered) else offered
                links = [l for l in env._functional_by_ref.get(ref, [])
                         if l["target"] == ref and l["function"] != "power_path" and l["source"] in env.positions]
                full = all_legal_geometry(env, ref) if links else np.zeros((0, 3))
                for link in links:
                    full_dist = env._functional_distances(ref, full, link) if len(full) else None
                    offered_dist = env._functional_distances(ref, offered, link) if len(offered) else None
                    selected_dist = env._functional_distances(ref, selected, link) if len(selected) else None
                    diagnostics.append(dict(ref=ref, function=link["function"], target_mm=link["target_mm"],
                                            min_full_mm=float(full_dist.min()) if full_dist is not None else None,
                                            min_offered_mm=float(offered_dist.min()) if offered_dist is not None else None,
                                            selected_mm=float(selected_dist[0]) if selected_dist is not None else None,
                                            offered_within_target=int(np.count_nonzero(offered_dist <= link["target_mm"])) if offered_dist is not None else 0))
                with contextlib.redirect_stdout(io.StringIO()):
                    obs, reward, done, _, info = env.step(action)
                invalid_actions += bool(info["invalid_action"])
                reward_sum += reward
                current_terms = env.last_quality["weighted_terms"]
                for name, value in current_terms.items():
                    components[name] -= QUALITY_REWARD_SCALE * (value - previous_terms.get(name, 0))
                previous_terms = dict(current_terms)
                if done:
                    break
            components["other"] = reward_sum - sum(components.values())
            result = dict(method=method, seed=seed, valid=layout_is_valid(env), reward=reward_sum,
                          metrics=deterministic_metrics(env, method), functional=env.functional_metrics(),
                          link_candidates=diagnostics, reward_components=dict(components),
                          invalid_actions=invalid_actions, action_counts=dict(Counter(action_indices)),
                          policy_statistics={key: float(np.mean([p[key] for p in probabilities]))
                                             for key in probabilities[0]} if probabilities else {},
                          seconds=round(time.perf_counter() - t, 3))
            results.append(result)
            (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"{method} seed={seed}: valid={result['valid']} reward={reward_sum:.1f} functional_cost={result['metrics']['Functional cost']} seconds={result['seconds']}", flush=True)
    print(f"Diagnostic completed in {time.perf_counter()-started:.1f}s: {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
