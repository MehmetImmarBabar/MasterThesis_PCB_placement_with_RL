"""Budgeted greedy-start PPO refinement, separate from placement-from-scratch."""
import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from extraction import extract_all
from graph import build_graph, save_graph
from gnn_policy import PCBGNNExtractor, LATENT_DIM
from ppo_full_placement import GNNPPOCallback, PPO_HYPERPARAMS, NET_ARCH
from rl_env_additions import FullPCBPlacementEnv
from refinement_env import GreedyRefinementEnv
from placement_objectives import electrical_quality, OBJECTIVE_VERSION
from placement_utils import layout_is_valid, deterministic_metrics
from pcb_export import export_to_kicad
from main_gnn_ppo import plot_layout, plot_training_curve
from main_gnn_ppo_20k import write_json

MODE = "greedy_refinement_v1"


def run_refinement(args):
    started = time.time()
    out = args.run_dir
    def remaining():
        return max(0.0, args.deadline - time.time())
    report = dict(mode=MODE, objective_version=OBJECTIVE_VERSION, target_steps=args.timesteps,
                  sweeps=args.sweeps, evaluations=[], stages={}, selected_method="greedy_initial")
    def save():
        report["elapsed_worker_seconds"] = round(time.time() - started, 2)
        write_json(out / "summary.json", report)

    data = extract_all(args.sch, args.pcb)
    graph = build_graph(data)
    save_graph(graph, out / "graph.pkl")
    write_json(out / "roles.json", graph.graph["role_detection"])
    write_json(out / "functional_relationships.json", graph.graph.get("functional_relationships", []))
    initial = FullPCBPlacementEnv(graph, data)
    initial.reset(seed=args.seed)
    for _ in range(initial.n_components):
        if remaining() < 10:
            report["status"] = "startup_time_limit"
            save()
            return
        action = max(range(len(initial.candidates)), key=lambda i: initial.candidates[i][3]) if initial.candidates else 0
        initial.step(action)
    if not layout_is_valid(initial):
        report["status"] = "no_valid_greedy_start"
        save()
        print("[refine] Greedy start is invalid; no refinement or unbounded repair attempted.")
        return
    baseline = dict(positions=dict(initial.positions), rotations=dict(initial.rotations),
                    connector_edges=dict(initial._connector_edge))
    baseline_quality = electrical_quality(initial)
    report["baseline_quality"] = baseline_quality
    report["baseline_metrics"] = deterministic_metrics(initial, "greedy_initial")
    write_json(out / "greedy_baseline.json", baseline)
    export_to_kicad(initial, args.pcb, out / "greedy_baseline.kicad_pcb")
    plot_layout(initial, initial.placement_log, out / "greedy_baseline.png", "Greedy initial placement")
    save()

    vec = DummyVecEnv([lambda: GreedyRefinementEnv(graph, data, baseline, sweeps=args.sweeps)])
    env = vec.envs[0]
    report["movable_components"] = len(env.refine_refs)
    report["actions"] = env.action_space.n
    report["episode_steps"] = env.horizon
    print(f"[refine] Initial greedy cost={baseline_quality['cost']:.5f}; "
          f"movable={len(env.refine_refs)}, actions={env.action_space.n}, episode_steps={env.horizon}", flush=True)
    if args.load_model:
        model = PPO.load(str(args.load_model), device="cpu")
        if getattr(model, "placement_mode", None) != MODE:
            raise ValueError("This mode requires a refinement model; old end-to-end models have a different action space.")
        if getattr(model, "placement_objective_version", None) != OBJECTIVE_VERSION:
            raise ValueError("Refinement model objective version differs; use a fresh run or matching code.")
        model.set_env(vec)
        report["loaded_model"] = str(args.load_model)
        callback = None
    else:
        reserve = min(180.0, max(30.0, args.max_minutes * 6))
        seconds = remaining() - reserve
        if seconds <= 0:
            report["status"] = "no_training_time_remaining"
            save()
            return
        rollout = max(2, min(1000, args.timesteps))
        batch = next((n for n in (100, 50, 25, 10, 5, 2) if rollout % n == 0), 2)
        params = dict(PPO_HYPERPARAMS, n_steps=rollout, batch_size=batch, seed=args.seed)
        model = PPO("MultiInputPolicy", vec, device="cpu", policy_kwargs=dict(
            features_extractor_class=PCBGNNExtractor,
            features_extractor_kwargs=dict(n_components=env.n_components, latent_dim=LATENT_DIM),
            net_arch=NET_ARCH), **params)
        model.placement_mode = MODE
        model.placement_objective_version = OBJECTIVE_VERSION
        callback = GNNPPOCallback(env, total_timesteps=args.timesteps, max_seconds=seconds,
                                  checkpoint_dir=out / "checkpoints")
        t = time.time()
        model.learn(total_timesteps=args.timesteps, callback=callback)
        model.save(str(out / "gnn_ppo_refinement_model.zip"))
        report["stages"]["training_seconds"] = round(time.time() - t, 2)
        report["training"] = callback.summary()
    report["actual_steps"] = int(model.num_timesteps)
    report["optimizer_updates"] = int(model._n_updates)
    save()

    best_cost, best_env = baseline_quality["cost"], initial
    report["evaluations"].append(dict(method="greedy_initial", valid=True,
                                      electrical_quality=baseline_quality))
    eval_deadline = min(args.deadline - 15, time.time() + min(110.0, remaining() * 0.8))
    methods = ["greedy_local_refinement", "ppo_deterministic_refinement"] + ["ppo_sampled_refinement"] * max(0, args.eval_attempts - 1)
    for attempt, method in enumerate(methods):
        if time.time() >= eval_deadline:
            break
        candidate = GreedyRefinementEnv(graph, data, baseline, sweeps=args.sweeps)
        obs, _ = candidate.reset(seed=args.seed + attempt)
        complete = False
        for _ in range(candidate.horizon):
            if time.time() >= eval_deadline:
                break
            if method == "greedy_local_refinement":
                action = candidate.greedy_action()
            else:
                action, _ = model.predict(obs, deterministic=method == "ppo_deterministic_refinement")
            obs, _, done, _, _ = candidate.step(int(action))
            if done:
                complete = True
                break
        terminal_cost = candidate.last_quality["cost"]
        # Preserve the best valid state visited, even if later exploration undoes it.
        candidate.restore(candidate.best_state)
        valid = layout_is_valid(candidate)
        quality = electrical_quality(candidate)
        report["evaluations"].append(dict(method=method, complete=complete, valid=valid,
            terminal_cost=terminal_cost, best_visited=True, electrical_quality=quality,
            improvement=baseline_quality["cost"] - quality["cost"]))
        if valid and quality["cost"] < best_cost - 1e-12:
            best_cost, best_env = quality["cost"], candidate
            report["selected_method"] = method
        print(f"[refine] {method}: valid={valid}, best={quality['cost']:.4f}, "
              f"gain={baseline_quality['cost'] - quality['cost']:.4f}", flush=True)
        save()
    report["final_valid"] = layout_is_valid(best_env)
    report["electrical_quality"] = electrical_quality(best_env)
    report["improvement_from_greedy"] = baseline_quality["cost"] - best_cost
    report["final_metrics"] = deterministic_metrics(best_env, report["selected_method"])
    report["functional_metrics"] = best_env.functional_metrics()
    report["selected"] = report["selected_method"]
    report["status"] = "completed"
    assert report["final_valid"] and best_cost <= baseline_quality["cost"] + 1e-12
    save()
    write_json(out / "placement.json", {r: dict(x=x, y=y, rotation=best_env.rotations[r])
                                       for r, (x, y) in best_env.positions.items()})
    if remaining() > 5:
        plot_layout(best_env, best_env.placement_log, out / "layout_gnn_ppo.png",
                    f"Greedy-start refinement: {report['selected_method']}")
        export_to_kicad(best_env, args.pcb, out / "gnn_ppo_placement.kicad_pcb")
    if callback is not None and callback.episode_rewards and remaining() > 5:
        plot_training_curve(callback, out / "training_curves.png")
    print(f"[refine] selected={report['selected_method']}; gain={report['improvement_from_greedy']:.4f}")
    save()
