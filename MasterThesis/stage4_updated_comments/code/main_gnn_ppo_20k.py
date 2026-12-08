"""20k placement experiment with a supervised 30-minute total wall-clock budget.

Run this file instead of main_gnn_ppo.py for a short experiment. Every run has
its own directory. The supervisor includes imports/training/evaluation/export
in the deadline and preserves completed checkpoints if a worker times out.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sch", type=Path, default=BASE / "test_circuit/boost_schematic.kicad_sch")
    p.add_argument("--pcb", type=Path, default=BASE / "test_circuit/boost_schematic.kicad_pcb")
    p.add_argument("--timesteps", type=int, default=20_000)
    p.add_argument("--max-minutes", type=float, default=30.0)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--refine", action="store_true", help="Train local refinement from a valid greedy placement")
    p.add_argument("--sweeps", type=int, default=2, help="Passes over movable parts per refinement episode")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--eval-attempts", type=int, default=4)
    p.add_argument("--repair-seconds", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--load-model", type=Path, help="Evaluate an existing model instead of training")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
    p.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.timesteps <= 0 or args.max_minutes <= 0 or args.torch_threads <= 0 or args.eval_attempts <= 0 or args.repair_seconds < 0 or args.sweeps <= 0:
        p.error("Step/time/thread/attempt budgets must be positive (repair may be zero).")
    if args.out_dir is None:
        args.out_dir = BASE / ("outputs_gnn_ppo_refine_20k" if args.refine else "outputs_gnn_ppo_20k")
    return args


def _json_numeric(value):
    # Lazy import keeps the timeout supervisor lightweight. SB3 counters may
    # become NumPy scalars on longer runs even when short tests use Python ints.
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path, data):
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(data, indent=2, default=_json_numeric), encoding="utf-8")
    # Windows file indexers/viewers can briefly hold the destination open.
    for attempt in range(6):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * (attempt + 1))


def supervise(args):
    started = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.out_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir()
    deadline = time.time() + args.max_minutes * 60
    command = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:],
               "--worker", "--deadline", str(deadline), "--run-dir", str(run_dir.resolve())]
    print(f"[20k] Output: {run_dir}\n[20k] Total time limit: {args.max_minutes:g} minutes", flush=True)
    child_env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS=str(args.torch_threads),
                     MKL_NUM_THREADS=str(args.torch_threads), PYTHONHASHSEED=str(args.seed))
    process = subprocess.Popen(command, env=child_env)
    status = "finished"
    try:
        process.wait(timeout=max(0.01, args.max_minutes * 60 - (time.monotonic() - started)))
        if process.returncode:
            status = "failed"
    except subprocess.TimeoutExpired:
        status = "time_limit"
        process.kill()
        process.wait()
        print("[20k] Total time limit reached; worker stopped. Completed checkpoints are preserved.", flush=True)
    except KeyboardInterrupt:
        status = "interrupted"
        if process.poll() is None:
            process.terminate()
            process.wait()
    result = dict(status=status, elapsed_seconds=round(time.monotonic() - started, 2),
                  exit_code=process.returncode,
                  checkpoints=[str(p) for p in sorted((run_dir / "checkpoints").glob("*.zip")) if ".partial" not in p.name])
    write_json(run_dir / "run_status.json", result)
    print(f"[20k] {status}; results: {run_dir}", flush=True)
    return 0 if status == "finished" else 2


def worker(args):
    # Imported in the worker only: the supervisor remains light and responsive.
    import torch
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    if args.refine:
        from refinement_training import run_refinement
        run_refinement(args)
        return
    from extraction import extract_all
    from graph import build_graph, save_graph
    from main_gnn_ppo import plot_layout, plot_training_curve
    from pcb_export import export_to_kicad
    from placement_utils import component_is_valid, deterministic_metrics, layout_is_valid, randomized_valid_layout
    from ppo_full_placement import load_model, train_gnn_ppo
    from rl_env_additions import FullPCBPlacementEnv
    from placement_objectives import electrical_quality, OBJECTIVE_VERSION, QUALITY_WEIGHTS

    started = time.time()
    out = args.run_dir
    report = dict(target_steps=args.timesteps, stages={}, evaluations=[], selected=None,
                  torch_threads=args.torch_threads,
                  candidate_strategy="pin_local_112_global_16_with_adaptive_expansion",
                  crossing_method="exact_batched",
                  objective_version=OBJECTIVE_VERSION, objective_weights=QUALITY_WEIGHTS,
                  note="20k experiment; validity/quality must be assessed before a final run.")

    def remaining():
        return max(0.0, args.deadline - time.time())

    def save_report():
        report["worker_elapsed_seconds"] = round(time.time() - started, 2)
        write_json(out / "summary.json", report)

    data = extract_all(args.sch, args.pcb)
    graph = build_graph(data)
    save_graph(graph, out / "graph.pkl")
    write_json(out / "roles.json", graph.graph["role_detection"])
    write_json(out / "functional_relationships.json", graph.graph.get("functional_relationships", []))
    callback = None
    if args.load_model:
        model = load_model(args.load_model, graph, data)
        report["loaded_model"] = str(args.load_model)
    else:
        # Reserve 3 minutes of a 30-minute run for evaluation, repair and outputs.
        reserve = min(180.0, max(30.0, args.max_minutes * 60 * 0.1))
        train_seconds = remaining() - reserve
        if train_seconds <= 0:
            report["status"] = "startup_time_limit"
            save_report()
            return
        # 1000-step rollouts divide 20k exactly. 100-sample batches avoid tiny
        # batches and reduce Python optimizer-call overhead in this test preset.
        rollout = min(1000, args.timesteps)
        batch = next((n for n in (100, 50, 25, 10, 5, 2) if rollout % n == 0), 2)
        t = time.time()
        model, callback = train_gnn_ppo(
            graph, data, total_timesteps=args.timesteps, max_seconds=train_seconds,
            model_save_path=out / "gnn_ppo_model.zip", device="cpu",
            ppo_overrides={"n_steps": max(2, rollout), "batch_size": batch, "seed": args.seed},
            checkpoint_dir=out / "checkpoints", checkpoint_every=5000)
        report["stages"]["training_seconds"] = round(time.time() - t, 2)
        report["training"] = callback.summary()
        report["ppo_settings"] = dict(n_steps=max(2, rollout), batch_size=batch)
    report["actual_steps"] = int(model.num_timesteps)
    report["optimizer_updates"] = int(model._n_updates)
    save_report()

    best = None
    last = None
    t = time.time()
    eval_deadline = min(args.deadline - 20, time.time() + min(90.0, remaining() * 0.5))
    for attempt in range(args.eval_attempts + 1):
        if time.time() >= eval_deadline:
            break
        env = FullPCBPlacementEnv(graph, data)
        obs, _ = env.reset(seed=args.seed + attempt)
        method = "greedy_baseline" if attempt == 0 else "ppo_deterministic" if attempt == 1 else "ppo_sampled"
        episode_reward, complete = 0.0, False
        for _ in range(env.n_components):
            if time.time() >= eval_deadline:
                break
            if method == "greedy_baseline":
                action = max(range(len(env.candidates)), key=lambda i: env.candidates[i][3]) if env.candidates else 0
            else:
                action, _ = model.predict(obs, deterministic=(method == "ppo_deterministic"))
            obs, reward, done, truncated, _ = env.step(int(action))
            episode_reward += float(reward)
            if done or truncated:
                complete = bool(done)
                break
        valid = complete and layout_is_valid(env)
        invalid = [r for r in env.components if not component_is_valid(env, r)]
        metrics = deterministic_metrics(env, f"raw_{attempt}") if complete else {}
        quality = electrical_quality(env) if complete else None
        report["evaluations"].append(dict(attempt=attempt, method=method, deterministic=method != "ppo_sampled", complete=complete,
                                            valid=valid, invalid_components=invalid, reward=episode_reward, metrics=metrics, electrical_quality=quality))
        # Geometry is mandatory; rank by the explicit final electrical cost.
        if valid and (best is None or quality["cost"] < best[0]):
            best = quality["cost"], env, method
        last = env
        print(f"[20k] Evaluation {attempt + 1}: valid={valid}, reward={episode_reward:.1f}, invalid={invalid}", flush=True)
        save_report()
    report["stages"]["evaluation_seconds"] = round(time.time() - t, 2)
    if best:
        env = best[1]
        report["selected"] = "greedy_baseline" if best[2] == "greedy_baseline" else "raw_policy"
        report["selected_method"] = best[2]
    elif last is not None and remaining() > 20:
        env = last
        # Preserve the raw result before any randomized repair. No expensive
        # repeated exhaustive rebuilding and no relaxation of clearances.
        plot_layout(env, env.placement_log, out / "layout_raw_invalid.png", "Raw policy placement (invalid)")
        t = time.time()
        repaired = randomized_valid_layout(env, "20k bounded repair", max_seconds=min(args.repair_seconds, remaining() - 20))
        report["stages"]["repair_seconds"] = round(time.time() - t, 2)
        report["selected"] = "randomized_repair" if repaired else None
    else:
        env = None
    if env is not None:
        report["final_valid"] = layout_is_valid(env)
        report["final_metrics"] = deterministic_metrics(env, "20k result")
        report["functional_metrics"] = env.functional_metrics()
        report["electrical_quality"] = electrical_quality(env)
        write_json(out / "placement.json", {ref: dict(x=x, y=y, rotation=env.rotations.get(ref, 0))
                                           for ref, (x, y) in env.positions.items()})
        if remaining() > 5:
            plot_layout(env, env.placement_log, out / "layout_gnn_ppo.png",
                        f"20k test ({report['actual_steps']:,} actual steps; {report['selected'] or 'invalid'})")
        if report["final_valid"] and remaining() > 5:
            export_to_kicad(env, args.pcb, out / "gnn_ppo_placement.kicad_pcb")
    if callback and callback.episode_rewards and remaining() > 5:
        plot_training_curve(callback, out / "training_curves.png")
    report["status"] = "completed" if report.get("final_valid") else "no_valid_layout"
    save_report()
    print(f"[20k] {report['status']}; summary: {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    args = parse_args()
    if args.worker:
        worker(args)
    else:
        raise SystemExit(supervise(args))
