"""Controlled within-board refinement experiment; no production files changed."""
import argparse
from datetime import datetime
from pathlib import Path
import time
import sys
import contextlib
import io

if __name__ == '__main__' and '--comparison-worker' not in sys.argv and '--help' not in sys.argv and '-h' not in sys.argv:
    from comparison_supervisor import supervise
    raise SystemExit(supervise(Path(__file__).resolve()))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from extraction import extract_all
from graph import build_graph
from rl_env_additions import FullPCBPlacementEnv
from refinement_env import GreedyRefinementEnv
from gnn_policy import PCBGNNExtractor
from comparison_policy import PCBNoMessageExtractor
from refinement_policy import LegalRefinementPolicy
from ppo_full_placement import PPO_HYPERPARAMS, NET_ARCH, GNNPPOCallback
from placement_objectives import electrical_quality, OBJECTIVE_VERSION
from placement_utils import layout_is_valid, deterministic_metrics
from main_gnn_ppo_20k import write_json

BASE = Path(__file__).resolve().parent


def training_schedule(target):
    if target < 2:
        raise ValueError('At least two training steps required')
    rollout = next((n for n in range(min(1000,target),1,-1) if target%n==0),target)
    batch = next((n for n in range(min(100,rollout),1,-1) if rollout%n==0),rollout)
    return rollout,batch


def balanced_budget(trials, expected_trials, target, expected_updates):
    return len(trials)==expected_trials and all(
        row['actual_steps']==target and row['updates']==expected_updates for row in trials)


def aggregate(evaluations):
    groups = {}
    for row in evaluations:
        key = row['method'] + ('_sampled' if row['sampled'] else '_deterministic')
        groups.setdefault(key, []).append(row)
    result = {}
    for key, rows in groups.items():
        terminal = [r['terminal_quality']['cost'] for r in rows]
        best = [r['best_quality']['cost'] for r in rows]
        result[key] = dict(n=len(rows), terminal_mean=float(np.mean(terminal)),
            terminal_std=float(np.std(terminal,ddof=1)) if len(rows)>1 else None,
            best_mean=float(np.mean(best)), valid_fraction=float(np.mean([r['terminal_valid'] for r in rows])))
    return result


def write_report(out, report):
    lines = ['# Learning comparison', '', f"Status: {report['status']}", '',
        f"Equal training budget verified: {report.get('equal_training_budget_verified', False)}", '',
        f"Translation radii (mm): {report.get('move_radii', 'legacy coarse 1/2/4')}", '',
        'Within-board refinement only. Lower cost is better. Three seeds are diagnostic evidence.', '',
        '| Method | Trials | Mean terminal cost | Mean best cost | Valid fraction |',
        '|---|---:|---:|---:|---:|']
    for method, row in report['aggregates'].items():
        lines.append(f"| {method} | {row['n']} | {row['terminal_mean']:.6f} | "
                     f"{row['best_mean']:.6f} | {row['valid_fraction']:.0%} |")
    lines += ['', 'Best cost includes the starting layout. Compare trained versus untrained,',
              'random valid moves and greedy search before attributing improvement to learning.',
              'Check actual training steps and runtime in comparison.json before comparing budgets.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def evaluate(graph, data, baseline, method, seed, sweeps, model=None, sampled=False,
             move_radii=(1.,2.,4.)):
    if model is not None and tuple(getattr(model,'refinement_move_radii',(1.,2.,4.))) != tuple(move_radii):
        raise ValueError('Model move radii differ from evaluation; action meanings must match')
    print(f'[comparison] Evaluate {method}, seed={seed}, sampled={sampled}',flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        env = GreedyRefinementEnv(graph, data, baseline, sweeps=sweeps,move_radii=move_radii)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    started = time.perf_counter()
    rejected = 0
    trace = []
    for _ in range(env.horizon):
        if method == "greedy_local":
            action = env.greedy_action()
        elif method == "random_valid":
            action = rng.choice(np.flatnonzero(np.logical_not(env.rejected)))
        elif model is None:
            action = 0
        else:
            action, _ = model.predict(obs, deterministic=not sampled)
        action = int(action)
        before = env.last_quality
        operation = env.operations[action]
        obs, reward, _, _, info = env.step(action)
        trace.append(dict(step=len(trace)+1,ref=info['ref'],action=action,operation=operation,
            before=before['cost'],after=env.last_quality['cost'],reward=reward,best=env.best_cost,
            weighted_term_changes={k:env.last_quality['weighted_terms'][k]-v
                                   for k,v in before['weighted_terms'].items()}))
        rejected += int(info["rejected"])
    terminal = electrical_quality(env)
    terminal_valid = layout_is_valid(env)
    env.restore(env.best_state)
    return dict(method=method, seed=seed, sampled=sampled,
                seconds=time.perf_counter()-started, rejected_moves=rejected,
                terminal_quality=terminal, terminal_valid=terminal_valid,
                move_radii=move_radii,trace=trace,
                deterioration_from_best=terminal['cost']-env.best_cost,
                best_quality=electrical_quality(env), best_valid=layout_is_valid(env),
                metrics=deterministic_metrics(env, method))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sch", type=Path, default=BASE/"test_circuit/boost_schematic.kicad_sch")
    parser.add_argument("--pcb", type=Path, default=BASE/"test_circuit/boost_schematic.kicad_pcb")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--timesteps", type=int, default=5000)
    parser.add_argument("--train-seconds", type=float, default=0,
                        help="Optional per-model cap; 0 disables it for equal-step training")
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument('--move-set',choices=['coarse','fine'],default='fine',
                        help='fine: 0.25/0.5/1 mm; coarse: original 1/2/4 mm')
    parser.add_argument("--out-dir", type=Path, default=BASE/"outputs_learning_comparison")
    parser.add_argument('--max-minutes',type=float,default=30,help='Hard total limit including all trials and evaluations')
    parser.add_argument('--comparison-worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--run-dir',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timesteps < 2 or args.train_seconds < 0 or args.sweeps < 1 or args.max_minutes <= 0:
        parser.error("Require >=2 timesteps, nonnegative train-seconds and positive time/sweeps")
    torch.set_num_threads(1)
    move_radii = (.25,.5,1.) if args.move_set == 'fine' else (1.,2.,4.)
    out = args.run_dir or args.out_dir/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=True)
    report = dict(objective_version=OBJECTIVE_VERSION, status="running",
                  equal_training_budget_verified=False,
                  policy_version='legal_refinement_v1',
                  move_radii=move_radii,
                  scope="within-board refinement; no generalization claim",
                  configuration=vars(args), trials=[], evaluations=[])
    report["configuration"] = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    def save():
        report['aggregates'] = aggregate(report['evaluations'])
        write_json(out/"comparison.json", report)
        write_report(out, report)
    save()
    data = extract_all(args.sch, args.pcb)
    graph = build_graph(data)
    initial = FullPCBPlacementEnv(graph, data)
    initial.reset(seed=args.seeds[0])
    for _ in range(initial.n_components):
        initial.step(max(range(len(initial.candidates)), key=lambda i: initial.candidates[i][3]) if initial.candidates else 0)
    if not layout_is_valid(initial):
        raise ValueError("Greedy initial layout invalid; comparison requires a valid shared start")
    baseline = dict(positions=dict(initial.positions), rotations=dict(initial.rotations),
                    connector_edges=dict(initial._connector_edge))
    report["baseline"] = electrical_quality(initial)
    write_json(out/"baseline.json", baseline)
    trial_index = 0
    rollout,batch = training_schedule(args.timesteps)
    expected_updates = (args.timesteps//rollout)*PPO_HYPERPARAMS['n_epochs']
    report['training_budget'] = dict(target_steps=args.timesteps,rollout=rollout,batch=batch,
                                     expected_updates=expected_updates)
    print(f'[comparison] Each model: exactly {args.timesteps} target steps, '
          f'{expected_updates} optimizer epochs; total watchdog {args.max_minutes:g} minutes.',flush=True)
    for seed in args.seeds:
        for method in ("noop", "greedy_local", "random_valid"):
            report["evaluations"].append(evaluate(graph,data,baseline,method,seed,args.sweeps,move_radii=move_radii))
            save()
        # Alternate ordering to reduce systematic warm-up/order effects.
        methods = [("ppo_no_message", PCBNoMessageExtractor), ("gnn_ppo", PCBGNNExtractor)]
        if args.seeds.index(seed) % 2:
            methods.reverse()
        for method, extractor in methods:
            trial_index += 1
            report['current_trial'] = dict(index=trial_index,total=2*len(args.seeds),method=method,seed=seed)
            save()
            print(f'[comparison] TRIAL {trial_index}/{2*len(args.seeds)}: {method}, seed={seed}',flush=True)
            with contextlib.redirect_stdout(io.StringIO()):
                vec = DummyVecEnv([lambda: GreedyRefinementEnv(graph,data,baseline,sweeps=args.sweeps,move_radii=move_radii)])
            env = vec.envs[0]
            params = dict(PPO_HYPERPARAMS,n_steps=rollout,batch_size=batch,seed=seed,verbose=0)
            model = PPO(LegalRefinementPolicy,vec,device="cpu",policy_kwargs=dict(
                features_extractor_class=extractor,
                features_extractor_kwargs=dict(n_components=env.n_components),net_arch=NET_ARCH),**params)
            model.refinement_move_radii = move_radii
            for sampled in (False, True):
                report["evaluations"].append(evaluate(graph,data,baseline,method+"_untrained",seed,args.sweeps,model,sampled,move_radii))
            save()
            # Restore a common training RNG after the untrained evaluations.
            model.set_random_seed(seed)
            callback = GNNPPOCallback(env,total_timesteps=args.timesteps,max_seconds=args.train_seconds or None,
                log_label=f'TRIAL {trial_index}/{2*len(args.seeds)} | {method} | seed={seed}')
            before_weights = {name: p.detach().clone() for name,p in
                              model.policy.features_extractor.named_parameters()}
            started = time.perf_counter()
            model.learn(args.timesteps,callback=callback)
            elapsed = time.perf_counter()-started
            model_path = out/f"{method}_seed{seed}.zip"
            partial_model = model_path.with_suffix('.partial.zip')
            model.save(str(partial_model))
            partial_model.replace(model_path)
            report["trials"].append(dict(method=method,seed=seed,training_seconds=elapsed,
                actual_steps=int(model.num_timesteps),updates=int(model._n_updates),
                encoder_weight_change_l2=float(sum((p.detach()-before_weights[name]).square().sum()
                    for name,p in model.policy.features_extractor.named_parameters()).sqrt()),
                parameters=sum(p.numel() for p in model.policy.parameters()),training=callback.summary()))
            save()
            print(f'[comparison] Training {trial_index}/{2*len(args.seeds)} finished: '
                  f'{int(model.num_timesteps)}/{args.timesteps} steps in {elapsed:.1f}s; evaluating.',flush=True)
            for sampled in (False,True):
                result = evaluate(graph,data,baseline,method,seed,args.sweeps,model,sampled,move_radii)
                report["evaluations"].append(result)
                save()
                print(f"[comparison] {method} seed={seed} sampled={sampled}: "
                      f"terminal={result['terminal_quality']['cost']:.6f}, best={result['best_quality']['cost']:.6f}",flush=True)
            vec.close()
            save()
    report['equal_training_budget_verified'] = balanced_budget(
        report['trials'],2*len(args.seeds),args.timesteps,expected_updates)
    report["status"] = "completed" if report['equal_training_budget_verified'] else 'completed_unequal_budgets'
    report["aggregates"] = aggregate(report["evaluations"])
    save()
    print(f"[comparison] Results: {out}",flush=True)


if __name__ == "__main__":
    main()
