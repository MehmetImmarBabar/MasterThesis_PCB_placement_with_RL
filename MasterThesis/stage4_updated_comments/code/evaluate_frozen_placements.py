"""Frozen complete-trajectory comparison. No training or PPO changes."""
import argparse
import contextlib
from datetime import datetime
import io
import json
from pathlib import Path
import sys
import time
BASE=Path(__file__).resolve().parent
if __name__=='__main__' and '--comparison-worker' not in sys.argv and not any(x in sys.argv for x in ('-h','--help')):
    from comparison_supervisor import supervise
    raise SystemExit(supervise(Path(__file__).resolve(),BASE/'outputs_frozen_placements',10))
import numpy as np
import torch
from candidate_move_ranker import CandidateMoveRanker
from comparison_policy import PCBNoMessageExtractor
from gnn_policy import PCBGNNExtractor
from extraction import extract_all
from graph import build_graph
from refinement_env import GreedyRefinementEnv
from placement_objectives import electrical_quality
from placement_utils import layout_is_valid,deterministic_metrics
from main_gnn_ppo_20k import write_json


def quiet_env(graph,data,baseline,sweeps=2,dynamic_nodes=False):
    with contextlib.redirect_stdout(io.StringIO()):
        return GreedyRefinementEnv(graph,data,baseline,sweeps=sweeps,move_radii=(.25,.5,1.),dynamic_nodes=dynamic_nodes)


def choose_action(env,obs,method,model=None):
    legal=~np.asarray(env.rejected)
    if method=='greedy_exact':
        return env.greedy_action()
    if method=='heuristic':
        scores=np.asarray([pose[3] for pose in env.candidates])
    else:
        if model is None:
            raise ValueError('Learned method requires a frozen scorer')
        tensors={k:torch.as_tensor(v,dtype=torch.float32).unsqueeze(0) for k,v in obs.items()}
        with torch.no_grad():
            scores=model(tensors).cpu().numpy()[0]
    return int(np.argmax(np.where(legal,scores,-np.inf)))


def run_trajectory(graph,data,baseline,method,model=None,sweeps=2,dynamic_nodes=None):
    started=time.perf_counter()
    if dynamic_nodes is None:
        dynamic_nodes=bool(getattr(getattr(model,'encoder',None),'dynamic_nodes',False))
    env=quiet_env(graph,data,baseline,sweeps,dynamic_nodes)
    obs,_=env.reset()
    baseline_cost=electrical_quality(env)['cost']
    trace=[]
    best_step=0
    for step in range(env.horizon):
        action=choose_action(env,obs,method,model)
        if env.rejected[action]:
            raise AssertionError('Selected an illegal move')
        before=env.last_quality['cost']
        best_before=env.best_cost
        operation=env.operations[action]
        obs,_,done,_,info=env.step(action)
        if env.best_cost<best_before-1e-12:
            best_step=step+1
        trace.append(dict(step=step+1,ref=info['ref'],action=action,operation=operation,
            before=before,after=env.last_quality['cost'],best=env.best_cost))
        if done:
            break
    seconds=time.perf_counter()-started
    terminal_quality=electrical_quality(env)
    terminal_valid=layout_is_valid(env)
    terminal_metrics=deterministic_metrics(env,method)
    env.restore(env.best_state)
    best_quality=electrical_quality(env)
    result=dict(method=method,steps=len(trace),seconds=seconds,baseline_cost=baseline_cost,
        terminal_quality=terminal_quality,best_quality=best_quality,
        terminal_valid=terminal_valid,best_valid=layout_is_valid(env),
        terminal_metrics=terminal_metrics,best_metrics=deterministic_metrics(env,method),
        best_step=best_step,lost_improvement=terminal_quality['cost']-best_quality['cost'],
        worsening_moves=sum(row['after']>row['before']+1e-10 for row in trace),
        improving_moves=sum(row['after']<row['before']-1e-10 for row in trace),trace=trace)
    return result,env


def write_report(out,report):
    lines=['# Frozen placement trajectories','',f"Status: {report['status']}",'',
        'Same converter, identical starts and moves, two full sweeps. No training.',
        'Neural rows include all three frozen model seeds; controls are run once per start.',
        'Runtime includes environment setup, action choice and objective monitoring; excludes model loading/export.', '',
        '| Method | Trajectories | Final cost | Best cost | Lost from best | Valid | Seconds |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for method in ('greedy_exact','heuristic','learned_no_message','learned_gnn'):
        rows=[r for r in report['trajectories'] if r['method']==method]
        if not rows:
            continue
        mean=lambda f:float(np.mean([f(r) for r in rows]))
        lines.append(f"| {method} | {len(rows)} | {mean(lambda r:r['terminal_quality']['cost']):.6f} | "
            f"{mean(lambda r:r['best_quality']['cost']):.6f} | {mean(lambda r:r['lost_improvement']):.6f} | "
            f"{mean(lambda r:r['terminal_valid'] and r['best_valid']):.0%} | {mean(lambda r:r['seconds']):.2f} |")
    lines+=['','Starts: original greedy layout plus two reproducible legal perturbations.',
        'Perturbed starts are related stress tests on this board, not independent converter cases.',
        'Best snapshots include the starting state. Final scores expose later regressions.',
        'Representative plots/PCBs use the original start and predeclared model seed 17 (or first requested seed).',
        'They show best visited states; all terminal scores and move traces remain in trajectories.json.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-run',type=Path,default=BASE/'outputs_candidate_ranking/run_20261029_153830_127582')
    p.add_argument('--seeds',type=int,nargs='+',default=[7,17,27])
    p.add_argument('--max-minutes',type=float,default=10)
    p.add_argument('--out-dir',type=Path,default=BASE/'outputs_frozen_placements')
    p.add_argument('--comparison-worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--run-dir',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    torch.set_num_threads(1)
    out=args.run_dir or args.out_dir/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=True)
    model_report=json.loads((args.model_run/'ranking.json').read_text())
    dataset_run=Path(model_report['configuration']['dataset_run'])
    dataset_report=json.loads((dataset_run/'ranking.json').read_text())
    source=Path(dataset_report['configuration']['source_run'])
    config=json.loads((source/'comparison.json').read_text())
    baseline=json.loads((source/'baseline.json').read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        data=extract_all(Path(config['configuration']['sch']),Path(config['configuration']['pcb']))
        graph=build_graph(data)
    starts=[('original',baseline)]
    for seed in (331,341):
        env=quiet_env(graph,data,baseline)
        rng=np.random.default_rng(seed)
        for _ in range(20):
            env.step(int(rng.choice(np.flatnonzero(~np.asarray(env.rejected)))))
        if not layout_is_valid(env):
            raise ValueError('Perturbed start invalid')
        starts.append((f'perturbed_{seed}',env.snapshot()))
    write_json(out/'starts.json',{name:state for name,state in starts})
    report=dict(status='running',model_run=str(args.model_run),trajectories=[],
                configuration=dict(seeds=args.seeds,sweeps=2,move_radii=(.25,.5,1.)),model_loading_seconds=0.)
    def save():
        write_json(out/'trajectories.json',report)
        write_report(out,report)
    save()
    template=quiet_env(graph,data,baseline)
    models={}
    for encoder,extractor in [('no_message',PCBNoMessageExtractor),('gnn',PCBGNNExtractor)]:
        for seed in args.seeds:
            started=time.perf_counter()
            checkpoint=torch.load(args.model_run/f'shared_residual_{encoder}_seed{seed}.pt',weights_only=True)
            if tuple(checkpoint['move_radii']) != (.25,.5,1.):
                raise ValueError('Model move radii mismatch')
            model=CandidateMoveRanker(template.observation_space,template.n_components,extractor)
            model.load_state_dict(checkpoint['state_dict'])
            model.eval().requires_grad_(False)
            models[(f'learned_{encoder}',seed)]=model
            report['model_loading_seconds']+=time.perf_counter()-started
    visual_seed=17 if 17 in args.seeds else args.seeds[0]
    representative={}
    for name,state in starts:
        methods=[('greedy_exact',None,None),('heuristic',None,None)]
        methods += [(method,seed,model) for (method,seed),model in models.items()]
        for method,seed,model in methods:
            result,env=run_trajectory(graph,data,state,method,model)
            result.update(start=name,model_seed=seed)
            report['trajectories'].append(result)
            write_json(out/f'{name}_{method}_{seed}_best.json',env.snapshot())
            if name=='original' and (seed is None or seed==visual_seed):
                representative[method]=env
            save()
            print(f"[frozen] {name} {method} seed={seed}: final={result['terminal_quality']['cost']:.6f}, "
                  f"best={result['best_quality']['cost']:.6f}, valid={result['terminal_valid']}, seconds={result['seconds']:.2f}",flush=True)
    from main_gnn_ppo import plot_layout
    from pcb_export import export_to_kicad
    for method,env in representative.items():
        plot_layout(env,env.placement_log,out/f'{method}_best.png',f'Frozen {method}: best state, original start')
        export_to_kicad(env,Path(config['configuration']['pcb']),out/f'{method}_best.kicad_pcb')
    report['status']='completed'
    save()
    print(f'[frozen] Completed: {out}',flush=True)


if __name__=='__main__':
    main()
