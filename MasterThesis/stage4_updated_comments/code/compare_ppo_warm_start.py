"""Frozen scorer versus equal-step PPO with supervised/random actor initialization."""
import argparse
import contextlib
from datetime import datetime
import io
import json
import hashlib
from pathlib import Path
import sys
import time
BASE=Path(__file__).resolve().parent
if __name__=='__main__' and '--comparison-worker' not in sys.argv and not any(x in sys.argv for x in ('-h','--help')):
    from comparison_supervisor import supervise
    raise SystemExit(supervise(Path(__file__).resolve(),BASE/'outputs_ppo_warm_start',30))
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from warm_start_policy import ScorerPPOPolicy
from candidate_move_ranker import CandidateMoveRanker
from comparison_policy import PCBNoMessageExtractor
from gnn_policy import PCBGNNExtractor
from extraction import extract_all
from graph import build_graph
from evaluate_frozen_placements import quiet_env,run_trajectory
from compare_learning import training_schedule,balanced_budget
from ppo_full_placement import PPO_HYPERPARAMS,GNNPPOCallback
from placement_objectives import OBJECTIVE_VERSION
from circuit_annotations import annotate_nets
from comparison_policy import extractor_for
from gnn_policy import STATIC_ENCODER_VERSION,DYNAMIC_ENCODER_VERSION
from main_gnn_ppo_20k import write_json


def report_markdown(out,report):
    lines=['# PPO actor initialization experiment','',f"Status: {report['status']}",'',
        f"Encoder version: {report.get('encoder_version',STATIC_ENCODER_VERSION)}",'',
        f"Equal training budgets verified: {report.get('equal_training_budget_verified',False)}",'',
        'Both PPO variants retain the same heuristic prior; random refers to neural weights.',
        'Costs below are means across model seeds and shared starting layouts. Lower is better.','',
        '| Encoder | Method | Trajectories | Final cost | Best cost | Valid | Seconds |',
        '|---|---|---:|---:|---:|---:|---:|']
    for encoder in report['configuration']['encoders']:
        for method in ('frozen','ppo_warm','ppo_random'):
            rows=[r for r in report['evaluations'] if r['encoder']==encoder and r['condition']==method]
            if rows:
                mean=lambda f:float(np.mean([f(r) for r in rows]))
                lines.append(f"| {encoder} | {method} | {len(rows)} | {mean(lambda r:r['terminal_quality']['cost']):.6f} | "
                    f"{mean(lambda r:r['best_quality']['cost']):.6f} | {mean(lambda r:r['terminal_valid'] and r['best_valid']):.0%} | "
                    f"{mean(lambda r:r['seconds']):.2f} |")
    lines+=['','Frozen actors receive no PPO updates. PPO critics/optimizers are fresh in both conditions.',
        'Evaluation uses deterministic actions on the original and two perturbed same-board starts.',
        'Frozen and pre-update warm actors must produce matching scores. All actors use legal actions.',
        'Inference time excludes training and model loading. Training times/updates are in experiment.json.',
        'A timeout is incomplete; do not interpret partial rows as a balanced comparison.',
        'This experiment tests local refinement on this converter, not cross-converter transfer.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def circuit_paths(model_run):
    manifest=model_run/'circuit.json'
    if manifest.exists():
        record=json.loads(manifest.read_text())
        for key in ('sch','pcb'):
            path=Path(record[key])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=record[key+'_sha256']:
                raise ValueError(f'Circuit {key} changed after scorer preparation; prepare fresh models')
        return record
    model_report=json.loads((model_run/'ranking.json').read_text())
    dataset=json.loads((Path(model_report['configuration']['dataset_run'])/'ranking.json').read_text())
    source=Path(dataset['configuration']['source_run'])
    return json.loads((source/'comparison.json').read_text())['configuration']


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-run',type=Path,default=BASE/'outputs_candidate_ranking/run_20261029_153830_127582')
    p.add_argument('--starts-run',type=Path,default=BASE/'outputs_frozen_placements/run_20261029_163848_554526')
    p.add_argument('--timesteps',type=int,default=2500)
    p.add_argument('--seeds',type=int,nargs='+',default=[7,17,27])
    p.add_argument('--encoders',nargs='+',choices=['no_message','gnn','gnn_1layer'],default=['no_message','gnn'])
    p.add_argument('--conditions',nargs='+',choices=['ppo_warm','ppo_random'],default=['ppo_warm','ppo_random'])
    p.add_argument('--checkpoint-every',type=int,default=1000)
    p.add_argument('--max-minutes',type=float,default=30)
    p.add_argument('--out-dir',type=Path,default=BASE/'outputs_ppo_warm_start')
    p.add_argument('--comparison-worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--run-dir',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    if args.timesteps<2 or len(set(args.seeds))!=len(args.seeds) or len(set(args.encoders))!=len(args.encoders):
        p.error('At least two steps and unique seeds/encoders required')
    torch.set_num_threads(1)
    out=args.run_dir or args.out_dir/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=True)
    starts=json.loads((args.starts_run/'starts.json').read_text())
    config=circuit_paths(args.model_run)
    encoder_version=config.get('encoder_version',STATIC_ENCODER_VERSION)
    dynamic_nodes=encoder_version==DYNAMIC_ENCODER_VERSION
    with contextlib.redirect_stdout(io.StringIO()):
        data=extract_all(Path(config['sch']),Path(config['pcb']))
        annotate_nets(data,config.get('input_nets',[]),config.get('output_nets',[]))
        graph=build_graph(data)
    write_json(out/'starts.json',starts)
    # A 500-step rollout and 100-step batches keep standard budgets exact and efficient.
    rollout,batch=(500,100) if args.timesteps%500==0 else training_schedule(args.timesteps)
    expected_updates=args.timesteps//rollout*PPO_HYPERPARAMS['n_epochs']
    report=dict(status='running',objective_version=OBJECTIVE_VERSION,configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        encoder_version=encoder_version,
        equal_training_budget_verified=False,trials=[],evaluations=[],
        budget=dict(steps=args.timesteps,rollout=rollout,batch=batch,expected_updates=expected_updates))
    def save():
        write_json(out/'experiment.json',report)
        report_markdown(out,report)
    save()
    total=len(args.seeds)*len(args.encoders)*len(args.conditions)
    count=0
    for encoder in args.encoders:
        extractor=extractor_for(encoder,encoder_version)
        for seed in args.seeds:
            template=quiet_env(graph,data,starts['original'],dynamic_nodes=dynamic_nodes)
            checkpoint=torch.load(args.model_run/f'shared_residual_{encoder}_seed{seed}.pt',weights_only=True)
            if tuple(checkpoint['move_radii'])!=(.25,.5,1.) or checkpoint['encoder']!=encoder:
                raise ValueError('Scorer metadata mismatch')
            if checkpoint.get('encoder_version',STATIC_ENCODER_VERSION)!=encoder_version:
                raise ValueError('Scorer encoder version differs; prepare fresh compatible models')
            frozen=CandidateMoveRanker(template.observation_space,template.n_components,extractor)
            frozen.load_state_dict(checkpoint['state_dict'])
            frozen.eval().requires_grad_(False)
            for name,state in starts.items():
                result,_=run_trajectory(graph,data,state,'learned',frozen)
                result.update(encoder=encoder,condition='frozen',seed=seed,start=name)
                report['evaluations'].append(result)
                save()
            order=['ppo_warm','ppo_random'] if args.seeds.index(seed)%2==0 else ['ppo_random','ppo_warm']
            conditions=[c for c in order if c in args.conditions]
            critic_initial=None
            for condition in conditions:
                count+=1
                print(f'[warm-start] TRIAL {count}/{total}: {encoder}, seed={seed}, {condition}',flush=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    vec=DummyVecEnv([lambda:quiet_env(graph,data,starts['original'],dynamic_nodes=dynamic_nodes)])
                env=vec.envs[0]
                params=dict(PPO_HYPERPARAMS,n_steps=rollout,batch_size=batch,seed=seed,verbose=0)
                model=PPO(ScorerPPOPolicy,vec,device='cpu',policy_kwargs=dict(
                    features_extractor_class=extractor,
                    features_extractor_kwargs=dict(n_components=env.n_components,latent_dim=16)),**params)
                model.placement_objective_version=OBJECTIVE_VERSION
                model.placement_mode='shared_scorer_refinement_v1'
                model.placement_encoder_version=encoder_version
                model.refinement_move_radii=(.25,.5,1.)
                critic={k:v.detach().clone() for k,v in model.policy.state_dict().items() if not k.startswith('actor.')}
                if critic_initial is None:
                    critic_initial=critic
                elif not all(torch.equal(v,critic_initial[k]) for k,v in critic.items()):
                    raise AssertionError('Critic initializations must match')
                if condition=='ppo_warm':
                    model.policy.actor.load_state_dict(checkpoint['state_dict'])
                obs,_=env.reset(seed=seed)
                tensors={k:torch.as_tensor(v,dtype=torch.float32).unsqueeze(0) for k,v in obs.items()}
                with torch.no_grad():
                    match=bool(torch.allclose(model.policy.actor(tensors),frozen(tensors),atol=1e-7,rtol=1e-6))
                if condition=='ppo_warm' and not match:
                    raise AssertionError('Transferred scorer scores changed before PPO training')
                actor_before={k:v.detach().clone() for k,v in model.policy.actor.state_dict().items()}
                callback=GNNPPOCallback(env,total_timesteps=args.timesteps,
                    checkpoint_dir=out/f'{encoder}_{seed}_{condition}_checkpoints',checkpoint_every=args.checkpoint_every,
                    log_label=f'TRIAL {count}/{total} | {encoder} | seed={seed} | {condition}')
                model.set_random_seed(seed)
                started=time.perf_counter()
                model.learn(args.timesteps,callback=callback)
                training_seconds=time.perf_counter()-started
                model.refinement_move_radii=(.25,.5,1.)
                path=out/f'{encoder}_seed{seed}_{condition}.zip'
                partial=path.with_suffix('.partial.zip')
                model.save(partial)
                partial.replace(path)
                delta=float(sum((v-actor_before[k]).square().sum() for k,v in model.policy.actor.state_dict().items()).sqrt())
                report['trials'].append(dict(encoder=encoder,seed=seed,condition=condition,
                    actual_steps=int(model.num_timesteps),updates=int(model._n_updates),training_seconds=training_seconds,
                    initial_frozen_scores_match=match,actor_weight_change_l2=delta,training=callback.summary(),
                    parameters=sum(p.numel() for p in model.policy.parameters())))
                save()
                model.policy.actor.eval().requires_grad_(False)
                for name,state in starts.items():
                    result,best=run_trajectory(graph,data,state,'learned',model.policy.actor)
                    result.update(encoder=encoder,condition=condition,seed=seed,start=name)
                    report['evaluations'].append(result)
                    write_json(out/f'{encoder}_seed{seed}_{condition}_{name}_best.json',best.snapshot())
                    save()
                    print(f"[warm-start] {condition} {name}: final={result['terminal_quality']['cost']:.6f}, best={result['best_quality']['cost']:.6f}",flush=True)
                vec.close()
    report['equal_training_budget_verified']=balanced_budget(report['trials'],total,args.timesteps,expected_updates)
    report['status']='completed' if report['equal_training_budget_verified'] else 'completed_unequal_budgets'
    save()
    print(f'[warm-start] Completed: {out}',flush=True)


if __name__=='__main__':
    main()
