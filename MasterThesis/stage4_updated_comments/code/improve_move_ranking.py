"""Compare shared heuristic-residual scoring to flat scoring on a fresh test split."""
import argparse
import contextlib
from datetime import datetime
import io
import json
from pathlib import Path
import sys
BASE=Path(__file__).resolve().parent
if __name__=='__main__' and '--comparison-worker' not in sys.argv and not any(x in sys.argv for x in ('-h','--help')):
    from comparison_supervisor import supervise
    raise SystemExit(supervise(Path(__file__).resolve(),BASE/'outputs_candidate_ranking',10))
import numpy as np
import torch
from extraction import extract_all
from graph import build_graph
from refinement_env import GreedyRefinementEnv
from supervised_move_ranking import collect,tensors,metrics,ranking_loss,MoveRanker
from candidate_move_ranker import CandidateMoveRanker
from comparison_policy import PCBNoMessageExtractor
from gnn_policy import PCBGNNExtractor
from main_gnn_ppo_20k import write_json


def write_candidate_report(out,report):
    groups={}
    for row in report['trials']:
        groups.setdefault((row['architecture'],row['encoder']),[]).append(row)
    lines=['# Candidate scoring comparison','',report['scope'],'',
        f"States: {report['train_states']} train, {report['validation_states']} validation, {report['test_states']} fresh test.",'',
        '| Architecture | Encoder | Seeds | Test improving choice | Test oracle match | Test regret |',
        '|---|---|---:|---:|---:|---:|']
    for (architecture,encoder),rows in groups.items():
        mean=lambda name:float(np.mean([r['test'][name] for r in rows]))
        improving=mean('improving_choice_rate') if all(r['test']['improving_choice_rate'] is not None for r in rows) else None
        text='n/a' if improving is None else f'{improving:.1%}'
        lines.append(f"| {architecture} | {encoder} | {len(rows)} | {text} | {mean('oracle_tie_accuracy'):.1%} | {mean('mean_regret'):.7f} |")
    h=report['controls']['heuristic']
    improving='n/a' if h['improving_choice_rate'] is None else f"{h['improving_choice_rate']:.1%}"
    lines.append(f"| Heuristic | — | — | {improving} | {h['oracle_tie_accuracy']:.1%} | {h['mean_regret']:.7f} |")
    lines+=['','All neural rows are means across seeds; per-seed details are in ranking.json.',
        'Shared residual uses a heuristic prior; improvements cannot be attributed solely to neural learning.',
        'Epoch zero means the heuristic prior was retained. Test data did not select checkpoints.',
        'Results concern single-step ranking on the same converter, not PPO or cross-converter performance.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-run',type=Path,default=BASE/'outputs_move_ranking/run_20261029_152458_637181')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--seeds',type=int,nargs='+',default=[7,17,27])
    p.add_argument('--test-trajectories',type=int,nargs='+',default=[231,241])
    p.add_argument('--max-minutes',type=float,default=10)
    p.add_argument('--out-dir',type=Path,default=BASE/'outputs_candidate_ranking')
    p.add_argument('--comparison-worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--run-dir',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.epochs<1:
        p.error('epochs must be positive')
    torch.set_num_threads(1)
    out=args.run_dir or args.out_dir/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=True)
    old=json.loads((args.dataset_run/'ranking.json').read_text())
    manifest=json.loads((args.dataset_run/'split_manifest.json').read_text())
    source=Path(old['configuration']['source_run'])
    cfg=json.loads((source/'comparison.json').read_text())
    baseline=json.loads((source/'baseline.json').read_text())
    prior_seeds={r['trajectory_seed'] for group in manifest.values() for r in group}
    if set(args.test_trajectories)&prior_seeds:
        p.error('Fresh test trajectories must not reuse earlier trajectory seeds')
    excluded={r['fingerprint'] for group in manifest.values() for r in group}
    with contextlib.redirect_stdout(io.StringIO()):
        data=extract_all(Path(cfg['configuration']['sch']),Path(cfg['configuration']['pcb']))
        graph=build_graph(data)
        env=GreedyRefinementEnv(graph,data,baseline,move_radii=(.25,.5,1.))
    saved=np.load(args.dataset_run/'dataset.npz')
    old_obs={key:torch.as_tensor(saved['train_'+key],dtype=torch.float32) for key in env.observation_space.spaces}
    old_gain=torch.as_tensor(saved['train_gains'],dtype=torch.float32)
    old_legal=torch.as_tensor(saved['train_legal'])
    validation_seed=max(r['trajectory_seed'] for r in manifest['train'])
    validation=torch.tensor([r['trajectory_seed']==validation_seed for r in manifest['train']])
    train_obs={k:v[~validation] for k,v in old_obs.items()}
    val_obs={k:v[validation] for k,v in old_obs.items()}
    train_gain,train_legal=old_gain[~validation],old_legal[~validation]
    val_gain,val_legal=old_gain[validation],old_legal[validation]
    if not len(train_gain) or not len(val_gain):
        raise ValueError('Require at least two saved training trajectories')
    report=dict(status='training',scope='Same-board move ranking, validation-selected checkpoints; fresh trajectory test after model selection',
        configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        train_states=len(train_gain),validation_states=len(val_gain),validation_seed=validation_seed,trials=[])
    def save():
        write_json(out/'ranking.json',report)
    save()
    # Select every checkpoint using validation only, before collecting fresh test labels.
    checkpoints=[]
    for seed in args.seeds:
        for architecture,cls in [('flat',MoveRanker),('shared_residual',CandidateMoveRanker)]:
            for name,extractor in [('no_message',PCBNoMessageExtractor),('gnn',PCBGNNExtractor)]:
                torch.manual_seed(seed)
                model=cls(env.observation_space,env.n_components,extractor)
                optimizer=torch.optim.Adam(model.parameters(),lr=3e-4,weight_decay=1e-4)
                with torch.no_grad():
                    best=metrics(model(val_obs),val_gain,val_legal)['mean_regret']
                selected_epoch=0
                selected={k:v.detach().clone() for k,v in model.state_dict().items()}
                for epoch in range(1,args.epochs+1):
                    model.train()
                    for batch in torch.randperm(len(train_gain)).split(64):
                        optimizer.zero_grad()
                        loss=ranking_loss(model({k:v[batch] for k,v in train_obs.items()}),train_gain[batch],train_legal[batch])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
                        optimizer.step()
                    model.eval()
                    with torch.no_grad():
                        regret=metrics(model(val_obs),val_gain,val_legal)['mean_regret']
                    if regret<best-1e-10:
                        best,selected_epoch=regret,epoch
                        selected={k:v.detach().clone() for k,v in model.state_dict().items()}
                model.load_state_dict(selected)
                path=out/f'{architecture}_{name}_seed{seed}.pt'
                torch.save(dict(state_dict=selected,architecture=architecture,encoder=name,
                    selected_epoch=selected_epoch,move_radii=(.25,.5,1.)),path)
                with torch.no_grad():
                    fitted=metrics(model(train_obs),train_gain,train_legal)
                    validated=metrics(model(val_obs),val_gain,val_legal)
                row=dict(architecture=architecture,encoder=name,seed=seed,selected_epoch=selected_epoch,
                         train=fitted,validation=validated,parameters=sum(p.numel() for p in model.parameters()))
                checkpoints.append((row,path))
                report['trials'].append(row)
                save()
                print(f'[candidate-ranking] {architecture}/{name} seed={seed}: selected epoch={selected_epoch}, validation regret={best:.7f}',flush=True)
    report['status']='testing'
    save()
    test,_=collect(graph,data,baseline,args.test_trajectories,excluded)
    test_obs,test_gain,test_legal=tensors(test)
    report['test_states']=len(test)
    write_json(out/'test_manifest.json',[{k:r[k] for k in ('fingerprint','trajectory_seed','step')} for r in test])
    np.savez_compressed(out/'test_dataset.npz',**{k:v.numpy() for k,v in test_obs.items()},
                        gains=test_gain.numpy(),legal=test_legal.numpy())
    report['controls']=dict(heuristic=metrics(test_obs['candidates'][:,:28,4],test_gain,test_legal))
    for row,path in checkpoints:
        extractor=PCBGNNExtractor if row['encoder']=='gnn' else PCBNoMessageExtractor
        cls=MoveRanker if row['architecture']=='flat' else CandidateMoveRanker
        model=cls(env.observation_space,env.n_components,extractor)
        model.load_state_dict(torch.load(path,weights_only=True)['state_dict'])
        model.eval()
        with torch.no_grad():
            row['test']=metrics(model(test_obs),test_gain,test_legal)
        save()
    report['status']='completed'
    save()
    write_candidate_report(out,report)
    print(f'[candidate-ranking] Completed: {out}',flush=True)


if __name__=='__main__':
    main()
