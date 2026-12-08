"""Diagnose move scoring using greedy labels on held-out placement trajectories."""
import argparse
import contextlib
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
if __name__=='__main__' and '--comparison-worker' not in sys.argv and not any(x in sys.argv for x in ('-h','--help')):
    from comparison_supervisor import supervise
    raise SystemExit(supervise(Path(__file__).resolve(),BASE/'outputs_move_ranking',10))

import numpy as np
import torch
from torch import nn
from extraction import extract_all
from graph import build_graph
from refinement_env import GreedyRefinementEnv
from diagnose_refinement import probe_actions
from gnn_policy import PCBGNNExtractor
from comparison_policy import PCBNoMessageExtractor
from main_gnn_ppo_20k import write_json


def fingerprint(obs):
    digest=hashlib.sha256()
    for key in ('positions','candidates','current_idx','progress'):
        digest.update(np.asarray(obs[key]).tobytes())
    if 'rotations' in obs:
        digest.update(np.asarray(obs['rotations']).tobytes())
    return digest.hexdigest()


def collect(graph,data,baseline,seeds,excluded=(),dynamic_nodes=False):
    records=[]
    seen=set(excluded)
    space=None
    for seed in seeds:
        with contextlib.redirect_stdout(io.StringIO()):
            env=GreedyRefinementEnv(graph,data,baseline,sweeps=2,move_radii=(.25,.5,1.),dynamic_nodes=dynamic_nodes)
        space=env.observation_space
        obs,_=env.reset(seed=seed)
        rng=np.random.default_rng(seed)
        for step in range(env.horizon):
            key=fingerprint(obs)
            gains=probe_actions(env)
            legal=~np.asarray(env.rejected)
            if key not in seen:
                records.append(dict(obs={k:v.copy() for k,v in obs.items()},gains=gains.copy(),
                    legal=legal.copy(),fingerprint=key,trajectory_seed=seed,step=step))
                seen.add(key)
            # Mixed teacher/random trajectories expose both useful and harmful states.
            action=int(np.argmax(np.where(legal,gains,-np.inf))) if rng.random()<.5 else int(rng.choice(np.flatnonzero(legal)))
            obs,_,_,_,_=env.step(action)
        print(f'[ranking] Collected trajectory seed={seed}; unique states={len(records)}',flush=True)
    if not records:
        raise ValueError('No unique held-out states remain; use different trajectory seeds')
    return records,space


def tensors(records):
    obs={k:torch.as_tensor(np.stack([r['obs'][k] for r in records]),dtype=torch.float32) for k in records[0]['obs']}
    return obs,torch.as_tensor(np.stack([r['gains'] for r in records]),dtype=torch.float32),torch.as_tensor(np.stack([r['legal'] for r in records]))


class MoveRanker(nn.Module):
    def __init__(self,space,n_components,extractor):
        super().__init__()
        self.encoder=extractor(space,n_components)
        self.head=nn.Sequential(nn.Linear(self.encoder.features_dim,256),nn.Tanh(),
                                nn.Linear(256,128),nn.Tanh(),nn.Linear(128,28))

    def forward(self,obs):
        return self.head(self.encoder(obs))


def ranking_loss(scores,gains,legal):
    best=gains.masked_fill(~legal,-torch.inf).max(dim=1,keepdim=True).values
    ties=legal & ((gains-best).abs()<1e-9)
    target=ties.float()/ties.sum(dim=1,keepdim=True)
    logprob=scores.masked_fill(~legal,-1e9).log_softmax(dim=1)
    imitation=-(target*logprob).sum(dim=1).mean()
    regression=nn.functional.smooth_l1_loss(scores[legal],1000*gains[legal])
    return imitation+.1*regression


def metrics(scores,gains,legal):
    choice=scores.masked_fill(~legal,-torch.inf).argmax(dim=1)
    selected=gains.gather(1,choice[:,None]).squeeze(1)
    oracle=gains.masked_fill(~legal,-torch.inf).max(dim=1).values
    opportunity=oracle>1e-9
    return dict(states=len(gains),opportunities=int(opportunity.sum()),
        oracle_tie_accuracy=float(((oracle-selected).abs()<1e-9).float().mean()),
        improving_choice_rate=float((selected[opportunity]>1e-9).float().mean()) if opportunity.any() else None,
        harmful_choice_rate=float((selected < -1e-9).float().mean()),
        mean_regret=float((oracle-selected).mean()),mean_selected_gain=float(selected.mean()))


def write_report(out,report):
    lines=['# Supervised move ranking','',f"Status: {report['status']}",'',report['scope'],'',
           f"States: {report['train_states']} training; {report['test_states']} held out.",'',
           '| Method | Seed | Train oracle match | Held-out oracle match | Held-out improving choice | Held-out regret |',
           '|---|---:|---:|---:|---:|---:|']
    for row in report['trials']:
        h=row['heldout']
        improvement='n/a' if h['improving_choice_rate'] is None else f"{h['improving_choice_rate']:.1%}"
        lines.append(f"| {row['method']} | {row['seed']} | {row['train']['oracle_tie_accuracy']:.1%} | {h['oracle_tie_accuracy']:.1%} | {improvement} | {h['mean_regret']:.6f} |")
    lines+=['','Controls on the same held-out states:','',
            '| Control | Oracle match | Improving choice | Mean regret |',
            '|---|---:|---:|---:|']
    for name,h in report['controls'].items():
        improvement='n/a' if h['improving_choice_rate'] is None else f"{h['improving_choice_rate']:.1%}"
        lines.append(f"| {name} | {h['oracle_tie_accuracy']:.1%} | {improvement} | {h['mean_regret']:.6f} |")
    lines+=['','Improving choice is conditional on an improving move existing. Oracle match allows ties.',
            'These are single-step scores on related same-board trajectory states, not PCB performance.',
            'Training/test observations have zero exact overlap; nearby states may still be similar.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,default=BASE/'outputs_learning_comparison/run_20261029_145105_763225')
    p.add_argument('--train-trajectories',type=int,nargs='+',default=[31,41,51])
    p.add_argument('--test-trajectories',type=int,nargs='+',default=[131,141])
    p.add_argument('--seeds',type=int,nargs='+',default=[7,17,27])
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--max-minutes',type=float,default=10)
    p.add_argument('--out-dir',type=Path,default=BASE/'outputs_move_ranking')
    p.add_argument('--comparison-worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--run-dir',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.epochs<1 or set(args.train_trajectories)&set(args.test_trajectories):
        p.error('Positive epochs and disjoint train/test trajectory seeds required')
    torch.set_num_threads(1)
    out=args.run_dir or args.out_dir/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=True)
    source=json.loads((args.source_run/'comparison.json').read_text())
    baseline=json.loads((args.source_run/'baseline.json').read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        data=extract_all(Path(source['configuration']['sch']),Path(source['configuration']['pcb']))
        graph=build_graph(data)
    report=dict(status='collecting',scope='Same-board, held-out trajectory-state move ranking; not converter generalization or PPO performance',
        configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},trials=[])
    def save():
        write_json(out/'ranking.json',report)
    save()
    train,space=collect(graph,data,baseline,args.train_trajectories)
    test,_=collect(graph,data,baseline,args.test_trajectories,{r['fingerprint'] for r in train})
    train_obs,train_gain,train_legal=tensors(train)
    test_obs,test_gain,test_legal=tensors(test)
    np.savez_compressed(out/'dataset.npz',**{f'train_{k}':v.numpy() for k,v in train_obs.items()},
        **{f'test_{k}':v.numpy() for k,v in test_obs.items()},train_gains=train_gain.numpy(),test_gains=test_gain.numpy(),
        train_legal=train_legal.numpy(),test_legal=test_legal.numpy())
    write_json(out/'split_manifest.json',{name:[{k:r[k] for k in ('fingerprint','trajectory_seed','step')} for r in rows]
                                        for name,rows in [('train',train),('test',test)]})
    report.update(status='training',train_states=len(train),test_states=len(test),
        controls=dict(noop=metrics(torch.nn.functional.one_hot(torch.zeros(len(test),dtype=torch.long),28).float(),test_gain,test_legal),
                      heuristic=metrics(test_obs['candidates'][:,:28,4],test_gain,test_legal)))
    save()
    for seed in args.seeds:
        for name,extractor in [('no_message',PCBNoMessageExtractor),('gnn',PCBGNNExtractor)]:
            torch.manual_seed(seed)
            model=MoveRanker(space,len(baseline['positions']),extractor)
            optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
            with torch.no_grad():
                untrained=metrics(model(test_obs),test_gain,test_legal)
            for epoch in range(args.epochs):
                for batch in torch.randperm(len(train)).split(64):
                    optimizer.zero_grad()
                    scores=model({k:v[batch] for k,v in train_obs.items()})
                    loss=ranking_loss(scores,train_gain[batch],train_legal[batch])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),.5)
                    optimizer.step()
            with torch.no_grad():
                fitted=metrics(model(train_obs),train_gain,train_legal)
                heldout=metrics(model(test_obs),test_gain,test_legal)
            torch.save(dict(state_dict=model.state_dict(),encoder=name,move_radii=(.25,.5,1.),seed=seed),out/f'{name}_seed{seed}.pt')
            report['trials'].append(dict(method=name,seed=seed,parameters=sum(p.numel() for p in model.parameters()),
                                         untrained=untrained,train=fitted,heldout=heldout))
            save()
            print(f'[ranking] {name} seed={seed}: train={fitted}, heldout={heldout}',flush=True)
    report['status']='completed'
    save()
    write_report(out,report)
    print(f'[ranking] Completed: {out}',flush=True)


if __name__=='__main__':
    main()
