"""One-file buck workflow: fresh scorer preparation, equal-step PPO and exports."""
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
    raise SystemExit(supervise(Path(__file__).resolve(),BASE/'outputs_buck_ppo_dynamic',30))
import numpy as np
import torch
from extraction import extract_all
from graph import build_graph
from rl_env_additions import FullPCBPlacementEnv
from evaluate_frozen_placements import quiet_env,run_trajectory
from placement_utils import layout_is_valid
from placement_objectives import electrical_quality
from candidate_move_ranker import CandidateMoveRanker
from comparison_policy import PCBNoMessageExtractor
from gnn_policy import PCBGNNExtractor
from supervised_move_ranking import collect,tensors,metrics,ranking_loss
from main_gnn_ppo_20k import write_json
from compare_ppo_warm_start import main as compare_ppo
from circuit_annotations import annotate_nets
from comparison_policy import extractor_for
from gnn_policy import DYNAMIC_ENCODER_VERSION


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sch',type=Path,default=BASE/'test_circuit/Buck_converterjlcpcb.kicad_sch')
    p.add_argument('--pcb',type=Path,default=BASE/'test_circuit/Buck_converterjlcpcb.kicad_pcb')
    p.add_argument('--input-nets',nargs='*',default=['VDC'],help='Reviewed external input rail before protection diode')
    p.add_argument('--output-nets',nargs='*',default=['V_out'])
    p.add_argument('--timesteps',type=int,default=20000)
    p.add_argument('--epochs',type=int,default=100,help='Supervised scorer epochs before PPO')
    p.add_argument('--seeds',type=int,nargs='+',default=[7,17,27])
    p.add_argument('--encoders',nargs='+',choices=['no_message','gnn','gnn_1layer'],default=['no_message','gnn'])
    p.add_argument('--conditions',nargs='+',choices=['ppo_warm','ppo_random'],default=['ppo_warm','ppo_random'])
    p.add_argument('--checkpoint-every',type=int,default=1000)
    p.add_argument('--max-minutes',type=float,default=30)
    p.add_argument('--out-dir',type=Path,default=BASE/'outputs_buck_ppo_dynamic')
    p.add_argument('--comparison-worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--run-dir',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.timesteps<2 or args.epochs<1 or len(set(args.seeds))!=len(args.seeds) or len(set(args.encoders))!=len(args.encoders):
        p.error('Positive epochs, >=2 steps and unique seeds/encoders required')
    torch.set_num_threads(1)
    out=args.run_dir or args.out_dir/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=True)
    prep=out/'buck_preparation'
    prep.mkdir(exist_ok=True)
    configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    write_json(out/'buck_configuration.json',configuration)
    progress=dict(status='extracting',encoder_version=DYNAMIC_ENCODER_VERSION,configuration=configuration,scorers=[])
    def save():
        write_json(out/'preparation.json',progress)
    save()
    print(f'[buck] Schematic: {args.sch}\n[buck] PCB: {args.pcb}',flush=True)
    data=extract_all(args.sch,args.pcb)
    annotate_nets(data,args.input_nets,args.output_nets)
    graph=build_graph(data)
    write_json(out/'roles.json',graph.graph['role_detection'])
    write_json(out/'functional_relationships.json',graph.graph.get('functional_relationships',[]))
    initial=FullPCBPlacementEnv(graph,data,dynamic_nodes=True)
    initial.reset(seed=7)
    for _ in range(initial.n_components):
        initial.step(max(range(len(initial.candidates)),key=lambda i:initial.candidates[i][3]) if initial.candidates else 0)
    if not layout_is_valid(initial):
        raise ValueError('Buck greedy start is invalid; inspect source courtyard/board data before training')
    baseline=dict(positions=dict(initial.positions),rotations=dict(initial.rotations),connector_edges=dict(initial._connector_edge))
    starts={'original':baseline}
    for seed in (331,341):
        env=quiet_env(graph,data,baseline,dynamic_nodes=True)
        rng=np.random.default_rng(seed)
        for _ in range(min(20,env.horizon)):
            env.step(int(rng.choice(np.flatnonzero(~np.asarray(env.rejected)))))
        if not layout_is_valid(env):
            raise ValueError('Buck perturbed start invalid')
        starts[f'perturbed_{seed}']=env.snapshot()
    write_json(prep/'starts.json',starts)
    circuit={key:value for kind,path in [('sch',args.sch),('pcb',args.pcb)]
        for key,value in [(kind,str(path.resolve())),(kind+'_sha256',hashlib.sha256(path.read_bytes()).hexdigest())]}
    circuit.update(input_nets=args.input_nets,output_nets=args.output_nets)
    circuit['encoder_version']=DYNAMIC_ENCODER_VERSION
    write_json(prep/'circuit.json',circuit)
    progress.update(status='labeling',components=initial.n_components,baseline_quality=electrical_quality(initial))
    save()
    print(f'[buck] {initial.n_components} components; baseline cost={progress["baseline_quality"]["cost"]:.6f}. Preparing fresh buck labels.',flush=True)
    train,space=collect(graph,data,baseline,[31,41],dynamic_nodes=True)
    validation,_=collect(graph,data,baseline,[51],{r['fingerprint'] for r in train},dynamic_nodes=True)
    train_obs,train_gain,train_legal=tensors(train)
    val_obs,val_gain,val_legal=tensors(validation)
    write_json(prep/'split_manifest.json',{group:[{key:row[key] for key in ('fingerprint','trajectory_seed','step')} for row in rows]
        for group,rows in [('train',train),('validation',validation)]})
    np.savez_compressed(prep/'labels.npz',**{'train_'+k:v.numpy() for k,v in train_obs.items()},
        **{'validation_'+k:v.numpy() for k,v in val_obs.items()},train_gains=train_gain.numpy(),validation_gains=val_gain.numpy(),
        train_legal=train_legal.numpy(),validation_legal=val_legal.numpy())
    progress.update(status='pretraining',train_states=len(train),validation_states=len(validation))
    save()
    for encoder in args.encoders:
        extractor=extractor_for(encoder,DYNAMIC_ENCODER_VERSION)
        for seed in args.seeds:
            torch.manual_seed(seed)
            scorer=CandidateMoveRanker(space,initial.n_components,extractor)
            optimizer=torch.optim.Adam(scorer.parameters(),lr=3e-4,weight_decay=1e-4)
            with torch.no_grad():
                best=metrics(scorer(val_obs),val_gain,val_legal)['mean_regret']
            selected={k:v.detach().clone() for k,v in scorer.state_dict().items()}
            epoch_selected=0
            for epoch in range(1,args.epochs+1):
                for batch in torch.randperm(len(train)).split(64):
                    optimizer.zero_grad()
                    loss=ranking_loss(scorer({k:v[batch] for k,v in train_obs.items()}),train_gain[batch],train_legal[batch])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(scorer.parameters(),.5)
                    optimizer.step()
                with torch.no_grad():
                    regret=metrics(scorer(val_obs),val_gain,val_legal)['mean_regret']
                if regret<best-1e-10:
                    best,epoch_selected=regret,epoch
                    selected={k:v.detach().clone() for k,v in scorer.state_dict().items()}
            torch.save(dict(state_dict=selected,encoder=encoder,architecture='shared_residual',
                selected_epoch=epoch_selected,move_radii=(.25,.5,1.),components=initial.n_components,
                encoder_version=DYNAMIC_ENCODER_VERSION),
                prep/f'shared_residual_{encoder}_seed{seed}.pt')
            progress['scorers'].append(dict(encoder=encoder,seed=seed,selected_epoch=epoch_selected,validation_regret=best))
            save()
            print(f'[buck] Fresh {encoder} scorer seed={seed}, selected epoch={epoch_selected}',flush=True)
    progress['status']='completed'
    save()
    controls=[]
    representatives={}
    for name,state in starts.items():
        for method in ('greedy_exact','heuristic'):
            result,best=run_trajectory(graph,data,state,method,dynamic_nodes=True)
            result['start']=name
            controls.append(result)
            if name=='original':
                representatives[method]=best
    write_json(out/'controls.json',controls)
    compare_ppo(['--model-run',str(prep),'--starts-run',str(prep),'--run-dir',str(out),
        '--comparison-worker','--timesteps',str(args.timesteps),'--max-minutes',str(args.max_minutes),
        '--seeds',*[str(seed) for seed in args.seeds],'--encoders',*args.encoders,
        '--conditions',*args.conditions,'--checkpoint-every',str(args.checkpoint_every)])
    from main_gnn_ppo import plot_layout
    from pcb_export import export_to_kicad
    seed=17 if 17 in args.seeds else args.seeds[0]
    for encoder in args.encoders:
        for condition in args.conditions:
            state=json.loads((out/f'{encoder}_seed{seed}_{condition}_original_best.json').read_text())
            env=quiet_env(graph,data,baseline,dynamic_nodes=True)
            env.restore(state)
            representatives[f'{encoder}_{condition}']=env
    plot_layout(initial,initial.placement_log,out/'buck_initial.png','Buck: original greedy start')
    for label,env in representatives.items():
        plot_layout(env,env.placement_log,out/f'buck_{label}.png',f'Buck {label}: best state')
        export_to_kicad(env,args.pcb,out/f'buck_{label}.kicad_pcb')
    summary=['','Buck controls (same starts; lower cost is better):','',
        '| Control | Mean final cost | Mean best cost |', '|---|---:|---:|']
    for method in ('greedy_exact','heuristic'):
        rows=[r for r in controls if r['method']==method]
        summary.append(f"| {method} | {np.mean([r['terminal_quality']['cost'] for r in rows]):.6f} | {np.mean([r['best_quality']['cost'] for r in rows]):.6f} |")
    summary+=['','Fresh buck scorers were prepared in this run. No boost checkpoint was loaded.',
        f'Representative PCB exports use model seed {seed} and the original start.']
    with (out/'report.md').open('a',encoding='utf-8') as handle:
        handle.write('\n'.join(summary)+'\n')
    print(f'[buck] COMPLETED. Share {out / "report.md"} and {out / "experiment.json"}',flush=True)


if __name__=='__main__':
    main()
