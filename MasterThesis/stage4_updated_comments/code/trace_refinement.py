"""Trace saved coarse-policy regressions and compare coarse/fine greedy moves."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from compare_learning import evaluate
from extraction import extract_all
from graph import build_graph
from main_gnn_ppo_20k import write_json

BASE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--sch',type=Path,default=BASE/'test_circuit/boost_schematic.kicad_sch')
    p.add_argument('--pcb',type=Path,default=BASE/'test_circuit/boost_schematic.kicad_pcb')
    args=p.parse_args()
    torch.set_num_threads(1)
    baseline=json.loads((args.run/'baseline.json').read_text())
    config=json.loads((args.run/'comparison.json').read_text())
    sweeps=config['configuration']['sweeps']
    with contextlib.redirect_stdout(io.StringIO()):
        data=extract_all(args.sch,args.pcb)
        graph=build_graph(data)
    results=[]
    def save():
        write_json(args.run/'trajectory_diagnostics.json',dict(evaluations=results))
    for path in sorted(args.run.glob('*_seed*.zip')):
        if '.partial' in path.name:
            continue
        model=PPO.load(path,device='cpu')
        seed=int(path.stem.rsplit('seed',1)[1])
        result=evaluate(graph,data,baseline,path.stem,seed,sweeps,model,
                        move_radii=getattr(model,'refinement_move_radii',(1.,2.,4.)))
        result['largest_worsening_moves']=sorted(result['trace'],key=lambda row:row['after']-row['before'],reverse=True)[:5]
        results.append(result)
        save()
    for name,radii in [('coarse',(1.,2.,4.)),('fine',(.25,.5,1.))]:
        result=evaluate(graph,data,baseline,'greedy_local',7,sweeps,move_radii=radii)
        result['move_set']=name
        results.append(result)
        save()
    for result in results:
        print(result['method'],result.get('move_set',''),
              f"terminal={result['terminal_quality']['cost']:.6f}",
              f"best={result['best_quality']['cost']:.6f}",
              f"lost={result['deterioration_from_best']:.6f}")


if __name__=='__main__':
    main()
