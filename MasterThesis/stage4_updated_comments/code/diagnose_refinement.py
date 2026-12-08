"""Probe saved policies on identical baseline states; no training or PCB edits."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from extraction import extract_all
from graph import build_graph
from refinement_env import GreedyRefinementEnv
from placement_objectives import electrical_quality, QUALITY_REWARD_SCALE
from main_gnn_ppo_20k import write_json

BASE = Path(__file__).resolve().parent


def probe_actions(env):
    ref = env.refine_refs[env.refine_step % len(env.refine_refs)]
    old = env.positions[ref], env.rotations[ref]
    before = electrical_quality(env)['cost']
    gains = np.zeros(env.action_space.n)
    try:
        for i, (x,y,r,_) in enumerate(env.candidates):
            if not env.rejected[i]:
                env.positions[ref], env.rotations[ref] = (x,y),r
                gains[i] = before-electrical_quality(env)['cost']
    finally:
        env.positions[ref], env.rotations[ref] = old
    return gains


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--sch',type=Path,default=BASE/'test_circuit/boost_schematic.kicad_sch')
    p.add_argument('--pcb',type=Path,default=BASE/'test_circuit/boost_schematic.kicad_pcb')
    args = p.parse_args()
    torch.set_num_threads(1)
    baseline = json.loads((args.run/'baseline.json').read_text())
    report = json.loads((args.run/'comparison.json').read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        data = extract_all(args.sch,args.pcb)
        graph = build_graph(data)
        env = GreedyRefinementEnv(graph,data,baseline,sweeps=1,
                                 move_radii=report.get('move_radii',(1.,2.,4.)))
    models = {path.stem:PPO.load(path,device='cpu') for path in sorted(args.run.glob('*_seed*.zip'))
              if '.partial' not in path.name}
    rows = []
    for step in range(len(env.refine_refs)):
        obs = env._get_obs()
        gains = probe_actions(env)
        beneficial = gains>1e-10
        rejected = np.asarray(env.rejected)
        row = dict(ref=env.refine_refs[step],valid=int((~rejected).sum()),
            improving=int(beneficial.sum()),best_reward=float(QUALITY_REWARD_SCALE*gains.max()),
            gains=gains.tolist(),policies={})
        for name,model in models.items():
            tensor,_ = model.policy.obs_to_tensor(obs)
            with torch.no_grad():
                probs = model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()[0]
            action = int(probs.argmax())
            row['policies'][name] = dict(action=action,noop_probability=float(probs[0]),
                invalid_probability=float(probs[rejected].sum()),
                improving_probability=float(probs[beneficial].sum()),
                chosen_improves=bool(beneficial[action]),chosen_rejected=bool(rejected[action]),
                chosen_reward=float(QUALITY_REWARD_SCALE*gains[action]-(.01 if rejected[action] else 0)),
                expected_reward=float((probs*(QUALITY_REWARD_SCALE*gains-.01*rejected)).sum()))
        rows.append(row)
        env.step(0)  # Every probe sees the original layout, with a different current part.
    opportunities = [r for r in rows if r['improving']]
    summary = dict(components=len(rows),components_with_improving_move=len(opportunities),
        mean_valid_actions=float(np.mean([r['valid'] for r in rows])),
        median_best_reward_on_opportunities=float(np.median([r['best_reward'] for r in opportunities])) if opportunities else 0,
        invalid_move_penalty=.01,policies={})
    for name in models:
        values = [r['policies'][name] for r in rows]
        summary['policies'][name] = dict(
            mean_noop_probability=float(np.mean([v['noop_probability'] for v in values])),
            mean_invalid_probability=float(np.mean([v['invalid_probability'] for v in values])),
            mean_improving_probability_on_opportunities=float(np.mean([r['policies'][name]['improving_probability'] for r in opportunities])) if opportunities else 0,
            improving_choices=sum(v['chosen_improves'] for v in values),
            invalid_choices=sum(v['chosen_rejected'] for v in values),
            noop_choices=sum(v['action']==0 for v in values))
    result = dict(scope='First-sweep baseline-state probes, not full trajectory evaluation',summary=summary,components=rows)
    write_json(args.run/'move_diagnostics.json',result)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
