"""
train.py
========
Train ONE placement policy on a SET of circuits (multi-task) with PPO or A2C.

    # GNN-PPO of the paper (run_experiments.py --suite final does this for 3 seeds)
    python multicircuit/train.py --run-dir multicircuit/runs/final/gcn_hints_s0 --encoder gcn         --train buck28 boost flyback stm32 stimulator anavi_flex anavi_infrared nucleo2usb                 nuco_v ilda_dac open_smartwatch         --eval anavi_light anavi_light_ctrl --timesteps 500000 --seed 0

    # A2C baseline of the paper: same network without message passing, trained with A2C
    ... --encoder mlp --algo a2c

    # fine-tune a trained model on a new circuit
    python multicircuit/train.py --run-dir multicircuit/runs/ft_new --train <circuit>         --init-model multicircuit/runs/final/gcn_hints_s0/final_model.zip --timesteps 50000

The J weights of the paper are set with the environment variable
PCB_J_WEIGHTS=multicircuit/results/rules/derived_weights_balanced.json (run_experiments.py
sets it automatically).

Outputs in --run-dir:
  config.json          all settings (hyper-parameters, weights, git-free)
  episodes.csv         every training episode: timestep, circuit, board scale, J terms
  eval_curve.csv       periodic deterministic evaluation on --eval circuits (scale 1)
  final_model.zip      model after the full budget (this is what gets reported)
  checkpoints/         intermediate models
  train_time.json      wall-clock, steps/s, hardware
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from stable_baselines3 import A2C, PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.utils import get_linear_fn, set_random_seed  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from multicircuit.core import DEFAULT_WEIGHTS  # noqa: E402
from multicircuit.env import MAX_NODES, MultiCircuitPlacementEnv  # noqa: E402
from multicircuit.evaluate import make_eval_env, rollout  # noqa: E402
from multicircuit.policy import PointerPlacementPolicy  # noqa: E402

PPO_DEFAULTS = dict(
    n_steps=256,            # per environment  → 256 × n_envs transitions per update
    batch_size=256,
    n_epochs=4,
    gamma=1.0,              # finite horizon; return == −5·J(final) exactly
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    target_kl=0.05,
)
LR_START, LR_END = 3e-4, 3e-5
# A2C baseline (reviewer comparison): same network, rollout length per update
# 8 envs x 32 = 256 transitions (PPO: 2048), one gradient step per rollout,
# Adam + same LR schedule, advantage normalisation as in PPO.
A2C_DEFAULTS = dict(
    n_steps=32,
    gamma=1.0,
    gae_lambda=0.95,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    use_rms_prop=False,
    normalize_advantage=True,
)


def make_env(train, seed, cand_mode, reward_mode, board_aug, weights):
    def _f():
        return MultiCircuitPlacementEnv(train, cand_mode=cand_mode, reward_mode=reward_mode,
                                        board_aug=board_aug, weights=weights, seed=seed)
    return _f


class LogCallback(BaseCallback):
    def __init__(self, run_dir: Path, eval_circuits, eval_every, cand_mode, weights,
                 ckpt_every, total):
        super().__init__()
        self.run_dir = run_dir
        self.eval_circuits = eval_circuits
        self.eval_every = eval_every
        self.ckpt_every = ckpt_every
        self.total = total
        self.next_eval = 0
        self.next_ckpt = ckpt_every
        self.cand_mode = cand_mode
        self.weights = weights
        self.t0 = time.time()
        self.ep_f = (run_dir / "episodes.csv").open("w", newline="", encoding="utf-8")
        self.ep_w = None
        self.ev_f = (run_dir / "eval_curve.csv").open("w", newline="", encoding="utf-8")
        self.ev_w = csv.writer(self.ev_f)
        self.ev_w.writerow(["timesteps", "wall_s", "circuit", "J", "c_wl", "c_loop",
                            "c_cross", "c_therm", "c_io", "loop_hull_mm2", "pad_ratsnest_mm"])
        self.eval_envs = {}
        self.recent = []
        self.offset = 0

    def _on_training_start(self) -> None:
        # fine-tuning continues the loaded model's counter (reset_num_timesteps=False);
        # log / evaluate relative to the start of THIS run
        self.offset = self.num_timesteps

    @property
    def steps(self) -> int:
        return self.num_timesteps - self.offset

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "terms" not in info:
                continue
            t = info["terms"]
            row = {"timesteps": self.steps, "wall_s": round(time.time() - self.t0, 1),
                   "circuit": info["circuit"], "sx": info["scale"][0], "sy": info["scale"][1],
                   "ep_return": round(info["ep_return"], 4)}
            row.update({k: round(float(v), 5) for k, v in t.items()})
            if self.ep_w is None:
                self.ep_w = csv.DictWriter(self.ep_f, fieldnames=list(row))
                self.ep_w.writeheader()
            self.ep_w.writerow(row)
            self.recent.append((info["circuit"], t["J"]))
        if self.steps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.eval_every
        if self.ckpt_every and self.steps >= self.next_ckpt:
            (self.run_dir / "checkpoints").mkdir(exist_ok=True)
            self.model.save(str(self.run_dir / "checkpoints" / f"model_{self.steps}.zip"))
            self.next_ckpt += self.ckpt_every
        return True

    def _evaluate(self):
        pol = self.model.policy
        was_training = pol.training
        pol.set_training_mode(False)
        msg = []
        for c in self.eval_circuits:
            if c not in self.eval_envs:
                self.eval_envs[c] = make_eval_env(c, cand_mode=self.cand_mode,
                                                  max_nodes=pol.observation_space["node_x"].shape[0],
                                                  weights=self.weights)
            t, _, _ = rollout(pol, self.eval_envs[c], c, deterministic=True, seed=0)
            self.ev_w.writerow([self.steps, round(time.time() - self.t0, 1), c,
                                round(t["J"], 5), *(round(t[k], 5) for k in
                                ["c_wl", "c_loop", "c_cross", "c_therm", "c_io",
                                 "loop_hull_mm2", "pad_ratsnest_mm"])])
            msg.append(f"{c}={t['J']:.3f}")
        pol.set_training_mode(was_training)
        self.ev_f.flush()
        self.ep_f.flush()
        el = time.time() - self.t0
        fps = self.steps / max(el, 1e-6)
        recent = {}
        for c, j in self.recent[-400:]:
            recent.setdefault(c, []).append(j)
        rec = " ".join(f"{c}:{np.mean(v):.3f}" for c, v in sorted(recent.items()))
        print(f"[train] {self.steps:>9,}/{self.total:,}  {el/60:6.1f} min  {fps:5.0f} sps  "
              f"eval J: {' '.join(msg)}  | train J (recent): {rec}", flush=True)

    def _on_training_end(self):
        self._evaluate()
        self.ep_f.close()
        self.ev_f.close()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--eval", nargs="*", default=None, help="default: = --train")
    ap.add_argument("--encoder", choices=["gcn", "mlp"], default="gcn")
    ap.add_argument("--algo", choices=["ppo", "a2c"], default="ppo")
    ap.add_argument("--cand-mode", choices=["heuristic", "random"], default="heuristic")
    ap.add_argument("--reward-mode", choices=["shaped", "terminal"], default="shaped")
    ap.add_argument("--no-aug", action="store_true", help="disable board-size augmentation")
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--ckpt-every", type=int, default=250_000)
    ap.add_argument("--init-model", type=str, default=None, help="fine-tune from this model")
    ap.add_argument("--lr", type=float, default=None, help="constant LR (default: linear 3e-4→3e-5)")
    ap.add_argument("--weights", type=str, default=None,
                    help='JSON overriding objective weights, e.g. \'{"loop": 2.0}\'')
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dummy-vec", action="store_true", help="single-process envs (debug)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    a.run_dir.mkdir(parents=True, exist_ok=True)
    eval_c = a.eval if a.eval else list(a.train)
    weights = dict(DEFAULT_WEIGHTS)
    if a.weights:
        weights.update(json.loads(a.weights))
    board_aug = None if a.no_aug else (0.9, 1.25)
    set_random_seed(a.seed)

    fns = [make_env(a.train, a.seed * 100 + k, a.cand_mode, a.reward_mode, board_aug, weights)
           for k in range(a.n_envs)]
    venv = DummyVecEnv(fns) if (a.dummy_vec or a.n_envs == 1) else SubprocVecEnv(fns, start_method="spawn")
    lr = a.lr if a.lr else get_linear_fn(LR_START, LR_END, 1.0)

    if a.init_model:
        model = PPO.load(a.init_model, env=venv, device=a.device,
                         custom_objects={"learning_rate": a.lr or 1e-4})
        model.set_random_seed(a.seed)
    elif a.algo == "a2c":
        model = A2C(PointerPlacementPolicy, venv, learning_rate=lr, seed=a.seed, device=a.device,
                    policy_kwargs=dict(encoder=a.encoder), verbose=0, **A2C_DEFAULTS)
    else:
        model = PPO(PointerPlacementPolicy, venv, learning_rate=lr, seed=a.seed, device=a.device,
                    policy_kwargs=dict(encoder=a.encoder), verbose=0, **PPO_DEFAULTS)

    cfg = vars(a).copy()
    cfg.update(run_dir=str(a.run_dir), eval=eval_c, weights=weights, board_aug=board_aug,
               ppo=(A2C_DEFAULTS if a.algo == "a2c" else PPO_DEFAULTS), lr_schedule=(a.lr or f"linear {LR_START}->{LR_END}"),
               max_nodes=MAX_NODES, params=sum(p.numel() for p in model.policy.parameters()),
               encoder=model.policy._encoder_kind)
    (a.run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(f"[train] {a.run_dir}  encoder={cfg['encoder']}  train={a.train}  eval={eval_c}  "
          f"steps={a.timesteps:,}  params={cfg['params']:,}  device={a.device}", flush=True)

    cb = LogCallback(a.run_dir, eval_c, a.eval_every, a.cand_mode, weights, a.ckpt_every, a.timesteps)
    t0 = time.time()
    model.learn(total_timesteps=a.timesteps, callback=cb, reset_num_timesteps=not a.init_model)
    wall = time.time() - t0
    model.save(str(a.run_dir / "final_model.zip"))
    hw = {
        "wall_s": round(wall, 1), "timesteps": a.timesteps,
        "steps_per_s": round(a.timesteps / max(wall, 1e-6), 1), "n_envs": a.n_envs,
        "cpu": platform.processor(), "cpu_count": os.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": a.device, "torch": torch.__version__, "python": platform.python_version(),
    }
    (a.run_dir / "train_time.json").write_text(json.dumps(hw, indent=2))
    print(f"[train] done in {wall/60:.1f} min -> {a.run_dir/'final_model.zip'}", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
