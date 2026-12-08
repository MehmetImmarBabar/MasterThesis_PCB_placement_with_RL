"""
evaluate.py
===========
Roll out a trained policy on one circuit and return a result record that has
exactly the same format as the baselines (baselines.py), so every method is
analysed by the same code.

Reported policies (reviewer 4.4 - what does the table show?)
  * "<method>"      : ONE deterministic (arg-max) episode of the FINAL model.
  * "<method>@k"    : best of k stochastic episodes of the same final model
                      (k = 32 by default; total wall time is reported).
No checkpoint is selected on the test circuits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from multicircuit.env import MultiCircuitPlacementEnv  # noqa: E402


def make_eval_env(circuit: str, cand_mode="heuristic", max_nodes=None, weights=None):
    kw = {} if max_nodes is None else {"max_nodes": max_nodes}
    return MultiCircuitPlacementEnv([circuit], cand_mode=cand_mode, board_aug=None,
                                    weights=weights, **kw)


def _obs_to_tensor(obs, device):
    return {k: torch.as_tensor(v, device=device).unsqueeze(0) for k, v in obs.items()}


@torch.no_grad()
def rollout(policy, env: MultiCircuitPlacementEnv, circuit: str, deterministic=True,
            scale=(1.0, 1.0), seed=None, gen=None):
    """One episode. Returns (terms, placement, seconds)."""
    t0 = time.time()
    obs, _ = env.reset(seed=seed, options={"circuit": circuit, "scale": scale})
    done = False
    info = {}
    device = policy.device
    while not done:
        o = _obs_to_tensor(obs, device)
        logits, _ = policy.net(policy.extract_features(o))
        if deterministic:
            a = int(torch.argmax(logits, dim=-1).item())
        else:
            probs = torch.softmax(logits, dim=-1)
            a = int(torch.multinomial(probs, 1, generator=gen).item())
        obs, _, done, _, info = env.step(a)
    return info["terms"], info["placement"], time.time() - t0


def evaluate_policy(model, circuit: str, method: str, n_samples: int = 32, seed: int = 0,
                    cand_mode: str = "heuristic", extra: dict | None = None) -> list[dict]:
    policy = model.policy
    policy.set_training_mode(False)
    env = make_eval_env(circuit, cand_mode=cand_mode,
                        max_nodes=policy.observation_space["node_x"].shape[0])
    rows = []
    terms, placement, dt = rollout(policy, env, circuit, deterministic=True, seed=seed)
    rows.append(_row(method, circuit, terms, placement, dt, seed, extra, policy_kind="greedy-argmax"))
    if n_samples > 0:
        gen = torch.Generator(device=policy.device)
        gen.manual_seed(seed)
        best, t_tot = None, 0.0
        for k in range(n_samples):
            t, p, dt = rollout(policy, env, circuit, deterministic=False, seed=seed * 1000 + k, gen=gen)
            t_tot += dt
            if best is None or t["J"] < best[0]["J"]:
                best = (t, p)
        rows.append(_row(f"{method}@{n_samples}", circuit, best[0], best[1], t_tot, seed, extra,
                         policy_kind=f"best-of-{n_samples}"))
    return rows


def _row(method, circuit, terms, placement, seconds, seed, extra, policy_kind=""):
    r = {"method": method, "circuit": circuit, "seed": seed, "policy": policy_kind,
         "inference_s": round(float(seconds), 4)}
    r.update({k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
              for k, v in terms.items()})
    if extra:
        r.update(extra)
    r["placement"] = placement
    return r


def save_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    from stable_baselines3 import PPO
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--circuits", nargs="+", required=True)
    ap.add_argument("--method", default="model")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    m = PPO.load(a.model, device=a.device)
    for c in a.circuits:
        save_rows(evaluate_policy(m, c, a.method, a.samples), a.out)
