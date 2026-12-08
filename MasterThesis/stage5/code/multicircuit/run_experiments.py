"""
run_experiments.py
==================
Experiments of the paper.  Every run is skipped if its output already exists, so the script
can be interrupted and resumed.  Run from stage5/code:

    python multicircuit/run_experiments.py --suite gnn_ppo   --seeds 0 1 2 --timesteps 500000
    python multicircuit/run_experiments.py --suite a2c       --seeds 0 1 2 --timesteps 500000
    python multicircuit/run_experiments.py --suite baselines --seeds 0 1 2
    python multicircuit/final_report.py                      # tables + figures

Suites
------
gnn_ppo    GNN-PPO: GCN encoder + candidate features, trained with PPO on the 11 training
           boards, evaluated on all 17 boards (single layout and best of 32).
a2c        A2C baseline: the same actor-critic network without message passing between
           components (identity adjacency), trained with A2C with the same budget.
baselines  Designer layouts, random placement and simulated annealing (best layout after 1k,
           5k and 20k evaluations).

All methods use the same boards, hard constraints and objective J, whose weights were derived
from designer layouts (results/rules/derived_weights_balanced.json).

Outputs: runs/final/<run>/ (models, logs) and results/final/*.jsonl (one row per
method/board/seed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs" / "final"
RESULTS = HERE / "results" / "final"
J_WEIGHTS = HERE / "results" / "rules" / "derived_weights_balanced.json"


def data_split():
    """11 training, 2 validation and 4 test boards; the test boards are never trained on."""
    from multicircuit.circuits import OPEN_SPLIT
    train = ["buck28", "boost", "flyback", "stm32", "stimulator"] + OPEN_SPLIT["train"]
    val = OPEN_SPLIT["validate"]
    test = ["buck12"] + OPEN_SPLIT["test"]
    return train, val, test


def train_run(run_dir: Path, train, eval_c, encoder="gcn", seed=0, timesteps=500_000,
              extra: list[str] | None = None, n_envs=8):
    if (run_dir / "final_model.zip").exists():
        print(f"[skip] {run_dir} (already trained)")
        return
    from multicircuit import train as T
    argv = ["--run-dir", str(run_dir), "--train", *train, "--eval", *eval_c,
            "--encoder", encoder, "--seed", str(seed), "--timesteps", str(timesteps),
            "--n-envs", str(n_envs)] + (extra or [])
    T.main(argv)


def eval_run(run_dir: Path, method: str, circuits, out: Path, seed: int, meta: dict, samples=32):
    """Single deterministic layout and best of `samples` sampled layouts per board."""
    marker = run_dir / f"evaluated_{out.stem}.flag"
    if marker.exists():
        print(f"[skip] eval {run_dir}")
        return
    import torch
    from stable_baselines3 import A2C, PPO
    from multicircuit.evaluate import evaluate_policy, save_rows

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    algo = json.loads((run_dir / "config.json").read_text()).get("algo", "ppo")
    model = (A2C if algo == "a2c" else PPO).load(str(run_dir / "final_model.zip"), device=dev)
    tt = json.loads((run_dir / "train_time.json").read_text())
    for c in circuits:
        m = dict(meta, held_out=c not in meta.get("train", []), train_wall_s=tt["wall_s"],
                 run_dir=str(run_dir.relative_to(HERE)))
        rows = evaluate_policy(model, c, method, n_samples=samples, seed=seed, extra=m)
        save_rows(rows, out)
        print("[eval] " + "  ".join(f"{r['method']}/{c} J={r['J']:.3f}" for r in rows), flush=True)
    marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def suite_gnn_ppo(seeds, ts):
    train, val, test = data_split()
    for s in seeds:
        rd = RUNS / f"gcn_hints_s{s}"
        train_run(rd, train, val, "gcn", s, ts)
        eval_run(rd, "GNN-PPO", val + test + train, RESULTS / "final.jsonl", s,
                 {"suite": "final", "train": train, "validate": val, "test": test,
                  "encoder": "gcn", "hints": True})


def suite_a2c(seeds, ts):
    train, val, test = data_split()
    for s in seeds:
        rd = RUNS / f"a2c_mlp_hints_s{s}"
        train_run(rd, train, val, "mlp", s, ts, extra=["--algo", "a2c"])
        eval_run(rd, "A2C", val + test + train, RESULTS / "a2c.jsonl", s,
                 {"suite": "final", "train": train, "validate": val, "test": test,
                  "encoder": "mlp", "hints": True, "algo": "a2c"})


def suite_baselines(seeds):
    from multicircuit import baselines as B
    train, val, test = data_split()
    out = RESULTS / "baselines.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["circuit"], r["method"].split("-")[0], r["seed"]))
    for c in val + test + train:
        if (c, "Human", 0) not in done:
            B.main(["--circuits", c, "--seeds", "0", "--out", str(out), "--methods", "human"])
        todo = [s for s in seeds if (c, "SA", s) not in done]
        if todo:
            B.main(["--circuits", c, "--seeds", *map(str, todo), "--out", str(out),
                    "--methods", "sa", "random"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True, choices=["gnn_ppo", "a2c", "baselines"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--timesteps", type=int, default=500_000)
    a = ap.parse_args()
    os.environ["PCB_J_WEIGHTS"] = str(J_WEIGHTS)        # before any import of multicircuit.core
    os.environ["PCB_NO_HINTS"] = ""
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.suite == "gnn_ppo":
        suite_gnn_ppo(a.seeds, a.timesteps)
    elif a.suite == "a2c":
        suite_a2c(a.seeds, a.timesteps)
    else:
        suite_baselines(a.seeds)
    print(f"[run_experiments] {a.suite} finished in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
