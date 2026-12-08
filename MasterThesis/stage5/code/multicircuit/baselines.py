"""
baselines.py
============
Non-learning baselines evaluated on EXACTLY the same problem as the RL agents
(same CircuitInstance, same hard constraints, same objective J):

  human   : the designer's placement from the source KiCad file, scored as-is
            (constraint violations are reported, not repaired).
  greedy  : always take the best candidate of the heuristic look-ahead score
            (= RL action 0).  Shows what the learned policy adds on top of the
            candidate heuristic.
  random  : uniformly random legal candidate at each step.
  sa      : simulated annealing on J, initialised from the greedy layout.
            Moves: relocate one part (uniform legal position, or one of the
            32 best-scored positions), rotate in place, swap two parts.
            Geometric cooling, T0 from the initial uphill-move statistics.
            Best-so-far J is logged at every budget in SA_BUDGETS so one run
            yields the whole quality-vs-evaluations (anytime) curve.

    python multicircuit/baselines.py --circuits buck12 boost --seeds 0 1 2 \
        --out results/baselines.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from multicircuit.circuits import load_circuit  # noqa: E402
from multicircuit.core import (Layout, build_instance, candidates,  # noqa: E402
                               legal_positions, score_positions)
from multicircuit.evaluate import _row, save_rows  # noqa: E402

SA_BUDGETS = (1_000, 5_000, 20_000)


def get_instance(name: str):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_instance(load_circuit(name))


def construct(inst, policy: str, rng: np.random.Generator) -> Layout:
    L = Layout(inst)
    for i in inst.movable:
        i = int(i)
        cs = candidates(L, i, mode="heuristic", rng=rng)
        if cs is None or len(cs) == 0:
            L.failed[i] = True
            continue
        a = 0 if policy == "greedy" else int(rng.integers(len(cs)))
        L.place(i, float(cs.x[a]), float(cs.y[a]), int(cs.rot[a]))
    return L


def run_human(inst):
    L = Layout(inst)
    L.set_from_dict(inst.human)
    t = L.terms()
    v = L.violations()
    t.update({f"viol_{k}": v[k] for k in v})
    return t, L.as_dict()


# ── simulated annealing ─────────────────────────────────────────────────────

def _relocate(L: Layout, i: int, rng) -> bool:
    old = (L.pos[i, 0], L.pos[i, 1], L.rot[i])
    L.remove(i)
    res = legal_positions(L, i)
    if res is None or len(res[0]) == 0:
        L.place(i, *old)
        return False
    x, y, rot, rects = res
    if rng.random() < 0.5:
        k = int(rng.integers(len(x)))
    else:
        cs = score_positions(L, i, x, y, rot, rects)
        top = np.argsort(-cs.score)[:32]
        k = int(rng.choice(top))
    L.place(i, float(x[k]), float(y[k]), int(rot[k]))
    return True


def _rotate(L: Layout, i: int, rng) -> bool:
    if L.inst.is_conn[i]:
        return False
    old = (L.pos[i, 0], L.pos[i, 1], int(L.rot[i]))
    cx = (L.rects[i, 0] + L.rects[i, 2]) / 2
    cy = (L.rects[i, 1] + L.rects[i, 3]) / 2
    L.remove(i)
    for r in rng.permutation([0, 90, 180, 270]):
        if r == old[2]:
            continue
        _, _, xo, yo = L.inst.rotated_dims(i, int(r))
        x, y = cx - xo, cy - yo
        if L.rect_legal(i, L.rect_of(i, x, y, int(r))) and L.free_mask(L.rect_of(i, x, y, int(r))[None])[0]:
            L.place(i, x, y, int(r))
            return True
    L.place(i, *old)
    return False


def _swap(L: Layout, i: int, j: int) -> bool:
    if L.inst.is_conn[i] != L.inst.is_conn[j]:
        return False
    oi = (L.pos[i, 0], L.pos[i, 1], int(L.rot[i]))
    oj = (L.pos[j, 0], L.pos[j, 1], int(L.rot[j]))
    ci = ((L.rects[i, 0] + L.rects[i, 2]) / 2, (L.rects[i, 1] + L.rects[i, 3]) / 2)
    cj = ((L.rects[j, 0] + L.rects[j, 2]) / 2, (L.rects[j, 1] + L.rects[j, 3]) / 2)
    L.remove(i)
    L.remove(j)
    _, _, xo, yo = L.inst.rotated_dims(i, oj[2])
    pi = (cj[0] - xo, cj[1] - yo, oj[2])
    _, _, xo, yo = L.inst.rotated_dims(j, oi[2])
    pj = (ci[0] - xo, ci[1] - yo, oi[2])
    ri = L.rect_of(i, *pi)
    if L.rect_legal(i, ri) and L.free_mask(ri[None])[0]:
        L.place(i, *pi)
        rj = L.rect_of(j, *pj)
        if L.rect_legal(j, rj) and L.free_mask(rj[None])[0]:
            L.place(j, *pj)
            return True
        L.remove(i)
    L.place(i, *oi)
    L.place(j, *oj)
    return False


def run_sa(inst, seed: int, budgets=SA_BUDGETS, log_every: int = 0,
           init: dict | None = None, t0_scale: float = 1.0):
    """SA on J.  ``init`` = placement dict to start from (e.g. a GNN-PPO
    layout → "GNN-PPO + SA" hybrid); default = greedy construction."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    if init is not None:
        L = Layout(inst)
        L.set_from_dict(init)
    else:
        L = construct(inst, "greedy", rng)
    cur = L.terms()["J"]
    best, best_layout = cur, L.copy()
    mov = inst.movable                      # fixed parts (holes, fiducials) never move
    N = len(mov)
    n_max = max(budgets)

    def propose():
        u = rng.random()
        if u < 0.6:
            return _relocate(L, int(mov[rng.integers(N)]), rng)
        if u < 0.8:
            return _rotate(L, int(mov[rng.integers(N)]), rng)
        i, j = rng.choice(mov, 2, replace=False)
        return _swap(L, int(i), int(j))

    # temperature from 30 probe moves (accept-all random walk, then restore)
    probe = L.copy()
    ups = []
    for _ in range(30):
        snap = L.copy()
        if propose():
            d = L.terms()["J"] - cur
            if d > 0:
                ups.append(d)
        L = snap
    L = probe
    T0 = t0_scale * (np.mean(ups) if ups else 0.05) / -math.log(0.8)
    T1 = T0 / 1000.0

    results = {}
    accepted = 0
    for k in range(1, n_max + 1):
        T = T0 * (T1 / T0) ** (k / n_max)
        snap = L.copy()
        if propose():
            new = L.terms()["J"]
            if new <= cur or rng.random() < math.exp(-(new - cur) / max(T, 1e-12)):
                cur = new
                accepted += 1
                if new < best:
                    best, best_layout = new, L.copy()
            else:
                L = snap
        else:
            L = snap
        if k in budgets:
            results[k] = (best_layout.copy(), time.time() - t0, accepted / k)
        if log_every and k % log_every == 0:
            print(f"[sa] {inst.name} seed={seed} {k}/{n_max} J={cur:.4f} best={best:.4f} T={T:.2e}",
                  flush=True)
    return results


def sa_label(b: int, prefix: str = "SA") -> str:
    return f"{prefix}-{b // 1000}k" if b % 1000 == 0 else f"{prefix}-{b}"


# ── CLI ─────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuits", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--methods", nargs="+", default=["human", "greedy", "random", "sa"])
    ap.add_argument("--sa-budgets", nargs="+", type=int, default=list(SA_BUDGETS))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for c in a.circuits:
        inst = get_instance(c)
        if "human" in a.methods and inst.human:
            t, p = run_human(inst)
            save_rows([_row("Human", c, t, p, 0.0, 0, {"source": load_circuit(c).get("human_source")})], a.out)
        if "greedy" in a.methods:
            t0 = time.time()
            L = construct(inst, "greedy", np.random.default_rng(0))
            save_rows([_row("Greedy", c, L.terms(), L.as_dict(), time.time() - t0, 0, None)], a.out)
        for s in a.seeds:
            if "random" in a.methods:
                t0 = time.time()
                L = construct(inst, "random", np.random.default_rng(s))
                save_rows([_row("Random", c, L.terms(), L.as_dict(), time.time() - t0, s, None)], a.out)
            if "sa" in a.methods:
                res = run_sa(inst, s, budgets=tuple(a.sa_budgets))
                rows = []
                for b, (Lb, dt, acc) in sorted(res.items()):
                    rows.append(_row(sa_label(b), c, Lb.terms(), Lb.as_dict(), dt, s,
                                     {"evaluations": b, "acceptance": round(acc, 3)}))
                save_rows(rows, a.out)
                print(f"[baselines] {c} seed {s}: " + "  ".join(
                    f"{r['method']} J={r['J']:.3f} ({r['inference_s']:.0f}s)" for r in rows), flush=True)
        print(f"[baselines] {c} done", flush=True)


if __name__ == "__main__":
    main()
