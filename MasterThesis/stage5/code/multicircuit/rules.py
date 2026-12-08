"""
rules.py
========
Derive placement rules from expert (human) layouts.

Candidate rules are measurable features of a layout (lower = better in the
feature's own direction).  For every expert board we generate a pool of
alternative layouts (greedy, random, SA under the current J) and compute, per
feature, the expert's WIN RATE = fraction of pool layouts that are worse than
the expert on that feature.  A rule that designers really follow has a high
win rate on most boards.

    python multicircuit/rules.py pool       # -> results/rules/pool.pkl (layout features)
    python multicircuit/rules.py report     # win-rate table per feature x board
"""

from __future__ import annotations

import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from multicircuit.circuits import OPEN_SPLIT, load_circuit  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "rules"
FIT_BOARDS = ["stm32", "stimulator"] + OPEN_SPLIT["train"] + OPEN_SPLIT["validate"]
CHECK_BOARDS = OPEN_SPLIT["test"] + ["buck12"]
NON_RECT = {"nucleo2usb", "open_smartwatch"}       # outline != rectangle (caveat)


# ── candidate features ───────────────────────────────────────────────────────

def _fp_names(inst):
    comps = load_circuit(inst.name)["component_data"]["components"]
    return [comps[r].get("footprint", "") for r in inst.refs]


def features(L, fp_names=None) -> dict:
    """All candidate rule features of layout L (lower is better)."""
    from multicircuit.core import _hull_area
    inst = L.inst
    t = L.terms()
    f = {k: t[f"c_{k}"] for k in ("wl", "cross", "therm", "io")}
    xy = L.pad_xy()
    placed = L.placed
    mov = np.array([i for i in inst.movable if placed[i]], dtype=np.int64)

    # loops: hull ratio (current), sqrt form, decoupling pin distance
    lo, lo_s, dec, lo_sw, lo_ot = [], [], [], [], []
    for g, name in enumerate(inst.loop_names):
        members = [i for i in range(inst.n) if g in inst.comp_loops[i]]
        if name.startswith("DECAP_") and len(members) == 2:
            ic, cap = sorted(members, key=lambda i: -inst.n_pads[i])
            cp = np.where((inst.pad_comp == cap) & (inst.pad_net >= 0))[0]
            best = None
            for p in cp:
                ip = np.where((inst.pad_comp == ic) & (inst.pad_net == inst.pad_net[p]))[0]
                if len(ip):
                    d = float(np.min(np.hypot(*(xy[ip] - xy[p]).T)))
                    best = d if best is None else min(best, d)
            if best is not None:
                dec.append(best / inst.L_ref)
            continue
        gp = inst.loop_groups[g]
        a = _hull_area(xy[gp]) if len(gp) >= 3 else 0.0
        lo.append(a / inst.loop_A[g])
        lo_s.append(math.sqrt(a / inst.loop_A[g]))
        (lo_sw if name.upper().startswith("SW") else lo_ot).append(a / inst.loop_A[g])
    f["loop_area"] = float(np.mean(lo)) if lo else 0.0
    f["loop_sw"] = float(np.mean(lo_sw)) if lo_sw else 0.0       # power-switching loops
    f["loop_other"] = float(np.mean(lo_ot)) if lo_ot else 0.0    # crystal / USB / RF / ...
    f["loop_sqrt"] = float(np.mean(lo_s)) if lo_s else 0.0
    f["decap_pin"] = float(np.mean(dec)) if dec else 0.0

    r = L.rects
    cx, cy = (r[:, 0] + r[:, 2]) / 2, (r[:, 1] + r[:, 3]) / 2
    # alignment: movable part shares a centre or edge line with another part (0.25 mm)
    if len(mov) >= 2:
        P = np.where(placed)[0]
        keys = [cx, cy, r[:, 0], r[:, 1], r[:, 2], r[:, 3]]
        aligned = 0
        for i in mov:
            ok = False
            for k in keys:
                d = np.abs(k[P] - k[i])
                d[P == i] = 9e9
                if d.min() < 0.25:
                    ok = True
                    break
            aligned += ok
        f["misalign"] = 1.0 - aligned / len(mov)
    else:
        f["misalign"] = 0.0

    # rotation consistency of same-footprint groups (2-pad parts: mod 180)
    if fp_names is not None:
        groups = defaultdict(list)
        for i in mov:
            groups[fp_names[i]].append(i)
        shares, wts = [], []
        for fp, ii in groups.items():
            if len(ii) < 2:
                continue
            mod = 180 if inst.n_pads[ii[0]] <= 2 else 360
            c = Counter(int(L.rot[i]) % mod for i in ii)
            shares.append(c.most_common(1)[0][1] / len(ii))
            wts.append(len(ii))
        f["rot_mixed"] = 1.0 - float(np.average(shares, weights=wts)) if shares else 0.0

    # routing congestion (RUDY): peak (top 5 %) / mean demand on a 1 mm grid
    W, H = inst.board_w, inst.board_h
    gx, gy = max(int(W), 1), max(int(H), 1)
    dem = np.zeros((gy, gx))
    for pads in inst.net_pads:
        pads = pads[placed[inst.pad_comp[pads]]]
        if len(pads) < 2:
            continue
        p = xy[pads]
        x0, y0 = np.clip(p.min(0), 0, [W, H])
        x1, y1 = np.clip(p.max(0), 0, [W, H])
        w, h = max(x1 - x0, 0.5), max(y1 - y0, 0.5)
        dem[int(y0):int(y1) + 1, int(x0):int(x1) + 1] += (w + h) / (w * h)
    m = dem.mean()
    f["congestion"] = float(np.mean(np.sort(dem.ravel())[-max(dem.size // 20, 1):]) / m) if m > 0 else 0.0

    # uneven use of the board: CV of courtyard area over a 4x4 grid
    occ = np.zeros((4, 4))
    for i in np.where(placed)[0]:
        bx = min(int(cx[i] / W * 4), 3)
        by = min(int(cy[i] / H * 4), 3)
        occ[by, bx] += (r[i, 2] - r[i, 0]) * (r[i, 3] - r[i, 1])
    f["density_cv"] = float(occ.std() / occ.mean()) if occ.mean() > 0 else 0.0

    # compactness: bounding box of movable parts / board area
    if len(mov):
        f["bbox_frac"] = float((r[mov, 2].max() - r[mov, 0].min()) * (r[mov, 3].max() - r[mov, 1].min()) / (W * H))
    f["J"] = t["J"]
    f["failed"] = float(L.failed.sum())
    return f


# ── pool of alternative layouts ──────────────────────────────────────────────

def _board_pool(name, seeds=(0, 1, 2)):
    from multicircuit.baselines import construct, get_instance, run_sa
    from multicircuit.core import Layout
    inst = get_instance(name)
    fp = _fp_names(inst)
    H = Layout(inst)
    H.set_from_dict(inst.human)
    rows = [("human", features(H, fp))]
    rows.append(("greedy", features(construct(inst, "greedy", np.random.default_rng(0)), fp)))
    for s in range(6):
        rows.append((f"random{s}", features(construct(inst, "random", np.random.default_rng(100 + s)), fp)))
    for s in seeds:
        for b, (Lb, _, _) in run_sa(inst, s, budgets=(1000, 5000)).items():
            rows.append((f"SA{b // 1000}k_s{s}", features(Lb, fp)))
    return name, rows


def build_pool(boards, fname="pool.pkl"):
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(min(len(boards), 6)) as pool:
        res = dict(pool.map(_board_pool, boards))
    (OUT / fname).write_bytes(pickle.dumps(res))
    print(f"[rules] pool for {len(res)} boards in {time.time() - t0:.0f}s -> {OUT / fname}")


def loophole_check(fname="pool_newJ.pkl"):
    """Round 2: alternatives generated by greedy / SA UNDER THE NEW J.  If the
    new J had a loophole, SA would find layouts that beat the experts easily."""
    import json
    w = json.loads((OUT / "derived_weights.json").read_text())["calibrated_weights"]
    wv = {"wl": w["wl"], "cross": w["cross"], "loop_sw": w["loop_sw"], "loop_other": 0.0,
          "decap_pin": w["decap"], "density_cv": w["density"], "therm": w["therm"], "io": w["io"]}
    wv = np.array([wv[k] for k in FIT_FEATS])
    dflt = np.array([DEFAULT_W[k] for k in FIT_FEATS])
    r1 = pickle.loads((OUT / "pool.pkl").read_bytes())
    r2 = pickle.loads((OUT / fname).read_bytes())
    boards = [b for b in FIT_BOARDS + CHECK_BOARDS if b in r2]
    m1, m2 = _mats(r1, boards), _mats(r2, boards)
    print(f"{'board':<17}{'old J vs old SA':>16}{'new J vs old SA':>16}{'new J vs NEW SA':>16}"
          f"   best NEW-SA layout vs expert (new J)")
    rows = []
    for b in boards:
        h, A2 = m2[b]
        s = A2 @ wv
        rows.append((_win(dflt, *m1[b]), _win(wv, *m1[b]), _win(wv, *m2[b])))
        print(f"{b:<17}{rows[-1][0]:>16.2f}{rows[-1][1]:>16.2f}{rows[-1][2]:>16.2f}"
              f"   {s.min():.3f} vs {h @ wv:.3f}")
    rows = np.array(rows)
    nf = sum(b in FIT_BOARDS for b in boards)
    print(f"{'mean fit':<17}" + "".join(f"{x:>16.2f}" for x in rows[:nf].mean(0)))
    print(f"{'mean check':<17}" + "".join(f"{x:>16.2f}" for x in rows[nf:].mean(0)))


def report():
    res = pickle.loads((OUT / "pool.pkl").read_bytes())
    feats = [k for k in res[next(iter(res))][0][1] if k not in ("failed",)]
    boards = [b for b in FIT_BOARDS + CHECK_BOARDS if b in res]
    print("expert win rate per feature (fraction of alternatives WORSE than the expert; "
          "1 = expert best, 0 = expert worst)\n")
    print(f"{'feature':<12}" + "".join(f"{b[:9]:>10}" for b in boards) + f"{'fit-mean':>10}{'fit>0.5':>8}")
    for k in feats:
        wr = []
        for b in boards:
            hum = res[b][0][1].get(k)
            alt = [f.get(k) for lab, f in res[b][1:] if f.get("failed", 0) == 0 and f.get(k) is not None]
            if not alt or hum is None or all(abs(a - hum) < 1e-9 for a in alt):
                wr.append(float("nan"))           # rule does not apply on this board
            else:                                  # ties count half
                wr.append(float(np.mean([(a > hum + 1e-9) + 0.5 * (abs(a - hum) <= 1e-9) for a in alt])))
        fit = [w for b, w in zip(boards, wr) if b in FIT_BOARDS and not np.isnan(w)]
        print(f"{k:<12}" + "".join(f"{w:>10.2f}" for w in wr) +
              f"{np.mean(fit):>10.2f}{sum(w > 0.5 for w in fit):>5}/{len(fit)}")


# ── weight fitting ───────────────────────────────────────────────────────────
FIT_FEATS = ["wl", "cross", "loop_sw", "loop_other", "decap_pin", "density_cv", "therm", "io"]
GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
DEFAULT_W = {"wl": 1.0, "cross": 0.2, "loop_sw": 1.0, "loop_other": 1.0, "decap_pin": 0.0,
             "density_cv": 0.0, "therm": 0.5, "io": 0.5}


def _mats(res, boards):
    """per board: (expert feature vector, alternative feature matrix)"""
    out = {}
    for b in boards:
        h = np.array([res[b][0][1].get(k, 0.0) for k in FIT_FEATS])
        A = np.array([[f.get(k, 0.0) for k in FIT_FEATS] for lab, f in res[b][1:]
                      if f.get("failed", 0) == 0])
        out[b] = (h, A)
    return out


def _win(w, h, A):
    s, sh = A @ w, h @ w
    return float(np.mean((s > sh + 1e-9) + 0.5 * (np.abs(s - sh) <= 1e-9)))


def _search(mats, boards):
    """grid search, w_wl = 1: maximise mean win rate, then worst board, then
    closeness to the default weights (fewer changes = simpler J)."""
    import itertools
    dflt = np.array([DEFAULT_W[k] for k in FIT_FEATS])
    Wm = np.array([(1.0,) + c for c in itertools.product(GRID, repeat=len(FIT_FEATS) - 1)])
    WR = []
    for b in boards:                                   # vectorised over all weight vectors
        h, A = mats[b]
        s, sh = A @ Wm.T, Wm @ h
        WR.append(np.mean((s > sh + 1e-9) + 0.5 * (np.abs(s - sh) <= 1e-9), axis=0))
    WR = np.array(WR)
    mean, worst = np.round(WR.mean(0), 4), np.round(WR.min(0), 4)
    dist = np.abs(Wm - dflt).sum(1)
    order = np.lexsort((dist, -worst, -mean))          # mean desc, worst desc, dist asc
    return Wm[order[0]]


def fit():
    import json
    res = pickle.loads((OUT / "pool.pkl").read_bytes())
    fitb = [b for b in FIT_BOARDS if b in res]
    mats = _mats(res, fitb + [b for b in CHECK_BOARDS if b in res])
    dflt = np.array([DEFAULT_W[k] for k in FIT_FEATS])
    t0 = time.time()
    w_all = _search(mats, fitb)
    print(f"[fit] weights on all {len(fitb)} fit boards ({time.time() - t0:.0f}s):")
    print("      " + "  ".join(f"{k}={v:g}" for k, v in zip(FIT_FEATS, w_all)))
    print(f"\n{'board':<17}{'default J':>10}{'new J':>8}{'new J (board left out)':>24}")
    lobo = {}
    for b in fitb:
        w_b = _search(mats, [x for x in fitb if x != b])
        lobo[b] = (_win(dflt, *mats[b]), _win(w_all, *mats[b]), _win(w_b, *mats[b]),
                   dict(zip(FIT_FEATS, w_b.tolist())))
        print(f"{b:<17}{lobo[b][0]:>10.2f}{lobo[b][1]:>8.2f}{lobo[b][2]:>24.2f}", flush=True)
    print(f"{'mean (fit)':<17}{np.mean([v[0] for v in lobo.values()]):>10.2f}"
          f"{np.mean([v[1] for v in lobo.values()]):>8.2f}{np.mean([v[2] for v in lobo.values()]):>24.2f}")
    print("\ncheck boards (never used for fitting):")
    chk = {}
    for b in CHECK_BOARDS:
        if b in mats:
            chk[b] = (_win(dflt, *mats[b]), _win(w_all, *mats[b]))
            print(f"{b:<17}{chk[b][0]:>10.2f}{chk[b][1]:>8.2f}")
    (OUT / "fit.json").write_text(json.dumps({
        "features": FIT_FEATS, "default": DEFAULT_W, "fitted": dict(zip(FIT_FEATS, w_all.tolist())),
        "lobo": lobo, "check": chk, "fit_boards": fitb}, indent=1))
    print(f"\n-> {OUT / 'fit.json'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "pool":
        build_pool(FIT_BOARDS + CHECK_BOARDS)
    elif cmd == "fit":
        fit()
    elif cmd == "pool_newJ":            # alternatives optimised under the NEW J
        import os
        os.environ["PCB_J_WEIGHTS"] = str(OUT / "derived_weights.json")
        build_pool(FIT_BOARDS + CHECK_BOARDS, "pool_newJ.pkl")
    elif cmd == "loophole":
        loophole_check()
    elif cmd == "pool_balanced":       # round 3: alternatives under the balanced J
        import os
        os.environ["PCB_J_WEIGHTS"] = str(OUT / "derived_weights_balanced.json")
        build_pool(FIT_BOARDS + CHECK_BOARDS, "pool_balanced.pkl")
    elif cmd == "nosacrifice":         # does SA under J improve EVERY rule vs the expert?
        fn = sys.argv[2] if len(sys.argv) > 2 else "pool_balanced.pkl"
        r = pickle.loads((OUT / fn).read_bytes())
        rules = ["wl", "cross", "loop_sw", "decap_pin", "density_cv"]
        print(f"best SA-5k layout vs expert, per rule: '+' SA better or equal, '-' SA worse ({fn})")
        print(f"{'board':<17}" + "".join(f"{k:>12}" for k in rules))
        cnt = {k: [0, 0] for k in rules}
        for b in FIT_BOARDS + CHECK_BOARDS:
            h = r[b][0][1]
            sa = [f for l, f in r[b][1:] if l.startswith("SA5k") and f["failed"] == 0]
            best = min(sa, key=lambda f: f["J"])
            cells = []
            for k in rules:
                if abs(h[k]) < 1e-12 and abs(best[k]) < 1e-12:
                    cells.append("n/a")
                    continue
                ok = best[k] <= h[k] + 1e-9
                cnt[k][0] += ok
                cnt[k][1] += 1
                cells.append(f"{'+' if ok else '-'} {best[k] / max(h[k], 1e-9):.2f}x")
            print(f"{b:<17}" + "".join(f"{c:>12}" for c in cells))
        print(f"{'SA better/equal':<17}" + "".join(f"{f'{a}/{n}':>12}" for a, n in cnt.values()))
    else:
        report()
