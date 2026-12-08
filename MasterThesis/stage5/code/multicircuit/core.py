"""
core.py
=======
Vectorised, circuit-agnostic placement core shared by EVERY method
(GNN-PPO, MLP-PPO, greedy, simulated annealing, human-layout scoring).

Everything that defines the optimisation problem lives here, so the methods
differ only in *how* they search, never in *what* they optimise:

  * CircuitInstance  – static, pre-computed description of one circuit on one
                       board (geometry, pads, nets, roles, graph).
  * Layout           – mutable placement state + legality + objective.
  * objective()      – the single normalised layout cost J (lower = better).
  * candidates()     – the legal-candidate generator (the RL action set).

Coordinate convention (identical to the original rl_env.py / pcb_export.py):
  origin = top-left corner of the board-outline bounding box, x right,
  y down, mm.  A component position is its footprint ORIGIN; the courtyard
  centre is origin + rotated(courtyard offset).  Rotations are KiCad
  orientations restricted to {0, 90, 180, 270}.

──────────────────────────────────────────────────────────────────────────────
OBJECTIVE  J = Σ_i  w_i · c_i      (all terms dimensionless, ≈ O(1))
──────────────────────────────────────────────────────────────────────────────
  c_wl     Weighted pad-level ratsnest.  For every non-ground net, the
           Euclidean minimum spanning tree over its PADS (what KiCad draws as
           the ratsnest).  Σ_n w_n·MST_n / (L_ref · Σ_n w_n·(k_n−1)),
           k_n = #pads in the net, w_n = 5 for power/switching nets, 1 else,
           L_ref = sqrt(Σ courtyard areas)  (size of a perfectly packed board).
           → "average ratsnest segment length in units of L_ref".
  c_loop   Hot-loop area.  Pads of the switching-loop components (schematic
           loop_group == "SW") that sit on nets shared by ≥2 loop components
           (ground included, because the loop closes through it).  Area of the
           convex hull of those pad centres, divided by Σ courtyard areas of
           the loop components.  The convex hull is the smallest polygon that
           contains any planar current path through those pads, i.e. an upper
           bound of the loop area on a single layer.
  c_cross  Ratsnest crossings / #ratsnest segments (segments that share a
           component are not counted as crossing).
  c_therm  Thermal crowding: for every (heat source h, other part o) pair,
           max(0, 1 − gap(h,o)/3 mm), summed and divided by #other parts.
           Heat sources = semiconductors (U/Q/D) and magnetics (L/T) of the
           switching loop, plus magnetics on a switching net.
  c_io     Power-flow coherence (0..1): 0.5·[input & output connectors share
           an edge → 1, adjacent edges → 0.5, opposite → 0]
           + 0.5·[fraction of input-side (output-side) parts that are closer
           to the output (input) connector than to their own].

HARD constraints (never violated – enforced by the candidate generator):
  * courtyards (+0.2 mm buffer from graph.py) do not overlap and keep
    ≥ 0.6 mm clearance (≥ 3 mm between two connectors),
  * non-connectors keep ≥ 0.5 mm from the board edge,
  * connectors sit flush on an edge (0.5 mm margin) facing outwards.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from multicircuit.graph import COURTYARD_CLEARANCE_MM, HIGH_POWER_NETS  # noqa: E402
from multicircuit.placement_rules import (  # noqa: E402
    BOARD_EDGE_CLEARANCE_DEFAULT_MM,
    BOARD_EDGE_CLEARANCE_MIN_MM,
    COMPONENT_MIN_GAP_MM,
    CONNECTOR_EDGE_ROTATION,
    CONNECTOR_EDGE_SNAP_MARGIN,
    CONNECTOR_SEPARATION_GAP_MM,
)

ROTATIONS = (0, 90, 180, 270)
EDGES = ("left", "right", "top", "bottom")

# ── objective weights (the ONLY place they are defined) ─────────────────────
DEFAULT_WEIGHTS: dict[str, float] = {
    "wl": 1.0,
    "loop": 1.0,
    "cross": 0.2,
    "therm": 0.5,
    "io": 0.5,
    # expert-derived rules (rules.py, log.md section 10); 0 = off (old J)
    "loop_sw": 0.0,     # hull/courtyard area of power-switching loops (name SW*) only
    "decap": 0.0,       # decoupling cap power pad -> nearest IC pin on that net / L_ref
    "density": 0.0,     # unevenness (CV) of part area over a 4x4 board grid
}
# An experiment can replace the weights for EVERY process (training workers,
# evaluation, baselines) by pointing PCB_J_WEIGHTS to a JSON file with a
# {"wl":..,"loop":..} dict or a rules.py output ("calibrated_weights").
if __import__("os").environ.get("PCB_J_WEIGHTS"):
    import json as _json
    _wf = _json.loads(Path(__import__("os").environ["PCB_J_WEIGHTS"]).read_text())
    DEFAULT_WEIGHTS.update(_wf.get("calibrated_weights", _wf))
THERMAL_GAP_MM = 3.0
POWER_NET_WEIGHT = 5.0
SIGNAL_NET_WEIGHT = 1.0
INFEASIBLE_PENALTY = 2.0      # added to J per component that could not be placed
RASTER_MM = 0.1               # occupancy-raster resolution for legality tests
RASTER_MAX_CELLS = 250_000

DEFAULT_GROUND_NETS = {"GND", "PGND", "AGND", "GND_PWR", "0V", "EARTH", "GNDPWR",
                       "/GND", "DGND", "SGND"}

# component classes from the reference designator prefix
_CLASS_BY_PREFIX = [
    ("TP", "mech"), ("FL", "magnetic"), ("TH", "resistor"),
    ("J", "connector"), ("P", "connector"), ("U", "ic"), ("Q", "transistor"),
    ("D", "diode"), ("L", "magnetic"), ("T", "magnetic"), ("C", "capacitor"),
    ("R", "resistor"), ("F", "mech"), ("H", "mech"),
]
NODE_CLASSES = ["connector", "ic", "transistor", "diode", "magnetic",
                "capacitor", "resistor", "mech", "other"]


def ref_class(ref: str) -> str:
    prefix = re.match(r"[A-Za-z]+", ref or "")
    p = prefix.group(0).upper() if prefix else ""
    for key, cls in _CLASS_BY_PREFIX:
        if p == key:
            return cls
    for key, cls in _CLASS_BY_PREFIX:
        if p.startswith(key):
            return cls
    return "other"


def _norm(net: str) -> str:
    return str(net).upper().replace("-", "_").lstrip("/")


def rot_offset(dx, dy, rot):
    """Rotate a footprint-local vector exactly like rl_env._rotate_vec."""
    rot = int(rot) % 360
    if rot == 90:
        return dy, -dx
    if rot == 180:
        return -dx, -dy
    if rot == 270:
        return -dy, dx
    return dx, dy


# ═════════════════════════════════════════════════════════════════════════════
#  CIRCUIT INSTANCE
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class CircuitInstance:
    name: str
    topology: str
    board_w: float
    board_h: float
    refs: list                     # placement order
    cls: list                      # component class per ref
    w: np.ndarray                  # courtyard width  (unrotated, buffered)
    h: np.ndarray
    xo: np.ndarray                 # courtyard centre offset from origin
    yo: np.ndarray
    is_conn: np.ndarray
    is_sw: np.ndarray
    is_heat: np.ndarray
    is_input: np.ndarray
    is_output: np.ndarray
    is_power: np.ndarray
    degree: np.ndarray
    n_pads: np.ndarray
    n_nets: np.ndarray
    pad_comp: np.ndarray           # (P,) component index per pad
    pad_dx: np.ndarray             # (P,) local pad offset
    pad_dy: np.ndarray
    pad_net: np.ndarray            # (P,) net index (-1 = no / ground net)
    nets: list                     # net names (non-ground, ≥2 pads)
    net_w: np.ndarray              # weight per net
    net_pads: list                 # list of pad-index arrays
    loop_pads: np.ndarray          # pad indices forming the hot loop
    adj: np.ndarray                # (N,N) weighted adjacency (no self loops)
    L_ref: float
    A_loop: float
    wl_den: float
    grid_step: float
    comp_nets: list = field(default_factory=list)   # net indices touched by each comp
    input_conn: list = field(default_factory=list)
    output_conn: list = field(default_factory=list)
    human: dict | None = None      # ref -> (x, y, rot) in this board frame
    source_pcb: str = ""
    scale: tuple = (1.0, 1.0)
    # critical loops (multi-loop generalisation of the SW hot loop):
    loop_names: list = field(default_factory=list)
    loop_groups: list = field(default_factory=list)   # per loop: pad indices
    loop_A: np.ndarray = field(default_factory=lambda: np.zeros(0))  # courtyard area per loop
    comp_loops: list = field(default_factory=list)    # per comp: loop indices it belongs to
    # fixed parts (mounting holes, fiducials): placed at reset, never moved
    is_fixed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    fixed_pos: dict = field(default_factory=dict)     # comp idx -> (x, y, rot)
    # design rules (defaults = the converters' rules; expert boards use the
    # rules of their own designer, see circuits.py "rules")
    min_gap: float = 0.6                              # nominal part-to-part gap
    edge_m: float = 0.5                               # nominal board-edge clearance
    conn_rot: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    loop_is_sw: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    # decoupling loops: (cap idx, ic idx, [(cap pad, ic pads on the same net), ...])
    decap_info: list = field(default_factory=list)

    @property
    def movable(self) -> np.ndarray:
        return np.where(~self.is_fixed)[0] if len(self.is_fixed) else np.arange(self.n)

    @property
    def n(self) -> int:
        return len(self.refs)

    def rotated_dims(self, i: int, rot: int):
        """(w', h', xoff', yoff') of component i at rotation rot."""
        w, h, xo, yo = self.w[i], self.h[i], self.xo[i], self.yo[i]
        if rot in (90, 270):
            w, h = h, w
        xo, yo = rot_offset(xo, yo, rot)
        return w, h, xo, yo


def build_instance(payload: dict, board_scale: tuple = (1.0, 1.0),
                   grid_cells: int = 2500, base_grid_mm: float = 1.0) -> CircuitInstance:
    """Turn a cached circuit payload (circuits.load_circuit) into an instance.

    ``board_scale`` stretches the board outline (data augmentation:
    same netlist, different board size / aspect ratio).
    """
    cd = payload["component_data"]
    comps = cd["components"]
    over = payload.get("role_overrides", {}) or {}
    ground = {_norm(g) for g in DEFAULT_GROUND_NETS} | {_norm(g) for g in over.get("ground_nets", [])}
    hp_norm = {_norm(n) for n in HIGH_POWER_NETS}

    # placement order = original rl_env rule (connectors, ICs, then by area)
    from multicircuit.graph import build_graph
    from multicircuit.placement_rules import _build_placement_order, _detect_connectors

    G = build_graph(cd)
    connectors = (set(_detect_connectors(G)) - set(over.get("not_connectors", []))) \
        | {r for r in over.get("extra_connectors", []) if r in comps}
    sw = [r for r, d in comps.items() if d.get("loop_group") == "SW"]
    sw += [r for r in over.get("extra_sw", []) if r in comps and r not in sw]
    # critical loops: default = the single schematic SW loop; a circuit may
    # define several named loops (role_overrides["loops"]).  Loops whose name
    # starts with "SW" are power (switching) loops -> heat / switching nets.
    multi = bool(over.get("loops"))
    loops_def = over.get("loops") or ({"SW": sw} if sw else {})
    loops_def = {k: [r for r in v if r in comps] for k, v in sorted(loops_def.items())}
    crit_refs = sorted({r for v in loops_def.values() for r in v})
    if multi:
        sw = sorted({r for k, v in loops_def.items() if k.upper().startswith("SW") for r in v})
    # sorted(): the old helper iterates a set -> order depended on PYTHONHASHSEED
    refs = _build_placement_order(G, sorted(connectors), crit_refs if multi else sw)
    idx = {r: i for i, r in enumerate(refs)}
    N = len(refs)

    rules = over.get("rules", {}) or {}
    cyc = float(rules.get("courtyard_clearance", COURTYARD_CLEARANCE_MM))
    w = np.array([comps[r]["courtyard"]["width"] + cyc for r in refs])
    h = np.array([comps[r]["courtyard"]["height"] + cyc for r in refs])
    xo = np.array([comps[r]["courtyard"]["x_offset"] for r in refs])
    yo = np.array([comps[r]["courtyard"]["y_offset"] for r in refs])
    # a J/P part that is NOT an edge connector (Tag-Connect, U.FL, header) -> "other"
    cls = ["connector" if r in connectors else
           (ref_class(r) if ref_class(r) != "connector" else "other") for r in refs]

    # ── nets & pads ─────────────────────────────────────────────────────────
    all_nets = {}
    for r in refs:
        for pad in comps[r].get("pads", []) or []:
            net = pad.get("net") or ""
            if net:
                all_nets.setdefault(net, []).append(r)
    sw_set = set(sw)
    # switching nets: shared by >=2 loop parts, or named like a switch node
    sw_name = re.compile(r"(^|[^A-Z])(V?SW|LX|PHASE|PH)([^A-Z]|$)")
    switching_nets = {n for n, rs in all_nets.items()
                      if _norm(n) not in ground and (len(sw_set & set(rs)) >= 2
                                                     or sw_name.search(_norm(n)))}
    switching_nets |= set(over.get("switching_nets", []))

    net_names = sorted(n for n, rs in all_nets.items()
                       if _norm(n) not in ground and len(rs) >= 2)
    net_id = {n: k for k, n in enumerate(net_names)}

    in_nets = set(over.get("input_nets", []))
    out_nets = set(over.get("output_nets", []))
    if not in_nets and not out_nets:
        # fall back to the original topology-based detector (uses Sim.Pins)
        from multicircuit.placement_rules import _detect_ics, auto_detect_io_by_topology
        res = auto_detect_io_by_topology(G, _detect_ics(G))
        in_nets, out_nets = set(res[3]), set(res[5])

    def is_power_net(n):
        u = _norm(n)
        return (u in hp_norm or n in switching_nets or n in in_nets or n in out_nets
                or u.startswith(("V", "+")) and not u.startswith("VSENSE"))

    pad_comp, pad_dx, pad_dy, pad_net, all_pad_net_names = [], [], [], [], []
    for r in refs:
        for pad in comps[r].get("pads", []) or []:
            pad_comp.append(idx[r])
            pad_dx.append(float(pad.get("x_offset", 0.0)))
            pad_dy.append(float(pad.get("y_offset", 0.0)))
            n = pad.get("net") or ""
            pad_net.append(net_id.get(n, -1))
            all_pad_net_names.append(n)
    pad_comp = np.array(pad_comp, dtype=np.int64)
    pad_dx = np.array(pad_dx)
    pad_dy = np.array(pad_dy)
    pad_net = np.array(pad_net, dtype=np.int64)

    net_w = np.array([POWER_NET_WEIGHT if is_power_net(n) else SIGNAL_NET_WEIGHT
                      for n in net_names])
    net_pads = [np.where(pad_net == k)[0] for k in range(len(net_names))]

    # loop pads per critical loop: pads of the loop's parts that sit on nets
    # shared by >= 2 of its parts (ground included: the loop closes through it)
    loop_names, loop_groups, loop_members = [], [], []
    for name, members in loops_def.items():
        mset = set(members)
        midx = {idx[r] for r in members}
        lnets = {n for n, rs in all_nets.items() if len(mset & set(rs)) >= 2}
        lp = np.array([p for p in range(len(pad_comp))
                       if pad_comp[p] in midx and all_pad_net_names[p] in lnets], dtype=np.int64)
        loop_names.append(name)
        loop_groups.append(lp)
        loop_members.append(sorted(midx))
    loop_pads = (np.unique(np.concatenate(loop_groups)) if loop_groups
                 else np.zeros(0, dtype=np.int64))
    sw_idx = {idx[r] for r in sw}

    # ── roles ───────────────────────────────────────────────────────────────
    comp_nets = {r: {p.get("net") for p in comps[r].get("pads", []) or [] if p.get("net")}
                 for r in refs}
    is_conn = np.array([c == "connector" for c in cls])
    crit_set = set(crit_refs) if multi else sw_set
    is_sw = np.array([r in crit_set for r in refs])          # "in a critical loop"
    in_power_loop = np.array([r in sw_set for r in refs])
    heat_cls = {"ic", "transistor", "diode", "magnetic"}
    is_heat = np.array([
        (cls[i] in heat_cls and in_power_loop[i])
        or (cls[i] in ("magnetic", "transistor") and bool(comp_nets[r] & switching_nets))
        or r in over.get("extra_heat", [])
        for i, r in enumerate(refs)
    ])
    is_input = np.array([bool(comp_nets[r] & in_nets) for r in refs])
    is_output = np.array([bool(comp_nets[r] & out_nets) for r in refs])
    both = is_input & is_output
    is_input &= ~both
    is_output &= ~both
    is_power = np.array([any(is_power_net(n) for n in comp_nets[r] if n in net_id) for r in refs])
    input_conn = [i for i in range(N) if is_conn[i] and is_input[i]]
    output_conn = [i for i in range(N) if is_conn[i] and is_output[i]]

    # ── weighted adjacency (clique per net, normalised by net size) ─────────
    adj = np.zeros((N, N), dtype=np.float32)
    for k, n in enumerate(net_names):
        members = sorted({int(pad_comp[p]) for p in net_pads[k]})
        if len(members) < 2:
            continue
        wk = net_w[k] / (len(members) - 1)
        for a in members:
            for b in members:
                if a != b:
                    adj[a, b] += wk
    for members in loop_members:           # loop proximity boost (graph.py), per loop
        for a in members:
            for b in members:
                if a != b:
                    adj[a, b] += POWER_NET_WEIGHT / max(len(members) - 1, 1)
    degree = (adj > 0).sum(axis=1).astype(np.float32)
    n_pads = np.bincount(pad_comp, minlength=N).astype(np.float32)
    n_nets = np.array([len(comp_nets[r]) for r in refs], dtype=np.float32)

    # ── board & normalisers ─────────────────────────────────────────────────
    bw = float(cd["board"]["width_mm"]) * board_scale[0]
    bh = float(cd["board"]["height_mm"]) * board_scale[1]
    area = float(np.sum(w * h))
    L_ref = math.sqrt(area)
    A_loop = float(np.sum((w * h)[is_sw])) if is_sw.any() else area
    wl_den = L_ref * float(sum(net_w[k] * max(len(net_pads[k]) - 1, 0)
                               for k in range(len(net_names))))
    grid_step = max(base_grid_mm, math.sqrt(bw * bh / grid_cells))

    loop_A = np.array([max(float(np.sum((w * h)[m])), 1e-6) for m in loop_members])
    comp_loops = [[g for g, m in enumerate(loop_members) if i in m] for i in range(N)]
    loop_is_sw = np.array([nm.upper().startswith("SW") for nm in loop_names], dtype=bool)
    decap_info = []
    for nm, m in zip(loop_names, loop_members):
        if not nm.startswith("DECAP_") or len(m) != 2:
            continue
        ic, cap = sorted(m, key=lambda i: -n_pads[i])
        pairs = []
        for cp in np.where((pad_comp == cap) & (pad_net >= 0))[0]:
            ip = np.where((pad_comp == ic) & (pad_net == pad_net[cp]))[0]
            if len(ip):
                pairs.append((int(cp), ip))
        if pairs:
            decap_info.append((int(cap), int(ic), pairs))

    hp = payload.get("human_placement")
    conn_rot = np.zeros(N, dtype=np.int64)
    if hp and rules.get("connectors_from_expert"):
        # Expert boards: (1) a connector's outward orientation is taken from
        # the designer (the default table assumes screw terminals); (2) the
        # part of a connector that overhangs the board in the expert layout
        # (USB-C, panel jacks) is not part of its on-board footprint.
        bw0 = float(cd["board"]["width_mm"])
        bh0 = float(cd["board"]["height_mm"])
        for i, r in enumerate(refs):
            if cls[i] != "connector" or r not in hp:
                continue
            x, y = hp[r]["x"], hp[r]["y"]
            rot = int(round(hp[r]["rotation"] / 90.0)) * 90 % 360
            ww, hh = (h[i], w[i]) if rot in (90, 270) else (w[i], h[i])
            dx, dy = rot_offset(xo[i], yo[i], rot)
            cx, cy = x + dx, y + dy
            x0, x1 = max(cx - ww / 2, 0.0), min(cx + ww / 2, bw0)
            y0, y1 = max(cy - hh / 2, 0.0), min(cy + hh / 2, bh0)
            if x1 - x0 > 0.2 and y1 - y0 > 0.2:
                ww, hh = x1 - x0, y1 - y0
                dlx, dly = rot_offset((x0 + x1) / 2 - x, (y0 + y1) / 2 - y, (360 - rot) % 360)
                w[i], h[i] = (hh, ww) if rot in (90, 270) else (ww, hh)
                xo[i], yo[i] = dlx, dly
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            d = {"left": cx - ww / 2, "right": bw0 - cx - ww / 2,
                 "top": cy - hh / 2, "bottom": bh0 - cy - hh / 2}
            edge = min(d, key=d.get)
            conn_rot[i] = (rot - CONNECTOR_EDGE_ROTATION[edge]) % 360
    fixed_refs = [r for r in over.get("fixed", []) if r in idx]
    is_fixed = np.array([r in fixed_refs for r in refs], dtype=bool)
    fixed_pos = {}
    for r in fixed_refs:          # fixed parts keep the designer position (scaled board)
        q = hp[r]
        fixed_pos[idx[r]] = (q["x"] * board_scale[0], q["y"] * board_scale[1],
                             int(round(q["rotation"] / 90.0)) * 90 % 360)

    human = None
    if hp and board_scale == (1.0, 1.0):
        human = {r: (hp[r]["x"], hp[r]["y"], int(round(hp[r]["rotation"] / 90.0)) * 90 % 360)
                 for r in refs if r in hp}

    return CircuitInstance(
        name=payload["name"], topology=payload.get("topology", ""),
        board_w=bw, board_h=bh, refs=refs, cls=cls, w=w, h=h, xo=xo, yo=yo,
        is_conn=is_conn, is_sw=is_sw, is_heat=is_heat, is_input=is_input,
        is_output=is_output, is_power=is_power, degree=degree, n_pads=n_pads,
        n_nets=n_nets, pad_comp=pad_comp, pad_dx=pad_dx, pad_dy=pad_dy,
        pad_net=pad_net, nets=net_names, net_w=net_w, net_pads=net_pads,
        loop_pads=loop_pads, adj=adj, L_ref=L_ref, A_loop=max(A_loop, 1e-6),
        wl_den=max(wl_den, 1e-6), grid_step=grid_step,
        comp_nets=[sorted({int(pad_net[p]) for p in np.where(pad_comp == i)[0] if pad_net[p] >= 0})
                   for i in range(N)],
        input_conn=input_conn, output_conn=output_conn, human=human,
        source_pcb=payload.get("source_pcb", ""), scale=tuple(board_scale),
        loop_names=loop_names, loop_groups=loop_groups, loop_A=loop_A,
        comp_loops=comp_loops, is_fixed=is_fixed, fixed_pos=fixed_pos,
        min_gap=float(rules.get("min_gap", COMPONENT_MIN_GAP_MM)),
        edge_m=float(rules.get("edge_clearance", BOARD_EDGE_CLEARANCE_DEFAULT_MM)),
        conn_rot=conn_rot, loop_is_sw=loop_is_sw, decap_info=decap_info,
    )


# ═════════════════════════════════════════════════════════════════════════════
#  GEOMETRY HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _mst_length(pts: np.ndarray) -> tuple[float, list]:
    """Prim's MST on a small point set → (length, edges as index pairs)."""
    k = len(pts)
    if k < 2:
        return 0.0, []
    d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    in_tree = np.zeros(k, dtype=bool)
    in_tree[0] = True
    best = d[0].copy()
    parent = np.zeros(k, dtype=np.int64)
    total, edges = 0.0, []
    for _ in range(k - 1):
        cand = np.where(in_tree, np.inf, best)
        j = int(np.argmin(cand))
        total += float(cand[j])
        edges.append((int(parent[j]), j))
        in_tree[j] = True
        upd = d[j] < best
        parent[upd] = j
        best = np.minimum(best, d[j])
    return total, edges


def _hull_area(pts: np.ndarray) -> float:
    """Convex-hull area (Andrew monotone chain + shoelace)."""
    if len(pts) < 3:
        return 0.0
    p = np.unique(np.round(pts, 6), axis=0)
    if len(p) < 3:
        return 0.0
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(tuple(q))
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(tuple(q))
    hull = np.array(lower[:-1] + upper[:-1])
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _count_crossings(seg: np.ndarray, owner: np.ndarray) -> int:
    """Proper crossings among segments (S,4); owner (S,2) component ids."""
    S = len(seg)
    if S < 2:
        return 0
    a, b = seg[:, None, 0:2], seg[:, None, 2:4]
    c, d = seg[None, :, 0:2], seg[None, :, 2:4]

    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - \
               (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    eps = 1e-3
    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    inter = (o1 * o2 < -eps) & (o3 * o4 < -eps)
    share = ((owner[:, None, 0] == owner[None, :, 0]) | (owner[:, None, 0] == owner[None, :, 1]) |
             (owner[:, None, 1] == owner[None, :, 0]) | (owner[:, None, 1] == owner[None, :, 1]))
    inter &= ~share
    return int(np.triu(inter, 1).sum())


def rect_gap_matrix(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Euclidean gap between every rect of r1 (A,4) and r2 (B,4) → (A,B)."""
    dx = np.maximum(np.maximum(r1[:, None, 0] - r2[None, :, 2], r2[None, :, 0] - r1[:, None, 2]), 0.0)
    dy = np.maximum(np.maximum(r1[:, None, 1] - r2[None, :, 3], r2[None, :, 1] - r1[:, None, 3]), 0.0)
    return np.hypot(dx, dy)


def _edge_of(inst: CircuitInstance, rect) -> str:
    d = {"left": rect[0], "right": inst.board_w - rect[2],
         "top": rect[1], "bottom": inst.board_h - rect[3]}
    return min(d, key=d.get)


def _edge_relation(e1: str, e2: str) -> float:
    if e1 == e2:
        return 1.0
    if {e1, e2} in ({"left", "right"}, {"top", "bottom"}):
        return 0.0
    return 0.5


# ═════════════════════════════════════════════════════════════════════════════
#  LAYOUT STATE
# ═════════════════════════════════════════════════════════════════════════════

class Layout:
    """Mutable placement of one CircuitInstance."""

    def __init__(self, inst: CircuitInstance, weights: dict | None = None):
        self.inst = inst
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        N = inst.n
        self.pos = np.zeros((N, 2))
        self.rot = np.zeros(N, dtype=np.int64)
        self.placed = np.zeros(N, dtype=bool)
        self.rects = np.zeros((N, 4))
        self.failed = np.zeros(N, dtype=bool)
        self._net_cache: dict = {}
        self._init_raster()
        for i, (x, y, r) in inst.fixed_pos.items():
            self.place(i, x, y, r)

    # ── occupancy raster (fast conservative legality test) ─────────────────
    def _init_raster(self) -> None:
        inst = self.inst
        self.res = max(RASTER_MM, math.sqrt(inst.board_w * inst.board_h / RASTER_MAX_CELLS))
        self.nx = int(math.ceil(inst.board_w / self.res)) + 1
        self.ny = int(math.ceil(inst.board_h / self.res)) + 1
        self.occ = np.zeros((self.ny, self.nx), dtype=np.int32)
        self._sat = None

    def _mark(self, rect: np.ndarray, val: int) -> None:
        g = self.inst.min_gap
        x0 = max(int(math.floor((rect[0] - g) / self.res)), 0)
        y0 = max(int(math.floor((rect[1] - g) / self.res)), 0)
        x1 = min(int(math.ceil((rect[2] + g) / self.res)), self.nx)
        y1 = min(int(math.ceil((rect[3] + g) / self.res)), self.ny)
        if x1 > x0 and y1 > y0:
            self.occ[y0:y1, x0:x1] += val
        self._sat = None

    def sat(self) -> np.ndarray:
        if self._sat is None:
            s = np.zeros((self.ny + 1, self.nx + 1), dtype=np.int32)
            np.cumsum(np.cumsum(self.occ > 0, axis=0, dtype=np.int32), axis=1, out=s[1:, 1:])
            self._sat = s
        return self._sat

    def free_mask(self, rects: np.ndarray) -> np.ndarray:
        """True where a rect (C,4) touches no inflated obstacle cell."""
        s = self.sat()
        x0 = np.clip(np.floor(rects[:, 0] / self.res).astype(np.int64), 0, self.nx)
        y0 = np.clip(np.floor(rects[:, 1] / self.res).astype(np.int64), 0, self.ny)
        x1 = np.clip(np.ceil(rects[:, 2] / self.res).astype(np.int64), 0, self.nx)
        y1 = np.clip(np.ceil(rects[:, 3] / self.res).astype(np.int64), 0, self.ny)
        tot = s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0]
        return tot == 0

    # ── state manipulation ─────────────────────────────────────────────────
    def copy(self) -> "Layout":
        c = Layout.__new__(Layout)
        c.inst, c.weights = self.inst, self.weights
        c.pos, c.rot = self.pos.copy(), self.rot.copy()
        c.placed, c.rects, c.failed = self.placed.copy(), self.rects.copy(), self.failed.copy()
        c.res, c.nx, c.ny = self.res, self.nx, self.ny
        c.occ, c._sat = self.occ.copy(), self._sat
        c._net_cache = dict(self._net_cache)
        return c

    def rect_of(self, i: int, x: float, y: float, rot: int) -> np.ndarray:
        w, h, xo, yo = self.inst.rotated_dims(i, rot)
        cx, cy = x + xo, y + yo
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def place(self, i: int, x: float, y: float, rot: int) -> None:
        if self.placed[i]:
            self._mark(self.rects[i], -1)
        self.pos[i] = (x, y)
        self.rot[i] = int(rot) % 360
        self.rects[i] = self.rect_of(i, x, y, rot)
        self.placed[i] = True
        self.failed[i] = False
        self._mark(self.rects[i], +1)
        self._dirty(i)

    def remove(self, i: int) -> None:
        if self.placed[i]:
            self._mark(self.rects[i], -1)
        self.placed[i] = False
        self._dirty(i)

    def _dirty(self, i: int) -> None:
        for k in self.inst.comp_nets[i]:
            self._net_cache.pop(k, None)

    def set_from_dict(self, placement: dict) -> None:
        for r, (x, y, rot) in placement.items():
            if r in self.inst.refs:
                self.place(self.inst.refs.index(r), x, y, rot)
        # a part missing from the dict could not be placed -> keep it penalised
        # (as_dict() omits unplaced parts; without this the penalty was lost)
        for i, r in enumerate(self.inst.refs):
            if r not in placement and not self.placed[i]:
                self.failed[i] = True

    def as_dict(self) -> dict:
        return {self.inst.refs[i]: (float(self.pos[i, 0]), float(self.pos[i, 1]), int(self.rot[i]))
                for i in range(self.inst.n) if self.placed[i]}

    # ── pads ────────────────────────────────────────────────────────────────
    def pad_xy(self, pads: np.ndarray | None = None) -> np.ndarray:
        inst = self.inst
        if pads is None:
            pads = np.arange(len(inst.pad_comp))
        comp = inst.pad_comp[pads]
        rot = self.rot[comp]
        dx, dy = inst.pad_dx[pads], inst.pad_dy[pads]
        rx = np.select([rot == 90, rot == 180, rot == 270], [dy, -dx, -dy], dx)
        ry = np.select([rot == 90, rot == 180, rot == 270], [-dx, -dy, dx], dy)
        return np.stack([self.pos[comp, 0] + rx, self.pos[comp, 1] + ry], axis=1)

    # ── legality ────────────────────────────────────────────────────────────
    def required_gap(self, i: int, others: np.ndarray) -> np.ndarray:
        g = np.full(len(others), self.inst.min_gap)
        if self.inst.is_conn[i]:
            g[self.inst.is_conn[others]] = CONNECTOR_SEPARATION_GAP_MM
        return g

    def rect_legal(self, i: int, rect: np.ndarray, edge_clear: float | None = None) -> bool:
        inst = self.inst
        m = inst.edge_m if edge_clear is None else edge_clear
        tol = 1e-6
        if inst.is_conn[i]:
            if rect[0] < -tol or rect[1] < -tol or rect[2] > inst.board_w + tol or rect[3] > inst.board_h + tol:
                return False
            e = min(rect[0], rect[1], inst.board_w - rect[2], inst.board_h - rect[3])
            if e > CONNECTOR_EDGE_SNAP_MARGIN + 0.5:
                return False
        elif rect[0] < m - tol or rect[1] < m - tol or rect[2] > inst.board_w - m + tol or rect[3] > inst.board_h - m + tol:
            return False
        others = np.where(self.placed)[0]
        others = others[others != i]
        if len(others) == 0:
            return True
        gaps = rect_gap_matrix(rect[None, :], self.rects[others])[0]
        return bool(np.all(gaps + 1e-6 >= self.required_gap(i, others)))

    def violations(self) -> dict:
        """Hard-constraint audit of the current layout (used for every method)."""
        inst = self.inst
        out = {"overlaps": 0, "spacing": 0, "out_of_board": 0, "edge_clearance": 0,
               "conn_not_on_edge": 0, "unplaced": int((~self.placed).sum())}
        P = np.where(self.placed)[0]
        if len(P) >= 2:
            g = rect_gap_matrix(self.rects[P], self.rects[P])
            iu = np.triu_indices(len(P), 1)
            gg = g[iu]
            ov = np.zeros_like(gg, dtype=bool)
            r = self.rects[P]
            a, b = iu
            ov = ~((r[a, 2] <= r[b, 0]) | (r[b, 2] <= r[a, 0]) | (r[a, 3] <= r[b, 1]) | (r[b, 3] <= r[a, 1]))
            out["overlaps"] = int(ov.sum())
            out["spacing"] = int(((gg + 1e-6 < inst.min_gap) & ~ov).sum())
        for i in P:
            r = self.rects[i]
            if r[0] < -1e-6 or r[1] < -1e-6 or r[2] > inst.board_w + 1e-6 or r[3] > inst.board_h + 1e-6:
                out["out_of_board"] += 1
            elif not inst.is_conn[i]:
                m = inst.edge_m
                if r[0] < m - 1e-6 or r[1] < m - 1e-6 or r[2] > inst.board_w - m + 1e-6 or r[3] > inst.board_h - m + 1e-6:
                    out["edge_clearance"] += 1
            if inst.is_conn[i] and min(r[0], r[1], inst.board_w - r[2], inst.board_h - r[3]) > 1.0:
                out["conn_not_on_edge"] += 1
        # hard minimum (manufacturable) vs nominal design rules
        hard_gap = max(inst.min_gap - 0.4, 0.0)
        hard_edge = min(BOARD_EDGE_CLEARANCE_MIN_MM, inst.edge_m)
        out["spacing_below_hard"] = 0
        out["edge_below_hard"] = 0
        if len(P) >= 2:
            out["spacing_below_hard"] = int(((gg + 1e-6 < hard_gap) & ~ov).sum())
        for i in P:
            r = self.rects[i]
            if not inst.is_conn[i] and min(r[0], r[1], inst.board_w - r[2], inst.board_h - r[3]) < hard_edge - 1e-6:
                out["edge_below_hard"] += 1
        out["legal"] = (out["overlaps"] == 0 and out["out_of_board"] == 0 and out["unplaced"] == 0
                        and out["spacing_below_hard"] == 0 and out["edge_below_hard"] == 0)
        out["legal_nominal"] = out["legal"] and out["spacing"] == 0 and out["edge_clearance"] == 0
        return out

    # ── objective ──────────────────────────────────────────────────────────
    def terms(self) -> dict:
        """Raw + normalised objective terms for the CURRENT (possibly partial) layout."""
        inst = self.inst
        placed_pad = self.placed[inst.pad_comp]
        allxy = self.pad_xy()

        # wirelength (pad-level MST per net) + ratsnest segments
        wl, segs, owners = 0.0, [], []
        wl_mm = 0.0
        for k, pads in enumerate(inst.net_pads):
            ent = self._net_cache.get(k)
            if ent is None:
                pads = pads[placed_pad[pads]]
                if len(pads) < 2:
                    ent = (0.0, [], [])
                else:
                    pts = allxy[pads]
                    length, edges = _mst_length(pts)
                    sg, ow = [], []
                    for a, b in edges:
                        ca, cb = inst.pad_comp[pads[a]], inst.pad_comp[pads[b]]
                        if ca != cb:
                            sg.append((*pts[a], *pts[b]))
                            ow.append((ca, cb))
                    ent = (length, sg, ow)
                self._net_cache[k] = ent
            wl += inst.net_w[k] * ent[0]
            wl_mm += ent[0]
            segs.extend(ent[1])
            owners.extend(ent[2])
        segs = np.array(segs).reshape(-1, 4)
        owners = np.array(owners, dtype=np.int64).reshape(-1, 2)
        n_cross = _count_crossings(segs, owners)

        # hot loop
        loop_area, loop_cost = 0.0, 0.0
        for g, gp in enumerate(inst.loop_groups):
            lp = gp[placed_pad[gp]] if len(gp) else gp
            a = _hull_area(allxy[lp]) if len(lp) >= 3 else 0.0
            loop_area += a
            loop_cost += a / inst.loop_A[g]
        loop_cost /= max(len(inst.loop_groups), 1)
        # expert-derived rules
        sw_l = [g for g in range(len(inst.loop_groups)) if inst.loop_is_sw[g]]
        loop_sw = 0.0
        for g in sw_l:
            gp = inst.loop_groups[g]
            lp = gp[placed_pad[gp]] if len(gp) else gp
            loop_sw += (_hull_area(allxy[lp]) if len(lp) >= 3 else 0.0) / inst.loop_A[g]
        loop_sw /= max(len(sw_l), 1)
        decap = 0.0
        for cap, ic, pairs in inst.decap_info:
            if self.placed[cap] and self.placed[ic]:
                decap += min(float(np.min(np.hypot(*(allxy[ip] - allxy[cp]).T))) for cp, ip in pairs)
        decap /= max(len(inst.decap_info), 1) * inst.L_ref
        density = _density_cv(self)
        swp = np.where(inst.is_sw & self.placed)[0]
        if len(swp) >= 2:
            p = self.pos[swp]
            sw_bbox = float(np.ptp(p[:, 0]) * np.ptp(p[:, 1]))
        else:
            sw_bbox = 0.0

        # thermal crowding
        heat = np.where(inst.is_heat & self.placed)[0]
        cold = np.where(~inst.is_heat & self.placed)[0]
        therm, n_therm_viol = 0.0, 0
        if len(heat) and len(cold):
            g = rect_gap_matrix(self.rects[heat], self.rects[cold])
            pen = np.clip(1.0 - g / THERMAL_GAP_MM, 0.0, None)
            therm = float(pen.sum())
            n_therm_viol = int((pen.max(axis=0) > 0).sum())
        n_cold_total = max(int((~inst.is_heat).sum()), 1)

        # power-flow coherence
        io = self._io_terms()

        c = {
            "wl": wl / inst.wl_den,
            "loop": loop_cost,
            "cross": n_cross / max(len(segs), 1),
            "therm": therm / n_cold_total,
            "io": io["io"],
            "loop_sw": loop_sw,
            "decap": decap,
            "density": density,
        }
        J = sum(self.weights.get(k, 0.0) * c[k] for k in c)
        J += INFEASIBLE_PENALTY * float(self.failed.sum())
        return {
            "J": J, **{f"c_{k}": v for k, v in c.items()},
            # human-readable engineering metrics
            "pad_ratsnest_mm": wl_mm,
            "weighted_ratsnest_mm": wl,
            "loop_hull_mm2": loop_area,
            "sw_bbox_mm2": sw_bbox,
            "crossings": n_cross,
            "thermal_viol_parts": n_therm_viol,
            "io_conn_same_edge": io["edge"],
            "io_side_ok_pct": 100.0 * (1.0 - io["misorder"]),
            "failed": int(self.failed.sum()),
        }

    def _io_terms(self) -> dict:
        inst = self.inst
        ic = [i for i in inst.input_conn if self.placed[i]]
        oc = [i for i in inst.output_conn if self.placed[i]]
        edge_term, mis = 0.0, 0.0
        if ic and oc:
            rel = [_edge_relation(_edge_of(inst, self.rects[a]), _edge_of(inst, self.rects[b]))
                   for a in ic for b in oc]
            edge_term = float(np.mean(rel))
            ci = self.pos[ic].mean(axis=0)
            co = self.pos[oc].mean(axis=0)
            parts = np.where((inst.is_input | inst.is_output) & ~inst.is_conn & self.placed)[0]
            if len(parts):
                di = np.hypot(*(self.pos[parts] - ci).T)
                do = np.hypot(*(self.pos[parts] - co).T)
                wrong = np.where(inst.is_input[parts], di > do, do > di)
                mis = float(wrong.mean())
        return {"io": 0.5 * edge_term + 0.5 * mis, "edge": edge_term, "misorder": mis}

    def cost(self) -> float:
        return self.terms()["J"]


# ═════════════════════════════════════════════════════════════════════════════
#  CANDIDATE GENERATION
# ═════════════════════════════════════════════════════════════════════════════

CAND_FEATURES = 13


@dataclass
class CandidateSet:
    x: np.ndarray
    y: np.ndarray
    rot: np.ndarray
    rects: np.ndarray
    score: np.ndarray          # heuristic score (higher = better)
    d_wl: np.ndarray
    d_loop: np.ndarray
    d_therm: np.ndarray
    d_io: np.ndarray

    def __len__(self):
        return len(self.x)

    def take(self, sel):
        return CandidateSet(*(getattr(self, f)[sel] for f in
                              ("x", "y", "rot", "rects", "score", "d_wl", "d_loop", "d_therm", "d_io")))


def legal_positions(layout: Layout, i: int, step: float | None = None,
                    edge_clear: float | None = None, gap_relax: float = 0.0):
    """ALL legal (x, y, rot, rect) for component i given the placed parts."""
    inst = layout.inst
    step = inst.grid_step if step is None else step
    m = inst.edge_m if edge_clear is None else edge_clear
    W, H = inst.board_w, inst.board_h
    xs_all, ys_all, rots_all, rects_all = [], [], [], []

    if inst.is_conn[i]:
        for edge in EDGES:
            rot = (CONNECTOR_EDGE_ROTATION[edge] + int(inst.conn_rot[i])) % 360
            w, h, xo, yo = inst.rotated_dims(i, rot)
            mg = CONNECTOR_EDGE_SNAP_MARGIN
            if edge in ("left", "right"):
                cx = np.array([w / 2 + mg if edge == "left" else W - w / 2 - mg])
                cys = np.arange(h / 2 + mg, H - h / 2 - mg + 1e-9, step)
                cxx, cyy = np.meshgrid(cx, cys)
            else:
                cy = np.array([h / 2 + mg if edge == "top" else H - h / 2 - mg])
                cxs = np.arange(w / 2 + mg, W - w / 2 - mg + 1e-9, step)
                cxx, cyy = np.meshgrid(cxs, cy)
            cxx, cyy = cxx.ravel(), cyy.ravel()
            if len(cxx) == 0:
                continue
            xs_all.append(cxx - xo)
            ys_all.append(cyy - yo)
            rots_all.append(np.full(len(cxx), rot))
            rects_all.append(np.stack([cxx - w / 2, cyy - h / 2, cxx + w / 2, cyy + h / 2], 1))
    else:
        seen_dims = set()
        for rot in ROTATIONS:
            w, h, xo, yo = inst.rotated_dims(i, rot)
            lo_x, hi_x = m + w / 2, W - m - w / 2
            lo_y, hi_y = m + h / 2, H - m - h / 2
            if lo_x > hi_x + 1e-9 or lo_y > hi_y + 1e-9:
                continue
            cxs = np.arange(lo_x, hi_x + 1e-9, step)
            cys = np.arange(lo_y, hi_y + 1e-9, step)
            if len(cxs) == 0:
                cxs = np.array([lo_x])
            if len(cys) == 0:
                cys = np.array([lo_y])
            cxx, cyy = np.meshgrid(cxs, cys)
            cxx, cyy = cxx.ravel(), cyy.ravel()
            xs_all.append(cxx - xo)
            ys_all.append(cyy - yo)
            rots_all.append(np.full(len(cxx), rot))
            rects_all.append(np.stack([cxx - w / 2, cyy - h / 2, cxx + w / 2, cyy + h / 2], 1))
            seen_dims.add((round(w, 4), round(h, 4)))

    if not xs_all:
        return None
    x = np.concatenate(xs_all)
    y = np.concatenate(ys_all)
    rot = np.concatenate(rots_all)
    rects = np.concatenate(rects_all)

    if gap_relax <= 0.0:
        # raster: conservative test of the 0.6 mm courtyard clearance
        ok = layout.free_mask(rects)
        x, y, rot, rects = x[ok], y[ok], rot[ok], rects[ok]
        others = np.where(layout.placed & inst.is_conn)[0] if inst.is_conn[i] else np.array([], int)
    else:
        others = np.where(layout.placed)[0]
    others = others[others != i]
    if len(others) and len(x):
        req = np.maximum(layout.required_gap(i, others) - gap_relax, 0.0)
        ok = np.ones(len(x), dtype=bool)
        for s in range(0, len(x), 4096):
            g = rect_gap_matrix(rects[s:s + 4096], layout.rects[others])
            ok[s:s + 4096] = np.all(g + 1e-6 >= req[None, :], axis=1)
        x, y, rot, rects = x[ok], y[ok], rot[ok], rects[ok]
    return x, y, rot, rects


def _occ_grid(layout, n=4):
    inst, r = layout.inst, layout.rects
    occ = np.zeros(n * n)
    P = np.where(layout.placed)[0]
    if len(P):
        cx, cy = (r[P, 0] + r[P, 2]) / 2, (r[P, 1] + r[P, 3]) / 2
        b = (np.minimum((cx / inst.board_w * n).astype(int), n - 1) +
             n * np.minimum((cy / inst.board_h * n).astype(int), n - 1))
        np.add.at(occ, np.clip(b, 0, n * n - 1), (r[P, 2] - r[P, 0]) * (r[P, 3] - r[P, 1]))
    return occ


def _density_cv(layout) -> float:
    occ = _occ_grid(layout)
    m = occ.mean()
    return float(occ.std() / m) if m > 0 else 0.0


def score_positions(layout: Layout, i: int, x, y, rot, rects) -> CandidateSet:
    """One-step look-ahead cost deltas (same normalisation as the objective)."""
    inst = layout.inst
    Wt = layout.weights
    C = len(x)
    my_pads = np.where(inst.pad_comp == i)[0]
    placed_pad = layout.placed[inst.pad_comp]

    # pad positions for all candidates: (C, p)
    if len(my_pads):
        dx, dy = inst.pad_dx[my_pads][None, :], inst.pad_dy[my_pads][None, :]
        r = rot[:, None]
        rx = np.select([r == 90, r == 180, r == 270], [dy + 0 * r, -dx + 0 * r, -dy + 0 * r], dx + 0 * r)
        ry = np.select([r == 90, r == 180, r == 270], [-dx + 0 * r, -dy + 0 * r, dx + 0 * r], dy + 0 * r)
        px, py = x[:, None] + rx, y[:, None] + ry
    else:
        px = py = np.zeros((C, 0))

    allxy = layout.pad_xy()

    # Δ wirelength ≈ Prim insertion: each new pad connects to the nearest placed
    # pad of its net (or to an earlier pad of the same part on that net).
    d_wl = np.zeros(C)
    for j, p in enumerate(my_pads):
        k = inst.pad_net[p]
        if k < 0:
            continue
        others = inst.net_pads[k]
        others = others[placed_pad[others] & (inst.pad_comp[others] != i)]
        if len(others) == 0:
            continue
        q = allxy[others]
        dist = np.hypot(px[:, j, None] - q[None, :, 0], py[:, j, None] - q[None, :, 1]).min(axis=1)
        d_wl += inst.net_w[k] * dist
    d_wl /= inst.wl_den

    # Δ hot-loop area (bounding-box proxy of the hull; exact hull in objective)
    d_loop = np.zeros(C)
    d_loop_sw = np.zeros(C)
    for g in inst.comp_loops[i]:
        lp = inst.loop_groups[g]
        if not len(lp):
            continue
        cur = lp[placed_pad[lp] & (inst.pad_comp[lp] != i)]
        mine = np.isin(my_pads, lp)
        if mine.any():
            nx_, ny_ = px[:, mine], py[:, mine]
            if len(cur):
                q = allxy[cur]
                x0, x1, y0, y1 = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
                old = (x1 - x0) * (y1 - y0)
            else:
                x0, x1, y0, y1 = np.inf, -np.inf, np.inf, -np.inf
                old = 0.0
            nx0 = np.minimum(nx_.min(axis=1), x0)
            nx1 = np.maximum(nx_.max(axis=1), x1)
            ny0 = np.minimum(ny_.min(axis=1), y0)
            ny1 = np.maximum(ny_.max(axis=1), y1)
            dg = ((nx1 - nx0) * (ny1 - ny0) - old) / inst.loop_A[g]
            d_loop = d_loop + dg
            if inst.loop_is_sw[g]:
                d_loop_sw = d_loop_sw + dg
    d_loop = d_loop / max(len(inst.loop_groups), 1)
    d_loop_sw = d_loop_sw / max(int(inst.loop_is_sw.sum()), 1)

    # Δ decoupling pin distance (cap <-> its IC, once both are placed)
    d_decap = np.zeros(C)
    if Wt.get("decap", 0.0) and inst.decap_info:
        for cap, ic, pairs in inst.decap_info:
            if i == cap and layout.placed[ic]:
                best = np.full(C, np.inf)
                for cp, ip in pairs:
                    j = int(np.where(my_pads == cp)[0][0])
                    q = allxy[ip]
                    best = np.minimum(best, np.hypot(px[:, j, None] - q[None, :, 0],
                                                     py[:, j, None] - q[None, :, 1]).min(axis=1))
                d_decap += best
            elif i == ic and layout.placed[cap]:
                best = np.full(C, np.inf)
                for cp, ip in pairs:
                    js = np.where(np.isin(my_pads, ip))[0]
                    q = allxy[cp]
                    best = np.minimum(best, np.hypot(px[:, js] - q[0], py[:, js] - q[1]).min(axis=1))
                d_decap += best
        d_decap /= len(inst.decap_info) * inst.L_ref

    # Δ density unevenness (4x4 grid CV)
    d_density = np.zeros(C)
    if Wt.get("density", 0.0):
        occ = _occ_grid(layout)
        n = 4
        a = (rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1])
        ccx, ccy = (rects[:, 0] + rects[:, 2]) / 2, (rects[:, 1] + rects[:, 3]) / 2
        b = (np.minimum((ccx / inst.board_w * n).astype(int), n - 1) +
             n * np.minimum((ccy / inst.board_h * n).astype(int), n - 1))
        b = np.clip(b, 0, n * n - 1)
        m0 = occ.mean()
        cv0 = occ.std() / m0 if m0 > 0 else 0.0
        s1, s2 = occ.sum(), (occ ** 2).sum()
        S1 = s1 + a
        S2 = s2 - occ[b] ** 2 + (occ[b] + a) ** 2
        mean = S1 / (n * n)
        var = np.maximum(S2 / (n * n) - mean ** 2, 0)
        d_density = np.sqrt(var) / np.maximum(mean, 1e-12) - cv0

    # Δ thermal crowding
    d_therm = np.zeros(C)
    opp = np.where(layout.placed & (inst.is_heat != inst.is_heat[i]))[0]
    if len(opp) and (inst.is_heat[i] or True):
        g = rect_gap_matrix(rects, layout.rects[opp])
        d_therm = np.clip(1.0 - g / THERMAL_GAP_MM, 0, None).sum(axis=1)
        d_therm /= max(int((~inst.is_heat).sum()), 1)

    # Δ io (connectors only: edge relation with placed opposite-role connectors)
    d_io = np.zeros(C)
    if inst.is_conn[i]:
        opp_c = [j for j in (inst.output_conn if i in inst.input_conn else
                             inst.input_conn if i in inst.output_conn else [])
                 if layout.placed[j]]
        if opp_c:
            W_, H_ = inst.board_w, inst.board_h
            dist = np.stack([rects[:, 0], W_ - rects[:, 2], rects[:, 1], H_ - rects[:, 3]], 1)
            my_edge = np.array(EDGES)[np.argmin(dist, axis=1)]
            for j in opp_c:
                e2 = _edge_of(inst, layout.rects[j])
                d_io += np.array([_edge_relation(e, e2) for e in my_edge]) * 0.5 / len(opp_c)

    score = -(Wt["wl"] * d_wl + Wt["loop"] * d_loop + Wt["therm"] * d_therm + Wt["io"] * d_io
              + Wt.get("loop_sw", 0.0) * d_loop_sw + Wt.get("decap", 0.0) * d_decap
              + Wt.get("density", 0.0) * d_density)
    # the d_loop hint follows the active loop rule
    hint_loop = d_loop if Wt["loop"] > 0 or not Wt.get("loop_sw", 0.0) else d_loop_sw
    return CandidateSet(x=x, y=y, rot=rot, rects=rects, score=score,
                        d_wl=d_wl, d_loop=hint_loop, d_therm=d_therm, d_io=d_io)


def select_candidates(cs: CandidateSet, inst: CircuitInstance, K: int,
                      mode: str = "heuristic", rng: np.random.Generator | None = None,
                      n_top: int | None = None, bins: int = 8) -> CandidateSet:
    """Choose the K candidates the agent may pick from.

    heuristic : K/2 best by heuristic score, then the best candidate of every
                spatial bin (bins×bins board partition) that is not yet chosen,
                in score order, until K are chosen; remaining slots by score.
                → the agent always sees the greedy choices AND globally spread
                alternatives (it can deviate from the greedy heuristic).
    random    : K uniformly random legal candidates (ablation), then ordered
                by score so that index semantics stay comparable.
    """
    C = len(cs)
    if C <= K:
        return cs.take(np.argsort(-cs.score, kind="stable"))
    if mode == "random":
        rng = rng or np.random.default_rng(0)
        sel = rng.choice(C, size=K, replace=False)
        return cs.take(sel[np.argsort(-cs.score[sel], kind="stable")])

    n_top = K // 2 if n_top is None else n_top
    order = np.argsort(-cs.score, kind="stable")
    chosen = list(order[:n_top])
    taken = np.zeros(C, dtype=bool)
    taken[chosen] = True
    cx = (cs.rects[:, 0] + cs.rects[:, 2]) / 2
    cy = (cs.rects[:, 1] + cs.rects[:, 3]) / 2
    bx = np.clip((cx / inst.board_w * bins).astype(int), 0, bins - 1)
    by = np.clip((cy / inst.board_h * bins).astype(int), 0, bins - 1)
    bin_id = by * bins + bx
    rest = order[~taken[order]]
    _, first = np.unique(bin_id[rest], return_index=True)      # best per bin
    extra = rest[np.sort(first)][:K - len(chosen)]
    chosen += list(extra)
    taken[extra] = True
    if len(chosen) < K:
        chosen += list(order[~taken[order]][:K - len(chosen)])
    chosen = np.array(chosen)
    return cs.take(chosen[np.argsort(-cs.score[chosen], kind="stable")])


def candidates(layout: Layout, i: int, K: int = 128, mode: str = "heuristic",
               rng=None) -> CandidateSet | None:
    """Legal candidates for component i; relaxes spacing only if none exist."""
    for edge_clear, relax in ((None, 0.0), (None, 0.4), (0.2, 0.4)):
        res = legal_positions(layout, i, edge_clear=edge_clear, gap_relax=relax)
        if res is not None and len(res[0]) > 0:
            cs = score_positions(layout, i, *res)
            return select_candidates(cs, layout.inst, K, mode=mode, rng=rng)
        # try a finer grid before relaxing constraints
        res = legal_positions(layout, i, step=layout.inst.grid_step / 2,
                              edge_clear=edge_clear, gap_relax=relax)
        if res is not None and len(res[0]) > 0:
            cs = score_positions(layout, i, *res)
            return select_candidates(cs, layout.inst, K, mode=mode, rng=rng)
    return None
