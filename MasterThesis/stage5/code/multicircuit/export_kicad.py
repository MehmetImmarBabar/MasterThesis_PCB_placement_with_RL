"""
export_kicad.py
===============
Write any layout from results/final/*.jsonl back into a KiCad board (KiCad python).

    "C:/Program Files/KiCad/9.0/bin/python.exe" multicircuit/export_kicad.py \
        --circuit buck12 --method GNN-PPO@32 --best
    "C:/Program Files/KiCad/9.0/bin/python.exe" multicircuit/export_kicad.py \
        --circuit boost --method SA-20k --seed 0

The source PCB of the circuit is copied, every footprint is moved to
(board origin + layout position) with the layout orientation, and the board is
saved to results/kicad/<circuit>_<method>_s<seed>.kicad_pcb (tracks are not
routed; routing is done afterwards - manual, Freerouting or KiCad's router).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
sys.path.insert(0, str(CODE_DIR))

import pcbnew  # noqa: E402

from multicircuit.circuits import load_circuit  # noqa: E402


RESULTS_DIR = HERE / "results" / "final"      # results of the paper (run_experiments.py)


def pick_row(circuit, method, seed=None, best=False):
    rows = []
    # "<m>@32" = best of {arg-max, 32 samples}: also consider the arg-max row
    names = {method, method[:-3]} if method.endswith("@32") else {method}
    for f in RESULTS_DIR.glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["circuit"] == circuit and r["method"] in names and (seed is None or r["seed"] == seed):
                rows.append(r)
    if not rows:
        raise SystemExit(f"no result for {circuit} / {method} / seed={seed}")
    return min(rows, key=lambda r: r["J"]) if best or seed is None else rows[0]


def export(row, out: Path):
    payload = load_circuit(row["circuit"])
    src = CODE_DIR / payload["source_pcb"]
    board = pcbnew.LoadBoard(str(src))
    bb = board.GetBoardEdgesBoundingBox()
    ox, oy = pcbnew.ToMM(bb.GetX()), pcbnew.ToMM(bb.GetY())
    moved = 0
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        if ref not in row["placement"]:
            continue
        x, y, rot = row["placement"][ref]
        fp.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(float(x) + ox), pcbnew.FromMM(float(y) + oy)))
        fp.SetOrientationDegrees(float(rot))
        moved += 1
    # placement only: drop the source design's routing (tracks, vias, copper pours);
    # keep-out / rule areas and the board outline are kept
    tracks = list(board.GetTracks())
    for t in tracks:
        board.Delete(t)          # Delete (not Remove): Remove segfaults in KiCad 9 python
    zones = [z for z in board.Zones() if not z.GetIsRuleArea()]
    for z in zones:
        board.Delete(z)
    n_tr, n_z = len(tracks), len(zones)
    out.parent.mkdir(parents=True, exist_ok=True)
    board.Save(str(out))
    print(f"[export] {row['circuit']} {row['method']} seed={row['seed']} J={row['J']:.3f}: "
          f"moved {moved} footprints, removed {n_tr} tracks/vias and {n_z} copper zones -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit")
    ap.add_argument("--method")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--best", action="store_true", help="lowest-J seed")
    ap.add_argument("--final", action="store_true",
                    help="final stage: best layout of each method on all 17 boards -> results/kicad/final/")
    a = ap.parse_args()
    if a.final:
        boards = ["buck12", "driverino_bldc", "boat_cc60a", "boat_relay30a", "anavi_light", "anavi_light_ctrl",
                  "buck28", "boost", "flyback", "stm32", "stimulator", "anavi_flex", "anavi_infrared",
                  "nucleo2usb", "nuco_v", "ilda_dac", "open_smartwatch"]
        for c in boards:
            for m in ("Human", "GNN-PPO@32", "A2C@32", "SA-20k"):
                try:
                    r = pick_row(c, m, best=True)
                except SystemExit as e:
                    print(e)
                    continue
                tag = m.replace("@32", "_bestof32")
                if m == "Human" and c in ("boost", "flyback"):
                    tag = "InitialState"   # no designer layout, only the initial state
                export(r, HERE / "results" / "kicad" / "final" / c / f"{c}_{tag}.kicad_pcb")
        raise SystemExit(0)
    r = pick_row(a.circuit, a.method, a.seed, a.best)
    tag = a.method.replace("@", "_at").replace("+", "_").replace(" ", "")
    export(r, HERE / "results" / "kicad" / f"{a.circuit}_{tag}_s{r['seed']}.kicad_pcb")
