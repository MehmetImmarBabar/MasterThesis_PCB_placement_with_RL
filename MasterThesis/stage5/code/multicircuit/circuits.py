"""
circuits.py
===========
Circuit registry + extraction cache for multi-circuit / multi-topology training.

Why a cache?
------------
KiCad's ``pcbnew`` module only exists inside KiCad's bundled Python, while the
RL stack (torch + stable-baselines3) lives in a normal Python install.  We
therefore extract every circuit ONCE with KiCad's Python and store the result
as JSON.  Training / evaluation then only needs the JSON files.

    # 1) build the cache (KiCad python, once, or whenever a circuit changes)
    "C:/Program Files/KiCad/9.0/bin/python.exe" multicircuit/circuits.py --build

    # 2) anything else (normal python with torch / SB3)
    from multicircuit.circuits import load_circuit, CIRCUITS

Each cached circuit contains
  * ``component_data``   – exactly what ``extraction.extract_all`` returns
  * ``human_placement``  – the designer's original placement found in the
                           source .kicad_pcb (positions relative to the board
                           outline, KiCad orientation).  This is the human
                           baseline: same outline, same parts, same netlist.
  * ``kicad_courtyards`` – board-frame courtyard boxes measured by pcbnew, used
                           to verify the environment's rotation/offset maths.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(__file__).resolve().parent / "circuit_cache"
TEST_DIR = CODE_DIR / "test_circuit"
EXPERT_DIR = CODE_DIR.parent / "experts_circuits"     # expert-placed boards (imitation data)
OPEN_DIR = CODE_DIR.parent / "open_boards"            # open-source boards (Made with KiCad)

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


@dataclass(frozen=True)
class CircuitSpec:
    name: str            # short id used everywhere (file names, tables)
    topology: str        # buck / boost / flyback
    folder: str          # sub-folder of test_circuit/
    description: str
    # Optional designer metadata that overrides auto role detection.  Keep
    # empty unless auto-detection is demonstrably wrong for a circuit.
    role_overrides: dict = field(default_factory=dict)
    # Optional separate human/expert layout of the same circuit (same board
    # outline + parts).  Defaults to the placement stored in the source PCB.
    human_pcb: str = ""
    # expert-placed board: its own layout is used as an imitation demonstration
    expert: bool = False
    root: str = "test"            # "test" -> test_circuit/, "expert" -> experts_circuits/
    pcb_file: str = ""            # explicit PCB file name (else the only *.kicad_pcb)
    top_only: bool = False        # use only the top-side footprints (derived board)
    # open-source boards: derived "_prep" board (logos removed, bottom side
    # removed except keep_bottom, placeholder refs renamed), PCB-only netlist,
    # decoupling loops assigned automatically (cap -> nearest IC on its rail)
    prep: bool = False
    keep_bottom: tuple = ()
    auto_decap: bool = False
    split: str = ""               # train / validate / test (open boards)

    @property
    def dir(self) -> Path:
        return {"expert": EXPERT_DIR, "open": OPEN_DIR}.get(self.root, TEST_DIR) / self.folder

    @property
    def sch(self) -> Path | None:
        if self.root == "open":           # old/varied schematics: netlist from the PCB
            return None
        return next(iter(sorted(self.dir.glob("*.kicad_sch"))), None)

    @property
    def pcb(self) -> Path:
        if self.top_only:
            return self.dir / (Path(self.pcb_file).stem + "_toponly.kicad_pcb")
        if self.prep:
            return self.dir / (Path(self.pcb_file).stem + "_prep.kicad_pcb")
        if self.pcb_file:
            return self.dir / self.pcb_file
        return next(p for p in sorted(self.dir.glob("*.kicad_pcb")) if "_toponly" not in p.name)


# Expert boards are dense professional layouts: KiCad's own rule (courtyards
# must not overlap) instead of the converters' 0.2 mm buffer + 0.6 mm gap.
EXPERT_RULES = {"courtyard_clearance": 0.0, "min_gap": 0.2, "edge_clearance": 0.3,
                "connectors_from_expert": True}

CIRCUITS: dict[str, CircuitSpec] = {
    c.name: c for c in [
        CircuitSpec("buck12", "buck", "buck_12V_5V",
                    "12 V -> 5 V buck (paper circuit, fabricated)",
                    human_pcb="test_circuit/buck_12V_5V/expert_layout.kicad_pcb"),
        CircuitSpec("buck28", "buck", "Buck_28V_5V",
                    "28 V -> 5 V buck, different controller and board"),
        CircuitSpec("boost", "boost", "boost_5V_12V",
                    "5 V -> 12 V boost with external MOSFET",
                    role_overrides={"input_nets": ["VCC"], "output_nets": ["/V_out"]}),
        CircuitSpec("flyback", "flyback", "flyback_Converter",
                    "Isolated AC-USB-C flyback converter (open-source design)",
                    role_overrides={"input_nets": ["/L", "/N"],
                                    "output_nets": ["/VBUS"],
                                    "ground_nets": ["GND", "Earth"]}),
        # ── expert-placed boards (imitation demonstrations) ───────────────
        # STM32WB55 board: USB-C power, LDO, SMPS, 2 crystals, RF chain.
        # Critical loops = the high-frequency current loops of a MCU board.
        CircuitSpec("stm32", "mcu", "Stm32",
                    "STM32WB55 RF/USB-C MCU board, 4 layers (expert placement)",
                    expert=True, root="expert", pcb_file="Stm32.kicad_pcb",
                    role_overrides={
                        "input_nets": ["+5V"],
                        # designer rules: courtyards may touch, connectors as in the expert layout
                        "rules": EXPERT_RULES,
                        "fixed": ["H1", "H2", "H3", "H4", "FM1", "FM2", "FM3"],
                        # Tag-Connect pad field and U.FL sit inside the board
                        "not_connectors": ["J3", "J4"],
                        "loops": {
                            "SW_SMPS": ["U1", "L1", "L2", "C14", "C10"],
                            "XTAL_HSE": ["U1", "X2"],
                            "XTAL_LSE": ["U1", "X1", "C17", "C18"],
                            "RF": ["U1", "C15", "L3", "C16", "FLT1", "J4"],
                            "LDO": ["U3", "C1", "C2"],
                            "USB_ESD": ["J1", "U2"],
                            **{f"DECAP_{c}": ["U1", c] for c in
                               ["C4", "C5", "C6", "C7", "C8", "C9", "C11", "C12"]},
                        },
                    }),
        # T-type stimulator power stage (top side of a 2-sided board; the
        # bottom-side gate drivers are not part of the placement problem).
        # Q1/Q2 half bridge VDC-SW-GND, Q3/Q4 bidirectional switch SW-MIDPOINT.
        CircuitSpec("stimulator", "ttype", "Yuqian_TType_Stimulator",
                    "T-type stimulator power stage, top side (expert placement)",
                    expert=True, root="expert", pcb_file="PCB1.kicad_pcb", top_only=True,
                    role_overrides={
                        "input_nets": ["VDC", "+5"],
                        # designer rules: courtyards may touch, connectors as in the expert layout
                        "rules": EXPERT_RULES,
                        "output_nets": ["NetC1_2", "NetJ1_2"],
                        "fixed": ["MH1", "MH2", "MH3", "MH4", "MH5", "MH6"],
                        "not_connectors": ["J2", "P5"],
                        "extra_heat": ["R5"],
                        "loops": {
                            "SW_UPPER": ["Q1", "Q3", "Q4", "C28", "C29", "C32", "C33", "C34", "C35"],
                            "SW_LOWER": ["Q2", "Q3", "Q4", "C30", "C31", "C36", "C37", "C38", "C39"],
                        },
                    }),
    ]
}


# ── open-source boards (stage5/open_boards, see README.md there) ────────────
# Human-designed boards from the "Made with KiCad" gallery.  Mechanical
# interfaces (Pi / Arduino / Nucleo headers, mounting holes) are FIXED.
# Loops: switching / power / crystal / USB loops by hand, decoupling loops
# automatically (auto_decap).  Names starting with "SW" = power loops.
# KiCad's own rule as used by these designers: courtyards may touch, not overlap.
# Edge connectors = connectors the designer put within ~3 mm of the board edge;
# headers / terminals placed inside the board are declared not_connectors.
OPEN_RULES = {"courtyard_clearance": 0.0, "min_gap": 0.0, "edge_clearance": 0.3,
              "connectors_from_expert": True}


def _ob(name, split, folder, pcb, desc, topo, **over):
    keep = tuple(over.pop("keep_bottom", ()))
    return CircuitSpec(name, topo, f"{split}/{folder}", desc, root="open", pcb_file=pcb,
                       prep=True, keep_bottom=keep, auto_decap=True, split=split,
                       role_overrides={"rules": OPEN_RULES, **over})


PI_FIXED = ["RASP_CONN1", "REF1", "REF2", "REF3", "REF4"]
OPEN_BOARDS = [
    # ---------------- train ----------------
    _ob("anavi_flex", "train", "anavi_flex", "RaspberyPI_Hat.kicad_pcb",
        "Raspberry Pi HAT: IR, relay, buzzer, I2C sensors", "pi_hat",
        fixed=PI_FIXED, not_connectors=["JP1", "POT1", "KL1"], extra_connectors=["IRTX1", "IRRX1"],
        input_nets=["+5V"],
        loops={"SW_RELAY": ["REL1", "D2", "Q2"]}),
    _ob("anavi_infrared", "train", "anavi_infrared", "Infra-pHAT.kicad_pcb",
        "Raspberry Pi pHAT: IR transmit / receive", "pi_hat",
        fixed=PI_FIXED, not_connectors=["JP1"], input_nets=["+5V"],
        extra_connectors=["IRTX1", "IRTX2", "IRRX1"],
        ),
    _ob("nucleo2usb", "train", "nucleo2usb", "Nucleo2USB.kicad_pcb",
        "USB OTG shield for NUCLEO-64 (power switches, ESD)", "shield",
        keep_bottom=["X3", "X4"], fixed=["X3", "X4"], extra_connectors=["X1", "X2"],
        loops={"USB_ESD_FS": ["X1", "U3"], "USB_ESD_HS": ["X2", "U4"]}),
    _ob("nuco_v", "train", "nuco_v", "nuco-v.kicad_pcb",
        "STM32H7 NUCLEO-compatible board + debug probe (top side)", "mcu",
        fixed=["X1", "X7", "X2", "X3", "X5", "X6"], extra_connectors=["X8"],
        loops={"XTAL_LSE": ["U1", "Y1", "C2", "C3", "SB5", "SB6"],
               "XTAL_HSE": ["U1", "Y2", "C4", "C5", "SB8", "SB9"],
               "XTAL_BMP": ["U9", "Y3"], "USB_ESD": ["X8", "U8"],
               "VDDA": ["U1", "L1", "C11", "C12", "C21"]}),
    _ob("ilda_dac", "train", "ilda_dac", "ildagenerator.kicad_pcb",
        "16-bit 6-channel DAC, isolated +-15 V DC-DC module", "analog",
        extra_caps=["F1", "F2", "F3", "F4", "F5", "F6"], input_nets=["+5V"],
        not_connectors=["P2", "P4", "P5", "P6", "P7"],
        ),
    _ob("open_smartwatch", "train", "open_smartwatch", "osw.kicad_pcb",
        "ESP32 smartwatch: charger, power mux, LDOs, GPS (top side)", "wearable",
        extra_connectors=["U5", "XS1", "SW1", "SW2", "SW4", "SW5"], not_connectors=["J1"],
        loops={"CHARGER": ["U11", "C1", "C2"], "PWR_MUX": ["U9", "C5", "C6"]}),
    # ---------------- validate ----------------
    _ob("anavi_light", "validate", "anavi_light", "anavi-light.kicad_pcb",
        "Raspberry Pi pHAT: 3-channel 12 V LED strip MOSFET driver", "led_driver",
        fixed=PI_FIXED, extra_connectors=["DC1", "RGB1"], not_connectors=["JP1"],
        input_nets=["Net-(DC1-Pad3)"],
        loops={"SW_OUT": ["RGB1", "Q1", "Q2", "Q3"],
               "GATE_R": ["Q1", "R6"],
               "GATE_G": ["Q2", "R7"], "GATE_B": ["Q3", "R8"]}),
    _ob("anavi_light_ctrl", "validate", "anavi_light_ctrl", "anavi-light-controller.kicad_pcb",
        "ESP8266 WiFi 3-channel 12 V LED strip MOSFET driver + LDO", "led_driver",
        fixed=["MH1", "MH2", "MH3", "MH4"], extra_connectors=["DC1"], not_connectors=["P1"],
        decap_ics=["ESP-12", "V1"], input_nets=["+12V"],
        loops={"SW_OUT": ["J1", "Q1", "Q2", "Q3"],
               "GATE_R": ["Q1", "R6"],
               "GATE_G": ["Q2", "R5"], "GATE_B": ["Q3", "R4"], "LDO": ["V1", "C1", "C2"]}),
    # ---------------- test (power, never trained on) ----------------
    _ob("driverino_bldc", "test", "driverino_bldc", "Driverino-Shield.kicad_pcb",
        "Arduino shield: 36 V BLDC driver MCT8316Z with integrated buck", "motor_driver",
        fixed=["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"], not_connectors=["JP1", "JP2"],
        input_nets=["+36V"], output_nets=["/U", "/V", "/W"],
        loops={"SW_BUCK": ["U1", "L1", "C1"], "SW_VM": ["U1", "C2", "C3", "C4"],
               "CPUMP": ["U1", "C5", "C6"]}),
    _ob("boat_cc60a", "test", "boat_cc60a", "CommonCathode60A.kicad_pcb",
        "8 x 60 A latching relay add-on (load paths terminal-relay-terminal)", "relay",
        fixed=["H101", "H102", "H103", "H104", "J101"], not_connectors=["J101"],
        loops={f"SW_K{k}": ["J102", f"K10{k}", "J103"] for k in range(1, 9)}),
    _ob("boat_relay30a", "test", "boat_relay30a", "NonLatchingNO30A.kicad_pcb",
        "16 x 30 A relay add-on (load paths terminal-relay-terminal)", "relay",
        fixed=["H101", "H102", "H103", "H104", "J101"], not_connectors=["J101"],
        loops={f"SW_K{k}": ["J102", f"K1{k:02d}", "J103"] for k in range(1, 17)}),
]
CIRCUITS.update({c.name: c for c in OPEN_BOARDS})
OPEN_SPLIT = {sp: [c.name for c in OPEN_BOARDS if c.split == sp]
              for sp in ("train", "validate", "test")}

TRAIN_EXPERT = [n for n, c in CIRCUITS.items() if c.expert]


def _make_top_only(spec: CircuitSpec) -> Path:
    """Derived board with only the top-side footprints; footprints without a
    reference (mounting holes / pads imported from Altium) get MH1..MHn.
    The original file is not modified."""
    import pcbnew
    src = spec.dir / spec.pcb_file
    board = pcbnew.LoadBoard(str(src))
    bottom = [fp for fp in board.GetFootprints() if fp.IsFlipped()]
    for fp in bottom:
        board.Delete(fp)
    k = 0
    fps = [fp for fp in board.GetFootprints()]
    for fp in sorted(fps, key=lambda f: (f.GetPosition().x, f.GetPosition().y)):
        if not fp.GetReference():
            k += 1
            fp.SetReference(f"MH{k}")
            fp.SetValue("MountingHole")
    out = spec.pcb
    board.Save(str(out))
    return out


def _make_prep(spec: CircuitSpec) -> Path:
    """Derived board for an open-source design (original file untouched):
    pad-less footprints (logos) removed; bottom footprints removed except
    ``keep_bottom`` (flipped to the top in place: through-hole mechanical
    headers); empty / placeholder / duplicate references renamed (mounting
    holes -> MH1.., others -> XX1..) in position order."""
    import pcbnew
    board = pcbnew.LoadBoard(str(spec.dir / spec.pcb_file))
    for fp in list(board.GetFootprints()):
        if len(fp.Pads()) == 0 or (fp.IsFlipped() and fp.GetReference() not in spec.keep_bottom):
            board.Delete(fp)
    for fp in board.GetFootprints():
        if fp.IsFlipped():
            fp.Flip(fp.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT
                    if hasattr(pcbnew, "FLIP_DIRECTION_LEFT_RIGHT") else False)
    fps = sorted(board.GetFootprints(), key=lambda f: (f.GetPosition().x, f.GetPosition().y))
    seen, k_mh, k_x = {}, 0, 0
    for fp in fps:
        seen[fp.GetReference()] = seen.get(fp.GetReference(), 0) + 1
    for fp in fps:
        r = fp.GetReference()
        if not r or "*" in r or "?" in r or seen.get(r, 0) > 1:
            if "mountinghole" in (str(fp.GetFPID().GetLibItemName()) + fp.GetValue()).lower():
                k_mh += 1
                fp.SetReference(f"MH{k_mh}")
            else:
                k_x += 1
                fp.SetReference(f"XX{k_x}")
    out = spec.pcb
    board.Save(str(out))
    return out


_GROUNDS = {"GND", "PGND", "AGND", "GND_PWR", "0V", "EARTH", "GNDPWR", "DGND", "SGND"}


def _auto_decap_loops(spec: CircuitSpec, comps: dict, human: dict) -> dict:
    """Decoupling loops: every 2-terminal capacitor between a ground and a
    non-ground net is paired with the NEAREST (designer layout) IC that is on
    the same net.  ICs = U*/IC* refs with >= 5 pads, or role_overrides
    ``decap_ics``.  Capacitors already in a hand-made loop are skipped."""
    import math
    over = spec.role_overrides
    g = _GROUNDS | {n.upper().lstrip("/") for n in over.get("ground_nets", [])}
    manual = {r for v in over.get("loops", {}).values() for r in v}

    def nets(r):
        return {p.get("net") for p in comps[r].get("pads", []) or [] if p.get("net")}
    ics = over.get("decap_ics") or [r for r in comps if (r.upper().startswith("U") or
                                    r.upper().startswith("IC")) and len(comps[r].get("pads", []) or []) >= 5]
    caps = [r for r in comps if (r.upper().startswith("C") and r[1:2].isdigit())] + \
           [r for r in over.get("extra_caps", []) if r in comps]
    loops = {}
    for c in caps:
        if c in manual or c not in human:
            continue
        ns = nets(c)
        gnd = {n for n in ns if n.upper().lstrip("/") in g}
        pwr = ns - gnd
        if len(ns) != 2 or len(gnd) != 1:
            continue
        cand = [u for u in ics if u in human and pwr & nets(u)]
        if not cand:
            continue
        hc = human[c]
        u = min(cand, key=lambda u: math.hypot(human[u]["x"] - hc["x"], human[u]["y"] - hc["y"]))
        loops[f"DECAP_{c}"] = [u, c]
    return loops


def _extract_pcb_only(pcb: Path) -> dict:
    """extract_all() equivalent for boards without a KiCad schematic."""
    import pcbnew
    from multicircuit.pcb_extraction import extract_from_pcb
    data = extract_from_pcb(pcb)
    board = pcbnew.LoadBoard(str(pcb))
    vals = {fp.GetReference(): fp.GetValue() for fp in board.GetFootprints()}
    comps = {}
    for ref, c in data["components"].items():
        fp_full = c.get("footprint_full", "")
        comps[ref] = {
            "ref": ref, "value": vals.get(ref, ""),
            "footprint": fp_full.split(":")[-1], "footprint_full": fp_full,
            "footprint_lib": fp_full.split(":")[0] if ":" in fp_full else "",
            "loop_group": None, "courtyard": c["courtyard"], "nets": c["nets"],
            "net_pin_roles": {n: "" for n in c["nets"]},
            "largest_pad": c.get("largest_pad"), "pads": c.get("pads", []),
        }
    return {"board": data["board"], "components": comps}


# ═════════════════════════════════════════════════════════════════════════════
#  CACHE BUILD (KiCad python only)
# ═════════════════════════════════════════════════════════════════════════════

def _human_placement(pcb_path: Path) -> tuple[dict, dict]:
    import pcbnew

    board = pcbnew.LoadBoard(str(pcb_path))
    bbox = board.GetBoardEdgesBoundingBox()
    ox, oy = pcbnew.ToMM(bbox.GetX()), pcbnew.ToMM(bbox.GetY())
    placement, courtyards = {}, {}
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        if not ref or ref.startswith("#"):
            continue
        pos = fp.GetPosition()
        rot = float(fp.GetOrientationDegrees()) % 360.0
        placement[ref] = {
            "x": round(pcbnew.ToMM(pos.x) - ox, 4),
            "y": round(pcbnew.ToMM(pos.y) - oy, 4),
            "rotation": round(rot, 3),
            "side": "back" if fp.IsFlipped() else "front",
        }
        cy = None
        for layer in (pcbnew.F_CrtYd, pcbnew.B_CrtYd):
            try:
                b = fp.GetCourtyard(layer).BBox()
                if b.GetWidth() > 0 and b.GetHeight() > 0:
                    cy = b
                    break
            except Exception:
                pass
        if cy is not None:
            courtyards[ref] = [
                round(pcbnew.ToMM(cy.GetLeft()) - ox, 4),
                round(pcbnew.ToMM(cy.GetTop()) - oy, 4),
                round(pcbnew.ToMM(cy.GetRight()) - ox, 4),
                round(pcbnew.ToMM(cy.GetBottom()) - oy, 4),
            ]
    return placement, courtyards


def build_cache(names: list[str] | None = None, quiet: bool = True) -> None:
    from multicircuit.extraction import extract_all

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name in names or list(CIRCUITS):
        spec = CIRCUITS[name]
        buf = io.StringIO()
        ctx = contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()
        if spec.top_only:
            _make_top_only(spec)
        if spec.prep:
            _make_prep(spec)
        with ctx:
            data = extract_all(spec.sch, spec.pcb) if spec.sch else _extract_pcb_only(spec.pcb)
        human_src = ((CODE_DIR if spec.root == "test" else spec.dir) / spec.human_pcb
                     if spec.human_pcb else spec.pcb)
        human, kicad_cy = _human_placement(human_src)
        missing = sorted(set(data["components"]) - set(human))
        if missing:
            print(f"[cache] {spec.name}: human layout lacks {missing}; using source PCB")
            human_src = spec.pcb
            human, kicad_cy = _human_placement(spec.pcb)
        human = {r: v for r, v in human.items() if r in data["components"]}
        overrides = dict(spec.role_overrides)
        auto_loops = {}
        if spec.auto_decap:
            auto_loops = _auto_decap_loops(spec, data["components"], human)
            overrides["loops"] = {**overrides.get("loops", {}), **auto_loops}
        n_fallback = sum(
            1 for c in data["components"].values()
            if c["courtyard"].get("source") == "fab+pads"
        )
        payload = {
            "name": spec.name,
            "topology": spec.topology,
            "description": spec.description,
            "source_sch": os.path.relpath(spec.sch, CODE_DIR) if spec.sch else "",
            "source_pcb": os.path.relpath(spec.pcb, CODE_DIR),
            "expert": spec.expert,
            "component_data": data,
            "human_placement": human,
            "human_source": os.path.relpath(human_src, CODE_DIR),
            "kicad_courtyards": kicad_cy,
            "role_overrides": overrides,
            "auto_loops": sorted(auto_loops),
            "split": spec.split,
        }
        out = CACHE_DIR / f"{spec.name}.json"
        out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        b = data["board"]
        print(f"[cache] {spec.name:<8} {len(data['components']):>4} parts  "
              f"board {b['width_mm']}x{b['height_mm']} mm  "
              f"fallback courtyards={n_fallback}  -> {out.name}")


# ═════════════════════════════════════════════════════════════════════════════
#  LOADING (any python)
# ═════════════════════════════════════════════════════════════════════════════

def load_circuit(name: str) -> dict:
    """Return the cached payload for ``name`` (see module docstring)."""
    path = CACHE_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing - build it with KiCad's python:\n"
            f'  "C:/Program Files/KiCad/9.0/bin/python.exe" '
            f"multicircuit/circuits.py --build"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def available_circuits() -> list[str]:
    return [n for n in CIRCUITS if (CACHE_DIR / f"{n}.json").exists()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.build:
        build_cache(a.only, quiet=not a.verbose)
    else:
        for n in available_circuits():
            print(n)
