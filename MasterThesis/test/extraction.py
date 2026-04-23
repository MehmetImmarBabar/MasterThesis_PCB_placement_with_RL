"""
extraction.py
=============
Generalised data extraction from KiCad files.

Works with any small-to-medium power electronics circuit.

Sources:
  .kicad_sch  → loop_group annotations, component values,
                footprint names (full + short), on_board flag
  .kicad_pcb  → F_CrtYd courtyard raw coordinates (footprint-local mm),
                board boundary, pad-to-net mapping

Courtyard stored as raw coordinates:
  {
    'x_min', 'x_max', 'y_min', 'y_max',   # bounds in footprint-local mm
    'width', 'height',                    # derived: max - min
    'x_offset', 'y_offset',               # courtyard centre offset from origin
  }

All downstream code reads these. Width/height/offset are never assumed centred.

Public API:
  extract_all(sch_path, pcb_path) -> dict
"""

import re
import sys
from pathlib import Path

try:
    import pcbnew
    PCBNEW_AVAILABLE = True
except ImportError:
    PCBNEW_AVAILABLE = False


# ═════════════════════════════════════════════════════════════════════════════
#  SCHEMATIC  (.kicad_sch)
# ═════════════════════════════════════════════════════════════════════════════

def _split_symbol_blocks(text: str) -> list:
    """Extract top-level (symbol ...) blocks via parenthesis-depth walk."""
    blocks = []
    i = 0
    while i < len(text):
        if text[i:i+7] == "(symbol":
            depth, start = 0, i
            while i < len(text):
                if   text[i] == "(": depth += 1
                elif text[i] == ")":
                    depth -= 1
                    if depth == 0:
                        blocks.append(text[start:i+1])
                        break
                i += 1
        i += 1
    return blocks


def _extract_symbol_fields(block: str) -> dict:
    fields = {}
    for m in re.finditer(r'\(property\s+"([^"]+)"\s+"([^"]*)"', block):
        fields[m.group(1)] = m.group(2)
    m = re.search(r'\(on_board\s+(yes|no)\)', block)
    if m:
        fields["_on_board"] = m.group(1)
    return fields


def _extract_net_pins(block: str) -> dict:
    """Fallback net extraction from schematic — PCB is authoritative."""
    nets = {}
    for m in re.finditer(r'\(pin\s+"([^"]+)".*?\(net\s+"([^"]+)"\)',
                         block, re.DOTALL):
        nets[m.group(2)] = m.group(1)
    return nets


def _is_placeable(ref: str, fields: dict) -> bool:
    """Filter out power symbols, library stubs, and simulation sources."""
    if ref.startswith("#"):
        return False
    if not any(c.isdigit() for c in ref):
        return False
    if fields.get("_on_board") == "no":
        return False
    return True


def extract_from_schematic(sch_path: Path) -> dict:
    """Parse .kicad_sch → placeable components with schematic fields."""
    text = sch_path.read_text(encoding="utf-8")
    all_comps = {}

    for block in _split_symbol_blocks(text):
        fields = _extract_symbol_fields(block)
        ref = fields.get("Reference")
        if not ref:
            continue

        raw_fp = fields.get("Footprint", "")
        fields["ref"]            = ref
        fields["value"]          = fields.get("Value", "")
        fields["footprint_full"] = raw_fp                          # library:name
        fields["footprint"]      = raw_fp.split(":")[-1]           # name only
        fields["footprint_lib"]  = raw_fp.split(":")[0] if ":" in raw_fp else ""
        fields["loop_group"]     = fields.get("loop_group", None)
        fields["net_pins"]       = _extract_net_pins(block)
        all_comps[ref]           = fields

    placeable = {r: f for r, f in all_comps.items() if _is_placeable(r, f)}
    excluded  = sorted(set(all_comps) - set(placeable))

    print(f"[extraction] Schematic symbols       : {len(all_comps)}")
    print(f"[extraction] Excluded (non-placeable): {len(excluded)} → {excluded}")
    print(f"[extraction] Placeable components    : {len(placeable)}")

    return placeable


# ═════════════════════════════════════════════════════════════════════════════
#  PCB FILE  (.kicad_pcb)  — F_CrtYd raw coordinates in footprint-local mm
# ═════════════════════════════════════════════════════════════════════════════

def _get_courtyard_coords(fp) -> dict:
    """
    Extract courtyard coordinates in FOOTPRINT-LOCAL mm.

    KiCad GraphicalItems() returns absolute board coordinates for placed
    footprints. We subtract the footprint's own position to convert to local.

    Returns raw coordinates plus derived width/height/offset.
    """
    ref  = fp.GetReference()
    pos  = fp.GetPosition()
    fp_x = pcbnew.ToMM(pos.x)
    fp_y = pcbnew.ToMM(pos.y)

    xs, ys = [], []

    for item in fp.GraphicalItems():
        if item.GetLayer() != pcbnew.F_CrtYd:
            continue

        if hasattr(item, 'GetStart') and hasattr(item, 'GetEnd'):
            xs.append(pcbnew.ToMM(item.GetStart().x) - fp_x)
            ys.append(pcbnew.ToMM(item.GetStart().y) - fp_y)
            xs.append(pcbnew.ToMM(item.GetEnd().x)   - fp_x)
            ys.append(pcbnew.ToMM(item.GetEnd().y)   - fp_y)
        elif hasattr(item, 'GetBoundingBox'):
            bbox = item.GetBoundingBox()
            xs.extend([pcbnew.ToMM(bbox.GetLeft())  - fp_x,
                       pcbnew.ToMM(bbox.GetRight()) - fp_x])
            ys.extend([pcbnew.ToMM(bbox.GetTop())    - fp_y,
                       pcbnew.ToMM(bbox.GetBottom()) - fp_y])

    if not xs or not ys:
        raise ValueError(
            f"\n[extraction] ERROR: No F_CrtYd courtyard found for '{ref}'.\n"
            f"  Fix: Open '{ref}' in KiCad PCB editor and draw a courtyard "
            f"rectangle on the F.CrtYd layer."
        )

    x_min = round(min(xs), 4)
    x_max = round(max(xs), 4)
    y_min = round(min(ys), 4)
    y_max = round(max(ys), 4)
    width  = round(x_max - x_min, 4)
    height = round(y_max - y_min, 4)

    if width <= 0 or height <= 0:
        raise ValueError(
            f"\n[extraction] ERROR: Courtyard for '{ref}' has zero size.\n"
            f"  Fix: Redraw the courtyard for '{ref}' in KiCad."
        )

    return {
        "x_min":    x_min,
        "x_max":    x_max,
        "y_min":    y_min,
        "y_max":    y_max,
        "width":    width,
        "height":   height,
        "x_offset": round((x_max + x_min) / 2, 4),
        "y_offset": round((y_max + y_min) / 2, 4),
    }


def _get_board_info_mm(board) -> dict:
    bbox = board.GetBoardEdgesBoundingBox()
    return {
        "width_mm":    round(pcbnew.ToMM(bbox.GetWidth()),  2),
        "height_mm":   round(pcbnew.ToMM(bbox.GetHeight()), 2),
        "origin_x_mm": round(pcbnew.ToMM(bbox.GetX()),      3),
        "origin_y_mm": round(pcbnew.ToMM(bbox.GetY()),      3),
    }


def _get_nets_from_pcb(board) -> dict:
    nets_by_ref = {}
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        nets_by_ref[ref] = {}
        for pad in fp.Pads():
            net_name = pad.GetNetname()
            pad_num  = pad.GetNumber()
            if net_name:
                nets_by_ref[ref][net_name] = pad_num
    return nets_by_ref


def extract_from_pcb(pcb_path: Path) -> dict:
    """Parse .kicad_pcb → board info + per-component courtyard + nets."""
    if not PCBNEW_AVAILABLE:
        raise EnvironmentError(
            "[extraction] ERROR: pcbnew not available. "
            "KiCad must be installed."
        )

    board       = pcbnew.LoadBoard(str(pcb_path))
    board_info  = _get_board_info_mm(board)
    nets_by_ref = _get_nets_from_pcb(board)

    comp_data         = {}
    missing_courtyard = []

    for fp in board.GetFootprints():
        ref = fp.GetReference()
        if not ref or ref.startswith("#"):
            continue

        # Get full footprint ID from PCB (more reliable than schematic)
        try:
            fp_id_full = fp.GetFPIDAsString()   # "Library:FootprintName"
        except AttributeError:
            fp_id_full = ""

        try:
            courtyard = _get_courtyard_coords(fp)
        except ValueError as e:
            missing_courtyard.append(str(e))
            continue

        comp_data[ref] = {
            "courtyard":      courtyard,
            "nets":           nets_by_ref.get(ref, {}),
            "footprint_full": fp_id_full,
        }

    if missing_courtyard:
        print("\n" + "=" * 65)
        print("  COURTYARD ERRORS — Fix in KiCad before continuing")
        print("=" * 65)
        for msg in missing_courtyard:
            print(msg)
        raise ValueError(
            f"\n[extraction] {len(missing_courtyard)} footprint(s) missing "
            f"courtyard data. Fix in KiCad and re-run."
        )

    print(f"[extraction] Board size              : "
          f"{board_info['width_mm']} × {board_info['height_mm']} mm")
    print(f"[extraction] Board origin (KiCad)    : "
          f"({board_info['origin_x_mm']}, {board_info['origin_y_mm']}) mm")
    print(f"[extraction] Footprints extracted    : {len(comp_data)}")

    print(f"\n[extraction] Courtyard coordinates (F_CrtYd, footprint-local mm):")
    print(f"  {'Ref':<5} {'x_min':>7} {'x_max':>7} {'y_min':>7} "
          f"{'y_max':>7} {'width':>7} {'height':>7} {'x_off':>7} {'y_off':>7}")
    print(f"  {'-'*70}")
    for ref, d in sorted(comp_data.items()):
        c = d["courtyard"]
        print(f"  {ref:<5} {c['x_min']:>7.3f} {c['x_max']:>7.3f} "
              f"{c['y_min']:>7.3f} {c['y_max']:>7.3f} "
              f"{c['width']:>7.3f} {c['height']:>7.3f} "
              f"{c['x_offset']:>7.3f} {c['y_offset']:>7.3f}")

    return {"board": board_info, "components": comp_data}


# ═════════════════════════════════════════════════════════════════════════════
#  MERGE
# ═════════════════════════════════════════════════════════════════════════════

def extract_all(sch_path: Path, pcb_path: Path) -> dict:
    """Merge schematic + PCB data into one dict keyed by ref designator."""
    print("\n[extraction] ── Schematic (.kicad_sch) ─────────────────────────")
    sch_data = extract_from_schematic(sch_path)

    print("\n[extraction] ── PCB File (.kicad_pcb) ──────────────────────────")
    pcb_data = extract_from_pcb(pcb_path)

    merged  = {}
    no_pcb  = []

    for ref, sch_fields in sch_data.items():
        pcb_comp = pcb_data["components"].get(ref)
        if pcb_comp is None:
            no_pcb.append(ref)
            continue

        nets = pcb_comp["nets"] if pcb_comp["nets"] else sch_fields.get("net_pins", {})

        # PCB footprint_full is authoritative; fall back to schematic
        fp_full = pcb_comp.get("footprint_full") or sch_fields.get("footprint_full", "")

        merged[ref] = {
            "ref":            ref,
            "value":          sch_fields.get("value", ""),
            "footprint":      sch_fields.get("footprint", ""),
            "footprint_full": fp_full,
            "footprint_lib":  fp_full.split(":")[0] if ":" in fp_full else "",
            "loop_group":     sch_fields.get("loop_group"),
            "courtyard":      pcb_comp["courtyard"],
            "nets":           nets,
        }

    if no_pcb:
        print(f"\n[extraction] WARNING: {len(no_pcb)} schematic components "
              f"not found in PCB: {no_pcb}")

    result = {"board": pcb_data["board"], "components": merged}

    sw = [r for r, d in merged.items() if d["loop_group"] == "SW"]
    b  = result["board"]
    print(f"\n[extraction] ── Merged ─────────────────────────────────────────")
    print(f"[extraction] Final placeable components : {len(merged)}")
    print(f"[extraction] Switching loop (SW)        : {sw}")
    print(f"[extraction] Board                      : "
          f"{b['width_mm']} × {b['height_mm']} mm  "
          f"origin=({b['origin_x_mm']}, {b['origin_y_mm']})\n")

    return result


# ═════════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    BASE = Path(__file__).parent
    SCH_PATH = BASE / "test_circuit" / "test.kicad_sch"
    PCB_PATH = BASE / "test_circuit" / "test.kicad_pcb"

    for p in [SCH_PATH, PCB_PATH]:
        if not p.exists():
            print(f"ERROR: File not found → {p}")
            sys.exit(1)

    data = extract_all(SCH_PATH, PCB_PATH)

    print("=" * 85)
    print(f"  {'Ref':<5} {'Value':<10} {'loop_group':<12} "
          f"{'width':>7} {'height':>7} {'x_off':>7} {'y_off':>7}  Footprint")
    print("-" * 85)
    for ref, d in sorted(data["components"].items()):
        c = d["courtyard"]
        print(f"  {ref:<5} {d['value']:<10} {str(d['loop_group']):<12} "
              f"{c['width']:>7.3f} {c['height']:>7.3f} "
              f"{c['x_offset']:>7.3f} {c['y_offset']:>7.3f}  "
              f"{d['footprint_full']}")
