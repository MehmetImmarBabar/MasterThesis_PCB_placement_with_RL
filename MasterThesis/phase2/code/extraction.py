"""
extraction.py
=============
Phase 2 data extraction from KiCad files.

Pulls from TWO sources (each has what the other lacks):
  .kicad_sch  → loop_group annotations, net connectivity,
                component values, on_board flag
  .kicad_pcb  → footprint physical dimensions (courtyard w/h),
                board boundary

Public API (called by graph.py and main_test.py):
  extract_all(sch_path, pcb_path) -> ComponentData

Where ComponentData is a dict keyed by ref designator:
  {
    'U1': {
        'ref':        'U1',
        'value':      'LM2596S-5',
        'footprint':  'TO-263-5_TabPin3',
        'loop_group': 'SW',          # None if unlabelled
        'nets':       {'VIN': 'pin1', 'OUT': 'pin2', ...},
        'width_mm':   10.4,          # courtyard bounding box
        'height_mm':  8.6,
    },
    ...
  }
"""

import re
import sys
from pathlib import Path

# ── pcbnew import (KiCad Python API) ─────────────────────────────────────────
try:
    import pcbnew
    PCBNEW_AVAILABLE = True
except ImportError:
    PCBNEW_AVAILABLE = False


# ═════════════════════════════════════════════════════════════════════════════
#  SCHEMATIC EXTRACTION  (.kicad_sch)
# ═════════════════════════════════════════════════════════════════════════════

def _split_symbol_blocks(text: str) -> list:
    """Walk parenthesis depth to extract top-level (symbol ...) blocks."""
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
    """
    Extract (property "Name" "Value") pairs and on_board flag
    from a single symbol block.
    """
    fields = {}

    for m in re.finditer(r'\(property\s+"([^"]+)"\s+"([^"]*)"', block):
        fields[m.group(1)] = m.group(2)

    # on_board flag lives outside property tags: (on_board yes/no)
    m = re.search(r'\(on_board\s+(yes|no)\)', block)
    if m:
        fields["_on_board"] = m.group(1)

    return fields


def _extract_net_pins(block: str) -> dict:
    """
    Extract which nets each pin connects to from a symbol block.
    Returns { net_name: pin_number, ... }
    This is approximate from the schematic — PCB netlist is authoritative,
    but useful for graph edge construction when pcbnew is unavailable.
    """
    # KiCad sch format: (pin "number" (net "net_name"))
    nets = {}
    for m in re.finditer(r'\(pin\s+"([^"]+)".*?\(net\s+"([^"]+)"\)', block, re.DOTALL):
        nets[m.group(2)] = m.group(1)
    return nets


def _is_placeable(ref: str, fields: dict) -> bool:
    """
    True only for real, board-mounted components.
    Excludes: #PWR/#FLG symbols, bare library stubs (C/D/L/R/U/V),
              simulation sources (on_board = no).
    """
    if ref.startswith("#"):
        return False
    if not any(c.isdigit() for c in ref):
        return False
    if fields.get("_on_board") == "no":
        return False
    return True


def extract_from_schematic(sch_path: Path) -> dict:
    """
    Parse .kicad_sch and return placeable components with all schematic data.

    Returns:
        { 'C1': {'ref': 'C1', 'value': '220u', 'footprint': '....',
                 'loop_group': 'SW', '_on_board': 'yes',
                 'net_pins': {...}},
          ... }
    """
    text = sch_path.read_text(encoding="utf-8")
    all_comps = {}

    for block in _split_symbol_blocks(text):
        fields = _extract_symbol_fields(block)
        ref = fields.get("Reference")
        if not ref:
            continue
        fields["ref"]      = ref
        fields["value"]    = fields.get("Value", "")
        fields["footprint"]= fields.get("Footprint", "").split(":")[-1]
        fields["loop_group"] = fields.get("loop_group", None)
        fields["net_pins"] = _extract_net_pins(block)
        all_comps[ref] = fields

    placeable = {r: f for r, f in all_comps.items() if _is_placeable(r, f)}

    excluded = sorted(set(all_comps) - set(placeable))
    print(f"[extraction] Schematic symbols      : {len(all_comps)}")
    print(f"[extraction] Excluded (non-placeable): {len(excluded)} → {excluded}")
    print(f"[extraction] Placeable components    : {len(placeable)}")

    return placeable


# ═════════════════════════════════════════════════════════════════════════════
#  PCB FILE EXTRACTION  (.kicad_pcb)  — via pcbnew API
# ═════════════════════════════════════════════════════════════════════════════

def _courtyard_size_mm(fp) -> tuple:
    """
    Return (width_mm, height_mm) of a footprint's courtyard bounding box.
    Falls back to fab-layer bounding box if courtyard is absent.
    """
    IU_TO_MM = 1e-6   # KiCad internal units → mm (for pcbnew < 7)

    try:
        # pcbnew >= 7: values already in mm via ToMM()
        bbox = fp.GetCourtyard(pcbnew.F_CrtYd).GetBoundingBox()
        w = pcbnew.ToMM(bbox.GetWidth())
        h = pcbnew.ToMM(bbox.GetHeight())
        if w > 0 and h > 0:
            return round(w, 4), round(h, 4)
    except Exception:
        pass

    # Fallback: footprint bounding box
    bbox = fp.GetBoundingBox(False, False)
    w = pcbnew.ToMM(bbox.GetWidth())
    h = pcbnew.ToMM(bbox.GetHeight())
    return round(max(w, 0.5), 4), round(max(h, 0.5), 4)


def _board_dimensions_mm(board) -> dict:
    """Return board outline bounding box as a dict with origin + size."""
    bbox = board.GetBoardEdgesBoundingBox()
    return {
        "width_mm":   round(pcbnew.ToMM(bbox.GetWidth()),  2),
        "height_mm":  round(pcbnew.ToMM(bbox.GetHeight()), 2),
        "origin_x_mm": round(pcbnew.ToMM(bbox.GetX()),     3),
        "origin_y_mm": round(pcbnew.ToMM(bbox.GetY()),     3),
    }


def _nets_from_pcb(board) -> dict:
    """
    Extract net membership from PCB footprint pads.
    Returns { ref: { net_name: pad_number, ... }, ... }
    """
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
    """
    Parse .kicad_pcb and return physical data per component.

    Returns:
        {
          'board': {'width_mm': 80.0, 'height_mm': 60.0},
          'components': {
              'U1': {'width_mm': 10.4, 'height_mm': 8.6,
                     'nets': {'VIN': '1', 'OUT': '2', ...}},
              ...
          }
        }
    """
    if not PCBNEW_AVAILABLE:
        print("[extraction] WARNING: pcbnew not available — "
              "footprint sizes will be estimated from value strings.")
        return _estimate_sizes_fallback()

    board = pcbnew.LoadBoard(str(pcb_path))
    board_info = _board_dimensions_mm(board)
    nets_by_ref = _nets_from_pcb(board)

    comp_data = {}
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        if not ref or ref.startswith("#"):
            continue
        w, h = _courtyard_size_mm(fp)
        comp_data[ref] = {
            "width_mm":  w,
            "height_mm": h,
            "nets":      nets_by_ref.get(ref, {}),
        }

    print(f"[extraction] Board size              : "
          f"{board_info['width_mm']} × {board_info['height_mm']} mm")
    print(f"[extraction] Board origin (KiCad)    : "
          f"({board_info['origin_x_mm']}, {board_info['origin_y_mm']}) mm")
    print(f"[extraction] Footprints in PCB       : {len(comp_data)}")

    return {
        "board":      board_info,
        "components": comp_data,
    }


def _estimate_sizes_fallback() -> dict:
    """
    Rough size estimates when pcbnew is unavailable (e.g. running outside KiCad).
    Only used as a last resort — real courtyard data is always preferred.
    """
    print("[extraction] Using fallback size estimates (pcbnew unavailable).")
    return {
        "board": {"width_mm": 80.0, "height_mm": 60.0},
        "components": {},
    }


# ═════════════════════════════════════════════════════════════════════════════
#  MERGE — single unified component dict
# ═════════════════════════════════════════════════════════════════════════════

def extract_all(sch_path: Path, pcb_path: Path) -> dict:
    """
    Master extraction function. Merges schematic + PCB data.

    Called by graph.py:
        component_data = extract_all(SCH_PATH, PCB_PATH)

    Returns unified dict:
    {
      'board': {'width_mm': 80.0, 'height_mm': 60.0},
      'components': {
          'U1': {
              'ref':        'U1',
              'value':      'LM2596S-5',
              'footprint':  'TO-263-5_TabPin3',
              'loop_group': 'SW',
              'width_mm':   10.4,
              'height_mm':  8.6,
              'nets':       {'VIN': '1', 'OUT': '2', 'GND': '3'},
          },
          ...
      }
    }
    """
    print("\n[extraction] ── Schematic ──────────────────────────────────────")
    sch_data = extract_from_schematic(sch_path)

    print("\n[extraction] ── PCB File ───────────────────────────────────────")
    pcb_data = extract_from_pcb(pcb_path)

    # Merge: start from schematic (has loop_group), add physical data from PCB
    merged = {}
    for ref, sch_fields in sch_data.items():

        pcb_comp = pcb_data["components"].get(ref, {})

        # PCB nets are authoritative (include all pads); schematic nets are fallback
        nets = pcb_comp.get("nets") or sch_fields.get("net_pins", {})

        merged[ref] = {
            "ref":        ref,
            "value":      sch_fields.get("value", ""),
            "footprint":  sch_fields.get("footprint", ""),
            "loop_group": sch_fields.get("loop_group"),        # SW or None
            "width_mm":   pcb_comp.get("width_mm",  1.0),     # fallback 1mm
            "height_mm":  pcb_comp.get("height_mm", 1.0),
            "nets":       nets,
        }

    result = {
        "board":      pcb_data.get("board", {"width_mm": 80.0, "height_mm": 60.0}),
        "components": merged,
    }

    print(f"\n[extraction] ── Merged ─────────────────────────────────────────")
    print(f"[extraction] Final placeable components: {len(merged)}")
    sw = [r for r, d in merged.items() if d["loop_group"] == "SW"]
    print(f"[extraction] Switching loop (SW)       : {sw}")
    board = result["board"]
    print(f"[extraction] Board                     : "
          f"{board['width_mm']} × {board['height_mm']} mm  "
          f"origin=({board.get('origin_x_mm',0)}, {board.get('origin_y_mm',0)})\n")

    return result


# ═════════════════════════════════════════════════════════════════════════════
#  QUICK SELF-TEST  (python extraction.py)
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    BASE = Path(r"C:\Users\ekung\Desktop\KU Lueven\Master Thesis"
                r"\Buck_converter\RL-code\phase2\pcb_circuit_file")

    SCH_PATH = BASE / "Buck_converter.kicad_sch"
    PCB_PATH = BASE / "Buck_converter.kicad_pcb"

    for p in [SCH_PATH, PCB_PATH]:
        if not p.exists():
            print(f"ERROR: File not found → {p}")
            sys.exit(1)

    data = extract_all(SCH_PATH, PCB_PATH)

    print("=" * 65)
    print(f"  {'Ref':<8} {'Value':<12} {'loop_group':<14} "
          f"{'W mm':<8} {'H mm':<8} Nets")
    print("-" * 65)
    for ref, d in sorted(data["components"].items()):
        nets_str = ", ".join(list(d["nets"].keys())[:3])   # first 3 nets
        print(f"  {ref:<8} {d['value']:<12} "
              f"{str(d['loop_group']):<14} "
              f"{d['width_mm']:<8} {d['height_mm']:<8} {nets_str}")
