"""
Extraction from PCB file


Source:
    .kicad_pcb


    Data extracted from pcb file:

        i) F_CrtYd courtyard raw coordinates
        ii) board boundary,
        iii) pad-to-net mapping

Courtyard stored as raw coordinates:
    {
        'x_min', 'x_max', 'y_min', 'y_max',   # bounds in footprint-local mm
        'width', 'height',                    # derived: max - min
        'x_offset', 'y_offset',               # courtyard centre offset from origin
    }   

"""

import math
import re
import sys
from pathlib import Path

try:
    import pcbnew
    PCBNEW_AVAILABLE = True
except ImportError:
    PCBNEW_AVAILABLE = False
    

# IPC-7351 nominal courtyard excess used when a footprint has no courtyard.
FALLBACK_COURTYARD_MARGIN_MM = 0.25


def _get_courtyard_coords(fp) -> dict:
    """
    Extract courtyard coordinates in FOOTPRINT-LOCAL mm (zero-rotation frame).

    KiCad's GraphicalItems() returns ABSOLUTE board coordinates for placed
    footprints.  We:
      1. Subtract the footprint's position to get fp-origin-relative vectors.
      2. Un-rotate by the footprint's current orientation so the result is in
         the footprint's own local frame (as if rotation = 0°).

    This is critical: if we skip step 2 and the footprint is already rotated
    in the source PCB, the extracted width/height and centre-offset will be
    in the rotated board frame rather than the local frame the RL env expects.
    That mismatch causes the RL geometry check to approve placements that
    actually overlap in KiCad after export.

    KiCad uses a clockwise rotation convention (positive = CW on screen, Y-down):
      Forward CW θ :  x' =  cos θ · x + sin θ · y
                      y' = -sin θ · x + cos θ · y
      Inverse (un-rotate, CCW θ):
                      lx =  cos θ · bx - sin θ · by
                      ly =  sin θ · bx + cos θ · by
    """
    ref  = fp.GetReference()
    pos  = fp.GetPosition()
    fp_x = pcbnew.ToMM(pos.x)
    fp_y = pcbnew.ToMM(pos.y)

    # Inverse-rotation coefficients to convert board-relative → local-frame.
    rot_deg = fp.GetOrientationDegrees()
    theta   = math.radians(rot_deg)
    cos_t   = math.cos(theta)
    sin_t   = math.sin(theta)

    def _to_local(bx: float, by: float):
        return cos_t * bx - sin_t * by, sin_t * bx + cos_t * by

    local_xs, local_ys = [], []

    def _add_bbox(bbox):
        left   = pcbnew.ToMM(bbox.GetLeft())   - fp_x
        right  = pcbnew.ToMM(bbox.GetRight())  - fp_x
        top    = pcbnew.ToMM(bbox.GetTop())    - fp_y
        bottom = pcbnew.ToMM(bbox.GetBottom()) - fp_y
        for bx, by in [(left, top), (right, top), (right, bottom), (left, bottom)]:
            lx, ly = _to_local(bx, by)
            local_xs.append(lx); local_ys.append(ly)

    # 1) Real courtyard (front or back side).  The axis-aligned bounding box of
    #    each courtyard primitive is used so that circles, arcs and polygons are
    #    handled as well as lines/rectangles.
    #    Boards imported from Altium keep the courtyard on a USER layer named
    #    e.g. "Top Courtyard" -> any layer whose name contains "courtyard".
    board = fp.GetBoard()

    def _lname(item):
        try:
            return board.GetLayerName(item.GetLayer()).lower() if board else ""
        except Exception:
            return ""

    crtyd_layers = {pcbnew.F_CrtYd, pcbnew.B_CrtYd}
    for item in fp.GraphicalItems():
        if item.GetClass() == "PCB_SHAPE" and (item.GetLayer() in crtyd_layers
                                                or "courtyard" in _lname(item)):
            _add_bbox(item.GetBoundingBox())

    source = "courtyard"
    if not local_xs or (max(local_xs) - min(local_xs)) <= 1e-6             or (max(local_ys) - min(local_ys)) <= 1e-6:
        # 2) Fallback for footprints without a courtyard (common in older or
        #    hand-made libraries): union of fabrication outline and pads,
        #    expanded by the IPC-7351 nominal courtyard excess.
        local_xs, local_ys = [], []
        fab_layers = {pcbnew.F_Fab, pcbnew.B_Fab}
        for item in fp.GraphicalItems():
            # fab outline, or Altium-style "Assembly" / "3D Body" user layers
            if item.GetClass() == "PCB_SHAPE" and (
                    item.GetLayer() in fab_layers
                    or any(k in _lname(item) for k in ("assembly", "3d body"))):
                _add_bbox(item.GetBoundingBox())
        for pad in fp.Pads():
            _add_bbox(pad.GetBoundingBox())
        if local_xs:
            m = FALLBACK_COURTYARD_MARGIN_MM
            local_xs = [min(local_xs) - m, max(local_xs) + m]
            local_ys = [min(local_ys) - m, max(local_ys) + m]
            source = "fab+pads"

    if not local_xs or not local_ys:
        raise ValueError(
            f"\n[extraction] ERROR: No F_CrtYd courtyard found for '{ref}'.\n"
            f"  Fix: Open '{ref}' in KiCad PCB editor and draw a courtyard "
            f"rectangle on the F.CrtYd layer."
        )

    x_min = round(min(local_xs), 4)
    x_max = round(max(local_xs), 4)
    y_min = round(min(local_ys), 4)
    y_max = round(max(local_ys), 4)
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
        "source":   source,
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


def _pad_local_frame(fp):
    """Return footprint origin and board-to-local rotation helper."""
    ref = fp.GetReference()
    pos = fp.GetPosition()
    fp_x = pcbnew.ToMM(pos.x)
    fp_y = pcbnew.ToMM(pos.y)

    rot_deg = fp.GetOrientationDegrees()
    theta = math.radians(rot_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    def to_local(board_x_mm: float, board_y_mm: float):
        bx = board_x_mm - fp_x
        by = board_y_mm - fp_y
        return cos_t * bx - sin_t * by, sin_t * bx + cos_t * by

    return fp_x, fp_y, to_local


def _get_pad_infos(fp):
    """Return all pads with local offsets from the footprint origin."""
    _, _, to_local = _pad_local_frame(fp)
    pads = []
    for pad in fp.Pads():
        size = pad.GetSize()
        sx = pcbnew.ToMM(size.x)
        sy = pcbnew.ToMM(size.y)
        area = sx * sy
        if area <= 0:
            continue

        pad_pos = pad.GetPosition()
        lx, ly = to_local(pcbnew.ToMM(pad_pos.x), pcbnew.ToMM(pad_pos.y))
        pads.append({
            "number": str(pad.GetNumber()),
            "net": pad.GetNetname(),
            "area_mm2": round(area, 4),
            "width_mm": round(sx, 4),
            "height_mm": round(sy, 4),
            "x_offset": round(lx, 4),
            "y_offset": round(ly, 4),
        })
    return pads


def _get_largest_pad_info(fp):
    """Return the largest pad area and local offset from the footprint origin."""
    ref = fp.GetReference()
    pads = _get_pad_infos(fp)
    if not pads:
        print(f"[extraction] WARNING: no pads found for {ref}")
        return None

    largest = None
    for info in pads:
        if largest is None or info["area_mm2"] > largest["area_mm2"]:
            largest = info
    return largest

def extract_from_pcb(pcb_path: Path) -> dict:
    """Parse .kicad_pcb → board info + per-component courtyard + nets."""
    if not PCBNEW_AVAILABLE:
        raise EnvironmentError(
            "[extraction] ERROR: pcbnew not available. "
            "KiCad must be installed."
        )

    board  = pcbnew.LoadBoard(str(pcb_path))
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
            "largest_pad":    _get_largest_pad_info(fp),
            "pads":           _get_pad_infos(fp),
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

    print(f"\n[extraction] Courtyard coordinates (F_CrtYd, footprint-LOCAL mm, un-rotated):")
    print(f"  {'Ref':<5} {'rot°':>5} {'x_min':>7} {'x_max':>7} {'y_min':>7} "
        f"{'y_max':>7} {'width':>7} {'height':>7} {'x_off':>7} {'y_off':>7}")
    print(f"  {'-'*78}")
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        if ref not in comp_data:
            continue
        c   = comp_data[ref]["courtyard"]
        rot = fp.GetOrientationDegrees()
        print(f"  {ref:<5} {rot:>5.1f} {c['x_min']:>7.3f} {c['x_max']:>7.3f} "
            f"{c['y_min']:>7.3f} {c['y_max']:>7.3f} "
            f"{c['width']:>7.3f} {c['height']:>7.3f} "
            f"{c['x_offset']:>7.3f} {c['y_offset']:>7.3f}")

    return {"board": board_info, "components": comp_data}
