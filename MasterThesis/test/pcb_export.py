"""
pcb_export.py
=============
Writes RL-optimised component positions back to a .kicad_pcb file.

The source PCB is NEVER overwritten — results always saved to a new file.

Works with any power electronics circuit.  Connector references are read
from the trained environment (env.connector_refs) — no refs are hardcoded.

── CONNECTOR ROTATION TUNING ────────────────────────────────────────────────
The rotation applied to a connector placed on a board edge is:

    rotation = (CONNECTOR_BASE_ROTATION + EDGE_ROTATION_OFFSET[edge]) % 360

Where EDGE_ROTATION_OFFSET = {top:0, right:90, bottom:180, left:270}.

If connectors face inward after export, adjust CONNECTOR_BASE_ROTATION:
    0   → wire-entry faces top  (default)
    90  → wire-entry faces right
    180 → wire-entry faces bottom
    270 → wire-entry faces left

If a SINGLE connector is still wrong after adjusting the base, add it to
CONNECTOR_ROTATION_OVERRIDE with its correct absolute rotation, e.g.:
    CONNECTOR_ROTATION_OVERRIDE = {"J2": 180}

No overrides are set by default — the base formula works for most footprints.
─────────────────────────────────────────────────────────────────────────────
"""

import sys
from pathlib import Path

try:
    import pcbnew
    PCBNEW_AVAILABLE = True
except ImportError:
    PCBNEW_AVAILABLE = False


# ── TUNE THESE if connectors face the wrong direction after export ────────────

# Rotation when the connector's wire-entry faces the top edge (0° = top)
CONNECTOR_BASE_ROTATION = 0

# Per-connector absolute rotation override.
# Set to None for a ref to use the base formula; set to a float to fix it.
# Example: {"J2": 180.0}  means J2 is always 180°, regardless of which edge.
CONNECTOR_ROTATION_OVERRIDE: dict = {}

# Per-component rotation override for ICs / special packages.
# Use only if a specific footprint requires a fixed orientation.
# Example: {"U1": 0.0}
COMPONENT_ROTATION_OVERRIDE: dict = {}

EDGE_ROTATION_OFFSET = {
    "top":    0,
    "right":  90,
    "bottom": 180,
    "left":   270,
}


def _connector_rotation_for_edge(ref: str, edge: str) -> float:
    """Return correct outward-facing rotation for a connector on a given edge."""
    override = CONNECTOR_ROTATION_OVERRIDE.get(ref)
    if override is not None:
        return float(override)
    offset = EDGE_ROTATION_OFFSET.get(edge, 0)
    return float((CONNECTOR_BASE_ROTATION + offset) % 360)


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN EXPORT FUNCTION
# ═════════════════════════════════════════════════════════════════════════════

def export_to_kicad(env, source_pcb_path: Path, output_path: Path) -> dict:
    """
    Move each footprint to its RL-optimised position and save a new PCB file.

    Args:
        env:             Trained PCBPlacementEnv after a completed episode
        source_pcb_path: Path to the original .kicad_pcb (never modified)
        output_path:     Path to write the new RL-optimised .kicad_pcb

    Returns:
        report: dict with placement details for logging and comparison
    """
    if not PCBNEW_AVAILABLE:
        print("[export] ERROR: pcbnew not available. "
              "Install KiCad to enable PCB export.")
        return {}

    if not source_pcb_path.exists():
        print(f"[export] ERROR: Source PCB not found → {source_pcb_path}")
        return {}

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[export] Loading source PCB ← {source_pcb_path.name}")
    board = pcbnew.LoadBoard(str(source_pcb_path))

    # ── Board origin in KiCad absolute coordinates ────────────────────────
    # RL environment uses (0,0) = board corner.
    # KiCad uses absolute coordinates — board may start at e.g. (90mm, 60mm).
    bbox     = board.GetBoardEdgesBoundingBox()
    origin_x = pcbnew.ToMM(bbox.GetX())
    origin_y = pcbnew.ToMM(bbox.GetY())
    print(f"[export] Board origin in KiCad : ({origin_x:.3f}, {origin_y:.3f}) mm")

    # Auto-detect connector refs from env (no hardcoding)
    connector_refs = getattr(env, "connector_refs", set())

    report  = {}
    moved   = []
    skipped = []

    for fp in board.GetFootprints():
        ref = fp.GetReference()

        if ref not in env.positions:
            skipped.append(ref)
            continue

        x_mm, y_mm = env.positions[ref]

        # ── Determine rotation ─────────────────────────────────────────────
        if ref in connector_refs:
            # Use edge-based rotation formula
            edge     = getattr(env, "_connector_edge", {}).get(ref)
            rotation = _connector_rotation_for_edge(ref, edge) if edge else 0.0
        elif ref in COMPONENT_ROTATION_OVERRIDE:
            # Fixed rotation for components requiring a specific orientation
            rotation = COMPONENT_ROTATION_OVERRIDE[ref]
        else:
            rotation = float(env.rotations.get(ref, 0))

        # Record original position for comparison
        orig_pos = fp.GetPosition()
        orig_x   = pcbnew.ToMM(orig_pos.x)
        orig_y   = pcbnew.ToMM(orig_pos.y)
        orig_rot = fp.GetOrientationDegrees()

        # Apply RL position — pcbnew uses nanometres internally.
        # Cast to float: pcbnew rejects numpy.float64.
        # Add board origin offset: RL uses (0,0)=board corner, KiCad uses absolute.
        final_x = float(x_mm) + origin_x
        final_y = float(y_mm) + origin_y

        new_pos = pcbnew.VECTOR2I(
            pcbnew.FromMM(final_x),
            pcbnew.FromMM(final_y)
        )
        fp.SetPosition(new_pos)
        fp.SetOrientationDegrees(float(rotation))

        moved.append(ref)
        report[ref] = {
            "original":  (round(orig_x, 3), round(orig_y, 3)),
            "rl_placed": (round(x_mm, 3),   round(y_mm, 3)),
            "orig_rot":  orig_rot,
            "rl_rot":    rotation,
            "delta_mm":  round(_distance(orig_x, orig_y, x_mm, y_mm), 3),
        }

    board.BuildListOfNets()
    board.Save(str(output_path))

    # ── Print report ──────────────────────────────────────────────────────
    print(f"\n[export] ── Placement Report ───────────────────────────────────")
    print(f"  {'Ref':<8} {'Original (mm)':<22} {'RL placed (mm)':<22} "
          f"{'Δ mm':<8} {'Rot°'}")
    print(f"  {'-'*70}")
    for ref, d in sorted(report.items()):
        orig_str = f"({d['original'][0]}, {d['original'][1]})"
        rl_str   = f"({d['rl_placed'][0]}, {d['rl_placed'][1]})"
        rot_str  = f"{d['orig_rot']}→{d['rl_rot']}"
        print(f"  {ref:<8} {orig_str:<22} {rl_str:<22} "
              f"{d['delta_mm']:<8} {rot_str}")

    if skipped:
        print(f"\n  Skipped (not placed by RL): {skipped}")

    print(f"\n[export] Moved    : {len(moved)} components")
    print(f"[export] Skipped  : {len(skipped)} components")
    print(f"[export] PCB saved → {output_path}")
    print(f"\n[export] Open in KiCad to inspect:")
    print(f"  Original : {source_pcb_path}")
    print(f"  RL result: {output_path}")

    return report


# ═════════════════════════════════════════════════════════════════════════════
#  COMPARISON UTILITY
# ═════════════════════════════════════════════════════════════════════════════

def compare_layouts(report: dict, sw_loop: list):
    """Print a comparison table showing displacement per component."""
    if not report:
        return

    print("\n[export] ── Layout Comparison ──────────────────────────────────")
    print(f"  {'Component':<12} {'Group':<8} {'Displacement (mm)'}")
    print(f"  {'-'*40}")

    sw_deltas    = []
    other_deltas = []

    for ref, d in sorted(report.items()):
        group = "SW" if ref in sw_loop else "other"
        print(f"  {ref:<12} {group:<8} {d['delta_mm']:.3f} mm")
        if group == "SW":
            sw_deltas.append(d["delta_mm"])
        else:
            other_deltas.append(d["delta_mm"])

    if sw_deltas:
        print(f"\n  SW loop avg displacement   : "
              f"{sum(sw_deltas)/len(sw_deltas):.2f} mm")
    if other_deltas:
        print(f"  Other components avg disp  : "
              f"{sum(other_deltas)/len(other_deltas):.2f} mm")


# ─────────────────────────────────────────────────────────────────────────────

def _distance(x1, y1, x2, y2) -> float:
    return ((x2 - x1)**2 + (y2 - y1)**2) ** 0.5


# ═════════════════════════════════════════════════════════════════════════════
#  QUICK SELF-TEST  (python pcb_export.py)
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("pcb_export.py — run via main_test.py, not directly.")
    print(f"pcbnew available: {PCBNEW_AVAILABLE}")
    print(f"CONNECTOR_BASE_ROTATION      : {CONNECTOR_BASE_ROTATION}")
    print(f"CONNECTOR_ROTATION_OVERRIDE  : {CONNECTOR_ROTATION_OVERRIDE}")
    print(f"COMPONENT_ROTATION_OVERRIDE  : {COMPONENT_ROTATION_OVERRIDE}")
