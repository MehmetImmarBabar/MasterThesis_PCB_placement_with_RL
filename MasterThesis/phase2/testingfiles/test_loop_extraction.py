"""
test_loop_extraction.py
-----------------------
Tests extraction of loop_group annotations from a KiCad schematic (.kicad_sch).
KiCad schematics use S-expression format, parsed with regex.

Run from anywhere:
    python test_loop_extraction.py
"""

import re
from pathlib import Path
from collections import defaultdict

# ── CONFIG ────────────────────────────────────────────────────────────────────
SCHEMATIC_PATH = Path(
    r"C:\Users\ekung\Desktop\KU Lueven\Master Thesis"
    r"\Buck_converter\RL-code\phase2\pcb_circuit_file\Buck_converter.kicad_sch"
)
# ─────────────────────────────────────────────────────────────────────────────


def _split_symbol_blocks(text: str) -> list:
    """Extract individual (symbol ...) top-level blocks via parenthesis-depth walk."""
    blocks = []
    i = 0
    while i < len(text):
        if text[i:i+7] == "(symbol":
            depth, start = 0, i
            while i < len(text):
                if text[i] == "(":
                    depth += 1
                elif text[i] == ")":
                    depth -= 1
                    if depth == 0:
                        blocks.append(text[start:i+1])
                        break
                i += 1
        i += 1
    return blocks


def _extract_fields(block: str) -> dict:
    """
    Extract all (property "Name" "Value" ...) entries from a symbol block.
    Also extracts the on_board flag directly from the S-expression.
    """
    fields = {}

    # Match: (property "FieldName" "FieldValue" ...)
    for match in re.finditer(r'\(property\s+"([^"]+)"\s+"([^"]*)"', block):
        fields[match.group(1)] = match.group(2)

    # Extract on_board flag: (on_board yes) or (on_board no)
    m = re.search(r'\(on_board\s+(yes|no)\)', block)
    if m:
        fields["_on_board"] = m.group(1)   # 'yes' or 'no'

    return fields


def is_placeable(ref: str, fields: dict) -> bool:
    """
    True only for real, physical, board-mounted components. Filters out:
      - Power/flag symbols  (#PWR, #FLG)
      - Library stubs       (C, D, L, R, U, V — no trailing digit)
      - on_board = no       (simulation sources like V1)
    """
    if ref.startswith("#"):
        return False
    if not any(c.isdigit() for c in ref):
        return False
    if fields.get("_on_board") == "no":
        return False
    return True


def parse_kicad_sch(filepath: Path) -> dict:
    """
    Parse .kicad_sch and return only placeable components.
    { 'C1': {'Value': '220u', 'loop_group': 'SW', '_on_board': 'yes', ...}, ... }
    """
    text = filepath.read_text(encoding="utf-8")
    all_components = {}

    for block in _split_symbol_blocks(text):
        fields = _extract_fields(block)
        ref = fields.get("Reference")
        if ref:
            all_components[ref] = fields

    placeable = {r: f for r, f in all_components.items() if is_placeable(r, f)}
    excluded  = sorted(set(all_components) - set(placeable))

    print(f"Total symbols in schematic : {len(all_components)}")
    print(f"Excluded (non-placeable)   : {len(excluded)}  -> {excluded}")
    print(f"Placeable components       : {len(placeable)}\n")

    return placeable


def summarize(components: dict):
    """Print a clear summary of extracted placeable components."""

    print("=" * 65)
    print("  Placeable Component Summary")
    print("=" * 65)
    print(f"\n{'Ref':<8} {'Value':<12} {'Footprint':<35} {'loop_group'}")
    print("-" * 65)
    for ref, fields in sorted(components.items()):
        value     = fields.get("Value", "?")
        footprint = fields.get("Footprint", "?").split(":")[-1]
        loop      = fields.get("loop_group", "-")
        print(f"{ref:<8} {value:<12} {footprint:<35} {loop}")

    groups = defaultdict(list)
    for ref, fields in sorted(components.items()):
        groups[fields.get("loop_group", "- (unlabelled)")].append(ref)

    print("\n" + "=" * 65)
    print("  Placement Groups (for RL reward)")
    print("=" * 65)
    for group, refs in sorted(groups.items()):
        print(f"  {group:<20} -> {refs}")

    print("\n" + "=" * 65)
    print("  Switching Loop Validation")
    print("=" * 65)
    expected_sw   = {"U1", "D2", "C1", "C2"}
    sw_components = set(groups.get("SW", []))

    for ref in sorted(expected_sw):
        print(f"  {ref:<8} {'OK' if ref in sw_components else 'MISSING'}")

    unexpected = sw_components - expected_sw
    if unexpected:
        print(f"\n  Extra SW components: {unexpected}")

    if expected_sw == sw_components:
        print("\n  All switching loop components correctly labelled!")
    else:
        missing = expected_sw - sw_components
        print(f"\n  Missing labels on: {missing}")
        print("  -> Open those components in KiCad and add loop_group = SW")


def get_switching_loop(components: dict) -> list:
    """Returns SW-labelled refs. Called by the Phase 2 RL environment."""
    return [ref for ref, fields in components.items()
            if fields.get("loop_group") == "SW"]


def get_placement_groups(components: dict) -> dict:
    """Returns all placement groups. Extend when you add output_filter etc."""
    groups = defaultdict(list)
    for ref, fields in components.items():
        group = fields.get("loop_group")
        if group:
            groups[group].append(ref)
    return dict(groups)


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    if not SCHEMATIC_PATH.exists():
        print(f"ERROR: Schematic not found at:\n  {SCHEMATIC_PATH}")
        raise SystemExit(1)

    print(f"Reading schematic: {SCHEMATIC_PATH.name}\n")
    components = parse_kicad_sch(SCHEMATIC_PATH)

    if not components:
        print("ERROR: No components extracted.")
        raise SystemExit(1)

    summarize(components)

    print("\n" + "=" * 65)
    print("  RL Environment Output")
    print("=" * 65)
    print(f"  get_switching_loop()   -> {get_switching_loop(components)}")
    print(f"  get_placement_groups() -> {get_placement_groups(components)}")
    print()
