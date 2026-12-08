"""

This file combines both the dictionaries from the schematic and PCB and 
make a final dictionary.

sources:
        pcb_extraction.py + schematic_extraction.py
        
        
"""


import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent

sys.path.insert(0, str(BASE_DIR))

from schematic_extraction import extract_from_schematic
from pcb_extraction import extract_from_pcb


def _parse_sim_pins(value: str) -> dict:
    pins = {}
    for token in str(value or "").replace(",", " ").split():
        if "=" not in token:
            continue
        number, name = token.split("=", 1)
        pins[number.strip()] = name.strip()
    return pins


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
        sim_pins = _parse_sim_pins(sch_fields.get("Sim.Pins", ""))
        pin_names = dict(sch_fields.get("pin_names", {}))
        pin_names.update(sim_pins)
        # Use every pad: the legacy net->pin mapping loses multiple pins on a net.
        net_pin_roles = {}
        for pad in pcb_comp.get("pads", []):
            net, name = pad.get("net"), pin_names.get(str(pad.get("number")), "")
            if net and name:
                net_pin_roles.setdefault(net, set()).add(name)
        for net, pin in nets.items():
            name = pin_names.get(str(pin), "")
            if name:
                net_pin_roles.setdefault(net, set()).add(name)
        net_pin_roles = {net: "|".join(sorted(names)) for net, names in net_pin_roles.items()}

        merged[ref] = {
            "ref":            ref,
            "value":          sch_fields.get("value", ""),
            "footprint":      sch_fields.get("footprint", ""),
            "footprint_full": fp_full,
            "footprint_lib":  fp_full.split(":")[0] if ":" in fp_full else "",
            "loop_group":     sch_fields.get("loop_group"),
            "courtyard":      pcb_comp["courtyard"],
            "nets":           nets,
            "net_pin_roles":  net_pin_roles,
            "largest_pad":    pcb_comp.get("largest_pad"),
            "pads":           pcb_comp.get("pads", []),
            "placement_role": sch_fields.get("placement_role", ""),
            "placement_input_nets": sch_fields.get("placement_input_nets", ""),
            "placement_output_nets": sch_fields.get("placement_output_nets", ""),
            "placement_switching_nets": sch_fields.get("placement_switching_nets", ""),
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
