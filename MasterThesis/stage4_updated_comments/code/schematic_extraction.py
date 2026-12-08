"""
Extraction from Schematic


Source:
       .kicad_sch
       

Data extracted from schematic:

i) loop_group annotations
ii) Component Values,
iii) footprint names (full + short)
iv) on_board flag           
       
    
    
"""

import re
import sys
from pathlib import Path


def _split_symbol_blocks(text:str) -> list:
    """Extract top-level (symbol ...) blocks via parenthesis-depth walk."""
    blocks = []
    i = 0
    while i < len(text):
        if text[i:i+7] == "(symbol":
            depth, start =0,i
            while i < len(text):
                if text[i] == "(": depth += 1
                elif text[i] ==")": 
                    depth -=1
                    if depth == 0:
                        blocks.append(text[start:i+1])
                        break
                i += 1
        i +=1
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
    """ extracting the net -pin pair ,
        Mainly _pcb file will be used this is for the fallback
    """
    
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
    blocks = _split_symbol_blocks(text)
    # Embedded library symbols carry real pin names even without Sim.Pins.
    pin_names = {}
    for block in blocks:
        name = re.match(r'\(symbol\s+"([^"]+)"', block)
        if name:
            pin_names[name.group(1)] = dict(
                (number, pin_name) for pin_name, number in re.findall(
                    r'\(pin\s+[^()\s]+\s+[^()\s]+.*?\(name\s+"([^"]*)".*?\(number\s+"([^"]+)"',
                    block, re.DOTALL)
            )

    for block in blocks:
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
        lib_id = re.search(r'\(lib_id\s+"([^"]+)"', block)
        fields["pin_names"] = pin_names.get(lib_id.group(1), {}) if lib_id else {}
        all_comps[ref]           = fields

    placeable = {r: f for r, f in all_comps.items() if _is_placeable(r, f)}
    excluded  = sorted(set(all_comps) - set(placeable))

    print(f"[extraction] Schematic symbols       : {len(all_comps)}")
    print(f"[extraction] Excluded (non-placeable): {len(excluded)} → {excluded}")
    print(f"[extraction] Placeable components    : {len(placeable)}")

    return placeable
    
    
