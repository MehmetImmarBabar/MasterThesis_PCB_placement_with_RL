"""
placement_rules.py
==================
Constants and role-detection helpers shared by the placement problem (core.py).

They come unchanged from the single-circuit environment of the initial iterations (rl_env.py):
  * clearance constants used as hard constraints,
  * connector / IC detection from footprints and reference prefixes,
  * the placement order (connectors, ICs, then by decreasing area),
  * input / switching / output net detection from the IC pins (used when a circuit has no
    explicit input/output nets).
"""


# ── clearances (hard constraints) ────────────────────────────────────────────
BOARD_EDGE_CLEARANCE_MM         = 0.5
BOARD_EDGE_CLEARANCE_DEFAULT_MM = 0.5
BOARD_EDGE_CLEARANCE_MIN_MM     = 0.2

# Snap gap: connector body flush with board edge plus this margin
CONNECTOR_EDGE_SNAP_MARGIN  = 0.5

# Minimum separation between two connectors placed on the same edge
CONNECTOR_SEPARATION_GAP_MM = 3.0

# General courtyard-to-courtyard spacing required between any two components.
# This is applied as a hard legality rule during candidate generation and
# legalization, so close-but-non-overlapping placements are rejected.
COMPONENT_MIN_GAP_MM = 0.6

# ── connector edge rotation ──────────────────────────────────────────────────
CONNECTOR_EDGE_ROTATION = {
    "top": 180,
    "right": 90,
    "bottom": 0,
    "left": 270,
}

# ── role detection (footprint- and reference-based) ──────────────────────────
# Keywords in the footprint LIBRARY name that identify a connector footprint
_CONNECTOR_LIB_KEYWORDS = ("connector", "conn_")

# Keywords in the footprint NAME that identify a connector when ref starts 'H'
_HEADER_FP_KEYWORDS = ("pinheader", "header", "terminal")

# Keywords in the footprint name that identify a large IC (needs clearance)
_IC_FP_KEYWORDS = (
    "soic", "qfp", "qfn", "lqfp", "tqfp", "plcc",
    "to-263", "to263", "to-220", "to220", "to-247",
    "sot-23", "sot23", "sop-", "dip",
)


def _detect_connectors(G) -> set:
    """
    Return the set of connector refs: footprint library starts with
    'Connector' / 'Conn_', or ref prefix is J/P, or H-prefix with header fp.
    """
    connectors = set()
    for ref, data in G.nodes(data=True):
        fp_full = data.get("footprint_full", "").lower()
        fp      = data.get("footprint",      "").lower()
        lib     = fp_full.split(":")[0] if ":" in fp_full else fp_full

        by_lib = any(lib.startswith(k) for k in _CONNECTOR_LIB_KEYWORDS)
        by_ref = ref and ref[0].upper() in ("J", "P")
        by_h   = (ref and ref[0].upper() == "H" and
                  any(k in fp for k in _HEADER_FP_KEYWORDS))

        if by_lib or by_ref or by_h:
            connectors.add(ref)
    return connectors


def _detect_ics(G) -> set:
    """
    Return refs of large ICs: ref prefix 'U', or IC-class footprint keyword.
    These components need routing clearance from non-SW neighbours.
    """
    ics = set()
    for ref, data in G.nodes(data=True):
        fp = data.get("footprint", "").lower()
        if ref and ref[0].upper() == "U":
            ics.add(ref)
        elif any(k in fp for k in _IC_FP_KEYWORDS):
            ics.add(ref)
    return ics

_GROUND_NETS = {"GND", "PGND", "AGND", "GND_PWR", "0V"}


def _norm_net(name: str) -> str:
    return str(name).upper().replace("-", "_").replace("/", "")

def _build_placement_order(G, connector_refs: set, sw_loop: list) -> list:
    """
    Build component placement order:
      1. Connectors first (placed as fixed edge anchors)
      2. ICs next
      3. Remaining parts by decreasing footprint area; ties are broken by
         switching-loop membership, then by graph degree
    """
    placed  = set()
    order   = []

    for ref in connector_refs:
        if ref in G.nodes():
            order.append(ref)
            placed.add(ref)

    for ref in sorted(_detect_ics(G)):
        if ref in G.nodes() and ref not in placed:
            order.append(ref)
            placed.add(ref)

    rest = sorted(
        [n for n in G.nodes() if n not in placed],
        key=lambda n: (
            G.nodes[n].get("width_mm", 1.0) * G.nodes[n].get("height_mm", 1.0),
            10 if n in sw_loop else 0,
            G.degree(n),
        ),
        reverse=True,
    )
    order.extend(rest)
    return order

def auto_detect_io_by_topology(G, ic_refs):
    """
    Automatically detect input/output components by tracing nets from IC pins.
    Propagates through inductors and diodes to find full input/output networks.

    Returns:
        input_refs: set of component references that belong to input side
        output_refs: set of component references that belong to output side
        ambiguous_refs: set of components connected to both input and output nets
        input_nets: set of net names identified as input nets
        switching_nets: set of net names identified as switching nodes
        output_nets: set of net names identified as output nets
    """
    input_nets = set()
    switching_nets = set()
    output_nets = set()

    input_refs = set()
    output_refs = set()
    ambiguous_refs = set()

    INPUT_PIN_KEYWORDS = {"VIN", "PVIN", "VCC", "VDD", "VBUS"}
    SWITCH_PIN_KEYWORDS = {"SW", "LX", "PH", "SWOUT"}
    OUTPUT_PIN_KEYWORDS = {"VOUT", "OUT"}

    def component_class(ref, data) -> str:
        cls = str(data.get("component_class", "")).lower()
        if cls:
            return cls

        fp = str(data.get("footprint", "")).lower()
        ref_prefix = ref[:1].upper() if ref else ""
        if ref_prefix == "L" or "inductor" in fp:
            return "inductor"
        if ref_prefix == "D" or "diode" in fp or "led" in fp:
            return "diode"
        if ref_prefix == "C" or "capacitor" in fp:
            return "capacitor"
        if ref_prefix == "R" or "resistor" in fp:
            return "resistor"
        if ref_prefix in {"J", "P"} or "connector" in fp or "terminal" in fp:
            return "connector"
        if ref_prefix == "U":
            return "ic"
        return ""

    def is_ground(net) -> bool:
        return _norm_net(net) in _GROUND_NETS

    def net_touches_class(net, class_name: str) -> bool:
        for other_ref, other_data in G.nodes(data=True):
            if net in set(other_data.get("nets", []) or []):
                if component_class(other_ref, other_data) == class_name:
                    return True
        return False

    # Step 1: get seed nets from IC pins
    for ic_ref in ic_refs:
        if ic_ref not in G.nodes:
            continue
        ic_data = G.nodes[ic_ref]
        net_pin_roles = ic_data.get("net_pin_roles", {}) or {}

        for net, role in net_pin_roles.items():
            role_upper = str(role).upper().replace(" ", "")

            if role_upper in INPUT_PIN_KEYWORDS:
                input_nets.add(net)
            elif role_upper in SWITCH_PIN_KEYWORDS:
                switching_nets.add(net)
            elif role_upper in OUTPUT_PIN_KEYWORDS:
                # Many power ICs name the switching pin OUT. If that OUT net
                # directly touches an inductor, treat it as the switch node;
                # the far side of the inductor becomes the real output net.
                if role_upper == "OUT" and net_touches_class(net, "inductor"):
                    switching_nets.add(net)
                else:
                    output_nets.add(net)

    # Step 2: propagate through input-side diodes (input source -> VIN net)
    for ref, data in G.nodes(data=True):
        comp_class = component_class(ref, data)
        comp_nets = list(data.get("nets", []) or [])

        if comp_class == "diode":
            if any(net in input_nets for net in comp_nets):
                for net in comp_nets:
                    if net not in input_nets and not is_ground(net):
                        input_nets.add(net)
                        input_refs.add(ref)

    # Step 3: propagate through inductors (switching -> output)
    for ref, data in G.nodes(data=True):
        comp_class = component_class(ref, data)
        comp_nets = list(data.get("nets", []) or [])

        if comp_class == "inductor":
            if any(net in switching_nets for net in comp_nets):
                for net in comp_nets:
                    if net not in switching_nets and not is_ground(net):
                        output_nets.add(net)
                        output_refs.add(ref)

    # Step 4: propagate through diodes (switching -> output)
    for ref, data in G.nodes(data=True):
        comp_class = component_class(ref, data)
        comp_nets = list(data.get("nets", []) or [])

        if comp_class == "diode":
            if any(net in switching_nets for net in comp_nets):
                for net in comp_nets:
                    if net not in switching_nets and not is_ground(net):
                        output_nets.add(net)
                        output_refs.add(ref)

    # Step 5: classify all components by net membership
    for ref, data in G.nodes(data=True):
        if ref in ic_refs:
            continue

        comp_nets = set(data.get("nets", []) or [])
        if not comp_nets:
            continue

        connected_input = bool(comp_nets & input_nets)
        connected_output = bool(comp_nets & output_nets)
        connected_switching = bool(comp_nets & switching_nets)

        if connected_input and (connected_output or connected_switching):
            ambiguous_refs.add(ref)
        elif connected_input:
            input_refs.add(ref)
        elif connected_output or connected_switching:
            # Switching-node components are power-stage/output side.
            output_refs.add(ref)

    input_refs -= ambiguous_refs
    output_refs -= ambiguous_refs
    return input_refs, output_refs, ambiguous_refs, input_nets, switching_nets, output_nets
