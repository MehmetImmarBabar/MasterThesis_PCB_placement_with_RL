"""
graph.py
========
Generalised graph construction from extracted component data.

Works with any power electronics circuit — no hardcoded component references.

Nodes carry full courtyard geometry (width, height, x_offset, y_offset) and
footprint identity so downstream role-detection works correctly.

A 2% courtyard buffer is applied here so every consumer automatically gets
physical clearance between touching components (≥ JLCPCB 0.2 mm minimum).

Edges are net-based, with SW-group components getting boosted weights to
encourage tight clustering in the reward function.  GND nets are skipped
to avoid spurious long-range connections through the ground plane.

Public API:
  build_graph(component_data)  → nx.Graph
  get_switching_loop(G)        → list[str]
  get_placement_groups(G)      → dict[str, list[str]]
  save_graph(G, path)
  load_graph(path)             → nx.Graph
  graph_summary(G)
"""

import pickle
import networkx as nx
from pathlib import Path
from collections import defaultdict

# ── Net classification ────────────────────────────────────────────────────────

# Common high-power net names across power electronics topologies
HIGH_POWER_NETS = {
    # Voltage rails
    "VIN", "Vin", "vin", "VIN+",
    "VOUT", "Vout", "V_out", "vout", "VOUT+",
    "VCC", "Vcc", "vcc", "VDD", "Vdd", "vdd",
    "V12", "V5", "V3V3", "V3.3", "+12V", "+5V", "+3.3V",
    # Switching nodes
    "SW", "sw", "PH", "ph", "PHASE", "LX",
    "Net-(U1-OUT)", "Net-(U1-SW)", "Net-(U1-LX)",
    # Bootstrap / gate drive
    "BOOT", "HDRV", "LDRV",
}

# Nets to skip when creating edges (ground plane connects everything — unhelpful)
SKIP_NETS = {"GND", "gnd", "PGND", "AGND", "/GND", "GND_PWR", "0V"}

HIGH_POWER_WEIGHT = 5
SIGNAL_WEIGHT     = 1

# 2% buffer expands every courtyard — guarantees the JLCPCB 0.2 mm min gap
# between components whose courtyards would otherwise touch.
COURTYARD_BUFFER  = 1.05


# ═════════════════════════════════════════════════════════════════════════════
#  BUILD
# ═════════════════════════════════════════════════════════════════════════════

def build_graph(component_data: dict) -> nx.Graph:
    """Build weighted NetworkX graph from extract_all() output."""
    components = component_data["components"]
    G = nx.Graph()

    # ── 1. Nodes with full courtyard geometry (buffered) ──────────────────
    for ref, data in components.items():
        c = data["courtyard"]

        # Apply 2% buffer — dimensions grow, offset stays the same
        buf_w    = c["width"]  * COURTYARD_BUFFER
        buf_h    = c["height"] * COURTYARD_BUFFER
        buf_xoff = c["x_offset"]
        buf_yoff = c["y_offset"]

        gnd_pads = sum(
            1 for net in data["nets"]
            if net.upper() in {"GND", "PGND", "AGND", "GND_PWR"}
        )

        fp_full = data.get("footprint_full", "")
        fp_lib  = data.get("footprint_lib",  fp_full.split(":")[0] if ":" in fp_full else "")

        G.add_node(ref,
            ref            = ref,
            value          = data["value"],
            footprint      = data["footprint"],
            footprint_full = fp_full,
            footprint_lib  = fp_lib,
            loop_group     = data["loop_group"],
            is_sw_loop     = (data["loop_group"] == "SW"),
            width_mm       = buf_w,
            height_mm      = buf_h,
            x_offset       = buf_xoff,
            y_offset       = buf_yoff,
            gnd_pads       = gnd_pads,
            net_count      = len(data["nets"]),
        )

    # ── 2. Net → components lookup ────────────────────────────────────────
    net_to_comps = defaultdict(list)
    for ref, data in components.items():
        for net in data["nets"]:
            net_to_comps[net].append(ref)

    # ── 3. Edges from shared nets (skip GND variants) ─────────────────────
    skip_upper = {n.upper() for n in SKIP_NETS}

    for net, comps in net_to_comps.items():
        if net.upper() in skip_upper:
            continue

        weight = HIGH_POWER_WEIGHT if net in HIGH_POWER_NETS else SIGNAL_WEIGHT

        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                u, v = comps[i], comps[j]
                if G.has_edge(u, v):
                    G[u][v]["weight"] += weight
                    G[u][v]["nets"].append(net)
                else:
                    G.add_edge(u, v, weight=weight, nets=[net])

    # ── 4. Boost SW-loop edges (stronger placement pull) ──────────────────
    sw_nodes = [n for n, d in G.nodes(data=True) if d["is_sw_loop"]]
    for i in range(len(sw_nodes)):
        for j in range(i + 1, len(sw_nodes)):
            u, v = sw_nodes[i], sw_nodes[j]
            if G.has_edge(u, v):
                G[u][v]["weight"]     += HIGH_POWER_WEIGHT
                G[u][v]["sw_boosted"]  = True
            else:
                G.add_edge(u, v,
                           weight    = HIGH_POWER_WEIGHT,
                           nets      = ["_sw_proximity"],
                           sw_boosted= True)

    return G


# ═════════════════════════════════════════════════════════════════════════════
#  QUERY HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def get_switching_loop(G: nx.Graph) -> list:
    """Return refs in the switching loop (loop_group == 'SW')."""
    return [n for n, d in G.nodes(data=True) if d.get("loop_group") == "SW"]


def get_placement_groups(G: nx.Graph) -> dict:
    """Return { group_name: [refs] } for all annotated groups."""
    groups = defaultdict(list)
    for n, d in G.nodes(data=True):
        group = d.get("loop_group")
        if group:
            groups[group].append(n)
    return dict(groups)


def get_board_dims(component_data: dict) -> tuple:
    """Return (width_mm, height_mm) of the board."""
    board = component_data.get("board", {})
    return board.get("width_mm", 80.0), board.get("height_mm", 60.0)


# ═════════════════════════════════════════════════════════════════════════════
#  SERIALISATION
# ═════════════════════════════════════════════════════════════════════════════

def save_graph(G: nx.Graph, output_path: Path):
    with open(output_path, "wb") as f:
        pickle.dump(G, f)
    print(f"[graph] Graph saved → {output_path}")


def load_graph(graph_path: Path) -> nx.Graph:
    with open(graph_path, "rb") as f:
        G = pickle.load(f)
    print(f"[graph] Graph loaded ← {graph_path}")
    return G


# ═════════════════════════════════════════════════════════════════════════════
#  SUMMARY
# ═════════════════════════════════════════════════════════════════════════════

def graph_summary(G: nx.Graph):
    print("=" * 80)
    print("  Graph Summary")
    print("=" * 80)
    print(f"  Nodes : {G.number_of_nodes()}")
    print(f"  Edges : {G.number_of_edges()}")

    print(f"\n  {'Ref':<6} {'Value':<10} {'loop_group':<12} "
          f"{'width':>7} {'height':>7} {'x_off':>7} {'y_off':>7} "
          f"{'GND':>4} {'deg':>4}  Footprint")
    print("  " + "-" * 78)
    for ref, data in sorted(G.nodes(data=True)):
        fp_short = data['footprint'][:28]
        print(f"  {ref:<6} {data['value']:<10} "
              f"{str(data['loop_group']):<12} "
              f"{data['width_mm']:>7.3f} {data['height_mm']:>7.3f} "
              f"{data['x_offset']:>7.3f} {data['y_offset']:>7.3f} "
              f"{data['gnd_pads']:>4} {G.degree(ref):>4}  {fp_short}")

    print(f"\n  Top 5 edges by weight:")
    sorted_edges = sorted(G.edges(data=True),
                          key=lambda x: x[2]["weight"], reverse=True)
    for u, v, d in sorted_edges[:5]:
        boosted  = " [SW boosted]" if d.get("sw_boosted") else ""
        nets_str = ", ".join(d["nets"][:3])
        print(f"    {u} ↔ {v}  weight={d['weight']}  "
              f"nets=[{nets_str}]{boosted}")

    print(f"\n  Placement groups:")
    for group, refs in get_placement_groups(G).items():
        print(f"    {group:<20} → {refs}")
    print(f"\n  Switching loop: {get_switching_loop(G)}")
    print("=" * 80)


# ═════════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    from extraction import extract_all

    BASE = Path(__file__).parent
    SCH_PATH = BASE / "test_circuit" / "test.kicad_sch"
    PCB_PATH = BASE / "test_circuit" / "test.kicad_pcb"

    for p in [SCH_PATH, PCB_PATH]:
        if not p.exists():
            print(f"ERROR: File not found → {p}")
            sys.exit(1)

    component_data = extract_all(SCH_PATH, PCB_PATH)
    G = build_graph(component_data)
    graph_summary(G)

    OUT_DIR = BASE / "outputs"
    OUT_DIR.mkdir(exist_ok=True)
    save_graph(G, OUT_DIR / "test_graph.pkl")
