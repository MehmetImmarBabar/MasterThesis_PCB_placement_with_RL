"""
graph.py :

    The file is used to create a graph from the components extracted from the PCB
    and schematic file.

    In a graph there are nodes and edges and is used to define the relationship
    between different components. It consists of nodes and edges. The nodes will
    be the components and will consist of all the courtyard dimensions. The edges
    are the lines connecting nodes and will be the nets in our case.
    The nets are weighted to encourage tighter clustering. The GND and power nets
    are skipped to avoid unnecessary connections.

    A 2.0 mm additive courtyard buffer is applied for routing clearance.
    """

import pickle
import networkx as nx
from pathlib import Path 
from collections import defaultdict 
from role_detection import detect_roles
from functional_placement import build_relationships


# Common high-power net names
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

# Nets to skip 
SKIP_NETS = {"GND", "gnd", "PGND", "AGND", "/GND", "GND_PWR", "0V"}

HIGH_POWER_WEIGHT = 5
SIGNAL_WEIGHT     = 1

# Add 0.2 mm to each courtyard dimension (minimum component clearance).
# This expands each side by 0.1 mm so two adjacent courtyards keep ≥ 0.2 mm gap.
COURTYARD_CLEARANCE_MM = 0.2


def build_graph(component_data: dict) -> nx.Graph:
    # Building a weighted graph from extract_all
    components = component_data["components"]
    G = nx.Graph()
    
    #Nodes 
    for ref, data in components.items():
        c = data["courtyard"]
        
        # Additive clearance buffer
        buf_w    = c["width"]  + COURTYARD_CLEARANCE_MM
        buf_h    = c["height"] + COURTYARD_CLEARANCE_MM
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
            nets           = list(data["nets"].keys()),
            net_pin_roles  = data.get("net_pin_roles", {}),
            largest_pad    = data.get("largest_pad"),
            pads           = data.get("pads", []),
            width_mm       = buf_w,
            height_mm      = buf_h,
            x_offset       = buf_xoff,
            y_offset       = buf_yoff,
            gnd_pads       = gnd_pads,
            net_count      = len(data["nets"]),
            placement_role = data.get("placement_role", ""),
            placement_input_nets = data.get("placement_input_nets", ""),
            placement_output_nets = data.get("placement_output_nets", ""),
            placement_switching_nets = data.get("placement_switching_nets", ""),
        )
        
    # Infer once and carry metadata into every environment (including resets).
    G.graph["role_detection"] = detect_roles(G)
    report = G.graph["role_detection"]
    for ref, info in report["components"].items():
        G.nodes[ref]["electrical_role"] = info
        if info["role"] in {"controller", "integrated_regulator", "input", "output"}:
            print(f"[roles] {ref}: {info['role']} confidence={info['confidence']:.2f}; "
                  + "; ".join(info["evidence"]))
    for net, info in sorted(report["nets"].items()):
        print(f"[roles] {net}: {info['role']} confidence={info['confidence']:.2f}; "
              + "; ".join(info["evidence"]))
    for warning in report["warnings"]:
        print(f"[roles] WARNING: {warning}")

    # Nets 
    net_to_comps = defaultdict(list)
    for ref, data in components.items():
        for net in data["nets"]:
            net_to_comps[net].append(ref)
    
    
    #  Edges from shared nets - skip GND 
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
                    
        
    # More weight for the SW-loop edges 
    
    sw_nodes = [n for n, d in G.nodes(data=True) if d["is_sw_loop"]]
    for i in range(len(sw_nodes)):
        for j in range(i + 1, len(sw_nodes)):
            u, v = sw_nodes[i], sw_nodes[j]
            if G.has_edge(u, v):
                G[u][v]["weight"]     += HIGH_POWER_WEIGHT
                G[u][v]["sw_boosted"]  = True
            else:
                G.add_edge(u, v,
                           weight     = HIGH_POWER_WEIGHT,
                           nets       = ["_sw_proximity"],
                           sw_boosted = True)

    G.graph["functional_relationships"] = build_relationships(G)
    for link in G.graph["functional_relationships"]:
        print(f"[functional] {link['function']}: {link['source']} -> {link['target']} "
              f"(soft target {link['target_mm']:g} mm; via {link['via']})")
    return G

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

def save_graph(G: nx.Graph, output_path: Path):
    with open(output_path, "wb") as f:
        pickle.dump(G, f)
    print(f"[graph] Graph saved → {output_path}")


def load_graph(graph_path: Path) -> nx.Graph:
    with open(graph_path, "rb") as f:
        G = pickle.load(f)
    print(f"[graph] Graph loaded ← {graph_path}")
    return G
    
# Summary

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
