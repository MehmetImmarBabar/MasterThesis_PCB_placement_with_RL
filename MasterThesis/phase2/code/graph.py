"""
graph.py
========
Phase 2 graph construction from extracted component data.

Builds a weighted NetworkX graph where:
  Nodes  = placeable components
           attributes: ref, value, footprint, loop_group,
                       width_mm, height_mm, is_sw_loop,
                       gnd_pads, net_count
  Edges  = shared net connections between components
           attributes: weight, nets (list of shared net names)

Edge weight logic (same as Phase 1, preserved for continuity):
  HIGH_POWER_NETS (VIN, VOUT, SW node) → weight 5
  Signal / control nets               → weight 1
  GND                                 → skipped (encoded on nodes as gnd_pads)

Public API (called by main_test.py and rl_env.py):
  build_graph(component_data)  → nx.Graph
  get_switching_loop(G)        → list[str]
  get_placement_groups(G)      → dict[str, list[str]]
  graph_summary(G)             → prints human-readable summary
"""

import pickle
import networkx as nx
from pathlib import Path
from collections import defaultdict

# ── Net classification ────────────────────────────────────────────────────────
# Nets that carry high power/switching currents → stronger placement pull
HIGH_POWER_NETS = {
    "VIN", "Vin", "vin",
    "VOUT", "Vout", "V_out", "vout",
    "SW", "sw", "Net-(U1-OUT)",        # switching node common aliases
}
SKIP_NETS = {"GND", "gnd", "PGND", "AGND", "/GND"}   # encoded on nodes instead

HIGH_POWER_WEIGHT = 5
SIGNAL_WEIGHT     = 1


# ═════════════════════════════════════════════════════════════════════════════
#  GRAPH BUILDER
# ═════════════════════════════════════════════════════════════════════════════

def build_graph(component_data: dict) -> nx.Graph:
    """
    Build weighted NetworkX graph from extract_all() output.

    Args:
        component_data: dict returned by extraction.extract_all()
                        keys: 'board', 'components'

    Returns:
        nx.Graph with node and edge attributes ready for Phase 2 RL env.
    """
    components = component_data["components"]
    G = nx.Graph()

    # ── 1. Add nodes ──────────────────────────────────────────────────────
    for ref, data in components.items():
        # Count GND pads — a proxy for thermal/decoupling importance
        gnd_pads = sum(
            1 for net in data["nets"]
            if net in SKIP_NETS or net.upper() in {"GND", "PGND", "AGND"}
        )

        G.add_node(ref,
            ref        = ref,
            value      = data["value"],
            footprint  = data["footprint"],
            loop_group = data["loop_group"],           # 'SW' or None
            is_sw_loop = (data["loop_group"] == "SW"), # bool convenience flag
            width_mm   = data["width_mm"],
            height_mm  = data["height_mm"],
            gnd_pads   = gnd_pads,
            net_count  = len(data["nets"]),
        )

    # ── 2. Build net → component lookup ───────────────────────────────────
    net_to_comps: dict[str, list[str]] = defaultdict(list)
    for ref, data in components.items():
        for net in data["nets"]:
            net_to_comps[net].append(ref)

    # ── 3. Add edges (skip GND, weight by net type) ───────────────────────
    for net, comps in net_to_comps.items():
        # Skip GND — encoded as node attribute to avoid over-weighting
        if net in SKIP_NETS or net.upper() in {"GND", "PGND", "AGND"}:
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

    # ── 4. Boost edges between SW-loop components ─────────────────────────
    # Encodes the constraint that SW group members should be tightly clustered.
    # This directly influences ratsnest-based reward in the RL environment.
    sw_nodes = [n for n, d in G.nodes(data=True) if d["is_sw_loop"]]
    for i in range(len(sw_nodes)):
        for j in range(i + 1, len(sw_nodes)):
            u, v = sw_nodes[i], sw_nodes[j]
            if G.has_edge(u, v):
                G[u][v]["weight"]    += HIGH_POWER_WEIGHT
                G[u][v]["sw_boosted"] = True
            else:
                # SW components may share no net directly (e.g. C1 bulk cap)
                # but still need physical proximity — add a synthetic edge
                G.add_edge(u, v,
                           weight=HIGH_POWER_WEIGHT,
                           nets=["_sw_proximity"],
                           sw_boosted=True)

    return G


# ═════════════════════════════════════════════════════════════════════════════
#  QUERY HELPERS  (used by RL environment)
# ═════════════════════════════════════════════════════════════════════════════

def get_switching_loop(G: nx.Graph) -> list:
    """Return list of refs in the switching loop (loop_group == 'SW')."""
    return [n for n, d in G.nodes(data=True) if d.get("loop_group") == "SW"]


def get_placement_groups(G: nx.Graph) -> dict:
    """Return all named placement groups as { group_name: [refs] }."""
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
    """Pickle the graph for fast reloading during RL training."""
    with open(output_path, "wb") as f:
        pickle.dump(G, f)
    print(f"[graph] Graph saved → {output_path}")


def load_graph(graph_path: Path) -> nx.Graph:
    """Load a previously saved graph pickle."""
    with open(graph_path, "rb") as f:
        G = pickle.load(f)
    print(f"[graph] Graph loaded ← {graph_path}")
    return G


# ═════════════════════════════════════════════════════════════════════════════
#  SUMMARY / DEBUG
# ═════════════════════════════════════════════════════════════════════════════

def graph_summary(G: nx.Graph):
    """Print a human-readable summary of the graph."""

    print("=" * 65)
    print("  Graph Summary")
    print("=" * 65)
    print(f"  Nodes : {G.number_of_nodes()}")
    print(f"  Edges : {G.number_of_edges()}")

    print(f"\n  {'Ref':<8} {'Value':<12} {'loop_group':<14} "
          f"{'W mm':<7} {'H mm':<7} {'GND pads':<10} {'Edges'}")
    print("  " + "-" * 63)
    for ref, data in sorted(G.nodes(data=True)):
        deg = G.degree(ref)
        print(f"  {ref:<8} {data['value']:<12} "
              f"{str(data['loop_group']):<14} "
              f"{data['width_mm']:<7} {data['height_mm']:<7} "
              f"{data['gnd_pads']:<10} {deg}")

    print(f"\n  Top 5 edges by weight:")
    sorted_edges = sorted(G.edges(data=True),
                          key=lambda x: x[2]["weight"], reverse=True)
    for u, v, d in sorted_edges[:5]:
        boosted = " [SW boosted]" if d.get("sw_boosted") else ""
        nets_str = ", ".join(d["nets"][:3])
        print(f"    {u} ↔ {v}  weight={d['weight']}  "
              f"nets=[{nets_str}]{boosted}")

    print(f"\n  Placement groups:")
    for group, refs in get_placement_groups(G).items():
        print(f"    {group:<20} → {refs}")

    print(f"\n  Switching loop: {get_switching_loop(G)}")
    print("=" * 65)


# ═════════════════════════════════════════════════════════════════════════════
#  QUICK SELF-TEST  (python graph.py)
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    from extraction import extract_all

    BASE = Path(r"C:\Users\ekung\Desktop\KU Lueven\Master Thesis"
                r"\Buck_converter\RL-code\phase2\pcb_circuit_file")

    SCH_PATH = BASE / "Buck_converter.kicad_sch"
    PCB_PATH = BASE / "Buck_converter.kicad_pcb"

    for p in [SCH_PATH, PCB_PATH]:
        if not p.exists():
            print(f"ERROR: File not found → {p}")
            sys.exit(1)

    # Extract → Build → Summarise
    component_data = extract_all(SCH_PATH, PCB_PATH)
    G = build_graph(component_data)
    graph_summary(G)

    # Save for RL training
    OUT_DIR = BASE.parent / "graphs"
    OUT_DIR.mkdir(exist_ok=True)
    save_graph(G, OUT_DIR / "phase2_graph.pkl")
