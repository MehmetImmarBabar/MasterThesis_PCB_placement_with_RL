"""Draw the circuit graph the GNN sees (nodes = components, weighted edges = nets).

usage (from stage5/code):  python -m multicircuit.make_graph_fig buck12 boost
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D

from multicircuit.env import InstanceCache

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

COL = {"connector": "#D9D9D9", "ic": "#D9C8EC", "transistor": "#F4B6B6", "magnetic": "#F9D4A8",
       "capacitor": "#BFD7F2", "diode": "#C6E5C1", "resistor": "#F2E8B0"}
NAME = {"connector": "Connector", "ic": "IC", "transistor": "Transistor", "magnetic": "Inductor / transformer",
        "capacitor": "Capacitor", "diode": "Diode", "resistor": "Resistor", "other": "Other"}
OTHER = "#EDEDED"
TOPO = {"buck12": "12 V to 5 V buck converter", "boost": "Boost converter",
        "flyback": "Flyback converter"}


# three groups only, so the switching loop stands out
GROUP = {"Switching-loop component": "#F4B6B6", "Other component": "#DCE6F2", "Connector": "#D9D9D9"}
LOOP_E = "#C00000"


def group(inst, i):
    if inst.is_sw[i]:
        return "Switching-loop component"
    return "Connector" if inst.cls[i] == "connector" else "Other component"


def draw(ax, inst, label_all, seed=3):
    N = inst.n
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for a in range(N):
        for b in range(a + 1, N):
            if inst.adj[a, b] > 0:
                G.add_edge(a, b, weight=float(inst.adj[a, b]), dist=1.0 / float(inst.adj[a, b]))
    iso = [i for i in range(N) if G.degree(i) == 0]     # test points / mounting holes
    G.remove_nodes_from(iso)
    keep = sorted(G.nodes())
    pos = nx.kamada_kawai_layout(G, weight=None)
    w = np.array([G[u][v]["weight"] for u, v in G.edges()])
    wn = w / w.max()
    loop = [bool(inst.is_sw[u] and inst.is_sw[v]) for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.4 + 3.2 * wn,
                           edge_color=[LOOP_E if l else "#404040" for l in loop],
                           alpha=[0.9 if l else 0.25 + 0.5 * x for l, x in zip(loop, wn)])
    size = 520 if label_all else 330
    cols = [GROUP[group(inst, i)] for i in keep]
    edge = [LOOP_E if inst.is_sw[i] else "#404040" for i in keep]
    lw = [2.4 if inst.is_sw[i] else 1.0 for i in keep]
    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=keep, node_color=cols, node_size=size, edgecolors=edge,
                           linewidths=lw)
    if label_all:
        lab = {i: inst.refs[i] for i in keep}
    else:   # only the power-stage parts on the large graph
        lab = {i: inst.refs[i] for i in keep
               if inst.is_sw[i] or inst.cls[i] in ("ic", "magnetic", "transistor", "connector")}
    nx.draw_networkx_labels(G, pos, lab, ax=ax, font_size=9 if label_all else 7,
                            font_color="black", font_weight="bold",
                            font_family="serif")
    if draw.multi:
        ax.set_title((f"({'ab'[draw.k]}) " if draw.multi else "") + f"{TOPO.get(inst.name, inst.name)}: {N} nodes, "
                     f"{G.number_of_edges()} edges"
                     + (f" ({len(iso)} unconnected not shown)" if iso else ""), fontsize=12)
    draw.k += 1
    ax.axis("off")
    return {group(inst, i) for i in keep}


def main():
    names = sys.argv[1:] or ["buck12", "boost"]
    out = Path(__file__).parent / "results" / "report_final" / ("fig_circuit_graphs_ieee" if len(names) > 1 else f"fig_circuit_graph_{names[0]}_ieee")
    cache = InstanceCache()
    fig, axes = plt.subplots(1, len(names), figsize=(6.2 * len(names), 5.6) if len(names) > 1 else (11, 3.3))
    axes = np.atleast_1d(axes)
    draw.k = 0
    draw.multi = len(names) > 1
    used = set()
    for ax, n in zip(axes, names):
        inst = cache.get(n)
        used |= draw(ax, inst, label_all=inst.n <= 15)
    h = [Line2D([], [], marker="o", ls="", ms=11, mfc=GROUP[g], mec=LOOP_E if g.startswith("Switching") else "#404040",
                mew=2.2 if g.startswith("Switching") else 1.0, label=g) for g in GROUP if g in used]
    h.append(Line2D([], [], color=LOOP_E, lw=3, label="Net within the switching loop"))
    h.append(Line2D([], [], color="#404040", lw=3, alpha=0.6, label="Other net (width = net weight)"))
    if len(names) > 1:
        fig.legend(handles=h, loc="lower center", handlelength=2.2, ncol=min(len(h), 5), frameon=False, fontsize=10.5)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
    else:   # wide, short figure for a two-column figure*
        fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.74, 0.5), handlelength=2.2, ncol=1,
                   frameon=False, fontsize=11)
        fig.tight_layout(rect=(0, 0, 0.73, 1))
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.03)
    print(out)


if __name__ == "__main__":
    main()







