"""Workflow figure in IEEE style (white boxes, thin coloured outlines, tinted section panels).

usage (from stage5/code):  python -m multicircuit.make_workflow_fig
Layout follows the Canva version (figures/Final_Workflow.png); coordinates are in its pixel frame.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

W, H = 2576, 1063
OUT = Path(__file__).parent / "results" / "report_final"
PCB = OUT / "pcb_render_crop.png"

TITLE = "#C00000"                     # section titles (as in the reference paper)
NEUTRAL = ("#F2F2F2", "#595959")      # inputs / outputs: (fill, edge)
SEC = {                               # section: (panel tint, outline colour)
    "pre": ("#FEF6EC", "#D9822B"),
    "env": ("#EEF3FA", "#3C6EB4"),
    "agent": ("#F4F0FA", "#7A5BA8"),
    "reward": ("#EFF6EE", "#4E8A4E"),
}
FEED = "#C00000"

fig, ax = plt.subplots(figsize=(14, 14 * H / W))
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)


def box(x0, y0, x1, y1, text, fc="white", ec="black", fs=12.5, lw=1.3, r=12, bold=True, tc="black"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", linespacing=1.15)


def panel(x0, y0, x1, y1, key, title, ty=None):
    tint, edge = SEC[key]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=18",
                                fc=tint, ec=edge, lw=1.6, ls=(0, (5, 3))))
    ax.text((x0 + x1) / 2, ty if ty else y0 + 45, title, ha="center", va="center", fontsize=13,
            color=TITLE, fontweight="bold")


def inner(x0, x1, rows, texts, key, fs=12.5):
    for (y0, y1), t in zip(rows, texts):
        box(x0, y0, x1, y1, t, fc="white", ec=SEC[key][1], fs=fs)


def arrow(p, q, label=None, lx=None, ly=None, fs=12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="simple,head_width=1.5,head_length=1.0,tail_width=0.6",
                                 mutation_scale=15, fc="#D9D9D9", ec="#262626", lw=1.0))
    if label:
        ax.text(lx if lx else (p[0] + q[0]) / 2, ly, label, ha="center", va="center", fontsize=fs,
                fontweight="bold")


def feedback(p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.9",
                                                    color=FEED, lw=2.0, ls=(0, (4, 2)),
                                                    shrinkA=0, shrinkB=0))


ROWS = [(210, 312), (334, 436), (458, 560)]

# input
box(60, 255, 225, 420, "KiCad\nDesign\nFiles", *NEUTRAL[:1], ec=NEUTRAL[1], fs=14)
arrow((240, 337), (352, 337))

# preprocessing
panel(372, 88, 692, 587, "pre", "Preprocessing", ty=140)
inner(395, 668, ROWS, ["Data Extraction", "Graph\nConstruction", "Node Features"], "pre", fs=13.5)
arrow((715, 337), (858, 337), "Circuit\nGraph", ly=280)

# placement environment
panel(870, 88, 1233, 587, "env", "Placement Environment", ty=140)
inner(925, 1195, ROWS, ["Board State", "Candidate\nGeneration", "Place One\nComponent"], "env", fs=13.5)
ax.annotate("", xy=(922, 261), xytext=(922, 509),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.7", color="#262626", lw=1.4,
                            connectionstyle="bar,fraction=-0.12", shrinkA=0, shrinkB=0))

# agent
arrow((1250, 222), (1390, 222), "State +\nCandidates", ly=150)
arrow((1390, 478), (1250, 478), "Selected\nCandidate", ly=420)
panel(1407, 88, 1728, 587, "agent", "GNN-PPO Agent", ty=140)
inner(1432, 1703, ROWS, ["GCN Encoder", "Actor", "Critic"], "agent", fs=13.5)

# output
arrow((1752, 330), (1915, 330), "Trained\npolicy", ly=258)
box(1930, 255, 2205, 405, "Final Optimized\nPlacement\nin KiCad", fc=NEUTRAL[0], ec=NEUTRAL[1], fs=13)
img = plt.imread(PCB)
ax.imshow(img, extent=(2240, 2490, 485, 190), zorder=2)
ax.add_patch(plt.Rectangle((2240, 190), 250, 295, fc="none", ec="#595959", lw=1.0, zorder=3))

# reward evaluation
arrow((1050, 605), (1050, 680))
panel(752, 692, 1338, 978, "reward", "Reward Evaluation", ty=745)
box(790, 800, 1118, 945, "Placement Cost J", ec=SEC["reward"][1], fs=14)
box(1160, 800, 1312, 945, "Reward", ec=SEC["reward"][1], fs=14)
ax.annotate("", xy=(1158, 872), xytext=(1120, 872),
            arrowprops=dict(arrowstyle="-|>", color="#262626", lw=1.5, shrinkA=0, shrinkB=0))

box(348, 785, 552, 955, "Expert-\nDesigned\nLayouts", fc=NEUTRAL[0], ec=NEUTRAL[1], fs=14)
arrow((570, 868), (735, 868), "Weights", ly=825)

# PPO update + feedback
box(1440, 805, 1695, 945, "PPO Update", fc="#FBE9E9", ec=FEED, fs=14.5, lw=1.6)
feedback((1345, 872), (1435, 872))
feedback((1567, 798), (1567, 597))

# legend
ax.text(143, 668, "Data Flow", ha="center", va="center", fontsize=11.5, fontweight="bold")
arrow((95, 722), (195, 722))
ax.text(143, 795, "Reward / Training\nFeedback", ha="center", va="center", fontsize=11.5, fontweight="bold")
feedback((77, 858), (215, 858))

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig0_workflow_ieee.{ext}", dpi=400, facecolor="white", bbox_inches="tight",
                pad_inches=0.05)
print(OUT / "fig0_workflow_ieee.png")

