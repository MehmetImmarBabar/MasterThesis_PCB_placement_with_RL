"""
final_report.py
===============
Paper tables + figures for the FINAL stage (results/final/*.jsonl, runs/final/).

    python multicircuit/final_report.py        # -> results/report_final/

Conventions
  * J = expert-derived balanced J (results/rules/derived_weights_balanced.json); lower is better.
  * "single" = one deterministic (arg-max) roll-out.
  * "best of 32" = best of {arg-max, 32 sampled roll-outs}; its time = all 33 roll-outs.
  * Per board we first average over the 3 seeds; Human has a single layout.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
sys.path.insert(0, str(CODE_DIR))

RES = HERE / "results" / "final"
OUT = HERE / "results" / "report_final"
RUNS = HERE / "runs" / "final"
W = json.loads((HERE / "results" / "rules" / "derived_weights_balanced.json").read_text())["calibrated_weights"]

TRAIN = ["buck28", "boost", "flyback", "stm32", "stimulator", "anavi_flex", "anavi_infrared",
         "nucleo2usb", "nuco_v", "ilda_dac", "open_smartwatch"]
VAL = ["anavi_light", "anavi_light_ctrl"]
TEST = ["buck12", "driverino_bldc", "boat_cc60a", "boat_relay30a"]
SPLIT = {**{c: "train" for c in TRAIN}, **{c: "validate" for c in VAL}, **{c: "test" for c in TEST}}

POL = ["GNN-PPO", "PPO", "GNN-PPO (no hints)", "PPO (no hints)", "GNN-A2C", "A2C"]
ORDER = (["GNN-PPO", "GNN-PPO@32", "PPO", "PPO@32", "GNN-A2C", "GNN-A2C@32", "A2C", "A2C@32",
          "GNN-PPO (no hints)", "GNN-PPO (no hints)@32", "PPO (no hints)", "PPO (no hints)@32",
          "SA-1k", "SA-5k", "SA-20k", "Human", "Random"])
NICE = {m: m.replace("@32", ", best of 32") if "@32" in m else
        (m + ", single" if m in POL else m) for m in ORDER}
COL = {"GNN-PPO": "#16a34a", "PPO": "#7c3aed", "GNN-PPO (no hints)": "#86efac",
       "PPO (no hints)": "#c4b5fd", "GNN-A2C": "#ea580c", "A2C": "#0891b2", "SA": "#64748b", "Human": "#ef4444", "Random": "#94a3b8"}


def fam(m):
    if m.startswith("SA"):
        return "SA"
    return m.replace("@32", "")


# ---------------------------------------------------------------- data
NO_HUMAN = {"boost", "flyback"}


def load():
    rows = []
    for f in ("final.jsonl", "a2c.jsonl", "baselines.jsonl"):
        p = RES / f
        if p.exists():
            rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df = df[df["method"].isin(ORDER)].copy()
    # boost / flyback KiCad files hold only the initial (unplaced) state, not a designer layout
    df = df[~((df["method"] == "Human") & df["circuit"].isin(NO_HUMAN))].copy()
    # best of {arg-max, 32 samples}; time = all roll-outs
    for idx in df.index[df["method"].str.endswith("@32")]:
        r = df.loc[idx]
        a = df[(df["method"] == r["method"][:-3]) & (df["circuit"] == r["circuit"]) & (df["seed"] == r["seed"])]
        if len(a):
            a = a.iloc[0]
            t = float(a["inference_s"]) + float(r["inference_s"])
            if a["J"] < r["J"]:
                for col in df.columns:
                    if col not in ("method", "policy"):
                        df.at[idx, col] = a[col]
            df.at[idx, "inference_s"] = t
    df["split"] = df["circuit"].map(SPLIT)
    return df


def per_board(df):
    """board x method table of seed-mean J."""
    return df.groupby(["circuit", "method"])["J"].mean().unstack()[[m for m in ORDER if m in df["method"].unique()]]


# ---------------------------------------------------------------- tables
def md_table(d: pd.DataFrame, fmt="{:.3f}") -> str:
    cols = list(d.columns)
    s = "| " + " | ".join([d.index.name or ""] + cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
    for i, r in d.iterrows():
        s += "| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v)
                                           else ("–" if isinstance(v, float) else str(v)) for v in r]) + " |\n"
    return s


def tex_table(d: pd.DataFrame, caption, label, fmt="{:.3f}", bold_min=False) -> str:
    cols = list(d.columns)
    s = ("\\begin{table}[t]\n\\centering\n\\small\n\\caption{" + caption + "}\n\\label{" + label + "}\n"
         "\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\n")
    s += " & ".join([""] + [str(c).replace("_", "\\_") for c in cols]) + " \\\\\n\\midrule\n"
    for i, r in d.iterrows():
        cells = []
        for c, v in r.items():
            if isinstance(v, (float, np.floating)):
                t = "--" if np.isnan(v) else fmt.format(v)
                if bold_min and not np.isnan(v) and v == np.nanmin(d[c].values.astype(float)):
                    t = "\\textbf{" + t + "}"
            else:
                t = str(v)
            cells.append(t)
        s += " & ".join([str(i).replace("_", "\\_")] + cells) + " \\\\\n"
    return s + "\\bottomrule\n\\end{tabular}\n\\end{table}\n"


def main_table(df):
    """mean J per split (seed-mean per board, then board mean) +- std over seeds, and time."""
    out = []
    for m in ORDER:
        d = df[df["method"] == m]
        if d.empty:
            continue
        row = {"Method": NICE[m]}
        for sp in ("train", "validate", "test"):
            ds = d[d["split"] == sp]
            if ds.empty:
                row[sp] = "–"
                continue
            per_seed = ds.groupby("seed")["J"].mean()
            row[sp] = (f"{per_seed.mean():.3f} ± {per_seed.std():.3f}" if len(per_seed) > 1
                       else f"{per_seed.mean():.3f}")
        allb = d.groupby("circuit")["J"].mean()
        row["all 17"] = f"{allb.mean():.3f}"
        row["time / board (s)"] = "–" if m in ("Human", "Random") else f"{d['inference_s'].mean():.1f}"
        out.append(row)
    return pd.DataFrame(out).set_index("Method")


def paired(df, a, b, boards):
    """paired over (board, seed): wins of a, mean relative difference, Wilcoxon p."""
    x = df[df["method"] == a].set_index(["circuit", "seed"])["J"]
    y = df[df["method"] == b].set_index(["circuit", "seed"])["J"]
    k = [i for i in x.index.intersection(y.index) if i[0] in boards]
    if not k:
        return None
    x, y = x.loc[k].values, y.loc[k].values
    wins, ties = int((x < y - 1e-9).sum()), int((np.abs(x - y) <= 1e-9).sum())
    rel = float(np.mean((y - x) / y) * 100)
    try:
        p = float(stats.wilcoxon(x, y).pvalue)
    except ValueError:
        p = float("nan")
    return dict(n=len(k), wins=wins, ties=ties, losses=len(k) - wins - ties, rel=rel, p=p)


def stats_table(df):
    comps = [("GNN-PPO", "PPO", "GNN-PPO vs PPO (hints, single)"),
             ("GNN-PPO@32", "PPO@32", "GNN-PPO vs PPO (hints, best of 32)"),
             ("GNN-PPO (no hints)", "PPO (no hints)", "GNN-PPO vs PPO (no hints, single)"),
             ("GNN-PPO (no hints)@32", "PPO (no hints)@32", "GNN-PPO vs PPO (no hints, best of 32)"),
             ("GNN-PPO", "GNN-A2C", "GNN-PPO vs GNN-A2C (single)"),
             ("GNN-PPO@32", "GNN-A2C@32", "GNN-PPO vs GNN-A2C (best of 32)"),
             ("GNN-PPO", "A2C", "GNN-PPO vs A2C (single)"),
             ("GNN-PPO@32", "A2C@32", "GNN-PPO vs A2C (best of 32)"),
             ("PPO", "A2C", "PPO vs A2C (single)"),
             ("PPO@32", "A2C@32", "PPO vs A2C (best of 32)"),
             ("GNN-A2C", "A2C", "GNN-A2C vs A2C (single)"),
             ("GNN-A2C@32", "A2C@32", "GNN-A2C vs A2C (best of 32)"),
             ("GNN-PPO", "GNN-PPO (no hints)", "GNN-PPO: hints vs no hints (single)"),
             ("PPO", "PPO (no hints)", "PPO: hints vs no hints (single)"),
             ("GNN-PPO", "SA-1k", "GNN-PPO single vs SA-1k"),
             ("GNN-PPO@32", "SA-5k", "GNN-PPO best of 32 vs SA-5k"),
             ("GNN-PPO@32", "SA-20k", "GNN-PPO best of 32 vs SA-20k"),
             ("PPO@32", "SA-5k", "PPO best of 32 vs SA-5k")]
    rows = []
    for a, b, name in comps:
        for sp, boards in (("all 17", TRAIN + VAL + TEST), ("test", TEST)):
            r = paired(df, a, b, boards)
            if r:
                rows.append({"Comparison": name, "boards": sp, "pairs": r["n"],
                             "A wins / ties / losses": f"{r['wins']} / {r['ties']} / {r['losses']}",
                             "J lower by (%)": f"{r['rel']:+.1f}",
                             "Wilcoxon p": "–" if np.isnan(r["p"]) else (f"{r['p']:.2g}")})
    return pd.DataFrame(rows).set_index("Comparison")


def human_table(pb):
    h = pb["Human"].dropna()
    rows = []
    for m in ["GNN-PPO", "GNN-PPO@32", "PPO", "PPO@32", "GNN-A2C", "GNN-A2C@32", "A2C", "A2C@32", "SA-20k"]:
        if m in pb and pb[m].notna().any():
            v = pb[m].reindex(h.index)
            rows.append({"Method": NICE[m], "boards with lower J than human": f"{int((v < h).sum())} / {int(v.notna().sum())}",
                         "test boards": f"{int((v[h.index.isin(TEST)] < h[h.index.isin(TEST)]).sum())} / {int(h.index.isin(TEST).sum())}"})
    return pd.DataFrame(rows).set_index("Method")


# ---------------------------------------------------------------- figures
def fig_learning(df):
    curves = []
    for run in RUNS.glob("*_s*"):
        f = run / "eval_curve.csv"
        if f.exists() and f.stat().st_size:
            d = pd.read_csv(f)
            v, s = run.name.rsplit("_s", 1)
            d["variant"], d["seed"] = v, s
            curves.append(d)
    if not curves:
        return
    d = pd.concat(curves)
    lab = {"gcn_hints": "GNN-PPO", "mlp_hints": "PPO", "gcn_nohints": "GNN-PPO (no hints)",
           "mlp_nohints": "PPO (no hints)", "a2c_gcn_hints": "GNN-A2C", "a2c_mlp_hints": "A2C"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, c in zip(axes, VAL):
        for v, dv in d[d["circuit"] == c].groupby("variant"):
            piv = dv.pivot_table(index="timesteps", columns="seed", values="J").interpolate().dropna()
            piv = piv.rolling(5, min_periods=1).mean()
            mu, sd = piv.mean(1), piv.std(1).fillna(0)
            ax.plot(mu.index, mu.values, color=COL[lab[v]], label=lab[v], lw=1.4)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=COL[lab[v]], alpha=0.18)
        sa = df[(df["circuit"] == c) & (df["method"] == "SA-20k")]["J"].mean()
        hu = df[(df["circuit"] == c) & (df["method"] == "Human")]["J"].mean()
        ax.axhline(sa, ls="-.", color=COL["SA"], lw=1, label="SA-20k")
        ax.axhline(hu, ls="--", color=COL["Human"], lw=1, label="Human")
        ax.set_title(f"validation board: {c}")
        ax.set_xlabel("training steps")
        ax.set_ylabel("J, single layout (lower is better)")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_learning_curves.png", dpi=200)
    plt.close(fig)


def fig_quality_time(df, pb):
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for m in ORDER:
        if m not in pb or m in ("Human", "Random"):
            continue
        t = df[df["method"] == m]["inference_s"].mean()
        j = pb[m].mean()
        ax.scatter(t, j, s=50, color=COL[fam(m)], marker="s" if "@32" in m else ("D" if m.startswith("SA") else "o"),
                   zorder=3)
        off = {"GNN-PPO": (-12, -14), "PPO": (5, -11), "A2C": (-22, 8), "GNN-A2C": (7, -2),
               "GNN-PPO@32": (-75, -14), "PPO@32": (5, -11), "A2C@32": (-25, 8), "GNN-A2C@32": (7, -3)}
        ax.annotate(NICE[m], (t, j), fontsize=7, textcoords="offset points",
                    xytext=off.get(m, (5, -11) if m.startswith("PPO") else (5, 4)))
    if "Human" in pb:
        ax.axhline(pb["Human"].mean(), ls="--", color=COL["Human"], lw=1, label="Human (mean)")
    ax.set_xscale("log")
    ax.set_xlabel("time per board (s, log scale; training cost excluded)")
    ax.set_ylabel("mean J over 17 boards (lower is better)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_quality_vs_time.png", dpi=200)
    plt.close(fig)


def fig_per_board(pb):
    ms = [m for m in ["GNN-PPO@32", "PPO@32", "GNN-A2C@32", "A2C@32", "SA-5k", "SA-20k", "Human"] if m in pb]
    boards = [c for c in TRAIN + VAL + TEST if c in pb.index]
    x = np.arange(len(boards))
    w = 0.8 / len(ms)
    fig, ax = plt.subplots(figsize=(13, 3.8))
    for k, m in enumerate(ms):
        ax.bar(x + k * w - 0.4 + w / 2, pb.loc[boards, m], w, color=COL[fam(m)],
               alpha=1.0 if m != "SA-5k" else 0.5, label=NICE[m])
    for k, c in enumerate(boards):
        if c == VAL[0] or c == TEST[0]:
            ax.axvline(k - 0.5, color="k", lw=0.8)
    ax.text(len(TRAIN) / 2 - 0.5, ax.get_ylim()[1] * 0.97, "train", ha="center", fontsize=8)
    ax.text(len(TRAIN) + 0.5, ax.get_ylim()[1] * 0.97, "validate", ha="center", fontsize=8)
    ax.text(len(TRAIN) + len(VAL) + 1.5, ax.get_ylim()[1] * 0.97, "test (unseen)", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(boards, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("J (lower is better)")
    ax.set_ylim(0, min(ax.get_ylim()[1], 3.0))
    ax.legend(fontsize=7, ncol=len(ms))
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_per_board.png", dpi=200)
    plt.close(fig)


def fig_components(df):
    keys = [k for k, v in W.items() if v > 0]
    ms = [m for m in ["Human", "SA-20k", "GNN-PPO@32", "PPO@32", "GNN-PPO", "PPO"] if m in df["method"].unique()]
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=False)
    axes = axes.ravel()
    cols = ["#2563eb", "#f59e0b", "#dc2626", "#0d9488", "#7c3aed", "#64748b"]
    for ax, c in zip(axes, TEST):
        g = df[(df["circuit"] == c) & df["method"].isin(ms)].groupby("method")[[f"c_{k}" for k in keys]].mean()
        g = g.reindex([m for m in ms if m in g.index])
        left = np.zeros(len(g))
        for k, col in zip(keys, cols):
            v = g[f"c_{k}"].values * W[k]
            ax.barh([NICE[m] for m in g.index], v, left=left, color=col, label=f"{W[k]:g}·{k}")
            left += v
        ax.set_title(c, fontsize=9)
        ax.invert_yaxis()
        ax.tick_params(labelsize=7)
        ax.set_xlabel("J = sum of weighted terms")
    axes[-1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_J_breakdown_test.png", dpi=200)
    plt.close(fig)


def fig_layouts(df):
    from multicircuit.baselines import get_instance
    from multicircuit.core import Layout
    ms = ["Human", "GNN-PPO@32", "A2C@32", "SA-20k"]
    for c in TEST:
        with contextlib.redirect_stdout(io.StringIO()):
            inst = get_instance(c)
        avail = [m for m in ms if not df[(df["circuit"] == c) & (df["method"] == m)].empty]
        ar = inst.board_h / inst.board_w
        fig, axes = plt.subplots(1, len(avail), figsize=(3.6 * len(avail), 3.6 * ar + 0.7), squeeze=False)
        for ax, m in zip(axes[0], avail):
            r = df[(df["circuit"] == c) & (df["method"] == m)].sort_values("J").iloc[0]
            L = Layout(inst)
            L.set_from_dict({k: tuple(v) for k, v in r["placement"].items()})
            ax.add_patch(mpatches.Rectangle((0, 0), inst.board_w, inst.board_h, fill=False, lw=1.2))
            for i in np.where(L.placed)[0]:
                x0, y0, x1, y1 = L.rects[i]
                col = ("#ef4444" if inst.is_conn[i] else "#22c55e" if inst.is_sw[i] else
                       "#f59e0b" if inst.is_heat[i] else "#3b82f6")
                ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, color=col, alpha=0.4, lw=0))
                if inst.n <= 40:
                    ax.text((x0 + x1) / 2, (y0 + y1) / 2, inst.refs[i], fontsize=4.5, ha="center", va="center")
            ax.set_xlim(-1, inst.board_w + 1)
            ax.set_ylim(inst.board_h + 1, -1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{NICE[m]}\nJ = {r['J']:.3f}", fontsize=8)
        fig.suptitle(f"{c} (unseen test board)  red = connector, green = switching part, "
                     "orange = hot part, blue = other", fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"fig5_layouts_{c}.png", dpi=200)
        plt.close(fig)
        # 2 x 2 version for a single paper column; colour legend goes in the caption
        fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.5 * ar + 0.55))
        for k, (ax, m) in enumerate(zip(axes.ravel(), avail)):
            r = df[(df["circuit"] == c) & (df["method"] == m)].sort_values("J").iloc[0]
            L = Layout(inst)
            L.set_from_dict({kk: tuple(v) for kk, v in r["placement"].items()})
            ax.add_patch(mpatches.Rectangle((0, 0), inst.board_w, inst.board_h, fill=False, lw=0.8))
            for i in np.where(L.placed)[0]:
                x0, y0, x1, y1 = L.rects[i]
                col = ("#ef4444" if inst.is_conn[i] else "#22c55e" if inst.is_sw[i] else
                       "#f59e0b" if inst.is_heat[i] else "#3b82f6")
                ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, color=col, alpha=0.4, lw=0))
                if inst.n <= 40:
                    ax.text((x0 + x1) / 2, (y0 + y1) / 2, inst.refs[i], fontsize=5.5, ha="center", va="center")
            ax.set_xlim(-1, inst.board_w + 1)
            ax.set_ylim(inst.board_h + 1, -1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"({'abcd'[k]}) {NICE[m]}, J = {r['J']:.3f}", fontsize=6.5, pad=2)
        for ax in axes.ravel()[len(avail):]:
            ax.axis("off")
        fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
        fig.savefig(OUT / f"fig5_layouts_{c}_2x2.png", dpi=300)
        plt.close(fig)


def train_cost():
    rows = []
    for f in RUNS.glob("*/train_time.json"):
        t = json.loads(f.read_text())
        rows.append({"run": f.parent.name, "minutes": round(t["wall_s"] / 60, 1), "steps/s": t.get("steps_per_s")})
    return pd.DataFrame(rows).sort_values("run")


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    pb = per_board(df)
    t1 = main_table(df)
    t2 = pb.copy()
    t2.insert(0, "split", [SPLIT[c] for c in t2.index])
    t2 = t2.loc[[c for c in TRAIN + VAL + TEST if c in t2.index]]
    t2 = t2[["split"] + [m for m in ["GNN-PPO", "GNN-PPO@32", "PPO", "PPO@32", "GNN-A2C@32", "A2C@32", "SA-1k", "SA-5k", "SA-20k", "Human", "Random"] if m in t2]]
    t2.columns = ["split"] + [NICE[m] for m in t2.columns[1:]]
    t2.index.name = "Board"
    t3 = stats_table(df)
    t4 = human_table(pb)
    tc = train_cost()

    for f in (fig_learning, ):
        f(df)
    fig_quality_time(df, pb)
    fig_per_board(pb)
    fig_components(df)
    try:
        fig_layouts(df)
    except Exception as e:  # drawing is optional
        print("layout drawing failed:", e)

    md = ["# Final-stage results (paste-ready)\n",
          "J = expert-derived balanced objective (lower is better): "
          + ", ".join(f"{v:g}·{k}" for k, v in W.items() if v > 0) + ".\n"
          "11 train, 2 validation and 4 unseen test boards; 3 seeds; 500k PPO steps per run. "
          "'single' = one deterministic layout; 'best of 32' = best of the deterministic layout and 32 sampled layouts. "
          "No SA polishing is applied to the policies.\n",
          "\n## Table 1. Mean J per split (mean ± std over 3 seeds) and time per board\n\n", md_table(t1, "{}"),
          "\n## Table 2. J per board (mean over seeds)\n\n", md_table(t2),
          "\n## Table 3. Paired comparisons over (board, seed); A = first method\n\n", md_table(t3, "{}"),
          "\n## Table 4. Boards where the method's J is lower than the designer's layout\n\n", md_table(t4, "{}"),
          "\n## Training cost (CPU, one run)\n\n",
          f"mean {tc['minutes'].mean():.0f} min per 500k-step run ({len(tc)} runs).\n" if len(tc) else "",
          "\n## Figures\n\n- fig1_learning_curves.png - validation J during training\n"
          "- fig2_quality_vs_time.png - mean J vs time per board\n- fig3_per_board.png - J per board\n"
          "- fig4_J_breakdown_test.png - which rule terms make up J on the test boards\n"
          "- fig5_layouts_<board>.png - Human vs GNN-PPO vs PPO vs SA-20k on each test board\n"]
    (OUT / "results.md").write_text("".join(md), encoding="utf-8")
    tex = (tex_table(t1, "Mean $J$ per split (mean $\\pm$ std over 3 seeds; lower is better) and time per board.",
                     "tab:final_main", "{}") +
           tex_table(t2.drop(columns="split"), "$J$ per board (mean over 3 seeds); best per board in bold is per column.",
                     "tab:final_boards", bold_min=False) +
           tex_table(t3, "Paired comparisons over (board, seed) pairs; Wilcoxon signed-rank test.", "tab:final_stats", "{}") +
           tex_table(t4, "Boards on which the layout has a lower $J$ than the designer's layout.", "tab:final_human", "{}"))
    (OUT / "tables.tex").write_text(tex.replace("±", "$\\pm$").replace("–", "--"), encoding="utf-8")
    df.drop(columns=["placement"]).to_csv(OUT / "all_rows.csv", index=False)
    print((OUT / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
