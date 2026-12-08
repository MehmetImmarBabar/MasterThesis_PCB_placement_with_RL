"""Convergence curves and standalone metrics for a PPO run (no greedy comparison).

Reads experiment.json from a run directory and writes, next to it:
  convergence_cost.png    per-seed training cost vs steps + mean band
  convergence_reward.png  per-seed episode reward vs steps
  cost_terms.png          weighted cost-term breakdown of the best layouts
  metrics_summary.md      per-seed table: costs, improvement vs start, valid %,
                          switching-loop area, ratsnest length, training time

Usage: python plot_boost_metrics.py <run_dir> [--window 25]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def rolling(values, window):
    if len(values) < 2:
        return np.asarray(values, dtype=float)
    window = max(1, min(window, len(values)))
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode='valid')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--window', type=int, default=25, help='Episodes in the rolling mean')
    args = p.parse_args()
    report = json.loads((args.run_dir / 'experiment.json').read_text())
    trials = [t for t in report['trials'] if t['condition'] != 'frozen']
    evals = report['evaluations']

    # ── Convergence curves ──────────────────────────────────────────────
    for key, ylabel, fname in [('cost_history', 'Mean electrical cost (episode)', 'convergence_cost.png'),
                               ]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        curves = []
        for t in trials:
            steps = np.asarray(t['training']['step_history'], dtype=float)
            costs = np.asarray(t['training'][key], dtype=float)
            w = args.window
            smooth = rolling(costs, w)
            smooth_steps = steps[len(steps) - len(smooth):]
            ax.plot(smooth_steps, smooth, alpha=0.8,
                    label=f"{t['encoder']} seed={t['seed']} ({t['condition']})")
            curves.append((smooth_steps, smooth))
        if len(curves) > 1:
            grid = np.linspace(max(c[0][0] for c in curves), min(c[0][-1] for c in curves), 400)
            stack = np.vstack([np.interp(grid, s, v) for s, v in curves])
            ax.plot(grid, stack.mean(0), 'k-', lw=2, label='mean of seeds')
            ax.fill_between(grid, stack.mean(0) - stack.std(0), stack.mean(0) + stack.std(0),
                            color='k', alpha=0.12, label='±1 std')
        ax.set_xlabel('PPO training steps')
        ax.set_ylabel(ylabel)
        ax.set_title(f"Training convergence (rolling mean, window={args.window} episodes)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.run_dir / fname, dpi=150)
        plt.close(fig)
        print(f'[plot] {args.run_dir / fname}')

    # Reward curve derived from cost history (reward tracks cost reduction).
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for t in trials:
        steps = np.asarray(t['training']['step_history'], dtype=float)
        costs = np.asarray(t['training']['cost_history'], dtype=float)
        best = np.minimum.accumulate(costs)
        ax.plot(steps, best, label=f"seed={t['seed']} best-so-far")
    ax.set_xlabel('PPO training steps')
    ax.set_ylabel('Best episode cost so far')
    ax.set_title('Best-so-far training cost')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.run_dir / 'convergence_best.png', dpi=150)
    plt.close(fig)
    print(f"[plot] {args.run_dir / 'convergence_best.png'}")

    # ── Cost-term breakdown of evaluated best layouts ───────────────────
    conditions = sorted({e['condition'] for e in evals})
    terms = list(evals[0]['best_quality']['weighted_terms'].keys())
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(conditions))
    bottom = np.zeros(len(conditions))
    for term in terms:
        vals = np.array([np.mean([e['best_quality']['weighted_terms'][term]
                                  for e in evals if e['condition'] == c]) for c in conditions])
        ax.bar(x, vals, 0.55, bottom=bottom, label=term)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_ylabel('Weighted cost contribution')
    ax.set_title('Electrical cost composition of best layouts (mean over seeds & starts)')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.run_dir / 'cost_terms.png', dpi=150)
    plt.close(fig)
    print(f"[plot] {args.run_dir / 'cost_terms.png'}")

    # ── Metrics table ───────────────────────────────────────────────────
    lines = ['# Standalone training metrics', '',
             'Improvement is relative to the shared starting layout cost (baseline_cost),',
             'not to any other placement method.', '',
             '| Seed | Condition | Episodes | Train time | Final train cost | Best eval cost | '
             'Improvement vs start | Valid | SW area (mm2) | Ratsnest (mm) |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for t in trials:
        tr = t['training']
        rows = [e for e in evals if e['condition'] == t['condition'] and e['seed'] == t['seed']]
        best = float(np.mean([e['best_quality']['cost'] for e in rows]))
        base = float(np.mean([e['baseline_cost'] for e in rows]))
        valid = float(np.mean([e['terminal_valid'] and e['best_valid'] for e in rows]))
        hours = t['training_seconds'] / 3600
        lines.append(f"| {t['seed']} | {t['condition']} | {tr['Episodes']} | {hours:.2f} h | "
                     f"{tr['Mean electrical cost']:.4f} | {best:.6f} | "
                     f"{(base - best) / base:.1%} | {valid:.0%} | "
                     f"{tr.get('Avg SW area (mm²)', tr.get('Avg SW area (mm²)', float('nan'))):.1f} | "
                     f"{tr['Avg ratsnest (mm)']:.0f} |")
    frozen_rows = [e for e in evals if e['condition'] == 'frozen']
    if frozen_rows:
        base = float(np.mean([e['baseline_cost'] for e in frozen_rows]))
        best = float(np.mean([e['best_quality']['cost'] for e in frozen_rows]))
        lines += ['', f'Frozen scorer (no PPO) reference: best cost {best:.6f} '
                      f'({(base - best) / base:.1%} vs start).']
    totals = sum(t['training_seconds'] for t in trials)
    lines += ['', f'Total PPO training time: {totals / 3600:.2f} h across {len(trials)} trials.']
    out = args.run_dir / 'metrics_summary.md'
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[metrics] {out}')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
