"""Redraw the main result and optional percentile-band diagnostic from saved data."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

RESULTS = Path(__file__).resolve().parent / 'results'
INK, MUTED, GRID = '#152c3b', '#465c69', '#dce3e6'
BEFORE, AFTER = '#587183', '#087b77'


def style(ax, grid_axis):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#aebcc1')
    ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=10)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.75)
    ax.set_axisbelow(True)


def main_result():
    audit = json.loads((RESULTS / 'weight_rotation.json').read_text())
    with (RESULTS / 'rotation_table.csv').open(newline='') as stream:
        accuracies = list(csv.DictReader(stream))
    fig, (err, acc) = plt.subplots(1, 2, figsize=(11.4, 4.1))
    fig.subplots_adjust(left=.102, right=.97, bottom=.23, top=.67, wspace=.33)
    fig.text(.025, .96, 'Rotation lowered weight error in both settings', fontsize=19, weight='bold', va='top')
    fig.text(.025, .83, 'Raw matched MNLI accuracy rose with group scales and fell with per-channel scales.', fontsize=11, color=MUTED)
    for ax in (err, acc):
        style(ax, 'x')
        ax.set(ylim=(-.55, 1.58), yticks=[1, 0], yticklabels=['Group-128', 'Per channel'])
    err.set_title('Weight reconstruction error', loc='left', fontsize=13, pad=10)
    acc.set_title('Accuracy change across three draws', loc='left', fontsize=13, pad=10)
    for y, setting in [(1, 'g128'), (0, 'per_channel')]:
        runs = [r for r in audit['results'] if r['setting'] == setting]
        off = 100 * mean(r['relative_error'] for r in runs if r['draw'] is None)
        on = 100 * mean(r['relative_error'] for r in runs if r['draw'] is not None)
        err.plot([on, off], [y, y], color='#99a9ae', lw=2.5)
        err.scatter(off, y, s=48, facecolors='white', edgecolors=BEFORE, linewidths=1.8, zorder=3)
        err.scatter(on, y, s=52, color=AFTER, zorder=4)
        err.annotate(f'{off:.2f}%', (off, y), (4, 8), textcoords='offset points', ha='center', color=BEFORE)
        err.annotate(f'{on:.2f}%', (on, y), (-4, -18), textcoords='offset points', ha='center', color=AFTER)
        changes = [float(r['raw_change']) for r in accuracies if r['granularity'] == setting and r['rotation'] != 'none']
        for delta, offset in zip(changes, [-.10, 0, .10], strict=True):
            acc.plot([0, delta], [y + offset, y + offset], color='#b9d5d3', lw=1.2)
            acc.scatter(delta, y + offset, s=37, color=AFTER, zorder=3)
    err.set(xlim=(9.4, 15.1), xticks=range(10, 16), xlabel='Relative weight error (%)')
    acc.set(xlim=(-17, 11), xticks=range(-15, 11, 5), xlabel='Change from no rotation (percentage points)')
    acc.axvline(0, color=INK, lw=1)
    fig.text(.102, .052, 'Open = unrotated. Filled = mean over draws.', color=MUTED, fontsize=9.5)
    fig.text(.596, .052, 'Each dot averages five merged adapters.', color=MUTED, fontsize=9.5)
    fig.savefig(RESULTS / 'weight_rotation.png', dpi=200)
    plt.close(fig)


def band_diagnostic():
    cases = [('model.layers.9.mlp.gate_proj', 'FFN gate, layer 10'),
             ('model.layers.17.self_attn.k_proj', 'Attention key, layer 18')]
    colors = ['#b9ceda', '#568ca1', '#085561']
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 6.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.093, right=.978, bottom=.15, top=.78, hspace=.68, wspace=.075)
    fig.text(.025, .971, 'Qwen weight distributions before and after rotation', fontsize=19, weight='bold', va='top')
    fig.text(.025, .895, 'Signed weights across all output rows at each input coordinate, before rounding', fontsize=11, color=MUTED)
    with np.load(RESULTS / 'weight_bands.npz') as data:
        assert np.array_equal(data['quantiles'], [0, .01, .25, .75, .99, 1])
        limit = max(np.abs(data[f'{key}.{side}']).max() for key, _ in cases for side in ('before', 'after'))
        bound = np.ceil(limit / 2) * 2
        for row, (key, description) in enumerate(cases):
            for col, (side, title) in enumerate([('before', 'Unrotated'), ('after', 'Rotated')]):
                ax = axes[row, col]
                style(ax, 'y')
                vals = data[f'{key}.{side}']
                x = np.arange(vals.shape[1])
                for lo, hi, color in zip([0, 1, 2], [5, 4, 3], colors, strict=True):
                    ax.fill_between(x, vals[lo], vals[hi], facecolor=color, linewidth=.35, edgecolor=color)
                ax.set(xlim=(0, 1023), ylim=(-bound, bound), xticks=[0, 256, 512, 768, 1023], yticks=[-10, -5, 0, 5, 10])
                ax.set_title(f'{description}   /   {title}', loc='left', fontsize=12, pad=6)
                if col == 0:
                    ax.set_ylabel('Weight / RMS')
                if row == 1:
                    ax.set_xlabel('Input coordinate')
                ax.text(.985, .955, f'Peak |w| = {np.abs(vals).max():.2f}×', transform=ax.transAxes,
                        color=INK, ha='right', va='top', fontsize=9, bbox=dict(facecolor='white', edgecolor='none', pad=1))
    labels = ['Min–max', '1st–99th percentile', '25th–75th percentile']
    fig.legend([Patch(facecolor=color) for color in colors], labels, loc='upper left',
               bbox_to_anchor=(.020, .875), ncol=3, frameon=False, fontsize=10, columnspacing=2)
    fig.text(.025, .026, 'Qwen3-0.6B-Base weights, seed 42, group-128 draw 0. QuaRot Figure 1 measures Llama 2 activations.',
             fontsize=9.5, color=MUTED)
    fig.savefig(RESULTS / 'weight_bands.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': MUTED,
                         'axes.titleweight': 'semibold', 'savefig.facecolor': 'white'})
    main_result()
    band_diagnostic()
