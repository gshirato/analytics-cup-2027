"""Figures for the three-minute talk: large type, few labels, read from a distance.

reception-shot: share of receptions followed by a shot, by where the pass was received.
conditions-dots: forward and line-breaking shares by pressure and by where the pass came from.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from figures import LENGTH, WIDTH, CENTER, LEFT, RIGHT, BOLD, INK, MUTED, RULE, SERIES, SURFACE, SHADE, pitch  # noqa: E402
from overview import PRESSURE, RECEIVED  # noqa: E402
from table import RECEPTION, possessions  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
COLUMNS, ROWS = 6, 5
MIN_CELL = 30
CEILING = 0.30
FONT = 'Helvetica Neue'


def reception_cells(table):
    """Receptions (any ending) by the receiver's position at the start of the possession."""
    table = table[(table.start_type == RECEPTION) & table.x_start.notna() & table.y_start.notna()]
    x = np.clip(((table.x_start + LENGTH / 2) / (LENGTH / COLUMNS)).astype(int), 0, COLUMNS - 1)
    y = np.clip(((table.y_start + WIDTH / 2) / (WIDTH / ROWS)).astype(int), 0, ROWS - 1)
    total = np.zeros((COLUMNS, ROWS), dtype=int)
    hits = np.zeros((COLUMNS, ROWS), dtype=int)
    np.add.at(total, (x, y), 1)
    np.add.at(hits, (x, y), table.shot.to_numpy().astype(int))
    thirds = {name: {'k': int(part.shot.sum()), 'n': len(part)} for name, part in table.groupby('third_start')}
    return hits, total, thirds, len(table)


def reception_figure(hits, total):
    figure, axis = plt.subplots(figsize=(10, 6.9), facecolor=SURFACE)
    pitch(axis)
    step_x, step_y = LENGTH / COLUMNS, WIDTH / ROWS
    for i in range(COLUMNS):
        for j in range(ROWS):
            if total[i, j] < MIN_CELL:
                continue
            value = hits[i, j] / total[i, j]
            left, bottom = -LENGTH / 2 + i * step_x, -WIDTH / 2 + j * step_y
            axis.fill_between([left, left + step_x], bottom, bottom + step_y, color=SHADE(min(value / CEILING, 1.0)),
                              linewidth=0, zorder=1)
            axis.text(left + step_x / 2, bottom + step_y / 2, f'{100 * value:.0f}%', ha=CENTER, va=CENTER,
                      color=SURFACE if value / CEILING > 0.6 else INK, fontsize=21, fontweight=BOLD, zorder=4)
    axis.annotate('', xy=(14, -WIDTH / 2 - 5), xytext=(-14, -WIDTH / 2 - 5), annotation_clip=False,
                  arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=1.6, mutation_scale=16))
    axis.text(0, -WIDTH / 2 - 9.5, 'attack', ha=CENTER, va=CENTER, color=MUTED, fontsize=17)
    axis.set_ylim(-WIDTH / 2 - 12, WIDTH / 2 + 1)
    return figure


def dots(axis, forward, crossing, keys, labels, title, show_legend):
    x = np.arange(len(keys))
    for series, colour, name, above in ((forward, SERIES, 'forward pass', True),
                                        (crossing, INK, 'line-breaking pass', False)):
        values = np.array([100 * series[k]['k'] / series[k]['n'] for k in keys])
        axis.plot(x, values, color=colour, lw=2.4, zorder=2)
        axis.scatter(x, values, s=150, color=colour, zorder=3)
        for xi, value in zip(x, values):
            axis.text(xi, value + (2.2 if above else -2.2), f'{value:.0f}%', ha=CENTER,
                      va='bottom' if above else 'top', color=colour, fontsize=17, fontweight=BOLD)
        if show_legend:
            axis.text(len(keys) - 0.1, 34 if above else 30, name, ha=RIGHT, va=CENTER, color=colour, fontsize=16,
                      fontweight=BOLD)
    axis.set_facecolor(SURFACE)
    for side in ('top', 'right', 'left'):
        axis.spines[side].set_visible(False)
    axis.spines['bottom'].set_visible(False)
    axis.set_yticks([])
    axis.set_xticks(x)
    axis.set_xticklabels(labels, fontsize=16, color=INK)
    axis.tick_params(axis='x', length=0, pad=10)
    axis.set_ylim(-4, 36)
    axis.set_xlim(-0.4, len(keys) - 0.6)
    axis.set_title(title, loc='left', fontsize=19, fontweight=BOLD, color=INK, pad=14)


def conditions_figure(report):
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=SURFACE,
                                         gridspec_kw=dict(width_ratios=[5, 4.6], wspace=0.08))
    dots(left, report['forwardByPressure'], report['lineBreakByPressure'], PRESSURE,
         ['none', 'low', 'medium', 'high', 'very\nhigh'], 'Pressure on the receiver', False)
    dots(right, report['forwardByReceived'], report['lineBreakByReceived'], tuple(RECEIVED),
         ['from\nahead', 'from the\nside', 'from\nbehind'], 'Where the pass came from', True)
    return figure


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams['font.family'] = FONT
    report = json.loads((HERE / 'overview.json').read_text())
    hits, total, thirds, receptions = reception_cells(possessions())
    figures = {'reception-shot': reception_figure(hits, total), 'conditions-dots': conditions_figure(report)}
    for name, figure in figures.items():
        figure.savefig(OUT / f'{name}-en.png', dpi=170, facecolor=SURFACE, bbox_inches='tight', pad_inches=0.15)
        plt.close(figure)
    summary = {'receptions': receptions, 'shotByReceptionThird': thirds}
    (HERE / 'final.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
