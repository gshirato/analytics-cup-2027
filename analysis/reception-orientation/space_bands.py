"""Forward-pass share by body orientation, among receptions with the nearest opponent at a similar distance.

Exploratory, added for the lecture on 2026-12-18: not one of the criteria set in advance.
Uses the receptions of the nearest-opponent figure (eligible, nearest opponent goal-side).
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from coordinated import receptions  # noqa: E402
from model import BANDS  # noqa: E402

OUT = Path(__file__).resolve().parent / 'figures'
SURFACE, INK, MUTED, SERIES, MIDDLE, RULE = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#9a9993', '#c9c8c2'
CENTER, LEFT, RIGHT, BOLD = 'center', 'left', 'right', 'bold'
DISTANCES = (('All distances', 0.0, np.inf), ('Under 2 m', 0.0, 2.0), ('2–5 m', 2.0, 5.0), ('5 m or more', 5.0, np.inf))
ORIENTATIONS = (('Facing opponent goal', SERIES), ('Side-on', MIDDLE), ('Facing own goal', INK))
MIN_CELL = 30
STEP = 0.3


def shares(table):
    """k forward passes of n receptions for every distance band and orientation band."""
    band = pd.cut(table.facing, BANDS, labels=False, include_lowest=True)
    result = {}
    for name, low, high in DISTANCES:
        near = (table.opponent_distance >= low) & (table.opponent_distance < high)
        result[name] = [{'k': int(table.forward[near & (band == index)].sum()), 'n': int((near & (band == index)).sum())}
                        for index in range(len(ORIENTATIONS))]
    return result


def figure_of(result):
    plt.rcParams['font.family'] = 'Helvetica Neue'
    figure, axis = plt.subplots(figsize=(6.6, 6.2), facecolor=SURFACE)
    axis.axis('off')
    for row, (name, cells) in enumerate(result.items()):
        top = (len(result) - 1 - row) * 1.45
        axis.text(0, top + 0.36, name, ha=LEFT, va=CENTER, color=INK, fontsize=12.5, fontweight=BOLD)
        for index, (cell, (orientation, colour)) in enumerate(zip(cells, ORIENTATIONS)):
            y = top - index * STEP
            value = 100 * cell['k'] / cell['n']
            few = cell['n'] < MIN_CELL
            axis.plot([0, value], [y, y], color=RULE if few else colour, lw=5, solid_capstyle='butt')
            axis.text(value + 0.8, y, f'{value:.1f}%', ha=LEFT, va=CENTER, color=MUTED if few else INK, fontsize=12,
                      fontweight=BOLD)
            axis.text(value + 8.2, y, f"{cell['k']} / {cell['n']}" + ('  (under 30)' if few else ''), ha=LEFT,
                      va=CENTER, color=MUTED, fontsize=9.5)
            if row == 0:
                axis.text(66, y, orientation, ha=RIGHT, va=CENTER, color=colour, fontsize=11, fontweight=BOLD)
    axis.set_xlim(0, 66)
    axis.set_ylim(-0.85, (len(result) - 1) * 1.45 + 0.6)
    figure.subplots_adjust(left=0.03, right=0.97, top=0.98, bottom=0.02)
    return figure


def main():
    result = shares(receptions())
    figure_of(result).savefig(OUT / 'forward-by-facing-distance-en.png', dpi=180, facecolor=SURFACE)
    for name, cells in result.items():
        print(name, ' | '.join(f"{c['k']}/{c['n']} = {100 * c['k'] / c['n']:.1f}%" for c in cells))


if __name__ == '__main__':
    main()
