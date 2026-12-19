"""Exploratory, added 2026-12-18 for the three-minute talk (not one of the PROTOCOL.md criteria).

Forward share by body facing, for receptions of a pass from a teammate behind against all other receptions.
The pass direction is the provider's `pass_direction_received` (a forward pass arrives from behind), joined
from the Dynamic Events; receptions without it are left out.
"""
import importlib.util
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from model import PASS  # noqa: E402
from table import load  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
SURFACE, INK, MUTED, SERIES = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6'
BANDS = [0, 60, 120, 180]
BAND_NAMES = ('facing the\nopponent goal', 'side-on', 'facing\nown goal')
FROM_BEHIND, OTHER = 'from behind', 'other passes'
FORWARD_WITHIN = 45.0
MATCH, EVENT, DIRECTION = 'match', 'event_id', 'pass_direction_received'
KEYS = [MATCH, EVENT]
LEFT, CENTER, BOLD = 'left', 'center', 'bold'


def directions():
    spec = importlib.util.spec_from_file_location('pass_table', HERE.parent / 'pass-overview' / 'table.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events = module.possessions()[['match_id', EVENT, DIRECTION]].copy()
    events[MATCH] = events.match_id.astype(str)
    events[EVENT] = events[EVENT].astype(str)
    return events[[*KEYS, DIRECTION]]


def receptions(events):
    table = load()
    table = table[table.eligible].merge(events, on=KEYS, how=LEFT)
    table = table[table[DIRECTION].notna()].reset_index(drop=True)
    table['forward'] = (table.end_type == PASS) & (table.pass_angle <= FORWARD_WITHIN)
    table['source'] = np.where(table[DIRECTION] == 'forward', FROM_BEHIND, OTHER)
    table['band'] = pd.cut(table.facing, BANDS, labels=range(3), include_lowest=True).astype(int)
    return table


def shares(table):
    return {source: [{'k': int(part[part.band == b].forward.sum()), 'n': int((part.band == b).sum())}
                     for b in range(3)]
            for source, part in table.groupby('source')}


def figure_of(counts):
    figure, axis = plt.subplots(figsize=(10, 5.6), facecolor=SURFACE)
    x = np.arange(3)
    for source, colour in ((OTHER, INK), (FROM_BEHIND, SERIES)):
        values = np.array([100 * c['k'] / c['n'] for c in counts[source]])
        above = source == OTHER
        axis.plot(x, values, color=colour, lw=2.6, zorder=2)
        axis.scatter(x, values, s=170, color=colour, zorder=3)
        for xi, value in zip(x, values):
            axis.text(xi, value + (2.0 if above else -2.0), f'{value:.0f}%', ha=CENTER,
                      va='bottom' if above else 'top', color=colour, fontsize=19, fontweight=BOLD)
        name = 'pass from behind' if source == FROM_BEHIND else source
        axis.text(2.2, values[-1] + (1.6 if above else -1.6), name, ha=LEFT, va=CENTER, color=colour,
                  fontsize=18, fontweight=BOLD)
    axis.set_facecolor(SURFACE)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_yticks([])
    axis.set_xticks(x)
    axis.set_xticklabels(BAND_NAMES, fontsize=18, color=INK)
    axis.tick_params(axis='x', length=0, pad=10)
    axis.set_xlim(-0.35, 3.25)
    axis.set_ylim(0, 38)
    axis.set_title('Receptions ending in a forward pass', loc=LEFT, fontsize=20, fontweight=BOLD, color=INK, pad=14)
    return figure


def main():
    plt.rcParams['font.family'] = 'Helvetica Neue'
    table = receptions(directions())
    counts = shares(table)
    report = {'note': 'Exploratory, added 2026-12-18; not a PROTOCOL.md criterion.', 'receptions': len(table),
              'bands': ['under 60', '60 to 120', 'over 120'], 'forwardByFacing': counts}
    (HERE / 'source-facing.json').write_text(json.dumps(report, indent=2) + '\n')
    OUT.mkdir(exist_ok=True)
    figure = figure_of(counts)
    figure.savefig(OUT / 'forward-by-facing-source-en.png', dpi=170, facecolor=SURFACE, bbox_inches='tight',
                   pad_inches=0.15)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
