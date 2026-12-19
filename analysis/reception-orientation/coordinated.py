"""Coordinated views, animated: one selection on the distance to the nearest opponent, and the
body-orientation and forward-pass views redraw for the same receptions.

Uses the receptions of the nearest-opponent figure (eligible, nearest opponent goal-side).
"""
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from model import PASS  # noqa: E402
from table import load  # noqa: E402

OUT = Path(__file__).resolve().parent / 'figures'
SURFACE, INK, MUTED, SERIES, REST = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#d9d8d2'
CENTER, LEFT, RIGHT, BOLD = 'center', 'left', 'right', 'bold'
FORWARD_WITHIN = 45.0
WINDOW = 2.0          # width of the selection, metres
LAST_START = 8.0      # the selection slides from 0–2 m to 8–10 m
STEP = 0.25
HOLD = 36             # frames held at each end: 3 s, long enough to read the numbers aloud
FPS = 12
DISTANCE_CAP = 15.0
DISTANCE_BINS = np.arange(0, DISTANCE_CAP + 1, 1.0)
ANGLE_BINS = np.arange(0, 181, 20.0)
SHARE_MAX = 50.0
SIZE = (12.8, 4.9)


@dataclass(frozen=True)
class Selection:
    low: float
    high: float
    mask: np.ndarray
    total: int
    forward: int
    median: float

    @property
    def share(self):
        return 100 * self.forward / self.total


def receptions():
    full = load()
    table = full[full.eligible & (full.opponent_cos > 0)].reset_index(drop=True)
    table['forward'] = (table.end_type == PASS) & (table.pass_angle <= FORWARD_WITHIN)
    return table


def select(table, low, high):
    mask = ((table.opponent_distance >= low) & (table.opponent_distance < high)).to_numpy()
    part = table[mask]
    return Selection(low, high, mask, len(part), int(part.forward.sum()), float(part.facing.median()))


def starts():
    forward = np.arange(0, LAST_START + STEP / 2, STEP)
    return np.concatenate([np.repeat(forward[0], HOLD), forward, np.repeat(forward[-1], HOLD), forward[::-1]])


def bars(axis, values, bins, colour):
    counts, _ = np.histogram(values, bins)
    return axis.bar(bins[:-1], counts, width=np.diff(bins) * 0.88, align='edge', color=colour, linewidth=0)


def note(axis, x, y, content, **style):
    return axis.text(x, y, content, **{'color': MUTED, 'fontsize': 14, 'ha': CENTER, 'va': CENTER, **style})


def build(table):
    plt.rcParams['font.family'] = 'Helvetica Neue'
    figure = plt.figure(figsize=SIZE, facecolor=SURFACE)
    distance_axis = figure.add_axes((0.035, 0.1, 0.36, 0.66))
    angle_axis = figure.add_axes((0.445, 0.1, 0.3, 0.66))
    share_axis = figure.add_axes((0.8, 0.1, 0.18, 0.66))
    for axis in (distance_axis, angle_axis, share_axis):
        axis.axis('off')
    shown = table.opponent_distance.clip(upper=DISTANCE_CAP - 0.01)
    all_distance = bars(distance_axis, shown, DISTANCE_BINS, REST)
    all_angle = bars(angle_axis, table.facing, ANGLE_BINS, REST)
    top_distance = max(bar.get_height() for bar in all_distance)
    top_angle = max(bar.get_height() for bar in all_angle)
    distance_axis.set_xlim(-0.3, DISTANCE_CAP + 0.3)
    distance_axis.set_ylim(-top_distance * 0.2, top_distance * 1.12)
    angle_axis.set_xlim(-4, 184)
    angle_axis.set_ylim(-top_angle * 0.2, top_angle * 1.12)
    share_axis.set_xlim(0, 1)
    share_axis.set_ylim(-SHARE_MAX * 0.2, SHARE_MAX * 1.12)
    for value in (0, 5, 10, 15):
        note(distance_axis, value, -top_distance * 0.08, f'{value}' + ('+' if value == DISTANCE_CAP else ''))
    note(angle_axis, 0, -top_angle * 0.08, '0°  opponent goal', ha=LEFT)
    note(angle_axis, 180, -top_angle * 0.08, 'own goal  180°', ha=RIGHT)
    titles = {'fontsize': 18, 'color': INK, 'fontweight': BOLD, 'ha': LEFT}
    figure.text(0.035, 0.9, 'Distance to nearest opponent (m)', **titles)
    figure.text(0.445, 0.9, 'Body orientation', **titles)
    figure.text(0.8, 0.9, 'Played forward', **titles)
    overall = 100 * table.forward.mean()
    share_axis.plot([0.42, 0.86], [overall, overall], color=MUTED, lw=1.2, zorder=3)
    note(share_axis, 0.38, overall, f'all {overall:.0f}%', ha=RIGHT)
    return figure, distance_axis, angle_axis, share_axis, shown, top_distance, top_angle


def animate(table, path):
    figure, distance_axis, angle_axis, share_axis, shown, top_distance, top_angle = build(table)
    drawn = []

    def frame(start):
        for artist in drawn:
            artist.remove()
        drawn.clear()
        chosen = select(table, start, start + WINDOW)
        drawn.append(distance_axis.axvspan(start, start + WINDOW, ymin=0.15, color=SERIES, alpha=0.1, linewidth=0))
        drawn.extend(bars(distance_axis, shown[chosen.mask], DISTANCE_BINS, SERIES))
        drawn.extend(bars(angle_axis, table.facing[chosen.mask], ANGLE_BINS, SERIES))
        drawn.append(note(distance_axis, start + WINDOW / 2, top_distance * 1.06,
                          f'{start:g}–{start + WINDOW:g} m',
                          color=SERIES, fontsize=16, fontweight=BOLD))
        drawn.extend(angle_axis.plot([chosen.median, chosen.median], [0, top_angle * 0.98], color=INK, lw=1.6))
        drawn.append(note(angle_axis, chosen.median, top_angle * 1.06, f'median {chosen.median:.0f}°', color=SERIES,
                          fontsize=16, fontweight=BOLD))
        drawn.extend(share_axis.bar(0.64, chosen.share, width=0.3, color=SERIES, linewidth=0))
        drawn.append(note(share_axis, 0.64, SHARE_MAX * 0.98, f'{chosen.share:.0f}%', color=SERIES, fontsize=34,
                          fontweight=BOLD))
        drawn.append(note(share_axis, 0.64, SHARE_MAX * 0.8, f'{chosen.forward} / {chosen.total}'))
        return drawn

    animation = FuncAnimation(figure, frame, frames=starts(), blit=False)
    animation.save(path, writer=PillowWriter(fps=FPS), dpi=100, savefig_kwargs={'facecolor': SURFACE})
    plt.close(figure)


def main():
    table = receptions()
    animate(table, OUT / 'coordinated-views-en.gif')
    for low, high in ((0, WINDOW), (LAST_START, LAST_START + WINDOW)):
        chosen = select(table, low, high)
        print(f'{low:.0f}-{high:.0f} m: forward {chosen.forward}/{chosen.total} = {chosen.share:.1f}%, '
              f'median orientation {chosen.median:.0f}')
    print(f'all: forward {int(table.forward.sum())}/{len(table)} = {100 * table.forward.mean():.1f}%')


if __name__ == '__main__':
    main()
