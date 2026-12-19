"""Overview figures from the Dynamic Events of all matches: space, time, space and time, players."""
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from overview import HELD_EDGES, PRESSURE, RECEIVED, with_bins  # noqa: E402
from table import passes, possessions  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
SURFACE, INK, MUTED, SERIES, RULE = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#c9c8c2'
LENGTH, WIDTH = 105.0, 68.0
COLUMNS, ROWS = 6, 5
SHADE = LinearSegmentedColormap.from_list('share', [SURFACE, SERIES])
CENTER, LEFT, RIGHT, BOLD = 'center', 'left', 'right', 'bold'
HALO = [patheffects.withStroke(linewidth=2.6, foreground=SURFACE)]
MIN_CELL = 30
HELD_GROUPS = ((-1, 1), (1, 3), (3, 60))


@dataclass(frozen=True)
class Text:
    code: str
    font: str
    held_names: tuple
    held_labels: tuple
    clock_labels: tuple
    positions: dict
    pressure: tuple
    received: tuple
    attack: str
    shot_title: str
    shot_points: str
    paths_title: str
    paths_shots: str
    clock_title: str
    held_title: str
    count: str
    positions_title: str
    positions_note: str
    pressure_title: str
    received_title: str
    forward_legend: str
    line_break_legend: str


TEXTS = (
    Text('ja', 'Hiragino Sans',
         ('ボールを持って1秒以内', '1〜3秒', '3秒より長い'),
         ('0.5秒以内', '0.5〜1秒', '1〜2秒', '2〜3秒', '3〜5秒', '5秒より長い'),
         ('0〜15分', '15〜30分', '30〜45分', '45〜60分', '60〜75分', '75分以降'),
         {'CB': 'CB', 'FB': 'SB・WB', 'DM': 'DM', 'GK': 'GK', 'WM': 'SH', 'AM': 'AM', 'W': 'WG', 'CF': 'CF'},
         ('プレッシャーなし', '弱い', '中程度', '強い', '非常に強い'),
         ('前方の味方から', '横の味方から', '後方の味方から'),
         '攻撃方向',
         'パスを出した位置ごとの、10秒以内に同じチームがシュートを打った割合',
         '点はシュートまで続いたパス {n:,}本',
         'ミドルサードから出して、相手のラインを越えたパス {n:,}本',
         'うち10秒以内に同じチームがシュートを打ったパス {n}本',
         '試合の時間帯', 'ボールを持ってからパスを出すまでの時間', '{n:,}本',
         '出したパスのうち、相手のラインを越えた割合', '点は選手(パス100本以上)、線はポジション全体',
         'パスを受けるときのプレッシャー', 'パスが来た方向',
         '前方へのパスを出した', '相手のラインを越えるパスを出した'),
    Text('en', 'Helvetica Neue',
         ('Within 1 s on the ball', '1–3 s', 'Over 3 s'),
         ('≤0.5 s', '0.5–1 s', '1–2 s', '2–3 s', '3–5 s', '>5 s'),
         ('0–15 min', '15–30', '30–45', '45–60', '60–75', '75+'),
         {'CB': 'CB', 'FB': 'FB · WB', 'DM': 'DM', 'GK': 'GK', 'WM': 'WM', 'AM': 'AM', 'W': 'W', 'CF': 'CF'},
         ('No pressure', 'Low', 'Medium', 'High', 'Very high'),
         ('From a teammate ahead', 'From the side', 'From a teammate behind'),
         'attack',
         'Share of passes followed by a same-team shot within 10 s, by pass origin',
         'dots: the {n:,} passes followed by a shot',
         '{n:,} line-breaking passes played from the middle third',
         '{n} followed by a same-team shot within 10 s',
         'Match clock', 'Time on the ball before the pass', '{n:,} passes',
         'Share of passes that broke a line', 'dots: players with 100+ passes; line: whole position',
         'Pressure when receiving', 'Where the pass came from',
         'played a forward pass', 'played a line-breaking pass'),
)


def bare(axis):
    axis.set_facecolor(SURFACE)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xticks([])
    axis.set_yticks([])


def pitch(axis):
    bare(axis)
    half_length, half_width = LENGTH / 2, WIDTH / 2
    style = dict(color=RULE, lw=0.9, zorder=2)
    axis.plot([-half_length, half_length, half_length, -half_length, -half_length],
              [-half_width, -half_width, half_width, half_width, -half_width], **style)
    axis.plot([0, 0], [-half_width, half_width], **style)
    for side in (-1, 1):
        edge = side * half_length
        axis.plot([edge, edge - side * 16.5, edge - side * 16.5, edge], [-20.16, -20.16, 20.16, 20.16], **style)
    axis.set_xlim(-half_length - 1, half_length + 1)
    axis.set_ylim(-half_width - 1, half_width + 1)
    axis.set_aspect(1)


def attack_arrow(axis, y, text):
    axis.annotate('', xy=(12, y), xytext=(-2, y), annotation_clip=False,
                  arrowprops=dict(arrowstyle='->', color=MUTED, lw=1))
    axis.text(-4, y, text.attack, ha=RIGHT, va=CENTER, color=MUTED, fontsize=8.5)


def ratio(hits, total):
    return f'{hits:,} / {total:,}'


def cells(table, column):
    """Count and share of `column` in a COLUMNS x ROWS grid of the pass origin; passes without an origin are left out."""
    table = table[table.x_end.notna() & table.y_end.notna()]
    x = np.clip(((table.x_end + LENGTH / 2) / (LENGTH / COLUMNS)).astype(int), 0, COLUMNS - 1)
    y = np.clip(((table.y_end + WIDTH / 2) / (WIDTH / ROWS)).astype(int), 0, ROWS - 1)
    total = np.zeros((COLUMNS, ROWS), dtype=int)
    hits = np.zeros((COLUMNS, ROWS), dtype=int)
    np.add.at(total, (x, y), 1)
    np.add.at(hits, (x, y), table[column].to_numpy().astype(int))
    return hits, total


def shade(axis, hits, total, ceiling, counts, size):
    step_x, step_y = LENGTH / COLUMNS, WIDTH / ROWS
    for i in range(COLUMNS):
        for j in range(ROWS):
            if total[i, j] < MIN_CELL:
                continue
            value = hits[i, j] / total[i, j]
            left, bottom = -LENGTH / 2 + i * step_x, -WIDTH / 2 + j * step_y
            axis.fill_between([left, left + step_x], bottom, bottom + step_y, color=SHADE(min(value / ceiling, 1.0)),
                              linewidth=0, zorder=1)
            dark = value / ceiling > 0.62
            centre = (left + step_x / 2, bottom + step_y / 2)
            axis.text(centre[0], centre[1] + (1.6 if counts else 0), f'{100 * value:.1f}%', ha=CENTER, va=CENTER,
                      color=SURFACE if dark else INK, fontsize=size, fontweight=BOLD, zorder=4)
            if counts:
                axis.text(centre[0], centre[1] - 2.6, ratio(hits[i, j], total[i, j]), ha=CENTER, va=CENTER,
                          color=SURFACE if dark else MUTED, fontsize=size * 0.62, zorder=4)


def shot_figure(balls, text):
    figure, axis = plt.subplots(figsize=(10, 6.7), facecolor=SURFACE)
    pitch(axis)
    hits, total = cells(balls, 'shot')
    shade(axis, hits, total, 0.32, True, 13)
    followed = balls[balls.shot]
    axis.scatter(followed.x_end, followed.y_end, s=3, color=INK, alpha=0.28, linewidth=0, zorder=3)
    attack_arrow(axis, -WIDTH / 2 - 4.5, text)
    axis.text(-LENGTH / 2, WIDTH / 2 + 3, text.shot_title, ha=LEFT,
              va=CENTER, color=INK, fontsize=11.5, fontweight=BOLD)
    axis.text(LENGTH / 2, -WIDTH / 2 - 4.5, text.shot_points.format(n=len(followed)), ha=RIGHT, va=CENTER,
              color=MUTED, fontsize=8.5)
    axis.set_ylim(-WIDTH / 2 - 7, WIDTH / 2 + 5)
    return figure


def paths_figure(balls, text):
    figure, axis = plt.subplots(figsize=(10, 6.7), facecolor=SURFACE)
    pitch(axis)
    crossing = balls[balls.line_break & (balls.third_end == 'middle_third')]
    if crossing.player_targeted_x_reception.isna().any():
        raise ValueError('Line-breaking pass without a reception point')
    for followed, colour, alpha, width, order in ((False, MUTED, 0.16, 0.6, 3), (True, SERIES, 0.9, 1.1, 4)):
        part = crossing[crossing.shot == followed]
        for row in part.itertuples():
            axis.annotate('', xy=(row.player_targeted_x_reception, row.player_targeted_y_reception),
                          xytext=(row.x_end, row.y_end), zorder=order,
                          arrowprops=dict(arrowstyle='-|>', color=colour, lw=width, alpha=alpha, mutation_scale=6,
                                          shrinkA=0, shrinkB=0))
    shots = int(crossing.shot.sum())
    axis.text(-LENGTH / 2, WIDTH / 2 + 3, text.paths_title.format(n=len(crossing)), ha=LEFT, va=CENTER, color=INK,
              fontsize=11.5, fontweight=BOLD)
    axis.text(LENGTH / 2, -WIDTH / 2 - 4.5, text.paths_shots.format(n=shots), ha=RIGHT, va=CENTER,
              color=SERIES, fontsize=11.5, fontweight=BOLD)
    axis.annotate('', xy=(-28, -WIDTH / 2 - 4.5), xytext=(-40, -WIDTH / 2 - 4.5), annotation_clip=False,
                  arrowprops=dict(arrowstyle='->', color=MUTED, lw=1))
    axis.text(-42, -WIDTH / 2 - 4.5, text.attack, ha=RIGHT, va=CENTER, color=MUTED, fontsize=8.5)
    axis.set_ylim(-WIDTH / 2 - 7, WIDTH / 2 + 5)
    return figure


def series(axis, values, labels, title, ceiling):
    bare(axis)
    xs = np.arange(len(values))
    shares = [100 * v['k'] / v['n'] for v in values]
    axis.plot(xs, shares, color=SERIES, lw=2, zorder=2)
    axis.scatter(xs, shares, s=46, color=SERIES, zorder=3)
    for x, value, item, name in zip(xs, shares, values, labels):
        axis.text(x, value + ceiling * 0.075, f'{value:.1f}%', ha=CENTER, va=CENTER, color=INK, fontsize=12,
                  fontweight=BOLD, path_effects=HALO, zorder=4)
        axis.text(x, -ceiling * 0.07, name, ha=CENTER, va=CENTER, color=INK, fontsize=9)
        axis.text(x, -ceiling * 0.145, ratio(item['k'], item['n']), ha=CENTER, va=CENTER, color=MUTED, fontsize=7.5)
    axis.plot([-0.4, len(values) - 0.6], [0, 0], color=RULE, lw=1)
    axis.text(-0.4, ceiling * 1.08, title, ha=LEFT, va=CENTER, color=INK, fontsize=11.5, fontweight=BOLD)
    axis.set_xlim(-0.5, len(values) - 0.5)
    axis.set_ylim(-ceiling * 0.2, ceiling * 1.15)


def time_figure(report, text):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE)
    series(axes[0], list(report['lineBreakByClock'].values()), text.clock_labels, text.clock_title, 16)
    series(axes[1], list(report['lineBreakByHeld'].values()), text.held_labels, text.held_title, 16)
    figure.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.03, wspace=0.08)
    return figure


def space_time_figure(balls, text):
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.9), facecolor=SURFACE)
    for axis, (low, high), name in zip(axes, HELD_GROUPS, text.held_names):
        pitch(axis)
        part = balls[(balls.duration > low) & (balls.duration <= high)]
        hits, total = cells(part, 'line_break')
        shade(axis, hits, total, 0.3, False, 9.5)
        axis.text(-LENGTH / 2, WIDTH / 2 + 5, name, ha=LEFT, va=CENTER, color=INK, fontsize=11.5, fontweight=BOLD)
        axis.text(LENGTH / 2, WIDTH / 2 + 5, text.count.format(n=len(part)), ha=RIGHT, va=CENTER, color=MUTED, fontsize=9)
        axis.set_ylim(-WIDTH / 2 - 9, WIDTH / 2 + 9)
    attack_arrow(axes[0], -WIDTH / 2 - 6, text)
    figure.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02, wspace=0.03)
    return figure


def positions_figure(report, text):
    groups = sorted(report['lineBreakByPosition'].items(), key=lambda item: -item[1]['k'] / item[1]['n'])
    figure, axis = plt.subplots(figsize=(10, 5.6), facecolor=SURFACE)
    bare(axis)
    rng = np.random.default_rng(11)
    for row, (name, item) in enumerate(groups):
        y = len(groups) - 1 - row
        value = 100 * item['k'] / item['n']
        players = [100 * p['k'] / p['n'] for p in report['players'] if p['position'] == name]
        axis.plot([0, 26], [y, y], color=RULE, lw=0.6, zorder=1)
        axis.scatter(players, y + rng.uniform(-0.16, 0.16, len(players)), s=34, color=SERIES, alpha=0.55,
                     linewidth=0, zorder=2)
        axis.plot([value, value], [y - 0.3, y + 0.3], color=INK, lw=2.2, zorder=3)
        axis.text(-1, y, text.positions[name], ha=RIGHT, va=CENTER, color=INK, fontsize=11, fontweight=BOLD)
        axis.text(27.5, y, f'{value:.1f}%', ha=LEFT, va=CENTER, color=INK, fontsize=12, fontweight=BOLD)
        axis.text(31.5, y, ratio(item['k'], item['n']), ha=LEFT, va=CENTER, color=MUTED, fontsize=8.5)
    for tick in (0, 5, 10, 15, 20, 25):
        axis.text(tick, -0.75, f'{tick}%', ha=CENTER, va=CENTER, color=MUTED, fontsize=8.5)
    axis.text(0, len(groups) - 0.25, text.positions_title, ha=LEFT, va=CENTER, color=INK,
              fontsize=11.5, fontweight=BOLD)
    axis.text(37, len(groups) - 0.25, text.positions_note, ha=RIGHT, va=CENTER, color=MUTED,
              fontsize=8.5)
    axis.set_xlim(-5, 37)
    axis.set_ylim(-1.1, len(groups) + 0.1)
    return figure


def bars(axis, forward, crossing, names, title):
    bare(axis)
    for row, (name, ahead, through) in enumerate(zip(names, forward, crossing)):
        y = len(names) - 1 - row
        axis.text(0, y + 0.3, name, ha=LEFT, va=CENTER, color=INK, fontsize=10.5, fontweight=BOLD)
        for offset, item, colour in ((0.0, ahead, SERIES), (-0.3, through, INK)):
            value = 100 * item['k'] / item['n']
            axis.plot([0, value], [y + offset, y + offset], color=colour, lw=5, solid_capstyle='butt')
            axis.text(value + 0.8, y + offset, f'{value:.1f}%', ha=LEFT, va=CENTER, color=INK, fontsize=10.5,
                      fontweight=BOLD)
            axis.text(value + 6.2, y + offset, ratio(item['k'], item['n']), ha=LEFT, va=CENTER, color=MUTED,
                      fontsize=7.5)
    axis.text(0, len(names) - 0.15, title, ha=LEFT, va=CENTER, color=INK, fontsize=11.5, fontweight=BOLD)
    axis.set_xlim(0, 44)
    axis.set_ylim(-0.7, len(names) + 0.1)


def conditions_figure(report, text):
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.4), facecolor=SURFACE)
    bars(axes[0], [report['forwardByPressure'][k] for k in PRESSURE], [report['lineBreakByPressure'][k] for k in PRESSURE],
         text.pressure, text.pressure_title)
    bars(axes[1], [report['forwardByReceived'][k] for k in RECEIVED], [report['lineBreakByReceived'][k] for k in RECEIVED],
         text.received, text.received_title)
    axes[1].text(44, len(text.received) - 0.15, text.forward_legend, ha=RIGHT, va=CENTER, color=SERIES, fontsize=9.5,
                 fontweight=BOLD)
    axes[1].text(44, len(text.received) - 0.4, text.line_break_legend, ha=RIGHT, va=CENTER, color=INK, fontsize=9.5,
                 fontweight=BOLD)
    axes[1].set_ylim(axes[0].get_ylim()[0] - 2, len(text.received) + 0.1)
    figure.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.03, wspace=0.06)
    return figure


def main():
    OUT.mkdir(exist_ok=True)
    report = json.loads((HERE / 'overview.json').read_text())
    balls = with_bins(passes(possessions()))
    written = 0
    for text in TEXTS:
        if len(text.held_labels) != len(HELD_EDGES) - 1:
            raise ValueError('Held-time labels do not match the bins')
        plt.rcParams['font.family'] = text.font
        figures = {'shot-by-origin': shot_figure(balls, text), 'line-break-paths': paths_figure(balls, text),
                   'time': time_figure(report, text), 'space-time': space_time_figure(balls, text),
                   'positions': positions_figure(report, text), 'reception-conditions': conditions_figure(report, text)}
        for name, figure in figures.items():
            figure.savefig(OUT / f'{name}-{text.code}.png', dpi=180, facecolor=SURFACE, bbox_inches='tight',
                           pad_inches=0.2)
            plt.close(figure)
        written += len(figures)
    print('overview figures written', written)


if __name__ == '__main__':
    main()
