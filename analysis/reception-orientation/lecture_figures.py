"""Lecture figures made after the lock: one reception as tracking dots and as a pose, the shoulder and
hip lines compared, and the movement groups with the nearest opponent added."""
import csv
import gzip
from dataclasses import dataclass
import json
import pickle
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from features import attack_sign  # noqa: E402
from figures import INK, MUTED, OUT, RULE, SERIES, SURFACE, bare  # noqa: E402
from groups import GROUP, joined  # noqa: E402
from reception_frames import FILES, ROOT  # noqa: E402
from report_figures import (BOLD, CENTER, LEFT, RIGHT, SAMPLES, TEXTS, body_points, draw_body, draw_pose,  # noqa: E402
                            nearest_observed)

HERE = Path(__file__).resolve().parent
EXAMPLE = ('1925299', '8_739')
LENGTH, WIDTH = 105.0, 68.0
DISTANCE_CAP = 20.0
CACHE = HERE / 'cache'


@dataclass(frozen=True)
class Extra:
    receives: str
    path_note: str
    attack: str
    facing: str
    shoulders: str
    hips: str
    receptions: str
    far: str
    facing_note: str
    distance_note: str


EXTRAS = {
    'ja': Extra('{name}がパスを受けた', '点線はボールを運んだ経路、矢印は{seconds:.1f}秒後に出したパス', 'Brisbaneの攻撃方向',
                '{name}   身体の向き {degrees:.0f}°', '両肩を結ぶ線から決めた向き', '腰の両側を結ぶ線から決めた向き',
                'パスを受けた{n:,}場面', '{metres:.0f} m以上', 'ボールに触る前の身体の向き\n(0°が相手ゴール側)',
                '最も近い相手守備者との距離\n(線と数字は中央値)'),
    'en': Extra('{name} receives', 'dotted: carry; arrow: the pass played {seconds:.1f} s later', 'Brisbane attack',
                '{name}   body facing {degrees:.0f}°', 'Facing from the shoulder line', 'Facing from the hip line',
                '{n:,} receptions', '{metres:.0f} m+', 'Body facing before touch\n(0° = opponent goal)',
                'Distance to nearest opponent\n(line and number: median)'),
}


def example():
    with gzip.open(CACHE / 'examples.pkl.gz', 'rb') as handle:
        chosen = next(e for e in pickle.load(handle) if (e.match, e.event_id) == EXAMPLE)
    with gzip.open(CACHE / f'frames-{chosen.match}.pkl.gz', 'rb') as handle:
        extraction = pickle.load(handle)
    sign = attack_sign(extraction.home_team, extraction.home_team_side, chosen.team, chosen.period)
    with open(ROOT / FILES[chosen.match][1], newline='') as handle:
        event = next(row for row in csv.DictReader(handle)
                     if row['event_type'] == 'player_possession' and row['event_id'] == chosen.event_id)
    return chosen, sign, event


def tracking_figure(text):
    extra = EXTRAS[text.code]
    chosen, sign, event = example()
    figure, axis = plt.subplots(figsize=(10, 6.7), facecolor=SURFACE)
    bare(axis)
    half_length, half_width = LENGTH / 2, WIDTH / 2
    line = dict(color=RULE, lw=0.9, zorder=1)
    axis.plot([-half_length, half_length, half_length, -half_length, -half_length],
              [-half_width, -half_width, half_width, half_width, -half_width], **line)
    axis.plot([0, 0], [-half_width, half_width], **line)
    for side in (-1, 1):
        edge = side * half_length
        axis.plot([edge, edge - side * 16.5, edge - side * 16.5, edge], [-20.16, -20.16, 20.16, 20.16], **line)
    mates = np.array([o.xy for o in chosen.others if o.team == chosen.team]) * sign
    opponents = np.array([o.xy for o in chosen.others if o.team != chosen.team]) * sign
    receiver = np.array(chosen.skeletons[0].xy) * sign
    axis.scatter(opponents[:, 0], opponents[:, 1], s=110, color=INK, zorder=3)
    axis.scatter(mates[:, 0], mates[:, 1], s=110, color=SERIES, zorder=3)
    axis.scatter(*receiver, s=110, color=SERIES, zorder=4)
    axis.scatter(*receiver, s=420, facecolor='none', edgecolor=SERIES, linewidth=1.6, zorder=4)
    end = np.array([float(event['x_end']), float(event['y_end'])])
    target = np.array([float(event['player_targeted_x_reception']), float(event['player_targeted_y_reception'])])
    axis.plot([receiver[0], end[0]], [receiver[1], end[1]], color=SERIES, lw=1.4, ls=(0, (2, 2)), zorder=2)
    axis.annotate('', xy=target, xytext=end, zorder=2,
                  arrowprops=dict(arrowstyle='-|>', color=SERIES, lw=1.6, shrinkA=0, shrinkB=6))
    axis.text(receiver[0], receiver[1] - 5.2, extra.receives.format(name=chosen.name), ha=CENTER, va=CENTER, color=SERIES,
              fontsize=10.5, fontweight=BOLD)
    axis.text(-half_length, half_width + 3, 'Brisbane', ha=LEFT, va=CENTER, color=SERIES, fontsize=11.5,
              fontweight=BOLD)
    axis.text(-half_length + 13.5, half_width + 3, 'Perth', ha=LEFT, va=CENTER, color=INK, fontsize=11.5,
              fontweight=BOLD)
    axis.text(half_length, half_width + 3, extra.path_note.format(seconds=float(event['duration'])), ha=RIGHT,
              va=CENTER, color=MUTED, fontsize=9.5)
    axis.annotate('', xy=(12, -half_width - 4.5), xytext=(-2, -half_width - 4.5), annotation_clip=False,
                  arrowprops=dict(arrowstyle='->', color=MUTED, lw=1))
    axis.text(-4, -half_width - 4.5, extra.attack, ha=RIGHT, va=CENTER, color=MUTED, fontsize=8.5)
    axis.set_xlim(-half_length - 1, half_length + 1)
    axis.set_ylim(-half_width - 7, half_width + 5)
    axis.set_aspect(1)
    return figure


def pose_figure(text):
    chosen, sign, _ = example()
    figure, axis = plt.subplots(figsize=(10, 4.6), facecolor=SURFACE)
    bare(axis)
    for slot, step in enumerate(sorted(chosen.skeletons)):
        origin = np.array([slot * 3.4, 0.0])
        draw_body(axis, body_points(chosen.skeletons[step], sign), origin, SERIES if step == 0 else INK)
        axis.text(origin[0], -1.1, text.steps[slot], ha=CENTER, va=CENTER, color=MUTED, fontsize=10)
    axis.annotate('', xy=(8.9, 2.6), xytext=(7.6, 2.6), annotation_clip=False,
                  arrowprops=dict(arrowstyle='->', color=MUTED, lw=1))
    axis.text(7.45, 2.6, text.goal, ha=RIGHT, va=CENTER, color=MUTED, fontsize=9)
    axis.text(-1.6, 2.6, EXTRAS[text.code].facing.format(name=chosen.name, degrees=chosen.facing), ha=LEFT, va=CENTER, color=INK,
              fontsize=11.5, fontweight=BOLD)
    axis.set_xlim(-1.6, 9.0)
    axis.set_ylim(-1.5, 3.0)
    axis.set_aspect(1)
    return figure


def lines_figure(text):
    extra = EXTRAS[text.code]
    table = pd.read_csv(CACHE / 'hips.csv')
    report = json.loads((HERE / 'hips.json').read_text())
    figure, axis = plt.subplots(figsize=(6.2, 6.2), facecolor=SURFACE)
    bare(axis)
    axis.plot([0, 180], [0, 180], color=RULE, lw=1, zorder=1)
    axis.scatter(table.shoulders, table.hips, s=9, color=SERIES, alpha=0.35, linewidth=0, zorder=2)
    for tick in (0, 60, 120, 180):
        axis.text(tick, -9, f'{tick}°', ha=CENTER, va=CENTER, color=MUTED, fontsize=9)
        axis.text(-7, tick, f'{tick}°', ha=RIGHT, va=CENTER, color=MUTED, fontsize=9)
    axis.text(90, -21, extra.shoulders, ha=CENTER, va=CENTER, color=INK, fontsize=10.5, fontweight=BOLD)
    axis.text(-27, 90, extra.hips, ha=CENTER, va=CENTER, color=INK, fontsize=10.5,
              fontweight=BOLD, rotation=90)
    axis.text(4, 172, extra.receptions.format(n=report['bothLines']), ha=LEFT, va=CENTER, color=MUTED, fontsize=9)
    axis.set_xlim(-34, 186)
    axis.set_ylim(-34, 186)
    axis.set_aspect(1)
    return figure


def strip(axis, values, y, span, scale, median, rng):
    x = span[0] + (span[1] - span[0]) * np.clip(values, 0, scale) / scale
    axis.plot(span, [y - 0.3, y - 0.3], color=RULE, lw=1)
    axis.scatter(x, y + rng.uniform(-0.22, 0.22, len(x)), s=9, color=SERIES, alpha=0.35, linewidth=0)
    mark = span[0] + (span[1] - span[0]) * min(median, scale) / scale
    axis.plot([mark, mark], [y - 0.3, y + 0.3], color=INK, lw=1.6)


def groups_figure(text):
    extra = EXTRAS[text.code]
    table, _ = joined()
    summary = json.loads((HERE / 'groups.json').read_text())['groups']
    saved = {e['uid']: e for e in json.loads((ROOT / 'public/data/match-symmetry.json').read_text())['events']}
    figure, axis = plt.subplots(figsize=(12, 8.2), facecolor=SURFACE)
    bare(axis)
    rows = len(summary)
    axis.set_xlim(0, 120)
    axis.set_ylim(-1.0, rows - 0.15)
    pose_x, pose_step, facing, distance = 27.0, 7.0, (55.0, 71.0), (76.0, 92.0)
    head = rows - 0.42
    for column, name in enumerate(text.times):
        axis.text(pose_x + column * pose_step, head, name, ha=CENTER, va=CENTER, color=MUTED, fontsize=7.5)
    for span, ends in ((facing, ('0°', '180°')), (distance, ('0 m', extra.far.format(metres=DISTANCE_CAP)))):
        axis.text(span[0], head, ends[0], ha=LEFT, va=CENTER, color=MUTED, fontsize=7.5)
        axis.text(span[1], head, ends[1], ha=RIGHT, va=CENTER, color=MUTED, fontsize=7.5)
    axis.text(119, head, text.share, ha=RIGHT, va=CENTER, color=MUTED, fontsize=7.5)
    rng = np.random.default_rng(7)
    for row, item in enumerate(summary):
        y = rows - 1 - row
        part = table[table[GROUP] == item['group']]
        axis.text(0, y + 0.12, text.group_names[item['group']], ha=LEFT, va=CENTER, color=INK, fontsize=10.5,
                  fontweight=BOLD)
        axis.text(0, y - 0.2, f"n = {item['n']}", ha=LEFT, va=CENTER, color=MUTED, fontsize=8)
        poses = saved[item['representatives'][0]]['pose']
        for column, index in enumerate(SAMPLES):
            draw_pose(axis, nearest_observed(poses, index), np.array([pose_x + column * pose_step, y - 0.02]),
                      np.array([6.0, 0.62]), SERIES if index == 10 else INK)
        strip(axis, part.facing.to_numpy(), y, facing, 180.0, item['facing_quartiles'][1], rng)
        strip(axis, part.opponent_distance.to_numpy(), y, distance, DISTANCE_CAP, item['opponent_distance_median'], rng)
        axis.text(distance[1] + 0.8, y - 0.3, f"{item['opponent_distance_median']:.1f} m", ha=LEFT, va=CENTER,
                  color=INK, fontsize=8.5)
        share = 100 * item['forward'] / item['n']
        axis.text(109.5, y + 0.08, f'{share:.1f}%', ha=RIGHT, va=CENTER, color=INK, fontsize=14, fontweight=BOLD)
        axis.text(119, y + 0.08, f"{item['forward']} / {item['n']}", ha=RIGHT, va=CENTER, color=MUTED, fontsize=8)
        axis.plot([101, 101 + 15 * share / 30], [y - 0.26, y - 0.26], color=SERIES, lw=3, solid_capstyle='butt')
    axis.text(sum(facing) / 2, -0.7, extra.facing_note, ha=CENTER, va=CENTER, color=MUTED,
              fontsize=8, linespacing=1.5)
    axis.text(sum(distance) / 2, -0.7, extra.distance_note, ha=CENTER, va=CENTER, color=MUTED,
              fontsize=8, linespacing=1.5)
    return figure


def main():
    written = 0
    for text in TEXTS:
        plt.rcParams['font.family'] = text.font
        figures = {'tracking-detail': tracking_figure(text), 'pose-detail': pose_figure(text),
                   'shoulders-hips': lines_figure(text), 'movement-groups-distance': groups_figure(text)}
        for name, figure in figures.items():
            figure.savefig(OUT / f'{name}-{text.code}.png', dpi=180, facecolor=SURFACE, bbox_inches='tight',
                           pad_inches=0.25)
            plt.close(figure)
        written += len(figures)
    print('lecture figures written', written)


if __name__ == '__main__':
    main()
