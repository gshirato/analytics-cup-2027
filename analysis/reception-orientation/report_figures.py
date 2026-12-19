"""Report figures: movement groups, the six pre-selected examples, nearest opponent."""
import gzip
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402

from features import attack_sign  # noqa: E402
from figures import INK, MUTED, OUT, RULE, SERIES, SURFACE, bare  # noqa: E402
from groups import GROUP, joined  # noqa: E402
from table import load  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CENTER, LEFT, RIGHT, BOLD = 'center', 'left', 'right', 'bold'
BONES = ((1, 0), (1, 2), (1, 3), (2, 4), (4, 6), (3, 5), (5, 7), (2, 8), (3, 9), (8, 9),
         (8, 10), (10, 12), (9, 11), (11, 13))
L_SHOULDER, R_SHOULDER = 'lShoulder', 'rShoulder'
FULL_BONES = tuple(pair.split('-') for pair in (
    'neck-nose neck-lShoulder neck-rShoulder lShoulder-lElbow lElbow-lWrist rShoulder-rElbow rElbow-rWrist '
    'neck-midHip midHip-lHip midHip-rHip lHip-lKnee lKnee-lAnkle rHip-rKnee rKnee-rAnkle').split())
POSE_X, POSE_STEP = 29.0, 7.5
SAMPLES = (0, 10, 20, 30)  # -1 s, 0 s, +1 s, +2 s in the saved 10 Hz pose windows
BAND_ORDER = ('toward_goal_under_60', 'sideways_60_120', 'toward_own_goal_over_120')


@dataclass(frozen=True)
class Text:
    code: str
    font: str
    group_names: tuple
    times: tuple
    steps: tuple
    facing_axis: str
    facing_ends: tuple
    share: str
    bands: tuple
    passed: tuple
    goal: str
    opponent: str
    teammate: str
    distance_axis: str
    median: str


TEXTS = (
    Text('ja', 'Hiragino Sans',
         ('ゆっくり向きを変える', '早めに向きを変えて保つ', '続けて向きを変える', '素早く大きく向きを変える',
          '頭の向きを戻す', '遅れて向きを変える', '大きく続けて向きを変える'),
         ('1秒前', '触る時', '1秒後', '2秒後'), ('1秒前', '0.3秒前', '触る時'),
         'ボールに触る前の身体の向き(0°が相手ゴール側、180°が自陣ゴール側)', ('相手ゴール側 0°', '自陣ゴール側 180°'),
         '前方へのパスで保持を終えた割合',
         ('相手ゴール側を向く', '横向き', '自陣ゴール側を向く'),
         ('前方へパスを出した', '前方へのパスなし'),
         '相手ゴール', '相手', '味方', '最も近い相手守備者との距離 (m)', '中央値'),
    Text('en', 'Helvetica Neue',
         ('Gradual turn', 'Early turn & hold', 'Continuous turn', 'Quick large turn',
          'Head realignment', 'Delayed turn', 'Large continuous turn'),
         ('−1 s', 'touch', '+1 s', '+2 s'), ('−1 s', '−0.3 s', 'touch'),
         'Body facing before the first touch (0° = opponent goal, 180° = own goal)', ('opponent goal 0°', 'own goal 180°'),
         'Receptions ending in a forward pass',
         ('Facing opponent goal', 'Side-on', 'Facing own goal'),
         ('Forward pass', 'No forward pass'),
         'opponent goal', 'opponent', 'teammate', 'Distance to nearest opponent (m)', 'median'),
)


def project(points, azimuth=-55.0, tilt=0.42):
    """Oblique view: rotate about the vertical axis, then fold depth into height."""
    angle = np.radians(azimuth)
    x = points[:, 0] * np.cos(angle) - points[:, 1] * np.sin(angle)
    depth = points[:, 0] * np.sin(angle) + points[:, 1] * np.cos(angle)
    return np.column_stack([x, points[:, 2] + tilt * depth])


def draw_pose(axis, pose, origin, scale, colour):
    flat = project(np.asarray(pose, dtype=float)) * scale + origin
    for a, b in BONES:
        axis.plot(flat[[a, b], 0], flat[[a, b], 1], color=colour, lw=1.6, solid_capstyle='round')
    axis.scatter(flat[0, 0], flat[0, 1], s=26, color=colour, zorder=3)


def nearest_observed(poses, index):
    available = [i for i, pose in enumerate(poses) if pose is not None]
    return poses[min(available, key=lambda i: abs(i - index))]


def groups_figure(text):
    table, _ = joined()
    summary = json.loads((HERE / 'groups.json').read_text())['groups']
    saved = {e['uid']: e for e in json.loads((ROOT / 'public/data/match-symmetry.json').read_text())['events']}
    figure, axis = plt.subplots(figsize=(10, 8.6), facecolor=SURFACE)
    bare(axis)
    axis.set_xlim(0, 100)
    axis.set_ylim(-0.9, len(summary) + 0.55)
    strip = (58.0, 76.0)
    for column, label in enumerate(text.times):
        axis.text(POSE_X + column * POSE_STEP, len(summary) + 0.2, label, ha=CENTER, va=CENTER, color=MUTED, fontsize=7.5)
    axis.text(strip[0], len(summary) + 0.2, '0°', ha=LEFT, va=CENTER, color=MUTED, fontsize=7.5)
    axis.text(strip[1], len(summary) + 0.2, '180°', ha=RIGHT, va=CENTER, color=MUTED, fontsize=7.5)
    axis.text(99, len(summary) + 0.2, text.share, ha=RIGHT, va=CENTER, color=MUTED, fontsize=7.5)
    rng = np.random.default_rng(7)
    for row, item in enumerate(summary):
        y = len(summary) - 1 - row
        part = table[table[GROUP] == item['group']]
        axis.text(0, y + 0.12, text.group_names[item['group']], ha=LEFT, va=CENTER, color=INK,
                  fontsize=10.5, fontweight=BOLD)
        axis.text(0, y - 0.2, f"G{item['group']}   n = {item['n']}", ha=LEFT, va=CENTER, color=MUTED, fontsize=8)
        poses = saved[item['representatives'][0]]['pose']
        for column, index in enumerate(SAMPLES):
            colour = SERIES if index == 10 else INK
            draw_pose(axis, nearest_observed(poses, index), np.array([POSE_X + column * POSE_STEP, y - 0.02]),
                      np.array([6.2, 0.62]), colour)
        x = strip[0] + (strip[1] - strip[0]) * part.facing.to_numpy() / 180
        axis.plot(strip, [y - 0.3, y - 0.3], color=RULE, lw=1)
        axis.scatter(x, y + rng.uniform(-0.22, 0.22, len(x)), s=9, color=SERIES, alpha=0.35, linewidth=0)
        median = strip[0] + (strip[1] - strip[0]) * item['facing_quartiles'][1] / 180
        axis.plot([median, median], [y - 0.3, y + 0.3], color=INK, lw=1.6)
        share = 100 * item['forward'] / item['n']
        axis.text(92, y + 0.08, f'{share:.1f}%', ha=RIGHT, va=CENTER, color=INK, fontsize=15, fontweight=BOLD)
        axis.text(99, y + 0.08, f"{item['forward']} / {item['n']}", ha=RIGHT, va=CENTER, color=MUTED, fontsize=8)
        axis.plot([84, 84 + 15 * share / 30], [y - 0.26, y - 0.26], color=SERIES, lw=3, solid_capstyle='butt')
    axis.text((strip[0] + strip[1]) / 2, -0.62, text.facing_axis, ha=CENTER, va=CENTER, color=MUTED, fontsize=8)
    axis.plot([67, 67], [-0.3, len(summary) - 0.55], color=RULE, lw=0.6, zorder=0)
    return figure


def body_points(skeleton_record, sign):
    """Joints relative to the tracked position, rotated so the opponent goal is at +x."""
    names = sorted(skeleton_record.joints)
    points = np.array([skeleton_record.joints[n] for n in names], dtype=float)
    points[:, :2] = points[:, :2] * sign - np.array(skeleton_record.xy) * sign
    return dict(zip(names, points))


def draw_body(axis, joints, origin, colour):
    flat = {name: project(point[None], azimuth=-25.0, tilt=0.38)[0] + origin for name, point in joints.items()}
    for a, b in FULL_BONES:
        if a in flat and b in flat:
            axis.plot([flat[a][0], flat[b][0]], [flat[a][1], flat[b][1]], color=colour, lw=1.9,
                      solid_capstyle='round')
    axis.scatter(*flat['nose'], s=42, color=colour, zorder=3)
    lateral = joints[L_SHOULDER][:2] - joints[R_SHOULDER][:2]
    forward = np.array([lateral[1], -lateral[0], 0.0]) / np.linalg.norm(lateral)
    feet = np.array([0.0, 0.0, 0.0])
    start, tip = (project((feet + forward * d)[None], azimuth=-25.0, tilt=0.38)[0] + origin for d in (0.25, 1.05))
    axis.annotate('', xy=tip, xytext=start, arrowprops=dict(arrowstyle='-|>', color=SERIES, lw=1.8))


def examples_figure(text):
    with gzip.open(HERE / 'cache' / 'examples.pkl.gz', 'rb') as handle:
        examples = pickle.load(handle)
    sides = {}
    for match_id in {e.match for e in examples}:
        with gzip.open(HERE / 'cache' / f'frames-{match_id}.pkl.gz', 'rb') as handle:
            extraction = pickle.load(handle)
        sides[match_id] = (extraction.home_team, extraction.home_team_side)
    figure, axes = plt.subplots(2, 3, figsize=(10, 6.4), facecolor=SURFACE)
    steps = sorted(examples[0].skeletons)
    for column, band in enumerate(BAND_ORDER):
        for row, passed in enumerate((True, False)):
            axis = axes[row][column]
            bare(axis)
            example = next(e for e in examples if e.band == band and e.forward_pass == passed)
            sign = attack_sign(*sides[example.match], example.team, example.period)
            for slot, step in enumerate(steps):
                origin = np.array([slot * 2.3, 0.0])
                draw_body(axis, body_points(example.skeletons[step], sign), origin, SERIES if step == 0 else INK)
                axis.text(origin[0], -1.05, text.steps[slot], ha=CENTER, va=CENTER, color=MUTED, fontsize=7.5)
            axis.set_xlim(-1.4, 6.0)
            axis.set_ylim(-1.5, 2.9)
            axis.set_aspect(1)
            if row == 0:
                axis.text(-1.4, 3.35, text.bands[column], ha=LEFT, va=CENTER, color=INK, fontsize=11,
                          fontweight=BOLD)
            axis.text(-1.4, 2.75, f'{text.passed[row]}   {example.facing:.0f}°', ha=LEFT, va=CENTER,
                      color=INK, fontsize=9.5)
            axis.text(-1.4, -1.75, f'{example.name}   {example.clock[:8]}', ha=LEFT, va=CENTER,
                      color=MUTED, fontsize=8)
    last = axes[0][2]
    last.annotate('', xy=(6.0, 4.05), xytext=(4.9, 4.05), annotation_clip=False,
                  arrowprops=dict(arrowstyle='->', color=MUTED, lw=1))
    last.text(4.75, 4.05, text.goal, ha=RIGHT, va=CENTER, color=MUTED, fontsize=8)
    return figure


def opponent_figure(text):
    full = load()
    table = full[full.eligible & (full.opponent_cos > 0)]
    figure, axis = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    bare(axis)
    distance = table.opponent_distance.clip(upper=20)
    axis.scatter(distance, table.facing, s=10, color=SERIES, alpha=0.3, linewidth=0)
    for low, high in ((0, 2), (2, 5), (5, 20)):
        part = table[(table.opponent_distance >= low) & (table.opponent_distance < max(high, 1e9 if high == 20 else high))]
        median = part.facing.median()
        axis.plot([low, high], [median, median], color=INK, lw=2)
        axis.text(high if high < 20 else 20, median + 7, f'{text.median} {median:.0f}°   n = {len(part)}',
                  ha=RIGHT if high == 20 else LEFT, va=CENTER, color=INK, fontsize=9,
                  path_effects=[patheffects.withStroke(linewidth=3.5, foreground=SURFACE)])
    for value in (0, 2, 5, 10, 15, 20):
        axis.text(value, -9, f'{value}' + ('+' if value == 20 else ''), ha=CENTER, va=CENTER, color=MUTED, fontsize=8.5)
    for value, name in ((0, text.facing_ends[0]), (180, text.facing_ends[1])):
        axis.text(-0.6, value, name, ha=RIGHT, va=CENTER, color=MUTED, fontsize=8.5)
    axis.text(10, -22, text.distance_axis, ha=CENTER, va=CENTER, color=MUTED, fontsize=9)
    axis.set_xlim(-6.5, 20.6)
    axis.set_ylim(-28, 190)
    return figure


def main():
    OUT.mkdir(exist_ok=True)
    for text in TEXTS:
        plt.rcParams['font.family'] = text.font
        for name, figure in (('movement-groups', groups_figure(text)), ('examples', examples_figure(text)),
                             ('nearest-opponent', opponent_figure(text))):
            figure.savefig(OUT / f'{name}-{text.code}.png', dpi=180, facecolor=SURFACE, bbox_inches='tight',
                           pad_inches=0.25)
            plt.close(figure)
    print('report figures written')


if __name__ == '__main__':
    main()
