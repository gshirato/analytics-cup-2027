"""Japanese figures for the squaring-up comparison: success by stance, and the adjusted differences."""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'reception-orientation'))

from compare import BANDS, GOAL_SIDE, MATCH, cohort  # noqa: E402
from counts import load  # noqa: E402
from figures import BOLD, CENTER, INK, MUTED, RIGHT, RULE, SERIES, SURFACE, arrow, bare  # noqa: E402

OUT = HERE / 'figures'
LEFT = 'left'
PRIMARY = 'primary'
BAND_ANGLES = (12.0, 60.0, 140.0)


@dataclass(frozen=True)
class Text:
    code: str
    font: str
    bands: tuple
    ranges: tuple
    conditions: dict
    success_title: str
    difference_title: str
    per_match: str
    opponent: str
    higher: str


TEXTS = (
    Text('ja', 'Hiragino Sans', ('正対', '半身', '相手守備者に背を向けた保持'), ('30°未満', '30°以上90°未満', '90°以上'), {
        PRIMARY: '固定した定義(相手ゴール側、6 m以内)',
        'reach_4m': '相手守備者との距離の上限を4 mにする',
        'reach_5m': '相手守備者との距離の上限を5 mにする',
        'nearest_any_opponent_4m': '相手守備者を、相手ゴール側に限らず4 m以内で最も近い相手にする',
        'squared_up_under_20': '正対とする角度を20°未満にする',
        'squared_up_under_40': '正対とする角度を40°未満にする',
        'window_0.9_to_0.6s_before': '正対かどうかを見る区間を0.3秒早める',
        'receptions_only': 'パスを受けて始まった保持だけを使う',
        'passes_only': 'パスで終わった保持だけを使う',
        'without_shots_and_fouls': 'シュートを打って終わった保持と、ファウルを受けて終わった保持を外す',
        'forward_pass_completed': '前方へのパスの成功で終わった保持の割合で比べる',
    }, '相手守備者に対する身体の向き別、最後のプレーが成功した保持の割合',
         '状況をそろえて比べた、成功の割合の差(正対 − 半身、ポイント)', '試合ごとの割合', '相手守備者', '正対のほうが高い →'),
    Text('en', 'Helvetica Neue', ('Squared up', 'Half-turned', 'Back to the opponent'),
         ('under 30°', '30° to under 90°', '90° or more'), {
        PRIMARY: 'Fixed definition (goal-side opponent within 6 m)',
        'reach_4m': 'Opponent within 4 m',
        'reach_5m': 'Opponent within 5 m',
        'nearest_any_opponent_4m': 'Nearest opponent in any direction, within 4 m',
        'squared_up_under_20': 'Squared up means under 20°',
        'squared_up_under_40': 'Squared up means under 40°',
        'window_0.9_to_0.6s_before': 'Stance measured 0.3 s earlier',
        'receptions_only': 'Only possessions that began with a pass reception',
        'passes_only': 'Only possessions that ended with a pass',
        'without_shots_and_fouls': 'Without possessions that ended with a shot or a foul won',
        'forward_pass_completed': 'Outcome: possession ended with a completed forward pass',
    }, "Possessions whose last action succeeded, by the ball carrier's stance toward the opponent",
         'Adjusted difference in success share (squared up − half-turned, percentage points)',
         'each match', 'opponent', 'higher when squared up →'),
)


def stance_glyph(axis, x, y, angle, inch):
    """Carrier seen from above with the opponent to the right; `inch` maps inches to data units."""
    theta = np.radians(angle)
    forward = np.array([np.cos(theta), np.sin(theta)])
    lateral = np.array([-forward[1], forward[0]])
    centre = np.array([x, y])
    ends = np.array([centre + lateral * 0.11 * inch, centre - lateral * 0.11 * inch])
    axis.plot(ends[:, 0], ends[:, 1], color=INK, lw=3.2, solid_capstyle='round')
    axis.scatter(x, y, s=52, color=INK, zorder=3)
    axis.annotate('', xy=centre + forward * 0.3 * inch, xytext=centre + forward * 0.09 * inch,
                  arrowprops=arrow(SERIES, '-|>', 1.8))
    axis.scatter(x + 0.5 * inch[0], y, s=52, color=SURFACE, edgecolor=INK, linewidth=1.6, zorder=3)


def success_figure(text, result, data):
    width, height, rows = 8.0, 3.7, len(BANDS)
    figure, axis = plt.subplots(figsize=(width, height), facecolor=SURFACE)
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    bare(axis)
    axis.set_xlim(0, 100)
    axis.set_ylim(-0.75, rows + 0.55)
    inch = np.array([100 / width, (rows + 1.3) / height])
    start, span = 45.0, 30.0   # bar origin and length of 100%
    for row, key in enumerate(BANDS):
        y = rows - 1 - row
        total, success = result['n'][key], int(result['successes'][key])
        share = 100 * success / total
        stance_glyph(axis, 5.5, y, BAND_ANGLES[row], inch)
        axis.text(15, y + 0.13, text.bands[row], ha=LEFT, va=CENTER, color=INK, fontsize=10.5, fontweight=BOLD)
        axis.text(15, y - 0.2, text.ranges[row], ha=LEFT, va=CENTER, color=MUTED, fontsize=8.5)
        axis.plot([start, start + span * share / 100], [y, y], color=SERIES, lw=7, solid_capstyle='butt')
        part = data[data.stance == key]
        for value in part.groupby(MATCH).success.mean():
            axis.scatter(start + span * value, y - 0.27, s=26, color=SURFACE, edgecolor=MUTED, linewidth=1.2, zorder=4)
        axis.text(89, y + 0.02, f'{share:.1f}%', ha=RIGHT, va=CENTER, color=INK, fontsize=17, fontweight=BOLD)
        axis.text(99, y + 0.02, f'{success} / {total}', ha=RIGHT, va=CENTER, color=MUTED, fontsize=8.5)
    last = data[data.stance == BANDS[-1]].groupby(MATCH).success.mean().max()
    axis.text(start + span * last + 1.2, -0.27, text.per_match, ha=LEFT, va=CENTER, color=MUTED, fontsize=8)
    axis.text(5.5 + 0.5 * inch[0], rows - 0.45, text.opponent, ha=CENTER, va=CENTER, color=MUTED, fontsize=8)
    axis.text(3, rows + 0.25, text.success_title, ha=LEFT, va=CENTER, color=INK, fontsize=11.5, fontweight=BOLD)
    return figure


def difference_figure(text, results):
    rows = [results[PRIMARY], *results['sensitivity'], results['secondary'][0]]
    figure, axis = plt.subplots(figsize=(8.6, 5.0), facecolor=SURFACE)
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    bare(axis)
    low, high = -24.0, 13.0
    axis.set_xlim(low - 64, high + 10)
    axis.set_ylim(-1.6, len(rows) + 1.7)
    axis.plot([0, 0], [-0.7, len(rows) + 0.1], color=RULE, lw=1)
    for index, result in enumerate(rows):
        y = len(rows) - index - (0.6 if index == len(rows) - 1 else 0) - (0 if index == 0 else 0.4)
        strong = index == 0
        interval = [100 * v for v in result['interval']]
        value = 100 * result['adjusted_difference']
        axis.plot(interval, [y, y], color=SERIES, lw=2.2 if strong else 1.4, solid_capstyle='round')
        axis.scatter(value, y, s=95 if strong else 48, color=SERIES, edgecolor=SURFACE, linewidth=1.8, zorder=3)
        axis.text(low - 61, y, text.conditions[result['label']], ha=LEFT, va=CENTER, fontsize=9.5 if strong else 9,
                  color=INK if strong else MUTED, fontweight=BOLD if strong else 'normal')
        axis.text(high + 8, y, f'{value:+.1f}'.replace('-', '−'), ha=RIGHT, va=CENTER, color=INK, fontsize=9.5)
    axis.text(1.2, -1.1, text.higher, ha=LEFT, va=CENTER, color=MUTED, fontsize=8.5)
    axis.text(-0.6, -1.1, '0', ha=RIGHT, va=CENTER, color=MUTED, fontsize=8.5)
    axis.text(low - 61, len(rows) + 0.95, text.difference_title, ha=LEFT, va=CENTER, color=INK, fontsize=11.5,
              fontweight=BOLD)
    return figure


def main():
    OUT.mkdir(exist_ok=True)
    results = json.loads((HERE / 'results.json').read_text())
    data, _ = cohort(load(), GOAL_SIDE)
    for text in TEXTS:
        plt.rcParams['font.family'] = [text.font, TEXTS[0].font]
        for name, figure in (('stance-success', success_figure(text, results[PRIMARY], data)),
                             ('stance-difference', difference_figure(text, results))):
            figure.savefig(OUT / f'{name}-{text.code}.png', dpi=180, facecolor=SURFACE)
            plt.close(figure)
    print('figures written')


if __name__ == '__main__':
    main()
