"""README figures: forward-pass share by body facing, and the log-loss comparison."""
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from model import BANDS, PASS  # noqa: E402
from table import load  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
SURFACE, INK, MUTED, SERIES, RULE = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#c9c8c2'
MATCHES = ('1925299', '1996435')
BAND_ANGLES = (25.0, 90.0, 155.0)  # glyph facing for each band, degrees from the goal direction
Y_PER_X = 26.0   # y data units drawn per x data unit in the share figure
DOT_OFFSETS = (-0.37, -0.31)
CENTER, RIGHT, TOP, BOTTOM, BOLD = 'center', 'right', 'top', 'bottom', 'bold'
TITLE = dict(color=INK, fontsize=11.5, fontweight=BOLD, va=TOP)
VALUE = dict(color=INK, fontsize=20, fontweight=BOLD, ha=CENTER, va=BOTTOM)
NAME = dict(color=INK, fontsize=10, ha=CENTER, va=TOP)
NOTE = dict(color=MUTED, fontsize=8.5, ha=CENTER, va=CENTER)


@dataclass(frozen=True)
class Text:
    code: str
    font: str
    share_title: str
    bands: tuple
    goal: str
    per_match: str
    loss_title: str
    better: str
    pooled: str
    halves: tuple
    crosses: tuple


TEXTS = (
    Text('en', 'Helvetica Neue',
         'Receptions that ended in a forward pass, by the receiver\'s body facing before the possession starts',
         ('Facing opponent goal\nunder 60°', 'Side-on\n60–120°', 'Facing own goal\nover 120°'),
         'opponent goal', 'one match',
         'Change in log loss when body facing is added to the receiver\'s position and movement',
         'better with body facing', 'Four held-out halves, pooled (95% interval)',
         ('Brisbane–Perth, 1st half', 'Brisbane–Perth, 2nd half',
          'Sydney–Adelaide, 1st half', 'Sydney–Adelaide, 2nd half'),
         ('Trained on Sydney–Adelaide, tested on Brisbane–Perth',
          'Trained on Brisbane–Perth, tested on Sydney–Adelaide')),
    Text('ja', 'Hiragino Sans',
         'ボールに触る前の身体の向き別、パスを受けた選手が前方へのパスで保持を終えた割合',
         ('相手ゴール側を向く\n60°未満', '横向き\n60〜120°', '自陣ゴール側を向く\n120°超'),
         '相手ゴール', '1試合',
         '選手の位置と移動に身体の向きを加えたときの、対数損失の変化',
         '身体の向きを加えたほうがよい', '評価用の4区間の合計(95%区間)',
         ('Brisbane対Perth 前半', 'Brisbane対Perth 後半',
          'Sydney対Adelaide 前半', 'Sydney対Adelaide 後半'),
         ('Sydney対Adelaideで学習し、Brisbane対Perthで評価',
          'Brisbane対Perthで学習し、Sydney対Adelaideで評価')),
)


def bare(axis):
    axis.set_facecolor(SURFACE)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length=0)
    axis.set_xticks([])
    axis.set_yticks([])


def label(axis, x, y, content, style, **overrides):
    axis.text(x, y, content, **{**style, **overrides})


def glyph(axis, x, y, angle, size):
    """Top view of a player: head, shoulder line and facing arrow; goal is to the right."""
    theta = np.radians(angle)
    stretch = np.array([1.0, Y_PER_X])
    forward = np.array([np.cos(theta), np.sin(theta)]) * stretch
    lateral = np.array([-np.sin(theta), np.cos(theta)]) * stretch
    centre = np.array([x, y])
    ends = np.array([centre + lateral * size, centre - lateral * size])
    axis.plot(ends[:, 0], ends[:, 1], color=INK, lw=3.2, solid_capstyle='round')
    axis.scatter(x, y, s=58, color=INK, zorder=3)
    axis.annotate('', xy=centre + forward * size * 1.9, xytext=centre + forward * size * 0.6,
                  arrowprops=arrow(SERIES, '-|>', 1.8))


def arrow(colour, style, width):
    return dict(arrowstyle=style, color=colour, lw=width)


def share_figure(text, table):
    outcome = ((table.end_type == PASS) & (table.pass_angle <= 45.0)).astype(int)
    band = pd.cut(table.facing, BANDS, labels=False, include_lowest=True)
    figure, axis = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    bare(axis)
    for index in range(3):
        mask = band == index
        total, forward = int(mask.sum()), int(outcome[mask].sum())
        share = 100 * forward / total
        axis.bar(index, share, width=0.34, color=SERIES)
        label(axis, index, share + 2.9, f'{share:.1f}%', VALUE)
        label(axis, index, share + 0.5, f'{forward} / {total}', NOTE, va=BOTTOM)
        for offset, match in zip(DOT_OFFSETS, MATCHES):
            part = mask & (table.match == match)
            axis.scatter(index + offset, 100 * outcome[part].mean(), s=30, color=SURFACE,
                         edgecolor=MUTED, linewidth=1.3, zorder=4)
        name, degrees = text.bands[index].split('\n')
        label(axis, index, -2.2, name, NAME)
        label(axis, index, -4.6, degrees, NOTE, va=TOP)
        glyph(axis, index, -10.6, BAND_ANGLES[index], 0.075)
    first = 100 * outcome[(band == 0) & (table.match == MATCHES[0])].mean()
    label(axis, DOT_OFFSETS[0] - 0.05, first, text.per_match, NOTE, ha=RIGHT)
    label(axis, 2.58, -10.6, text.goal, NOTE, ha=RIGHT)
    axis.annotate('', xy=(2.74, -10.6), xytext=(2.61, -10.6), arrowprops=arrow(MUTED, '->', 1))
    axis.set_xlim(-0.85, 2.75)
    axis.set_ylim(-14.5, 38)
    axis.set_aspect(1 / Y_PER_X)
    figure.text(0.04, 0.95, text.share_title, **TITLE)
    return figure


def loss_figure(text, result):
    halves = [result['half_differences'][f'{m}:{p}'] for m in MATCHES for p in (1, 2)]
    crosses = [result['match_differences'][m] for m in MATCHES]
    figure, axis = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE)
    bare(axis)
    axis.axvline(0, color=RULE, lw=1)
    low, high = result['interval']
    axis.plot([low, high], [7.2, 7.2], color=SERIES, lw=2, solid_capstyle='round')
    axis.scatter(result['difference'], 7.2, s=110, color=SERIES, edgecolor=SURFACE, linewidth=2, zorder=3)
    label(axis, -0.0345, 7.2, text.pooled, NAME, ha='left', va=CENTER, fontweight=BOLD)
    label(axis, 0.0085, 7.2, f"{result['difference']:+.4f}", NAME, ha=RIGHT, va=CENTER)
    rows = [(5.6 - i * 0.85, name, value) for i, (name, value) in enumerate(zip(text.halves, halves))]
    rows += [(1.3 - i * 0.85, name, value) for i, (name, value) in enumerate(zip(text.crosses, crosses))]
    for y, name, value in rows:
        axis.scatter(value, y, s=64, color=SERIES, edgecolor=SURFACE, linewidth=2, zorder=3)
        label(axis, -0.0345, y, name, NAME, ha='left', va=CENTER, color=MUTED)
        label(axis, 0.0085, y, f'{value:+.4f}', NAME, ha=RIGHT, va=CENTER)
    axis.annotate(text.better, xy=(-0.0125, -0.75), xytext=(-0.0005, -0.75), ha=RIGHT, va=CENTER,
                  color=MUTED, fontsize=8.5, arrowprops=arrow(MUTED, '->', 1))
    label(axis, 0.0003, -0.75, '0', NOTE, ha='left')
    axis.set_xlim(-0.035, 0.009)
    axis.set_ylim(-1.3, 8.1)
    figure.text(0.04, 0.95, text.loss_title, **TITLE)
    return figure


def main():
    OUT.mkdir(exist_ok=True)
    full = load()
    table = full[full.eligible].reset_index(drop=True)
    result = json.loads((HERE / 'results.json').read_text())['primary']
    for text in TEXTS:
        plt.rcParams['font.family'] = text.font
        for name, figure in (('forward-by-facing', share_figure(text, table)),
                             ('log-loss-difference', loss_figure(text, result))):
            figure.subplots_adjust(left=0.04, right=0.98, top=0.86, bottom=0.03)
            for suffix in ('png', 'svg'):
                figure.savefig(OUT / f'{name}-{text.code}.{suffix}', dpi=200, facecolor=SURFACE)
            plt.close(figure)
    print('figures written to', OUT)


if __name__ == '__main__':
    main()
