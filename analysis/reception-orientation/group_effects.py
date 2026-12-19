"""Exploratory, added 2026-12-19, after the lock: forward-pass share by movement group, raw and adjusted.

Adjusted shares use the baseline situation of the locked model (position, speed and movement direction, the
received pass, the nearest opponent, teammates ahead, phase of play): one logistic regression of a forward pass
on the situation and the group, then each group's share is the mean predicted probability when every reception
keeps its own situation and is given that group (g-computation). Intervals: block bootstrap over match, half
and five-minute block, refitting the model each time.

The groups include the two seconds after the reception, so this describes how a movement goes with the next
pass in a given situation; it is not a prediction and not a causal effect.
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from groups import GROUP, NAMES, joined  # noqa: E402
from model import BLOCK, FACING, compare, design  # noqa: E402

HERE = Path(__file__).resolve().parent
SEED = 20261219
REPEATS = 2000
FOCUS = (2, 3, 5)                       # Continuous turn, Quick large turn, Delayed turn
CONTRAST = (2, 5)                       # Continuous turn minus Delayed turn
SURFACE, INK, MUTED, SERIES, RULE = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#c9c8c2'
FORWARD = 'forward'
CENTER = 'center'


@dataclass
class GroupShare:
    group: int
    name: str
    n: int
    forward: int
    raw: float
    raw_interval: tuple
    adjusted: float
    adjusted_interval: tuple


def features(situation, groups):
    dummies = pd.get_dummies(pd.Categorical(groups, categories=range(len(NAMES))), prefix=GROUP, dtype=float)
    dummies.index = situation.index
    return pd.concat([situation, dummies], axis=1)


def adjusted_shares(situation, groups, outcome):
    """Mean predicted probability of each group, with every row keeping its own situation."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    model.fit(features(situation, groups), outcome)
    return np.array([model.predict_proba(features(situation, np.full(len(situation), g)))[:, 1].mean()
                     for g in range(len(NAMES))])


def raw_shares(groups, outcome):
    frame = pd.DataFrame({GROUP: groups, FORWARD: outcome})
    return frame.groupby(GROUP)[FORWARD].mean().reindex(range(len(NAMES))).to_numpy()


def bootstrap(situation, groups, outcome, blocks, rng):
    keys = blocks.unique()
    rows = {key: np.flatnonzero(blocks.to_numpy() == key) for key in keys}
    raw, adjusted = [], []
    for _ in range(REPEATS):
        chosen = np.concatenate([rows[k] for k in rng.choice(keys, size=len(keys))])
        s, g, o = situation.iloc[chosen].reset_index(drop=True), groups[chosen], outcome[chosen]
        raw.append(raw_shares(g, o))
        adjusted.append(adjusted_shares(s, g, o))
    return np.array(raw), np.array(adjusted)


def interval(draws):
    return tuple(float(v) for v in np.nanpercentile(draws, [2.5, 97.5]))


def figure(shares, overall, path):
    plt.rcParams['font.family'] = 'Helvetica Neue'
    fig, axis = plt.subplots(figsize=(10, 4.2), facecolor=SURFACE)
    axis.set_facecolor(SURFACE)
    rows = list(reversed(shares))
    for y, s in enumerate(rows):
        axis.plot(s.adjusted_interval, [y, y], color=SERIES, lw=3, solid_capstyle='round')
        axis.scatter(s.adjusted, y, s=140, color=SERIES, zorder=3)
        axis.scatter(s.raw, y + 0.28, s=60, facecolor=SURFACE, edgecolor=MUTED, lw=1.5, zorder=3)
        axis.text(-0.01, y, s.name, ha='right', va=CENTER, fontsize=17, color=INK, fontweight='bold',
                  transform=axis.get_yaxis_transform())
        axis.text(s.adjusted_interval[1] + 0.015, y, f'{100 * s.adjusted:.0f}%', va=CENTER, fontsize=16,
                  color=SERIES, fontweight='bold')
    top = rows[-1]
    axis.text(top.raw + 0.012, len(rows) - 1 + 0.28, 'raw', va=CENTER, fontsize=13, color=MUTED)
    axis.text(top.adjusted_interval[1] + 0.015, len(rows) - 1 - 0.22, 'same situations', va='top', fontsize=13,
              color=SERIES)
    axis.axvline(overall, color=RULE, lw=1.2, zorder=1)
    axis.text(overall - 0.006, len(rows) - 0.35, f'all {100 * overall:.0f}%', ha='right', va='bottom', fontsize=13,
              color=MUTED)
    axis.set_xlim(0, 0.6)
    axis.set_ylim(-0.6, len(rows) - 0.1)
    axis.set_xticks([0, 0.2, 0.4, 0.6], ['0%', '20%', '40%', '60%'])
    axis.tick_params(length=0, labelsize=13, colors=MUTED)
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.9, bottom=0.12)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def with_groups(table):
    situation, _ = design(table, FACING)
    return situation, features(situation, table[GROUP].to_numpy())


def main():
    table, _ = joined()
    situation, _ = design(table, FACING)
    groups, outcome = table[GROUP].to_numpy(), table[FORWARD].to_numpy()
    blocks = table[BLOCK].astype(str).agg(':'.join, axis=1)
    raw_draws, adjusted_draws = bootstrap(situation, groups, outcome, blocks, np.random.default_rng(SEED))
    raw, adjusted = raw_shares(groups, outcome), adjusted_shares(situation, groups, outcome)
    counts = pd.Series(groups).value_counts()
    shares = [GroupShare(g, NAMES[g], int(counts[g]), int(outcome[groups == g].sum()), float(raw[g]),
                         interval(raw_draws[:, g]), float(adjusted[g]), interval(adjusted_draws[:, g]))
              for g in range(len(NAMES))]
    a, b = CONTRAST
    contrast = {'groups': [NAMES[a], NAMES[b]], 'adjustedDifference': float(adjusted[a] - adjusted[b]),
                'interval': interval(adjusted_draws[:, a] - adjusted_draws[:, b])}
    overall = float(outcome.mean())
    prediction, _, _ = compare(table, 'situation_vs_situation_plus_group', reference=with_groups)
    report = {'note': __doc__.split('\n\n')[0], 'n': len(table), 'forward': int(outcome.sum()),
              'groups': [asdict(s) for s in shares], 'contrast': contrast, 'prediction': asdict(prediction)}
    (HERE / 'group-effects.json').write_text(json.dumps(report, indent=2) + '\n')
    figure([shares[g] for g in FOCUS], overall, HERE / 'figures' / 'group-effects-en.png')
    for s in shares:
        print(f'{s.name}: {s.forward}/{s.n} raw {s.raw:.3f} {s.raw_interval} adjusted {s.adjusted:.3f} '
              f'{s.adjusted_interval}')
    print('contrast', contrast)
    print('prediction', prediction.difference, prediction.interval, prediction.halves_improved, prediction.supported)


if __name__ == '__main__':
    main()
