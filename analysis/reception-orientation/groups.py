"""Exploratory, after the lock: join the saved receiver movement groups to the reception table.

The groups (G0-G6) were learned in September from pose and head motion over -1 s to +2 s.
They include two seconds after t0, so they describe the movement, not a prediction input.
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from model import PASS
from table import load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = ('Gradual turn', 'Early turn & hold', 'Continuous turn', 'Quick large turn',
         'Head realignment', 'Delayed turn', 'Large continuous turn')
ORDER = (1, 5, 0, 4, 2, 6, 3)  # saved similarity order of the group layout
GROUP = 'group'


@dataclass
class GroupSummary:
    group: int
    name: str
    n: int
    forward: int
    facing_quartiles: tuple
    opponent_distance_median: float
    one_touch: int
    representatives: list


def joined():
    saved = json.loads((ROOT / 'public/data/goal-context.json').read_text())['baseline']['roles']['receiver']
    parts = [uid.split(':') for uid in saved['ids']]
    labels = pd.DataFrame({'match': [p[0] for p in parts], 'event_id': [p[1] for p in parts],
                           GROUP: saved['labels']})
    table = load()
    table = table[table.eligible].merge(labels, on=['match', 'event_id'], how='inner')
    table['forward'] = ((table.end_type == PASS) & (table.pass_angle <= 45.0)).astype(int)
    return table.reset_index(drop=True), saved


def main():
    table, saved = joined()
    representatives = {g['cluster']: g['representatives'] for g in saved['groups']}
    summaries = []
    for group in ORDER:
        part = table[table[GROUP] == group]
        summaries.append(GroupSummary(
            group, NAMES[group], len(part), int(part.forward.sum()),
            tuple(float(v) for v in np.percentile(part.facing, [25, 50, 75])),
            float(part.opponent_distance.median()), int(part.one_touch.sum()), representatives[group]))
    report = {'note': 'Exploratory after the lock; groups include two seconds after t0.',
              'savedEvents': len(saved['ids']), 'joined': len(table), 'forward': int(table.forward.sum()),
              'groups': [asdict(s) for s in summaries]}
    (HERE / 'groups.json').write_text(json.dumps(report, indent=2) + '\n')
    for s in summaries:
        print(f'G{s.group} {s.name}: n={s.n} forward={s.forward} ({100 * s.forward / s.n:.1f}%) '
              f'facing={s.facing_quartiles[1]:.0f} opp={s.opponent_distance_median:.1f} one_touch={s.one_touch}')


if __name__ == '__main__':
    main()
