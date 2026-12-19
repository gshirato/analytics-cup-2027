"""Counts, missingness and outcome-definition check. No outcome-by-orientation table."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from table import load

HERE = Path(__file__).resolve().parent
FORWARD_LIMIT = 45.0


def counts(series):
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).sort_index().items()}


def main():
    table = load()
    eligible = table[table.eligible]
    passes = eligible[eligible.end_type == 'pass']
    known = passes[passes.provider_direction != '']
    computed = known.pass_angle <= FORWARD_LIMIT
    provider = known.provider_direction == 'forward'
    numeric = ['x', 'abs_y', 'speed', 'move_cos', 'move_abs_sin', 'received_distance', 'received_cos',
               'received_abs_sin', 'opponent_distance', 'opponent_cos', 'teammates_ahead']
    report = {
        'receptions': len(table),
        'byMatch': counts(table.match),
        'exclusions': counts(table.exclusion.replace('', 'eligible')),
        'eligible': len(eligible),
        'eligibleByMatchPeriod': {f'{m}:{p}': int(n) for (m, p), n in
                                  eligible.groupby(['match', 'period']).size().items()},
        'eligiblePlayers': int(eligible.player.nunique()),
        'eligibleEndType': counts(eligible.end_type),
        'eligibleOneTouch': counts(eligible.one_touch),
        'eligiblePhase': counts(eligible.phase),
        'blocks': int(eligible.groupby(['match', 'period', 'block']).ngroups),
        'missingBaseline': {name: int(eligible[name].isna().sum()) for name in numeric},
        'facingBands': counts(pd.cut(eligible.facing, [0, 60, 120, 180], include_lowest=True).astype(str)),
        'facingEarlyAvailable': int(eligible.facing_early.notna().sum()),
        'facingFarAvailable': int(eligible.facing_far.notna().sum()),
        'facingAltAvailable': int(eligible.facing_alt.notna().sum()),
        'nearestOpponentDetected': counts(eligible.opponent_detected),
        'engagementRecorded': counts(eligible.engagement),
        'forwardDefinitionCheck': {
            'successfulPassesWithProviderDirection': len(known),
            'agreement': float(np.mean(computed == provider)),
            'computedForward': int(computed.sum()),
            'providerForward': int(provider.sum()),
        },
    }
    (HERE / 'audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
