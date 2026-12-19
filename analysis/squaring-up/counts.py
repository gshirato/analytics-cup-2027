"""Counts before the lock. The only outcome read is the combined failure total of two stance bands."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TEXT = ['event_id', 'start_type', 'end_type', 'phase']
BANDS = ('squared_up', 'half_turned', 'back_turned')
RECEPTION = 'pass_reception'
MATCH = 'match'


def goal_side(table, reach):
    """Bands against the nearest opponent on the opponent-goal side of the carrier."""
    cohort = table[table.long_enough & table.end_known & (table.goal_side_distance <= reach)
                   & table.goal_side_phi.notna() & table.goal_side_detected]
    stance = band(cohort.goal_side_phi)
    counts = {str(k): int(v) for k, v in stance.value_counts().reindex(list(BANDS)).items()}
    failures = int((cohort[stance.isin(BANDS[:2])].success == 0).sum())
    return {'byBand': counts, 'failuresInSquaredUpAndHalfTurnedCombined': failures}


def load():
    table = pd.read_csv(HERE / 'cache' / 'possessions.csv', dtype={name: str for name in TEXT})
    table[TEXT] = table[TEXT].fillna('')
    return table.astype({MATCH: str})


def band(phi, width=30.0):
    return pd.cut(phi, [0, width, 90, 180.001], labels=list(BANDS), right=False)


def eligible(table, reach=4.0):
    return table[table.long_enough & table.end_known & (table.opponent_distance <= reach)
                 & table.phi.notna() & table.positions_detected]


def by_band(cohort, width=30.0):
    return {str(k): int(v) for k, v in band(cohort.phi, width).value_counts().reindex(list(BANDS)).items()}


def main():
    table = load()
    steps = {'all_possessions': len(table)}
    remaining = table[table.long_enough]
    steps['shorter_than_0.6s'] = len(table) - len(remaining)
    kept = remaining[remaining.end_known]
    steps['end_type_not_used'] = len(remaining) - len(kept)
    near = kept[kept.opponent_distance <= 4.0]
    steps['no_opponent_within_4m'] = len(kept) - len(near)
    posed = near[near.phi.notna()]
    steps['shoulders_missing'] = len(near) - len(posed)
    cohort = posed[posed.positions_detected]
    steps['position_not_detected'] = len(posed) - len(cohort)
    stance = band(cohort.phi)
    two = cohort[stance.isin(BANDS[:2])]
    receptions = cohort[cohort.start_type == RECEPTION]
    summary = cohort.assign(stance=stance).groupby('stance', observed=True)
    report = {
        'steps': steps,
        'eligible': len(cohort),
        'byBand': by_band(cohort),
        'byMatchAndBand': {match: by_band(part) for match, part in cohort.groupby(MATCH)},
        'goalSideOpponent': {f'{reach}m': goal_side(table, float(reach)) for reach in (3, 4, 5, 6)},
        'reach5mFailuresCombined': int((eligible(table, 5.0).pipe(
            lambda c: c[band(c.phi).isin(BANDS[:2])]).success == 0).sum()),
        'playersByBand': {str(k): int(v) for k, v in summary.player.nunique().items()},
        'failuresInSquaredUpAndHalfTurnedCombined': int((two.success == 0).sum()),
        'medianOpponentDistanceByBand': {str(k): float(v) for k, v in summary.opponent_distance.median().items()},
        'medianCarrierSpeedByBand': {str(k): float(v) for k, v in summary.carrier_speed.median().items()},
        'medianElapsedByBand': {str(k): float(v) for k, v in summary.elapsed.median().items()},
        'receptionOnlyByBand': by_band(receptions),
        'reach3mByBand': by_band(eligible(table, 3.0)),
        'reach5mByBand': by_band(eligible(table, 5.0)),
        'width20ByBand': by_band(cohort, 20.0),
        'width40ByBand': by_band(cohort, 40.0),
        'earlyWindowAvailable': int((cohort.phi_early.notna() & (cohort.opponent_distance_early <= 4.0)).sum()),
        'ballRecorded': int(cohort.ball_forward.notna().sum()),
        'phiQuartiles': [float(v) for v in np.percentile(cohort.phi, [25, 50, 75])],
    }
    (HERE / 'counts.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
