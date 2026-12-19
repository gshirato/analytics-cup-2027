"""Fixed comparison from PROTOCOL.md: success of the last action, squared-up against half-turned."""
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from counts import BANDS, MATCH, RECEPTION, band, load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 20261126
REPEATS = 2000
MIN_PHASE = 30
SQUARED, HALF, BACK = BANDS
COVARIATES = ['distance', 'closing', 'carrier_speed', 'opponents_5m', 'opponents_10m', 'teammates_ahead',
              'x', 'abs_y', 'elapsed']
BLOCK = [MATCH, 'period', 'block']
SUCCESS = 'success'


@dataclass(frozen=True)
class Definition:
    """Which opponent defines the stance, and the columns that hold its measurements."""
    distance: str
    phi: str
    detected: str
    closing: str
    closing_after: str
    reach: float
    width: float = 30.0


GOAL_SIDE = Definition('goal_side_distance', 'goal_side_phi', 'goal_side_detected', 'goal_side_closing',
                       'goal_side_closing_after', 6.0)
NEAREST = Definition('opponent_distance', 'phi', 'positions_detected', 'closing_speed', 'closing_after', 4.0)


@dataclass
class Comparison:
    label: str
    n: dict
    successes: dict
    excluded_for_missing_covariates: int
    adjusted_difference: float
    interval: tuple
    by_match: dict
    back_turned_difference: float
    supported: bool


def cohort(table, definition, phi=None, distance=None):
    """Eligible possessions with the columns the comparison needs, under one definition."""
    phi, distance = phi or definition.phi, distance or definition.distance
    kept = table[table.long_enough & table.end_known & (table[distance] <= definition.reach)
                 & table[phi].notna() & table[definition.detected]].copy()
    kept['stance'] = band(kept[phi], definition.width).astype(str)
    kept['distance'] = kept[definition.distance]
    kept['closing'] = kept[definition.closing]
    kept['reaction'] = kept[definition.closing_after] - kept[definition.closing]
    complete = kept.dropna(subset=COVARIATES)
    return complete.reset_index(drop=True), len(kept) - len(complete)


def design(data):
    phase = data.phase.where(data.phase.map(data.phase.value_counts()) >= MIN_PHASE, 'other')
    frame = pd.concat([data[COVARIATES].astype(float), pd.get_dummies(phase, prefix='phase', dtype=float)], axis=1)
    frame[SQUARED] = (data.stance == SQUARED).astype(float)
    frame[BACK] = (data.stance == BACK).astype(float)
    return frame


def fit(features, target, binary):
    estimator = LogisticRegression(C=1.0, max_iter=2000) if binary else Ridge(alpha=1.0)
    return make_pipeline(StandardScaler(), estimator).fit(features, target)


def predict(model, features, binary):
    return model.predict_proba(features)[:, 1] if binary else model.predict(features)


def standardized_difference(data, target, binary, treated=SQUARED, reference=HALF):
    """Mean predicted outcome with stance set to `treated` minus `reference`, over those two bands."""
    features = design(data)
    model = fit(features, data[target], binary)
    units = features[data.stance.isin([treated, reference])]
    as_treated = units.assign(**{SQUARED: float(treated == SQUARED), BACK: float(treated == BACK)})
    as_reference = units.assign(**{SQUARED: float(reference == SQUARED), BACK: float(reference == BACK)})
    return float(np.mean(predict(model, as_treated, binary) - predict(model, as_reference, binary)))


def block_interval(data, target, binary, rng):
    keys = data[BLOCK].astype(str).agg(':'.join, axis=1)
    groups = [np.flatnonzero(keys == key) for key in keys.unique()]
    values = []
    for _ in range(REPEATS):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        sample = data.iloc[rows].reset_index(drop=True)
        if binary and sample[target].nunique() < 2:
            continue
        values.append(standardized_difference(sample, target, binary))
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def compare(table, label, definition=GOAL_SIDE, target=SUCCESS, binary=True, **columns):
    data, dropped = cohort(table, definition, **columns)
    data = data[data[target].notna()].reset_index(drop=True)
    difference = standardized_difference(data, target, binary)
    interval = block_interval(data, target, binary, np.random.default_rng(SEED))
    by_match = {match: standardized_difference(part.reset_index(drop=True), target, binary)
                for match, part in data.groupby(MATCH)}
    supported = bool(difference > 0 and interval[0] > 0 and all(v > 0 for v in by_match.values()))
    counts = data.stance.value_counts()
    return Comparison(
        label, {k: int(counts.get(k, 0)) for k in BANDS},
        {k: float(data[target][data.stance == k].sum()) for k in BANDS} if binary else {},
        dropped, difference, interval, by_match,
        standardized_difference(data, target, binary, treated=BACK), supported)


def describe(table):
    data, _ = cohort(table, GOAL_SIDE)
    saved = json.loads((ROOT / 'public/data/goal-context.json').read_text())['baseline']['roles']['receiver']
    parts = [uid.split(':') for uid in saved['ids']]
    labels = pd.DataFrame({MATCH: [p[0] for p in parts], 'event_id': [p[1] for p in parts],
                           'group': saved['labels']})
    grouped = data.merge(labels, on=[MATCH, 'event_id'])
    by_stance = data.groupby('stance')
    return {
        'ballForwardMedian': {k: float(v) for k, v in by_stance.ball_forward.median().items()},
        'ballLateralAbsMedian': {k: float(v) for k, v in data.ball_lateral.abs().groupby(data.stance).median().items()},
        'reactionMedian': {k: float(v) for k, v in by_stance.reaction.median().items()},
        'distanceMedian': {k: float(v) for k, v in by_stance.distance.median().items()},
        'carrierSpeedMedian': {k: float(v) for k, v in by_stance.carrier_speed.median().items()},
        'xMedian': {k: float(v) for k, v in by_stance.x.median().items()},
        'movementGroups': {f'G{int(g)}': {'n': len(part), 'squaredUp': int((part.stance == SQUARED).sum())}
                           for g, part in grouped.groupby('group')},
    }


def main():
    table = load()
    passes = table.assign(success=table.success.where(table.end_type == 'pass'))
    in_play = table.assign(success=table.success.where(~table.end_type.isin(['shot', 'foul_suffered'])))
    primary = compare(table, 'primary')
    sensitivity = [
        compare(table, 'reach_4m', definition=Definition(**{**asdict(GOAL_SIDE), 'reach': 4.0})),
        compare(table, 'reach_5m', definition=Definition(**{**asdict(GOAL_SIDE), 'reach': 5.0})),
        compare(table, 'nearest_any_opponent_4m', definition=NEAREST),
        compare(table, 'squared_up_under_20', definition=Definition(**{**asdict(GOAL_SIDE), 'width': 20.0})),
        compare(table, 'squared_up_under_40', definition=Definition(**{**asdict(GOAL_SIDE), 'width': 40.0})),
        compare(table, 'window_0.9_to_0.6s_before', phi='goal_side_phi_early', distance='goal_side_distance_early'),
        compare(table[table.start_type == RECEPTION], 'receptions_only'),
        compare(passes, 'passes_only'),
        compare(in_play, 'without_shots_and_fouls'),
    ]
    secondary = [
        compare(table.assign(forward=table.forward_success.astype(float)), 'forward_pass_completed', target='forward'),
        compare(table, 'opponent_closing_speed_change', target='reaction', binary=False),
    ]
    report = {'seed': SEED, 'bootstrapRepeats': REPEATS, 'primary': asdict(primary),
              'sensitivity': [asdict(r) for r in sensitivity], 'secondary': [asdict(r) for r in secondary],
              'description': describe(table)}
    (HERE / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    for r in [primary, *sensitivity, *secondary]:
        rates = ' '.join(f'{k}={int(r.successes[k])}/{r.n[k]}' for k in BANDS) if r.successes else str(r.n)
        print(f'{r.label}: {rates} diff={r.adjusted_difference:+.3f} '
              f'ci=({r.interval[0]:+.3f},{r.interval[1]:+.3f}) by_match='
              f'{ {k: round(v, 3) for k, v in r.by_match.items()} } back={r.back_turned_difference:+.3f} '
              f'dropped={r.excluded_for_missing_covariates} supported={r.supported}')


if __name__ == '__main__':
    sys.exit(main())
