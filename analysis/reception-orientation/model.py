"""Fixed comparison from PROTOCOL.md: position and movement, with and without body facing."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from table import load

HERE = Path(__file__).resolve().parent
SEED = 20261119
REPEATS = 2000
MIN_PHASE = 30
FACING = 'facing'
MATCH = 'match'
PASS = 'pass'
BAND = 'band'
BASE = ['x', 'abs_y', 'speed', 'move_cos', 'move_abs_sin', 'received_distance', 'received_cos',
        'received_abs_sin', 'opponent_distance', 'opponent_cos', 'teammates_ahead']
HALF = [MATCH, 'period']
BLOCK = [MATCH, 'period', 'block']
BANDS = [0, 60, 120, 180]
BAND_LABELS = ['toward_goal_under_60', 'sideways_60_120', 'toward_own_goal_over_120']


@dataclass
class Comparison:
    label: str
    n: int
    forward: int
    log_loss_base: float
    log_loss_pose: float
    difference: float
    interval: tuple
    brier_base: float
    brier_pose: float
    auc_base: float
    auc_pose: float
    half_differences: dict
    halves_improved: int
    match_differences: dict
    matches_improved: int
    supported: bool


def design(table, facing):
    phase = table.phase.where(table.phase.map(table.phase.value_counts()) >= MIN_PHASE, 'other')
    base = pd.concat([table[BASE], pd.get_dummies(phase, prefix='phase', dtype=float)], axis=1)
    angle = np.radians(table[facing])
    pose = base.assign(facing_cos=np.cos(angle), facing_abs_sin=np.sin(angle))
    return base, pose


def out_of_fold(features, outcome, groups):
    """Per-row predicted probability, each group predicted by a model fit on the others."""
    predicted = pd.Series(np.nan, index=features.index)
    for group in groups.unique():
        test = groups == group
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        model.fit(features[~test], outcome[~test])
        predicted[test] = model.predict_proba(features[test])[:, 1]
    return predicted


def losses(outcome, predicted):
    clipped = predicted.clip(1e-12, 1 - 1e-12)
    return -(outcome * np.log(clipped) + (1 - outcome) * np.log(1 - clipped))


def block_interval(difference, blocks, rng):
    sums = difference.groupby(blocks).sum().to_numpy()
    sizes = difference.groupby(blocks).size().to_numpy()
    draws = rng.integers(0, len(sums), size=(REPEATS, len(sums)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))


def compare(table, label, facing=FACING, limit=45.0, reference=None):
    """Compare base against base+facing; with `reference`, compare two supplied designs."""
    table = table.reset_index(drop=True)
    outcome = ((table.end_type == PASS) & (table.pass_angle <= limit)).astype(int)
    base, pose = reference(table) if reference else design(table, facing)
    half = table[HALF].astype(str).agg(':'.join, axis=1)
    match = table.match.astype(str)
    block = table[BLOCK].astype(str).agg(':'.join, axis=1)
    p_base, p_pose = out_of_fold(base, outcome, half), out_of_fold(pose, outcome, half)
    loss_base, loss_pose = losses(outcome, p_base), losses(outcome, p_pose)
    difference = loss_pose - loss_base
    interval = block_interval(difference, block, np.random.default_rng(SEED))
    by_half = difference.groupby(half).mean()
    cross = losses(outcome, out_of_fold(pose, outcome, match)) - losses(outcome, out_of_fold(base, outcome, match))
    by_match = cross.groupby(match).mean()
    supported = bool(difference.mean() < 0 and interval[1] < 0
                     and (by_half < 0).sum() >= 3 and (by_match < 0).all())
    result = Comparison(
        label, len(table), int(outcome.sum()), float(loss_base.mean()), float(loss_pose.mean()),
        float(difference.mean()), interval,
        float(((p_base - outcome) ** 2).mean()), float(((p_pose - outcome) ** 2).mean()),
        float(roc_auc_score(outcome, p_base)), float(roc_auc_score(outcome, p_pose)),
        {k: float(v) for k, v in by_half.items()}, int((by_half < 0).sum()),
        {k: float(v) for k, v in by_match.items()}, int((by_match < 0).sum()), supported)
    return result, p_base, outcome


def turn_designs(table):
    _, pose = design(table, FACING)
    return pose, pose.assign(turn=table.facing_far - table.facing)


def turn_against_base(table):
    return design(table, FACING)[0], turn_designs(table)[1]


def describe(table, outcome):
    band = pd.cut(table.facing, BANDS, labels=BAND_LABELS, include_lowest=True)
    distance = pd.cut(table.opponent_distance, [0, 2, 5, np.inf],
                      labels=['under_2m', '2_to_5m', 'over_5m'], include_lowest=True)
    side = np.where(table.opponent_cos > 0, 'opponent_goal_side', 'opponent_behind')
    rows = []
    for (d, s), part in table.groupby([distance, side], observed=True):
        quartiles = np.percentile(part.facing, [25, 50, 75])
        rows.append({'opponentDistance': str(d), 'opponentSide': s, 'n': len(part),
                     'facingQuartiles': [float(q) for q in quartiles],
                     'bands': {str(k): int(v) for k, v in
                               band[part.index].value_counts().reindex(BAND_LABELS).items()}})
    rate = pd.DataFrame({BAND: band, 'forward': outcome}).groupby(BAND, observed=True).forward
    unadjusted = {str(k): {'n': int(n), 'forward': int(f)} for k, n, f in
                  zip(rate.size().index, rate.size(), rate.sum())}
    passes = table[table.end_type == PASS]
    return {'facingByNearestOpponent': rows, 'unadjustedForwardByFacing': unadjusted,
            'lineBreakingPasses': int(passes.line_break.sum()), 'passes': len(passes)}


def examples(table, p_base, outcome):
    band = pd.cut(table.facing, BANDS, labels=BAND_LABELS, include_lowest=True)
    centre = p_base.median()
    chosen = []
    for label in BAND_LABELS:
        for value in (1, 0):
            pool = table.index[(band == label) & (outcome == value)]
            if len(pool) == 0:
                continue
            pick = (p_base[pool] - centre).abs().idxmin()
            chosen.append({BAND: label, 'forwardPass': bool(value), MATCH: str(table.match[pick]),
                           'eventId': table.event_id[pick], 'baseProbability': float(p_base[pick]),
                           'facing': float(table.facing[pick])})
    return chosen


def main():
    full = load()
    cohort = full[full.eligible].reset_index(drop=True)
    primary, p_base, outcome = compare(cohort, 'primary')
    sensitivity = [
        compare(cohort[cohort.facing_early.notna()], 'facing_0.6_to_0.3s_before', facing='facing_early')[0],
        compare(cohort[cohort.facing_alt.notna()], 'alternative_contact_time', facing='facing_alt')[0],
        compare(cohort[~cohort.one_touch], 'without_one_touch')[0],
        compare(cohort[cohort.end_type == PASS], 'passes_only')[0],
        compare(cohort, 'forward_within_30_degrees', limit=30.0)[0],
        compare(cohort, 'forward_within_60_degrees', limit=60.0)[0],
        compare(cohort[cohort.opponent_detected], 'nearest_opponent_detected')[0],
    ]
    turning = cohort[cohort.facing_far.notna()]
    secondary = [
        compare(turning, 'turn_added_to_base', reference=turn_against_base)[0],
        compare(turning, 'turn_added_to_facing', reference=turn_designs)[0],
    ]
    report = {
        'seed': SEED, 'bootstrapRepeats': REPEATS,
        'primary': asdict(primary),
        'sensitivity': [asdict(r) for r in sensitivity],
        'secondaryTurn': [asdict(r) for r in secondary],
        'description': describe(cohort, outcome),
        'examples': examples(cohort, p_base, outcome),
    }
    (HERE / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    for result in [primary, *sensitivity, *secondary]:
        print(f'{result.label}: n={result.n} forward={result.forward} base={result.log_loss_base:.4f} '
              f'pose={result.log_loss_pose:.4f} diff={result.difference:+.4f} '
              f'ci=({result.interval[0]:+.4f},{result.interval[1]:+.4f}) halves={result.halves_improved}/4 '
              f'matches={result.matches_improved}/2 auc={result.auc_base:.3f}->{result.auc_pose:.3f} '
              f'supported={result.supported}')


if __name__ == '__main__':
    main()
