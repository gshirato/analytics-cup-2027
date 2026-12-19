"""Exploratory, after the lock: is the body front better read from the shoulder line or the hip line?

Both lines are measured over the same 0.3 s before t0 with the rule of the locked table.
The locked analysis keeps the shoulder line; this comparison only describes the alternative.
"""
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from features import MIN_SHOULDER_FRAMES, MIN_SHOULDER_WIDTH, NEAR, attack_sign, window  # noqa: E402
from goal_geometry import geometry  # noqa: E402
from model import BAND_LABELS, BANDS, MATCH, PASS, SEED  # noqa: E402
from reception_frames import FILES  # noqa: E402
from table import load  # noqa: E402

LINES = ('shoulders', 'hips')
REPEATS = 2000
QUANTILES = (('median', 50), ('p90', 90))
FORWARD_DEGREES = 45.0
KEYS = [MATCH, 'event_id']
CACHE = HERE / 'cache'


def line_angles(frames, line, f0, sign, pitch_length):
    """Unsigned goal bearing of the forward normal of one body line, per frame of the window."""
    angles, errors, widths = [], [], []
    for frame in window(f0, NEAR):
        observed = frames.get(frame)
        if observed is None or observed[line] is None:
            continue
        left_x, left_y, right_x, right_y, error = observed[line]
        lateral = np.array([left_x - right_x, left_y - right_y])
        width = float(np.linalg.norm(lateral))
        if width < MIN_SHOULDER_WIDTH:
            continue
        position = np.array(observed['xy']) * sign
        _, signed, _ = geometry(position[None], lateral[None], sign, pitch_length)
        angles.append(abs(float(signed[0])))
        errors.append(error)
        widths.append(width)
    return angles, errors, widths


def measure():
    rows = []
    for match_id in FILES:
        with gzip.open(CACHE / f'frames-{match_id}.pkl.gz', 'rb') as handle:
            extraction = pickle.load(handle)
        with gzip.open(CACHE / f'hips-{match_id}.pkl.gz', 'rb') as handle:
            frames = pickle.load(handle)
        for reception in extraction.receptions:
            sign = attack_sign(extraction.home_team, extraction.home_team_side, reception.team, reception.period)
            row = dict(zip(KEYS, (match_id, reception.event_id)))
            for line in LINES:
                angles, errors, widths = line_angles(frames[reception.event_id], line, reception.f0, sign,
                                                     extraction.pitch_length)
                enough = len(angles) >= MIN_SHOULDER_FRAMES
                row[line] = float(np.median(angles)) if enough else np.nan
                row[f'{line}_step'] = float(np.median(np.abs(np.diff(angles)))) if enough else np.nan
                row[f'{line}_error'] = float(np.median(errors)) if enough else np.nan
                row[f'{line}_width'] = float(np.median(widths)) if enough else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def quantiles(values):
    return {name: float(np.percentile(values, q)) for name, q in QUANTILES}


def band_shares(table, line):
    bands = pd.cut(table[line], BANDS, labels=BAND_LABELS, include_lowest=True)
    return {name: {'k': int(part.forward.sum()), 'n': int(len(part))}
            for name, part in table.groupby(bands, observed=True)}


def auc_difference(table, rng):
    """AUC of each line alone for the forward pass, and a bootstrap interval of hips minus shoulders."""
    outcome = table.forward.to_numpy()
    scores = {line: -table[line].to_numpy() for line in LINES}
    point = {line: float(roc_auc_score(outcome, scores[line])) for line in LINES}
    differences = []
    for _ in range(REPEATS):
        index = rng.integers(0, len(table), len(table))
        if outcome[index].min() == outcome[index].max():
            continue
        differences.append(roc_auc_score(outcome[index], scores[LINES[1]][index])
                           - roc_auc_score(outcome[index], scores[LINES[0]][index]))
    return point, [float(v) for v in np.percentile(differences, [2.5, 97.5])]


def main():
    measured = measure()
    table = load().merge(measured, on=KEYS, how='left')
    table = table[table.eligible].copy()
    if not np.allclose(table.shoulders, table.facing, equal_nan=True):
        raise ValueError('Recomputed shoulder facing differs from the locked table')
    table['forward'] = ((table.end_type == PASS) & (table.pass_angle <= FORWARD_DEGREES)).astype(int)
    both = table[table.hips.notna()].copy()
    gap = (both.hips - both.shoulders).abs()
    same_band = (pd.cut(both.hips, BANDS, labels=BAND_LABELS, include_lowest=True).astype(str)
                 == pd.cut(both.shoulders, BANDS, labels=BAND_LABELS, include_lowest=True).astype(str))
    point, interval = auc_difference(both, np.random.default_rng(SEED))
    report = {
        'note': 'Exploratory after the lock; the locked analysis uses the shoulder line.',
        'eligible': int(len(table)), 'bothLines': int(len(both)),
        'absoluteDifferenceDegrees': quantiles(gap),
        'correlation': float(np.corrcoef(both.hips, both.shoulders)[0, 1]),
        'sameBand': {'k': int(same_band.sum()), 'n': int(len(both))},
        'frameToFrameChangeDegrees': {line: quantiles(both[f'{line}_step']) for line in LINES},
        'reportedJointErrorCm': {line: quantiles(both[f'{line}_error']) for line in LINES},
        'widthMetres': {line: float(both[f'{line}_width'].median()) for line in LINES},
        'forwardByBand': {line: band_shares(both, line) for line in LINES},
        'auc': point, 'aucDifferenceHipsMinusShoulders': interval,
    }
    (HERE / 'hips.json').write_text(json.dumps(report, indent=2) + '\n')
    both[[*KEYS, *LINES, 'forward']].to_csv(CACHE / 'hips.csv', index=False)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
