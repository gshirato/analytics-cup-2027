"""Feasibility check for 'squaring up' to a defender: frame-to-frame jitter of the
shoulder-derived facing, and how often a receiver faces the nearest opponent at t0.
Counts and noise only; no outcome is read.
"""
import gzip
import json
import pickle
from pathlib import Path

import numpy as np

from features import MIN_SHOULDER_WIDTH, NEAR, window
from reception_frames import FILES

HERE = Path(__file__).resolve().parent
CLOSE = 5.0  # metres: nearest opponent close enough to be squared up to


def forward(sample):
    left_x, left_y, right_x, right_y = sample.shoulders
    lateral = np.array([left_x - right_x, left_y - right_y])
    width = float(np.linalg.norm(lateral))
    if width < MIN_SHOULDER_WIDTH:
        return None, width
    return np.array([lateral[1], -lateral[0]]) / width, width


UPPER = (('median', 50), ('p75', 75), ('p90', 90))


def quantiles(values, points):
    return {name: float(np.percentile(values, q)) for name, q in points}


def angle_between(a, b):
    return float(np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), float(np.dot(a, b)))))


def main():
    steps, spreads, widths, to_opponent = [], [], [], []
    for match_id in FILES:
        with gzip.open(HERE / 'cache' / f'frames-{match_id}.pkl.gz', 'rb') as handle:
            extraction = pickle.load(handle)
        for reception in extraction.receptions:
            vectors = []
            for frame in window(reception.f0, NEAR):
                sample = reception.pre.get(frame)
                if sample is None or sample.shoulders is None:
                    vectors.append(None)
                    continue
                vector, width = forward(sample)
                widths.append(width)
                vectors.append(vector)
            pairs = [(a, b) for a, b in zip(vectors, vectors[1:]) if a is not None and b is not None]
            steps += [angle_between(a, b) for a, b in pairs]
            present = [v for v in vectors if v is not None]
            if len(present) >= 4:
                mean = np.mean(present, axis=0)
                spreads.append(float(np.median([angle_between(v, mean) for v in present])))
            at_t0 = reception.pre.get(reception.f0)
            if at_t0 is None or vectors[-1] is None or not reception.others:
                continue
            opponents = [o for o in reception.others if o.team != reception.team and not o.goalkeeper]
            if not opponents:
                continue
            offsets = np.array([o.xy for o in opponents]) - np.array(at_t0.xy)
            distances = np.linalg.norm(offsets, axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] <= CLOSE:
                to_opponent.append((float(distances[nearest]),
                                    angle_between(vectors[-1], offsets[nearest] / distances[nearest])))
    angles = np.array([a for _, a in to_opponent])
    report = {
        'consecutiveFrameChangeDegrees': quantiles(steps, UPPER),
        'withinWindowSpreadDegrees': quantiles(spreads, UPPER),
        'shoulderWidthMetres': quantiles(widths, (('p10', 10), UPPER[0], UPPER[2])),
        'nearestOpponentWithin5m': len(to_opponent),
        'facingToNearestOpponent': {
            'under30': int((angles < 30).sum()), '30to60': int(((angles >= 30) & (angles < 60)).sum()),
            '60to120': int(((angles >= 60) & (angles < 120)).sum()), 'over120': int((angles >= 120).sum())},
        'within2m': int(sum(d <= 2 for d, _ in to_opponent)),
    }
    (HERE / 'facing-noise.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
