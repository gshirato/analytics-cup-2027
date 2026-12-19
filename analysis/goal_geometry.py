"""Opponent-goal geometry in metric, attack-normalized pitch coordinates."""
import numpy as np


def attack_sign(match, team, period):
    if period not in (1, 2):
        raise ValueError('Unsupported period')
    if team not in (match['home_team']['id'], match['away_team']['id']):
        raise ValueError('Team absent from match')
    side = match['home_team_side'][period - 1]
    if side not in ('left_to_right', 'right_to_left'):
        raise ValueError('Unknown attack direction')
    return (1 if side == 'left_to_right' else -1) * (1 if team == match['home_team']['id'] else -1)


def geometry(positions, lateral_world, sign, pitch_length, reflected=False):
    """positions already face +X; lateral = LEFT shoulder minus RIGHT shoulder.

    Inputs must be finite. Returns physical signed goal bearing from body forward,
    and canonical features whose sine changes sign with the existing pose mirror.
    """
    positions = np.asarray(positions, dtype=float)
    lateral = np.asarray(lateral_world, dtype=float) * sign
    if sign not in (-1, 1) or not 80 <= pitch_length <= 130:
        raise ValueError('Invalid pitch geometry')
    if not np.isfinite(positions).all() or not np.isfinite(lateral).all():
        raise ValueError('Nonfinite goal input')
    width = np.linalg.norm(lateral, axis=-1)
    if np.any(width < .1):
        raise ValueError('Degenerate shoulder direction')
    forward = np.stack([lateral[..., 1], -lateral[..., 0]], axis=-1) / width[..., None]
    toward = np.array([pitch_length / 2, 0.]) - positions
    distance = np.linalg.norm(toward, axis=-1)
    if np.any(distance < .05):
        raise ValueError('Goal direction undefined at goal centre')
    unit = toward / distance[..., None]
    sine = forward[..., 0] * unit[..., 1] - forward[..., 1] * unit[..., 0]
    cosine = np.sum(forward * unit, axis=-1)
    signed = np.degrees(np.arctan2(sine, cosine))
    features = np.stack([sine * (-1 if reflected else 1), cosine, distance], axis=-1)
    return features, signed, forward


def extract_geometry(raw, match, reflected):
    positions = np.asarray([row[:2] for row in raw['context']], dtype=float)
    sign = attack_sign(match, raw['team'], raw['period'])
    pose = np.asarray([p if p is not None else np.zeros((14, 3)) for p in raw['samples']])
    observed = np.array([p is not None for p in raw['samples']])
    valid = np.flatnonzero(observed)
    if not len(valid):
        raise ValueError('No shoulder observations')
    # Same short-span interpolation as the pose input; missing angles stay masked.
    for j in (2, 3):
        for c in (0, 1):
            pose[:, j, c] = np.interp(np.arange(31), valid, pose[valid, j, c])
    lateral = pose[:, 2, :2] - pose[:, 3, :2]
    values, signed, forward = geometry(positions, lateral, sign, match['pitch_length'], reflected)
    mask = np.ones((31, 3), dtype=np.float32)
    mask[:, :2] = observed[:, None]
    display = {'positions': positions.tolist(), 'distance': values[:, 2].tolist(),
               'angle': signed.tolist(), 'canonicalAngle': (signed * (-1 if reflected else 1)).tolist(),
               'forward': forward.tolist(), 'angleObserved': observed.tolist(),
               'attackSign': sign, 'pitchLength': match['pitch_length'], 'pitchWidth': match['pitch_width']}
    return values.T.astype(np.float32), mask.T, display
