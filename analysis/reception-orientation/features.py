"""Build the reception table defined in PROTOCOL.md from the extracted frames."""
import csv
import gzip
import pickle
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'analysis'))

from reception_frames import FILES  # noqa: E402
from goal_geometry import geometry  # noqa: E402

FPS = 25
NEAR = (-7, 0)      # 0.3 s before t0 up to t0, in 25 fps frames
EARLY = (-15, -8)   # 0.6 s to 0.3 s before t0
FAR = (-25, -18)    # 1.0 s to 0.7 s before t0
MIN_SHOULDER_FRAMES = 4
MIN_SHOULDER_WIDTH = 0.1
AHEAD_MARGIN = 5.0
KEPT_END_TYPES = ('pass', 'possession_loss')
PASS_END = 'pass'
CACHE = HERE / 'cache'


@dataclass
class Row:
    match: str
    event_id: str
    player: int
    period: int
    block: int
    end_type: str
    one_touch: bool
    eligible: bool
    exclusion: str
    x: float = np.nan
    abs_y: float = np.nan
    speed: float = np.nan
    move_cos: float = np.nan
    move_abs_sin: float = np.nan
    received_distance: float = np.nan
    received_cos: float = np.nan
    received_abs_sin: float = np.nan
    opponent_distance: float = np.nan
    opponent_cos: float = np.nan
    opponent_detected: bool = False
    engagement: bool = False
    teammates_ahead: int = 0
    phase: str = ''
    facing: float = np.nan
    facing_early: float = np.nan
    facing_far: float = np.nan
    facing_alt: float = np.nan
    pass_angle: float = np.nan
    line_break: bool = False
    provider_direction: str = ''


def attack_sign(home_team, home_team_side, team, period):
    side = home_team_side[period - 1]
    if side not in ('left_to_right', 'right_to_left'):
        raise ValueError('Unknown attack direction')
    return (1 if side == 'left_to_right' else -1) * (1 if team == home_team else -1)


def goal_unit(position, pitch_length):
    toward = np.array([pitch_length / 2, 0.0]) - position
    return toward / np.linalg.norm(toward)


def relative_angle(vector, unit):
    """Unsigned angle in degrees between a vector and a unit direction."""
    cross = vector[0] * unit[1] - vector[1] * unit[0]
    return float(np.degrees(np.arctan2(abs(cross), float(np.dot(vector, unit)))))


def facing_angle(samples, frames, sign, pitch_length):
    """Median unsigned angle between shoulder-derived forward and the goal ray."""
    angles = []
    for frame in frames:
        observed = samples.get(frame)
        if observed is None or observed.shoulders is None:
            continue
        left_x, left_y, right_x, right_y = observed.shoulders
        lateral = np.array([left_x - right_x, left_y - right_y])
        if np.linalg.norm(lateral) < MIN_SHOULDER_WIDTH:
            continue
        position = np.array(observed.xy) * sign
        _, signed, _ = geometry(position[None], lateral[None], sign, pitch_length)
        angles.append(abs(float(signed[0])))
    if len(angles) < MIN_SHOULDER_FRAMES:
        return np.nan
    return float(np.median(angles))


def movement(samples, f0, sign, pitch_length):
    first, last = samples.get(f0 + NEAR[0]), samples.get(f0)
    if first is None or last is None:
        return None
    start, end = np.array(first.xy) * sign, np.array(last.xy) * sign
    step = end - start
    speed = float(np.linalg.norm(step)) / (-NEAR[0] / FPS)
    if speed == 0:
        return speed, 0.0, 0.0
    angle = np.radians(relative_angle(step, goal_unit(end, pitch_length)))
    return speed, float(np.cos(angle)), float(np.sin(angle))


def pass_angle(origin, target):
    """Unsigned angle of the pass vector to the attack direction (+x), in degrees."""
    return relative_angle(np.array(target) - np.array(origin), np.array([1.0, 0.0]))


def window(f0, span):
    return range(f0 + span[0], f0 + span[1] + 1)


def flag(value):
    return value in ('True', 'true', '1')


def number(value):
    return float(value) if value not in ('', None) else np.nan


def build_row(reception, event, extraction, engaged):
    end, target_x = event['end_type'], event['player_targeted_x_pass']
    row = Row(reception.match, reception.event_id, reception.player, reception.period,
              int(float(event['minute_start'])) // 5, end, flag(event['one_touch']), False, '')
    sign = attack_sign(extraction.home_team, extraction.home_team_side, reception.team, reception.period)
    length, f0 = extraction.pitch_length, reception.f0
    row.facing = facing_angle(reception.pre, window(f0, NEAR), sign, length)
    row.facing_early = facing_angle(reception.pre, window(f0, EARLY), sign, length)
    row.facing_far = facing_angle(reception.pre, window(f0, FAR), sign, length)
    if reception.alt is not None:
        row.facing_alt = facing_angle(reception.alt_pre, window(reception.alt, NEAR), sign, length)
    row.engagement = reception.event_id in engaged
    row.phase = event['team_in_possession_phase_type']
    row.line_break = any(flag(event[name]) for name in
                         ('first_line_break', 'second_last_line_break', 'last_line_break'))
    row.provider_direction = event['pass_direction']
    at_t0 = reception.pre.get(f0)
    moved = movement(reception.pre, f0, sign, length)
    if end not in KEPT_END_TYPES:
        row.exclusion = 'end_type_' + end
    elif np.isnan(row.facing):
        row.exclusion = 'shoulders_missing'
    elif at_t0 is None or not at_t0.detected:
        row.exclusion = 'receiver_not_detected'
    elif moved is None:
        row.exclusion = 'receiver_position_missing_before_t0'
    elif end == PASS_END and target_x == '':
        row.exclusion = 'pass_target_missing'
    elif event['pass_distance_received'] == '' or event['pass_angle_received'] == '':
        row.exclusion = 'received_pass_missing'
    if at_t0 is None or moved is None or reception.others is None:
        return row
    position = np.array(at_t0.xy) * sign
    unit = goal_unit(position, length)
    row.x, row.abs_y = float(position[0]), abs(float(position[1]))
    row.speed, row.move_cos, row.move_abs_sin = moved
    row.received_distance = number(event['pass_distance_received'])
    received = np.radians(number(event['pass_angle_received']))
    row.received_cos, row.received_abs_sin = float(np.cos(received)), abs(float(np.sin(received)))
    opponents = [o for o in reception.others if o.team != reception.team and not o.goalkeeper]
    mates = [o for o in reception.others if o.team == reception.team and not o.goalkeeper]
    if not opponents:
        row.exclusion = row.exclusion or 'no_opponent_position'
        return row
    offsets = np.array([o.xy for o in opponents]) * sign - position
    distances = np.linalg.norm(offsets, axis=1)
    nearest = int(np.argmin(distances))
    row.opponent_distance = float(distances[nearest])
    row.opponent_cos = float(np.cos(np.radians(relative_angle(offsets[nearest], unit))))
    row.opponent_detected = opponents[nearest].detected
    row.teammates_ahead = sum(o.xy[0] * sign >= position[0] + AHEAD_MARGIN for o in mates)
    if end == PASS_END and target_x != '':
        # Event coordinates are already normalized so that the team in possession attacks +x.
        row.pass_angle = pass_angle(
            (number(event['x_end']), number(event['y_end'])),
            (number(target_x), number(event['player_targeted_y_pass'])))
    row.eligible = row.exclusion == ''
    return row


def main():
    rows = []
    for match_id, (_, events_path) in FILES.items():
        with gzip.open(CACHE / f'frames-{match_id}.pkl.gz', 'rb') as handle:
            extraction = pickle.load(handle)
        with open(ROOT / events_path, newline='') as handle:
            table = list(csv.DictReader(handle))
        events = {r['event_id']: r for r in table if r['event_type'] == 'player_possession'}
        engaged = {r['associated_player_possession_event_id'] for r in table
                   if r['event_type'] == 'on_ball_engagement'}
        rows += [build_row(r, events[r.event_id], extraction, engaged) for r in extraction.receptions]
    names = list(asdict(rows[0]).keys())
    with open(CACHE / 'receptions.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    print('rows', len(rows), 'eligible', sum(r.eligible for r in rows))


if __name__ == '__main__':
    main()
