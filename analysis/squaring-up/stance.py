"""Build one row per possession: stance toward the nearest opponent just before the last action."""
import csv
import gzip
import pickle
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'reception-orientation'))

from features import attack_sign, flag, number, pass_angle  # noqa: E402
from reception_frames import FILES, ROOT  # noqa: E402

FPS = 25
MAIN = (-15, -8)    # 0.6 s to 0.3 s before the possession end
EARLY = (-23, -16)  # 0.9 s to 0.6 s before the possession end
AFTER = (-8, 0)     # last 0.3 s
MIN_FRAMES = 15     # possession must last 0.6 s
MIN_SHOULDER_FRAMES = 4
MIN_SHOULDER_WIDTH = 0.1
AHEAD_MARGIN = 5.0
PASS = 'pass'
SUCCESS_ENDS = ('shot', 'foul_suffered')
FAILURE_END = 'possession_loss'
CACHE = HERE / 'cache'


@dataclass
class Row:
    match: str
    event_id: str
    player: int
    period: int
    block: int
    start_type: str
    end_type: str
    phase: str
    long_enough: bool
    end_known: bool
    success: float = np.nan           # 1 success, 0 failure, nan when the end type is not used
    forward_success: bool = False
    opponent_distance: float = np.nan
    phi: float = np.nan
    positions_detected: bool = False
    opponent_distance_early: float = np.nan
    phi_early: float = np.nan
    closing_speed: float = np.nan
    closing_after: float = np.nan
    carrier_speed: float = np.nan
    opponents_5m: int = 0
    opponents_10m: int = 0
    teammates_ahead: int = 0
    x: float = np.nan
    abs_y: float = np.nan
    elapsed: float = np.nan
    ball_forward: float = np.nan
    ball_lateral: float = np.nan
    goal_side_distance: float = np.nan   # nearest opponent between the carrier and the opponent goal
    goal_side_phi: float = np.nan
    goal_side_detected: bool = False
    goal_side_closing: float = np.nan
    goal_side_closing_after: float = np.nan
    goal_side_distance_early: float = np.nan
    goal_side_phi_early: float = np.nan


def angle_between(a, b):
    """Unsigned angle in degrees between two plane vectors."""
    return float(np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), float(np.dot(a, b)))))


def body_forward(sample):
    if sample is None or sample.shoulders is None:
        return None
    left_x, left_y, right_x, right_y = sample.shoulders
    lateral = np.array([left_x - right_x, left_y - right_y])
    width = float(np.linalg.norm(lateral))
    if width < MIN_SHOULDER_WIDTH:
        return None
    return np.array([lateral[1], -lateral[0]]) / width


def outfield_opponents(moment, team):
    return [o for o in moment.others if o.team != team and not o.goalkeeper]


def nearest_opponent(moment, team, sign=0):
    """Nearest outfield opponent; with `sign`, only those on the opponent-goal side of the carrier."""
    if moment is None or moment.carrier is None:
        return None, np.nan
    opponents = [o for o in outfield_opponents(moment, team)
                 if (o.xy[0] - moment.carrier.xy[0]) * sign >= 0]
    if not opponents:
        return None, np.nan
    distances = [float(np.hypot(o.xy[0] - moment.carrier.xy[0], o.xy[1] - moment.carrier.xy[1]))
                 for o in opponents]
    index = int(np.argmin(distances))
    return opponents[index], distances[index]


def opponent_xy(moment, identifier):
    return next((np.array(o.xy) for o in moment.others if o.player == identifier), None)


def stance_angle(moments, frames, identifier):
    """Median angle between the carrier's body forward and the direction to one opponent."""
    angles = []
    for frame in frames:
        moment = moments.get(frame)
        if moment is None:
            continue
        forward = body_forward(moment.carrier)
        target = opponent_xy(moment, identifier)
        if forward is None or target is None:
            continue
        offset = target - np.array(moment.carrier.xy)
        if not np.any(offset):
            continue
        angles.append(angle_between(forward, offset))
    if len(angles) < MIN_SHOULDER_FRAMES:
        return np.nan
    return float(np.median(angles))


def gap(moment, identifier):
    target = opponent_xy(moment, identifier) if moment is not None and moment.carrier is not None else None
    if target is None:
        return np.nan
    return float(np.linalg.norm(target - np.array(moment.carrier.xy)))


def closing(moments, first, last, identifier):
    """Speed at which the opponent closes on the carrier, metres per second (positive = closing)."""
    start, end = gap(moments.get(first), identifier), gap(moments.get(last), identifier)
    return (start - end) / ((last - first) / FPS)


def frames(end, span):
    return range(end + span[0], end + span[1] + 1)


def outcome(event):
    end = event['end_type']
    if end == PASS:
        return 1.0 if event['pass_outcome'] == 'successful' else 0.0
    if end in SUCCESS_ENDS:
        return 1.0
    return 0.0 if end == FAILURE_END else np.nan


def build_row(possession, event, extraction):
    end = possession.end
    row = Row(possession.match, possession.event_id, possession.player, possession.period,
              int(float(event['minute_start'])) // 5, event['start_type'], '',
              event['team_in_possession_phase_type'], end - possession.start >= MIN_FRAMES,
              not np.isnan(outcome(event)))
    row.end_type = event['end_type']
    row.success = outcome(event)
    target_x = event['player_targeted_x_pass']
    if row.success == 1.0 and row.end_type == PASS and target_x != '':
        angle = pass_angle((number(event['x_end']), number(event['y_end'])),
                           (number(target_x), number(event['player_targeted_y_pass'])))
        row.forward_success = angle <= 45.0
    if not row.long_enough:
        return row
    moments = possession.moments
    anchor = moments.get(end + MAIN[1])
    opponent, row.opponent_distance = nearest_opponent(anchor, possession.team)
    early_opponent, row.opponent_distance_early = nearest_opponent(moments.get(end + EARLY[1]), possession.team)
    if early_opponent is not None:
        row.phi_early = stance_angle(moments, frames(end, EARLY), early_opponent.player)
    sign = attack_sign(extraction.home_team, extraction.home_team_side, possession.team, possession.period)
    goal_side, row.goal_side_distance = nearest_opponent(anchor, possession.team, sign)
    if goal_side is not None:
        row.goal_side_phi = stance_angle(moments, frames(end, MAIN), goal_side.player)
        row.goal_side_detected = anchor.carrier.detected and goal_side.detected
        row.goal_side_closing = closing(moments, end + MAIN[0], end + MAIN[1], goal_side.player)
        row.goal_side_closing_after = closing(moments, end + AFTER[0], end + AFTER[1], goal_side.player)
    early_goal_side, row.goal_side_distance_early = nearest_opponent(
        moments.get(end + EARLY[1]), possession.team, sign)
    if early_goal_side is not None:
        row.goal_side_phi_early = stance_angle(moments, frames(end, EARLY), early_goal_side.player)
    if opponent is None:
        return row
    carrier = anchor.carrier
    row.phi = stance_angle(moments, frames(end, MAIN), opponent.player)
    row.positions_detected = carrier.detected and opponent.detected
    row.closing_speed = closing(moments, end + MAIN[0], end + MAIN[1], opponent.player)
    row.closing_after = closing(moments, end + AFTER[0], end + AFTER[1], opponent.player)
    first = moments.get(end + MAIN[0])
    if first is not None and first.carrier is not None:
        step = np.array(carrier.xy) - np.array(first.carrier.xy)
        row.carrier_speed = float(np.linalg.norm(step)) / ((MAIN[1] - MAIN[0]) / FPS)
    position = np.array(carrier.xy) * sign
    row.x, row.abs_y = float(position[0]), abs(float(position[1]))
    distances = [float(np.linalg.norm(np.array(o.xy) - np.array(carrier.xy)))
                 for o in outfield_opponents(anchor, possession.team)]
    row.opponents_5m = sum(d <= 5.0 for d in distances)
    row.opponents_10m = sum(d <= 10.0 for d in distances)
    row.teammates_ahead = sum(o.xy[0] * sign >= position[0] + AHEAD_MARGIN for o in anchor.others
                              if o.team == possession.team and not o.goalkeeper)
    row.elapsed = (end + MAIN[1] - possession.start) / FPS
    forward = body_forward(carrier)
    if forward is not None and anchor.ball is not None:
        offset = np.array(anchor.ball[:2]) - np.array(carrier.xy)
        row.ball_forward = float(np.dot(offset, forward))
        row.ball_lateral = float(forward[0] * offset[1] - forward[1] * offset[0])
    return row


def main():
    rows = []
    for match_id, (_, events_path) in FILES.items():
        with gzip.open(CACHE / f'possessions-{match_id}.pkl.gz', 'rb') as handle:
            extraction = pickle.load(handle)
        with open(ROOT / events_path, newline='') as handle:
            events = {r['event_id']: r for r in csv.DictReader(handle) if r['event_type'] == 'player_possession'}
        rows += [build_row(p, events[p.event_id], extraction) for p in extraction.possessions]
    with open(CACHE / 'possessions.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    print('rows', len(rows))


if __name__ == '__main__':
    main()
