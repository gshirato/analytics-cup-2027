"""Overview numbers for the question: which passes are followed by a shot, and who plays them."""
import json
from pathlib import Path

import pandas as pd

from table import passes, possessions, receptions

HERE = Path(__file__).resolve().parent
THIRDS = ('defensive_third', 'middle_third', 'attacking_third')
MATCH_BINS = 6        # 15-minute bins of the match clock
HELD_EDGES = (-1, 0.5, 1, 2, 3, 5, 60)
MIN_PLAYER_PASSES = 100
PRESSURE = ('no_pressure', 'low_pressure', 'medium_pressure', 'high_pressure', 'very_high_pressure')
RECEIVED_BACKWARD, RECEIVED_SIDEWAYS, RECEIVED_FORWARD = 'from_ahead', 'from_side', 'from_behind'
# Provider direction of the pass that was received: a backward pass arrives from ahead of the receiver.
RECEIVED = {RECEIVED_BACKWARD: ('backward',), RECEIVED_SIDEWAYS: ('sideway_left', 'sideway_right'),
            RECEIVED_FORWARD: ('forward',)}
POSE_MATCHES = (1925299, 1996435)
SHOT, LINE_BREAK, FORWARD, POSITION = 'shot', 'line_break', 'forward', 'position'
KEY_LINE_BREAK = 'lineBreak'


def share(part, column):
    return {'k': int(part[column].sum()), 'n': int(len(part))}


def by(table, key, column, order=None):
    groups = {name: share(part, column) for name, part in table.groupby(key, observed=True)}
    return {str(name): groups[name] for name in (order or groups)}


def with_bins(balls):
    return balls.assign(
        clock=(balls.minute_start // 15).clip(upper=MATCH_BINS - 1).astype(int),
        held=pd.cut(balls.duration, HELD_EDGES, labels=False))


def with_received_direction(received):
    lookup = {raw: name for name, members in RECEIVED.items() for raw in members}
    return received.assign(direction=received.pass_direction_received.map(lookup))


def main():
    table = possessions()
    balls, received = with_bins(passes(table)), with_received_direction(receptions(table))
    middle = balls[balls.third_end == 'middle_third']
    players = balls.groupby(['player_id', POSITION]).line_break.agg(k='sum', n='size').reset_index()
    players = players[players.n >= MIN_PLAYER_PASSES]
    report = {
        'matches': int(table.match_id.nunique()),
        'passes': share(balls, SHOT),
        'shotByThird': by(balls, 'third_end', SHOT, THIRDS),
        'middleThirdShot': {KEY_LINE_BREAK: share(middle[middle.line_break], SHOT),
                            'other': share(middle[~middle.line_break], SHOT),
                            'completedOther': share(middle[middle.completed & ~middle.line_break], SHOT)},
        KEY_LINE_BREAK: share(balls, LINE_BREAK),
        'lineBreakForward': share(balls[balls.line_break], FORWARD),
        'lineBreakByClock': by(balls, 'clock', LINE_BREAK),
        'lineBreakByHeld': by(balls, 'held', LINE_BREAK),
        'lineBreakByPosition': by(balls, POSITION, LINE_BREAK),
        'players': [{POSITION: row.position, 'k': int(row.k), 'n': int(row.n)}
                    for row in players.itertuples()],
        'receptions': {FORWARD: share(received, FORWARD), KEY_LINE_BREAK: share(received, LINE_BREAK)},
        'forwardReceptionsLineBreak': share(received[received.forward], LINE_BREAK),
        'receptionsPoseMatches': share(received[received.match_id.isin(POSE_MATCHES)], FORWARD),
        'forwardByPressure': by(received, 'overall_pressure_start', FORWARD, PRESSURE),
        'lineBreakByPressure': by(received, 'overall_pressure_start', LINE_BREAK, PRESSURE),
        'forwardByReceived': by(received, 'direction', FORWARD, RECEIVED),
        'lineBreakByReceived': by(received, 'direction', LINE_BREAK, RECEIVED),
    }
    (HERE / 'overview.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, value in report.items():
        print(name, value)


if __name__ == '__main__':
    main()
