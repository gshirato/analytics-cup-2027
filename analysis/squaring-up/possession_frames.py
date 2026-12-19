"""Extract the last 0.9 s of every player possession from the raw body-pose archive.

Stores positions, shoulders and the ball only. Possession end types are joined later.
"""
import csv
import gzip
import json
import math
import pickle
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'reception-orientation'))

from reception_frames import FILES, FRAME, ROOT, others_at, sample  # noqa: E402

OUT = HERE / 'cache'
SPAN = 23  # frames before the possession end (0.92 s at 25 fps)


@dataclass
class Moment:
    carrier: object      # reception_frames.Sample, or None when the carrier has no position
    others: list         # reception_frames.Other
    ball: tuple | None   # x, y, z


@dataclass
class Possession:
    match: str
    event_id: str
    player: int
    team: int
    period: int
    start: int
    end: int
    moments: dict = field(default_factory=dict)


@dataclass
class Extraction:
    match: str
    home_team: int
    home_team_side: list
    pitch_length: float
    pitch_width: float
    frames_read: int
    possessions: list


def load_possessions(match_id, events_path, roster):
    possessions = []
    with open(ROOT / events_path, newline='') as handle:
        for row in csv.DictReader(handle):
            if row['event_type'] != 'player_possession':
                continue
            identifier = int(row['player_id'])
            if identifier not in roster:
                raise ValueError('Player absent from roster')
            possessions.append(Possession(
                match_id, row['event_id'], identifier, int(row['team_id']), int(row['period']),
                math.ceil(int(row['frame_start']) * 2.5), math.ceil(int(row['frame_end']) * 2.5)))
    return possessions


def ball_position(raw):
    if raw is None or raw['x'] is None or raw['y'] is None:
        return None
    return (raw['x'], raw['y'], raw['z'])


def main(match_id):
    match_path, events_path = FILES[match_id]
    archive = ROOT / 'raw' / f'{match_id}.jsonl.zip'
    match = json.loads((ROOT / match_path).read_text())
    roster = {p['id']: p for p in match['players']}
    possessions = load_possessions(match_id, events_path, roster)

    needed = {}
    for index, possession in enumerate(possessions):
        for frame in range(max(possession.start, possession.end - SPAN), possession.end + 1):
            needed.setdefault(frame, []).append(index)

    process = subprocess.Popen(['unzip', '-p', str(archive), f'{match_id}.jsonl'], stdout=subprocess.PIPE)
    seen = 0
    for line in process.stdout:
        found = FRAME.match(line)
        if not found:
            continue
        frame = int(found.group(1))
        if frame not in needed:
            continue
        record = json.loads(line)
        period = record['period']
        if period not in (1, 2):
            continue
        seen += 1
        raw_players = {p['player_id']: p for p in record['player_data']}
        ball = ball_position(record.get('ball_data'))
        for index in needed[frame]:
            possession = possessions[index]
            if period != possession.period:
                continue
            raw = raw_players.get(possession.player)
            carrier = sample(raw) if raw is not None else None
            possession.moments[frame] = Moment(
                carrier, others_at(frame, raw_players, roster, possession.player), ball)
    if process.wait() != 0:
        raise RuntimeError('unzip failed')

    OUT.mkdir(exist_ok=True)
    payload = Extraction(
        match_id,
        match['home_team']['id'], match['home_team_side'], match['pitch_length'], match['pitch_width'],
        seen, possessions)
    with gzip.open(OUT / f'possessions-{match_id}.pkl.gz', 'wb') as handle:
        pickle.dump(payload, handle)
    print(match_id, 'possessions', len(possessions), 'frames read', seen)


if __name__ == '__main__':
    import possession_frames  # pickle the dataclasses under the importable module name
    possession_frames.main(sys.argv[1])
