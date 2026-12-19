"""Extract pre-contact frames for pass receptions from the raw body-pose archive.

Stores only inputs available at or before t0 (provider possession start).
Outcome columns are joined later, in features.py, after the audit.
"""
import csv
import gzip
import json
import math
import pickle
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'cache'
FILES = {
    '1925299': ('raw/match.json', 'raw/dynamic_events.csv'),
    '1996435': ('raw/1996435_match.json', 'raw/1996435_dynamic_events.csv'),
}
FRAME = re.compile(rb'\{"frame": ?(\d+)')
PRE = 25  # one second of 25 fps pose frames before t0
ALT = 7   # 0.3 s window before the alternative contact time


@dataclass
class Sample:
    xy: tuple
    detected: bool
    shoulders: tuple | None  # left x, left y, right x, right y


@dataclass
class Other:
    player: int
    team: int
    goalkeeper: bool
    xy: tuple
    detected: bool


@dataclass
class Reception:
    match: str
    event_id: str
    player: int
    team: int
    period: int
    f0: int
    alt: int | None
    pre: dict = field(default_factory=dict)
    alt_pre: dict = field(default_factory=dict)
    others: list | None = None


@dataclass
class Extraction:
    match: str
    home_team: int
    home_team_side: list
    pitch_length: float
    pitch_width: float
    frames_read: int
    receptions: list


def sample(raw):
    if raw['x'] is None or raw['y'] is None:
        return None
    joints = raw.get('joints') or {}
    left, right = joints.get('lShoulder'), joints.get('rShoulder')
    pair = tuple(left['xyz'][:2] + right['xyz'][:2]) if left and right else None
    return Sample((raw['x'], raw['y']), bool(raw['is_detected']), pair)


def others_at(frame, raw_players, roster, focal):
    result = []
    for identifier, raw in raw_players.items():
        info = roster.get(identifier)
        if info is None or identifier == focal:
            continue
        total = info['playing_time']['total']
        if total is None or not total['start_frame'] <= frame / 2.5 <= total['end_frame']:
            continue
        if raw['x'] is None or raw['y'] is None:
            continue
        result.append(Other(identifier, info['team_id'], info['player_role']['acronym'] == 'GK',
                            (raw['x'], raw['y']), bool(raw['is_detected'])))
    return result


def load_receptions(match_id, events_path, roster):
    symmetry = json.loads((ROOT / 'public/data/match-symmetry.json').read_text())
    alternative = {e['sourceId']: e['analysisFrame'] for e in symmetry['events']
                   if e['role'] == 'receiver' and str(e['matchId']) == match_id
                   and e['alignmentStatus'] == 'candidate'}
    receptions = []
    with open(ROOT / events_path, newline='') as handle:
        for row in csv.DictReader(handle):
            if row['event_type'] != 'player_possession' or row['start_type'] != 'pass_reception':
                continue
            identifier = int(row['player_id'])
            if identifier not in roster:
                raise ValueError('Player absent from roster')
            receptions.append(Reception(
                match_id, row['event_id'], identifier, int(row['team_id']), int(row['period']),
                math.ceil(int(row['frame_start']) * 2.5), alternative.get(row['event_id'])))
    return receptions


def main(match_id):
    match_path, events_path = FILES[match_id]
    archive = ROOT / 'raw' / f'{match_id}.jsonl.zip'
    match = json.loads((ROOT / match_path).read_text())
    roster = {p['id']: p for p in match['players']}
    receptions = load_receptions(match_id, events_path, roster)

    needed = {}
    for index, reception in enumerate(receptions):
        for frame in range(reception.f0 - PRE, reception.f0 + 1):
            needed.setdefault(frame, []).append((index, False))
        if reception.alt is not None:
            for frame in range(reception.alt - ALT, reception.alt + 1):
                needed.setdefault(frame, []).append((index, True))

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
        for index, alternative in needed[frame]:
            reception = receptions[index]
            if period != reception.period:
                continue
            raw = raw_players.get(reception.player)
            observed = sample(raw) if raw is not None else None
            if observed is not None:
                (reception.alt_pre if alternative else reception.pre)[frame] = observed
            if not alternative and frame == reception.f0:
                reception.others = others_at(frame, raw_players, roster, reception.player)
    if process.wait() != 0:
        raise RuntimeError('unzip failed')

    OUT.mkdir(exist_ok=True)
    payload = Extraction(
        match_id,
        match['home_team']['id'], match['home_team_side'], match['pitch_length'], match['pitch_width'],
        seen, receptions)
    with gzip.open(OUT / f'frames-{match_id}.pkl.gz', 'wb') as handle:
        pickle.dump(payload, handle)
    print(match_id, 'receptions', len(receptions), 'frames read', seen)


if __name__ == '__main__':
    import reception_frames  # pickle the dataclasses under the importable module name
    reception_frames.main(sys.argv[1])
