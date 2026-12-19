"""Read full skeletons for the six pre-selected examples (results.json) from the raw archives."""
import gzip
import json
import pickle
import subprocess
from dataclasses import dataclass
from pathlib import Path

from reception_frames import FRAME, ROOT

HERE = Path(__file__).resolve().parent
STEPS = (-25, -8, 0)  # 1.0 s before, 0.3 s before, and t0, in 25 fps frames


@dataclass
class Skeleton:
    joints: dict   # name -> (x, y, z)
    xy: tuple


@dataclass
class Example:
    band: str
    forward_pass: bool
    match: str
    event_id: str
    player: int
    name: str
    team: int
    period: int
    f0: int
    facing: float
    clock: str
    skeletons: dict   # step -> Skeleton
    others: list      # Other records at t0


def skeleton(raw):
    joints = {name: tuple(value['xyz']) for name, value in (raw.get('joints') or {}).items() if value}
    return Skeleton(joints, (raw['x'], raw['y']))


def main():
    chosen = json.loads((HERE / 'results.json').read_text())['examples']
    examples = []
    for match_id in sorted({c['match'] for c in chosen}):
        with gzip.open(HERE / 'cache' / f'frames-{match_id}.pkl.gz', 'rb') as handle:
            extraction = pickle.load(handle)
        receptions = {r.event_id: r for r in extraction.receptions}
        match_path = 'raw/match.json' if match_id == '1925299' else f'raw/{match_id}_match.json'
        roster = {p['id']: p for p in json.loads((ROOT / match_path).read_text())['players']}
        wanted = {}
        for item in chosen:
            if item['match'] != match_id:
                continue
            reception = receptions[item['eventId']]
            example = Example(item['band'], item['forwardPass'], match_id, reception.event_id,
                              reception.player, roster[reception.player]['short_name'], reception.team,
                              reception.period, reception.f0, item['facing'], '', {}, reception.others)
            examples.append(example)
            for step in STEPS:
                wanted.setdefault(reception.f0 + step, []).append((example, step))
        archive = ROOT / 'raw' / f'{match_id}.jsonl.zip'
        process = subprocess.Popen(['unzip', '-p', str(archive), f'{match_id}.jsonl'], stdout=subprocess.PIPE)
        remaining = len(wanted)
        for line in process.stdout:
            found = FRAME.match(line)
            if not found or int(found.group(1)) not in wanted:
                continue
            record = json.loads(line)
            for example, step in wanted[record['frame']]:
                raw = next(p for p in record['player_data'] if p['player_id'] == example.player)
                example.skeletons[step] = skeleton(raw)
                if step == 0:
                    example.clock = record['timestamp']
            remaining -= 1
            if remaining == 0:
                process.kill()
                break
        process.wait()
    with gzip.open(HERE / 'cache' / 'examples.pkl.gz', 'wb') as handle:
        pickle.dump(examples, handle)
    for example in examples:
        print(example.match, example.event_id, example.name, example.clock, example.band,
              example.forward_pass, sorted(example.skeletons), len(example.skeletons[0].joints))


if __name__ == '__main__':
    import example_frames
    example_frames.main()
