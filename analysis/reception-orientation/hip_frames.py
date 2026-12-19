"""Exploratory, after the lock: read shoulder and hip joints for the 0.3 s before each reception.

The locked table uses the shoulder line. This extraction lets hips.py compare it with the hip line.
"""
import gzip
import json
import pickle
import subprocess
import sys

from reception_frames import FILES, FRAME, OUT, ROOT, load_receptions

WINDOW = 7  # 0.3 s before t0, in 25 fps frames
JOINTS = ('lShoulder', 'rShoulder', 'lHip', 'rHip')


def pair(joints, left, right):
    """Left x, left y, right x, right y and the larger reported joint error (cm)."""
    a, b = joints.get(left), joints.get(right)
    if not a or not b:
        return None
    return tuple(a['xyz'][:2] + b['xyz'][:2]) + (max(a['p90_mae_cm'], b['p90_mae_cm']),)


def main(match_id):
    match_path, events_path = FILES[match_id]
    match = json.loads((ROOT / match_path).read_text())
    receptions = load_receptions(match_id, events_path, {p['id']: p for p in match['players']})
    needed = {}
    for index, reception in enumerate(receptions):
        for frame in range(reception.f0 - WINDOW, reception.f0 + 1):
            needed.setdefault(frame, []).append(index)
    lines = {r.event_id: {} for r in receptions}
    process = subprocess.Popen(['unzip', '-p', str(ROOT / 'raw' / f'{match_id}.jsonl.zip'), f'{match_id}.jsonl'],
                               stdout=subprocess.PIPE)
    for line in process.stdout:
        found = FRAME.match(line)
        if not found or int(found.group(1)) not in needed:
            continue
        record = json.loads(line)
        players = {p['player_id']: p for p in record['player_data']}
        for index in needed[record['frame']]:
            reception = receptions[index]
            raw = players.get(reception.player)
            if record['period'] != reception.period or raw is None or raw['x'] is None:
                continue
            joints = raw.get('joints') or {}
            lines[reception.event_id][record['frame']] = {
                'xy': (raw['x'], raw['y']),
                'shoulders': pair(joints, JOINTS[0], JOINTS[1]),
                'hips': pair(joints, JOINTS[2], JOINTS[3]),
            }
    if process.wait() != 0:
        raise RuntimeError('unzip failed')
    with gzip.open(OUT / f'hips-{match_id}.pkl.gz', 'wb') as handle:
        pickle.dump(lines, handle)
    print(match_id, 'receptions', len(lines), 'with frames', sum(bool(v) for v in lines.values()))


if __name__ == '__main__':
    main(sys.argv[1])
