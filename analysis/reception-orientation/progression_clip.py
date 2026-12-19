"""Exploratory, added 2026-12-18 for the three-minute talk: one reception that led to a line-breaking forward pass.

Sydney FC v Adelaide United, event 8_729, movement group "Continuous turn". The clip runs from 1 s before the
reception to 1 s after the pass, at half speed, held for 2.5 s at the moment of the pass. The same moment twice, seen obliquely from the touchline with
attack to the right: left, the tracking data (one dot per player); right, the pose data (each player's joints).
Bodies are drawn at 2.5 times their size about the feet so their orientation is visible at this distance;
the right leg is darker and the left leg lighter.
"""
import csv
import gzip
import json
import pickle
import subprocess
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from features import attack_sign  # noqa: E402
from reception_frames import FILES, FRAME, ROOT  # noqa: E402
from report_figures import FULL_BONES  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures' / 'progression-clip-en.gif'
MATCH, EVENT = '1996435', '8_729'
SURFACE, INK, MUTED, SERIES, RULE, BALL = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#c9c8c2', '#e8a400'
LENGTH, WIDTH = 105.0, 68.0
HALF_X, HALF_Y = 14.0, 14.0
TILT = 0.6         # screen height per metre of pitch width
BODY = 2.5         # body drawn at 2.5 times its size
RATE = 25
BEFORE, AFTER = RATE, RATE
FPS = 12.5            # half speed
HOLD = 12             # last frame held for 1 s
PAUSE = 31            # the pass moment held for 2.5 s
CENTER, LEFT, BOLD = 'center', 'left', 'bold'
PLAYERS, PLAYER_ID = 'player_data', 'player_id'


def reception():
    with gzip.open(HERE / 'cache' / f'frames-{MATCH}.pkl.gz', 'rb') as handle:
        extraction = pickle.load(handle)
    chosen = next(r for r in extraction.receptions if r.event_id == EVENT)
    sign = attack_sign(extraction.home_team, extraction.home_team_side, chosen.team, chosen.period)
    with open(ROOT / FILES[MATCH][1], newline='') as handle:
        event = next(row for row in csv.DictReader(handle)
                     if row['event_type'] == 'player_possession' and row['event_id'] == EVENT)
    roster = {p['id']: p for p in json.loads((ROOT / FILES[MATCH][0]).read_text())['players']}
    return chosen, sign, event, roster


def frames(first, last):
    archive = ROOT / 'raw' / f'{MATCH}.jsonl.zip'
    process = subprocess.Popen(['unzip', '-p', str(archive), f'{MATCH}.jsonl'], stdout=subprocess.PIPE)
    found = {}
    for line in process.stdout:
        match = FRAME.match(line)
        if not match:
            continue
        number = int(match.group(1))
        if number > last:
            break
        if number >= first:
            found[number] = json.loads(line)
    process.kill()
    process.wait()
    missing = [f for f in range(first, last + 1) if f not in found]
    if missing:
        raise ValueError(f'Missing pose frames: {missing[:5]}')
    return [found[f] for f in range(first, last + 1)]


def screen(x, y, z=0.0):
    return np.array([x, y * TILT + z])


def pitch_lines(axis):
    style = dict(color=RULE, lw=1.0, zorder=1)
    half_length, half_width = LENGTH / 2, WIDTH / 2
    corners = [(-half_length, -half_width), (half_length, -half_width), (half_length, half_width),
               (-half_length, half_width), (-half_length, -half_width)]
    axis.plot(*np.array([screen(x, y) for x, y in corners]).T, **style)
    axis.plot(*np.array([screen(0, -half_width), screen(0, half_width)]).T, **style)
    angles = np.linspace(0, 2 * np.pi, 120)
    axis.plot(*np.array([screen(9.15 * np.cos(a), 9.15 * np.sin(a)) for a in angles]).T, **style)


def clean(axis):
    axis.set_facecolor(SURFACE)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xticks([])
    axis.set_yticks([])


def joints_of(player, sign):
    raw = {name: value['xyz'] for name, value in (player.get('joints') or {}).items() if value}
    if not raw:
        return None
    feet = np.array([player['x'], player['y']]) * sign
    points = {}
    for name, (x, y, z) in raw.items():
        offset = np.array([x, y]) * sign - feet
        points[name] = screen(*(feet + BODY * offset), BODY * z)
    return points


def mix(colour, other, amount):
    a = np.array(matplotlib.colors.to_rgb(colour))
    b = np.array(matplotlib.colors.to_rgb(other))
    return tuple(a + (b - a) * amount)


def bone_colour(a, b, colour):
    """Right leg darker, left leg lighter, so the two legs can be told apart."""
    if a.startswith('r') and b.startswith('r') and ('Knee' in a + b):
        return mix(colour, INK, 0.45)
    if a.startswith('l') and b.startswith('l') and ('Knee' in a + b):
        return mix(colour, SURFACE, 0.5)
    return colour


def draw_player(axis, player, sign, colour, size, pose, dot_if_missing=True):
    xy = np.array([player['x'], player['y']]) * sign
    points = joints_of(player, sign) if pose else None
    if points is None:
        if dot_if_missing:
            axis.scatter(*screen(*xy), s=size, color=colour, zorder=3, linewidth=0)
        return
    for a, b in FULL_BONES:
        if a in points and b in points:
            axis.plot([points[a][0], points[b][0]], [points[a][1], points[b][1]], color=bone_colour(a, b, colour), lw=2.2,
                      solid_capstyle='round', zorder=3)
    if 'nose' in points:
        axis.scatter(*points['nose'], s=size * 0.22, color=colour, zorder=4, linewidth=0)


def main():
    plt.rcParams['font.family'] = 'Helvetica Neue'
    chosen, sign, event, roster = reception()
    f_pass = chosen.f0 + int(round(float(event['duration']) * RATE))
    records = frames(chosen.f0 - BEFORE, f_pass + AFTER)
    team_of = {pid: p['team_id'] for pid, p in roster.items()}
    focal0 = next(p for p in records[BEFORE][PLAYERS] if p[PLAYER_ID] == chosen.player)
    centre = np.array([focal0['x'], focal0['y']]) * sign + np.array([7.0, 4.0])
    end = np.array([float(event['x_end']), float(event['y_end'])])
    target = np.array([float(event['player_targeted_x_reception']), float(event['player_targeted_y_reception'])])
    low, high = screen(*(centre - [HALF_X, HALF_Y])), screen(*(centre + [HALF_X, HALF_Y]))

    figure = plt.figure(figsize=(12.8, 5.0), facecolor=SURFACE)
    panels = [figure.add_axes((0.005, 0.02, 0.49, 0.80)), figure.add_axes((0.505, 0.02, 0.49, 0.80))]
    caption = figure.text(0.99, 0.94, '', ha='right', va=CENTER, color=INK, fontsize=24, fontweight=BOLD)
    for x, title in ((0.01, 'Tracking'), (0.51, 'Pose')):
        figure.text(x, 0.94, title, ha=LEFT, va=CENTER, color=MUTED, fontsize=20)
    at_pass = f_pass - (chosen.f0 - BEFORE)
    sequence = (list(range(at_pass + 1)) + [at_pass] * PAUSE + list(range(at_pass + 1, len(records)))
                + [len(records) - 1] * HOLD)

    def draw(step):
        index = sequence[step]
        record = records[index]
        frame = chosen.f0 - BEFORE + index
        for axis, pose in zip(panels, (False, True)):
            axis.cla()
            clean(axis)
            pitch_lines(axis)
            for player in record[PLAYERS]:
                if player[PLAYER_ID] not in team_of:
                    continue
                mine = team_of[player[PLAYER_ID]] == chosen.team
                if player[PLAYER_ID] == chosen.player:
                    draw_player(axis, player, sign, SERIES, 260, pose)
                    if not pose:
                        ring = screen(player['x'] * sign, player['y'] * sign)
                        axis.scatter(*ring, s=900, facecolor='none', edgecolor=SERIES, linewidth=2.0, zorder=2)
                else:
                    draw_player(axis, player, sign, '#8fb8ea' if mine else INK, 170, pose)
            ball = record['ball_data']
            if ball and ball.get('is_detected') and ball.get('x') is not None:
                axis.scatter(*screen(ball['x'] * sign, ball['y'] * sign, ball.get('z') or 0.0), s=80, color=BALL,
                             edgecolor=INK, linewidth=0.8, zorder=5)
            if frame >= f_pass:
                axis.annotate('', xy=screen(*target), xytext=screen(*end), zorder=6,
                              arrowprops=dict(arrowstyle='-|>', color=SERIES, lw=3.0, mutation_scale=22,
                                              shrinkA=0, shrinkB=10))
            axis.set_xlim(low[0], high[0])
            axis.set_ylim(low[1] - 0.5, high[1] + 3.5)
            axis.set_aspect(1)
        seconds = (frame - chosen.f0) / RATE
        if frame < f_pass:
            caption.set_text(f'{seconds:+.1f} s')
        else:
            caption.set_text('pass' if frame == f_pass else f'{seconds:+.1f} s')
        return []

    animation = FuncAnimation(figure, draw, frames=len(sequence), blit=False)
    animation.save(OUT, writer=PillowWriter(fps=FPS), dpi=100, savefig_kwargs={'facecolor': SURFACE})
    plt.close(figure)
    print('clip written', OUT.name, len(sequence), 'frames; pass', f_pass - chosen.f0, 'frames after touch')


if __name__ == '__main__':
    main()
