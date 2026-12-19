"""Exploratory, added 2026-12-18 for the three-minute talk: three similar match scenes, three movement groups.

Pool: receptions with a saved movement group that were not one-touch and ended in a completed pass 0.5-2.5 s
after the reception. Each triple (one Continuous turn, one Quick large turn, one Delayed turn) is scored by the
standardised distances between its members on position (x, |y|), distance to the nearest opponent, direction of
the incoming pass and body facing before the reception; the outcome is not used. The closest triple had all
three receivers already facing the opponent goal, so there was little turn to compare; the clip shows the
second closest: wide, side-on, nearest opponent 6-9 m away. Its delayed turn passed forward to where the teammate
was received (29 degrees) but not to where the teammate stood when the pass was played (66 degrees), so it looked
forward on screen; SCENES keeps the other two and takes the delayed turn closest to them among those whose pass was
at least 60 degrees from the attack by both measures (1996435 8_332, a pass back from near halfway, nearest
opponent 4.6 m). The similarity uses |y|, so scenes on the other wing are mirrored onto the same touchline (their
left and right legs swap shades).

Each panel shows the players' pose (bodies drawn at 2.5 times their size about the feet, the receiver at 3.75
times), attack to the right,
from 1 s before the reception until 0.6 s after the last of the three passes, at half speed, all three aligned
on the reception. The pass arrow points where the analysis measures it: from the passer to where the targeted
teammate stood when the pass was played (table.py). It is blue for a forward pass (within 45 degrees of the attack),
grey otherwise, and the label gives the angle. A teammate running onto the pass can receive further forward than
the arrow shows; that run is not counted.
"""
import csv
import gzip
import json
import pickle
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402

from features import attack_sign  # noqa: E402
from groups import NAMES  # noqa: E402
from progression_clip import (BALL, INK, MUTED, PLAYER_ID, PLAYERS, SERIES, SURFACE, clean,  # noqa: E402
                              draw_player, pitch_lines, screen)
from reception_frames import FILES, FRAME, ROOT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures' / 'group-scenes-en.mp4'
SCENES = (('1925299', '8_193', 2), ('1996435', '8_297', 3), ('1996435', '8_332', 5))
RATE = 25
BEFORE = RATE                  # 1 s before the reception
AFTER_PASS = 15                # 0.6 s after the last pass
FPS = 12.5                     # half speed
HOLD = 25                      # last frame held for 2 s
HALF_X, HALF_Y = 11.0, 11.0
AHEAD = np.array([5.0, 0.0])   # window centre ahead of the receiver
FORWARD_WITHIN = 45.0
TEAMMATE, OTHER = '#8fb8ea', '#a9a8a3'
RECEIVER_SCALE = 1.5           # receiver drawn 1.5 times larger than the others
JOINTS, XYZ = 'joints', 'xyz'
CENTER, LEFT, RIGHT, BOLD = 'center', 'left', 'right', 'bold'


@dataclass
class Scene:
    match: str
    group: int
    chosen: object
    sign: float
    teams: dict
    pass_frame: int
    start: np.ndarray
    teammate: np.ndarray
    angle: float
    flip: float
    records: dict = field(default_factory=dict)
    centre: np.ndarray = None

    @property
    def forward(self):
        return self.angle <= FORWARD_WITHIN


def scene(match, event_id, group):
    with gzip.open(HERE / 'cache' / f'frames-{match}.pkl.gz', 'rb') as handle:
        extraction = pickle.load(handle)
    chosen = next(r for r in extraction.receptions if r.event_id == event_id)
    sign = attack_sign(extraction.home_team, extraction.home_team_side, chosen.team, chosen.period)
    with open(ROOT / FILES[match][1], newline='') as handle:
        event = next(row for row in csv.DictReader(handle)
                     if row['event_type'] == 'player_possession' and row['event_id'] == event_id)
    roster = json.loads((ROOT / FILES[match][0]).read_text())['players']
    teams = {p['id']: p['team_id'] for p in roster}
    pass_frame = chosen.f0 + int(round(float(event['duration']) * RATE))
    flip = -1.0 if float(event['y_start']) > 0 else 1.0   # event coordinates already attack +x
    mirror = np.array([1.0, flip])
    start = np.array([float(event['x_end']), float(event['y_end'])]) * mirror
    # As in the analysis (table.py): towards where the targeted teammate stood when the pass was played.
    teammate = np.array([float(event['player_targeted_x_pass']), float(event['player_targeted_y_pass'])]) * mirror
    aimed = teammate - start
    angle = float(np.degrees(np.arctan2(abs(aimed[1]), aimed[0])))
    return Scene(match, group, chosen, sign, teams, pass_frame, start, teammate, angle, flip)


def oriented(player, sign, flip, enlarge=1.0):
    """The player in attack-right coordinates, mirrored by flip, with the body enlarged about the feet."""
    factor = np.array([sign, sign * flip])
    feet = np.array([player['x'], player['y']]) * factor
    joints = {}
    for name, value in (player.get(JOINTS) or {}).items():
        if not value:
            continue
        x, y, z = value[XYZ]
        xy = feet + enlarge * (np.array([x, y]) * factor - feet)
        joints[name] = {XYZ: (xy[0], xy[1], enlarge * z)}
    return {**player, 'x': feet[0], 'y': feet[1], JOINTS: joints}


def frames(match, ranges):
    """Pose frames of one match for every (first, last) range, read in one pass over the archive."""
    wanted = {f for first, last in ranges for f in range(first, last + 1)}
    archive = ROOT / 'raw' / f'{match}.jsonl.zip'
    process = subprocess.Popen(['unzip', '-p', str(archive), f'{match}.jsonl'], stdout=subprocess.PIPE)
    found = {}
    for line in process.stdout:
        hit = FRAME.match(line)
        if not hit:
            continue
        number = int(hit.group(1))
        if number > max(wanted):
            break
        if number in wanted:
            found[number] = json.loads(line)
    process.kill()
    process.wait()
    missing = sorted(wanted - set(found))
    if missing:
        raise ValueError(f'Missing pose frames in {match}: {missing[:5]}')
    return found


def main():
    plt.rcParams['font.family'] = 'Helvetica Neue'
    scenes = [scene(match, event_id, group) for match, event_id, group in SCENES]
    length = BEFORE + max(s.pass_frame - s.chosen.f0 for s in scenes) + AFTER_PASS
    by_match = {}
    for s in scenes:
        first = s.chosen.f0 - BEFORE
        by_match.setdefault(s.match, []).append((first, first + length))
    loaded = {match: frames(match, ranges) for match, ranges in by_match.items()}
    for s in scenes:
        s.records = loaded[s.match]
        focal = next(p for p in s.records[s.chosen.f0][PLAYERS] if p[PLAYER_ID] == s.chosen.player)
        s.centre = np.array([focal['x'], focal['y'] * s.flip]) * s.sign + AHEAD

    figure = plt.figure(figsize=(12.8, 5.4), facecolor=SURFACE)
    width = 0.325
    panels = [figure.add_axes((0.01 + k * (width + 0.005), 0.03, width, 0.74)) for k in range(3)]
    clock = figure.text(0.99, 0.93, '', ha=RIGHT, va=CENTER, color=INK, fontsize=22, fontweight=BOLD)
    for k, s in enumerate(scenes):
        figure.text(0.015 + k * (width + 0.005), 0.86, NAMES[s.group], ha=LEFT, va=CENTER, color=INK,
                    fontsize=20, fontweight=BOLD)
    outcomes = [figure.text(0.015 + k * (width + 0.005), 0.80, '', ha=LEFT, va=CENTER, fontsize=17,
                            fontweight=BOLD) for k in range(3)]
    steps = list(range(length + 1)) + [length] * HOLD

    def draw(step):
        offset = steps[step]
        for axis, s, outcome in zip(panels, scenes, outcomes):
            frame = s.chosen.f0 - BEFORE + offset
            record, sign = s.records[frame], s.sign
            axis.cla()
            clean(axis)
            pitch_lines(axis)
            for player in record[PLAYERS]:
                team = s.teams.get(player[PLAYER_ID])
                if team is None:
                    continue
                if player[PLAYER_ID] == s.chosen.player:
                    draw_player(axis, oriented(player, sign, s.flip, RECEIVER_SCALE), 1.0, SERIES, 260, True, False)
                else:
                    draw_player(axis, oriented(player, sign, s.flip), 1.0, TEAMMATE if team == s.chosen.team else INK,
                                150, True, False)
            ball = record['ball_data']
            if ball and ball.get('is_detected') and ball.get('x') is not None:
                axis.scatter(*screen(ball['x'] * sign, ball['y'] * sign * s.flip, ball.get('z') or 0.0), s=70, color=BALL,
                             edgecolor=INK, linewidth=0.8, zorder=5)
            colour = SERIES if s.forward else OTHER
            if frame >= s.pass_frame:
                arrow = axis.annotate('', xy=screen(*s.teammate), xytext=screen(*s.start), zorder=6, annotation_clip=False,
                                      arrowprops=dict(arrowstyle='-|>', color=colour, lw=3.0, mutation_scale=20,
                                                      shrinkA=0, shrinkB=8))
                arrow.arrow_patch.set_clip_on(True)
                arrow.arrow_patch.set_clip_box(axis.bbox)
                outcome.set_text(f"{'forward pass' if s.forward else 'pass, not forward'}, {s.angle:.0f}°")
                outcome.set_color(SERIES if s.forward else MUTED)
            else:
                outcome.set_text('')
            low, high = screen(*(s.centre - [HALF_X, HALF_Y])), screen(*(s.centre + [HALF_X, HALF_Y]))
            axis.set_xlim(low[0], high[0])
            axis.set_ylim(low[1] - 0.5, high[1] + 3.5)
            axis.set_aspect(1)
        seconds = (offset - BEFORE) / RATE
        clock.set_text('reception' if offset == BEFORE else f'{seconds:+.1f} s')
        return []

    animation = FuncAnimation(figure, draw, frames=len(steps), blit=False)
    animation.save(OUT, writer=FFMpegWriter(fps=FPS, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '20']),
                   dpi=100, savefig_kwargs={'facecolor': SURFACE})
    plt.close(figure)
    print('written', OUT.name, len(steps), 'frames', [(s.match, s.chosen.event_id, NAMES[s.group],
                                                       s.forward) for s in scenes])


if __name__ == '__main__':
    main()
