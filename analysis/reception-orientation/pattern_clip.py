"""Exploratory, added 2026-12-18 for the three-minute talk: three movement groups side by side as one video.

Each panel replays the first saved representative of its group (public/data/recorded-patterns.json): recorded pose,
pelvis-centred and torso-normalised, mirrored to the saved canonical side, from 1 s before to 2 s after the reception (the analysis anchor, not a verified ball contact).
The tracked ball uses the same per-frame pelvis origin, rotation, scale and mirror as the body (saved in the same file); it is
interpolated only between two detected samples, and an arrow at the panel edge points to it when it is out of view.
The share under each body is the group's forward-pass share from groups.json (receptions joined after the lock).
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'figures' / 'pattern-clip-en.mp4'
SURFACE, INK, MUTED, SERIES, BALL = '#fcfcfb', '#0b0b0b', '#52514e', '#2a78d6', '#e8a400'
XLIM, YLIM = (-1.0, 1.0), (-1.25, 0.95)
POINTS_PER_UNIT = 0.30 * 12.8 * 72 / (XLIM[1] - XLIM[0])
CENTER, BOLD = 'center', 'bold'
CHOSEN = (('Continuous turn', 2), ('Quick large turn', 3), ('Delayed turn', 5))
BONES = ((0, 1), (1, 2), (1, 3), (2, 4), (4, 6), (3, 5), (5, 7), (1, 8), (1, 9), (8, 9), (8, 10), (10, 12), (9, 11),
         (11, 13))
LEFT_LEG, RIGHT_LEG = {(8, 10), (10, 12)}, {(9, 11), (11, 13)}  # left lighter, right darker, as in progression_clip
FPS = 25
SPEED = 0.6
HOLD = 25
AZIMUTH, TILT = np.radians(-30.0), 0.35


def project(point):
    x, y, z = point
    return np.array([x * np.cos(AZIMUTH) - y * np.sin(AZIMUTH), z + TILT * (x * np.sin(AZIMUTH) + y * np.cos(AZIMUTH))])


def mix(colour, other, amount):
    a, b = (np.array(matplotlib.colors.to_rgb(c)) for c in (colour, other))
    return tuple(a + (b - a) * amount)


def interpolate(times, poses, t):
    i = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2))
    w = (t - times[i]) / (times[i + 1] - times[i])
    return poses[i] * (1 - w) + poses[i + 1] * w


def ball_at(times, balls, t):
    i = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2))
    if balls[i] is None or balls[i + 1] is None:
        return None
    w = (t - times[i]) / (times[i + 1] - times[i])
    return np.array(balls[i]) * (1 - w) + np.array(balls[i + 1]) * w


def edge_point(point, centre=(0.0, -0.15), margin=0.08):
    """Where the line from the panel centre to an out-of-view point leaves the panel, or None if it is in view."""
    low = np.array([XLIM[0], YLIM[0]]) + margin
    high = np.array([XLIM[1], YLIM[1]]) - margin
    if np.all(point >= low) and np.all(point <= high):
        return None
    direction = point - centre
    scale = min(((high if d > 0 else low)[k] - centre[k]) / d for k, d in enumerate(direction) if d != 0)
    return np.array(centre) + direction * scale, direction / np.linalg.norm(direction)


def draw_ball(axis, ball, floor, radius):
    flat = project(ball)
    outside = edge_point(flat)
    if outside is None:
        shadow = project((ball[0], ball[1], floor))
        axis.scatter(*shadow, s=(1.4 * radius * POINTS_PER_UNIT) ** 2, color='#d6d5cf', zorder=1, linewidth=0)
        axis.scatter(*flat, s=(2 * radius * POINTS_PER_UNIT) ** 2, color=BALL, zorder=4, linewidth=0)
        return
    tip, direction = outside
    axis.annotate('', xy=tip, xytext=tip - 0.16 * direction,
                  arrowprops={'arrowstyle': '-|>', 'color': BALL, 'lw': 3, 'mutation_scale': 22}, zorder=4)


def main():
    plt.rcParams['font.family'] = 'Helvetica Neue'
    data = json.loads((ROOT / 'public/data/recorded-patterns.json').read_text())
    shares = {g['name']: (g['forward'], g['n']) for g in json.loads((HERE / 'groups.json').read_text())['groups']}
    groups = {g['group']: g for g in data['roles']['receiver']['groups']}
    times = np.array(data['times'])
    panels = []
    for name, index in CHOSEN:
        event = data['events'][groups[index]['examples'][0]]
        panels.append((name, np.array(event['pose'], dtype=float), shares[name], event['balls'], event['ballRadius']))

    figure = plt.figure(figsize=(12.8, 5.6), facecolor=SURFACE)
    axes = [figure.add_axes((0.02 + k * 0.33, 0.24, 0.30, 0.68)) for k in range(3)]
    clock = figure.text(0.98, 0.94, '', ha='right', va=CENTER, color=INK, fontsize=22, fontweight=BOLD)
    for k, (name, _, (forward, n), _, _) in enumerate(panels):
        x = 0.17 + k * 0.33
        figure.text(x, 0.15, name, ha=CENTER, va=CENTER, color=INK, fontsize=22, fontweight=BOLD)
        figure.text(x, 0.06, f'{100 * forward / n:.0f}% forward pass', ha=CENTER, va=CENTER, color=SERIES, fontsize=20,
                    fontweight=BOLD)
    steps = np.arange(times[0], times[-1] + 1e-9, SPEED / FPS)
    sequence = list(steps) + [steps[-1]] * HOLD

    def draw(frame):
        t = sequence[frame]
        for axis, (_, poses, _, balls, radius) in zip(axes, panels):
            axis.cla()
            axis.set_facecolor(SURFACE)
            axis.axis('off')
            pose = interpolate(times, poses, t)
            flat = np.array([project(p) for p in pose])
            floor = poses[:, 12:14, 2].min()
            ground = np.array([project((x, y, floor)) for x, y in ((-0.8, -0.8), (0.8, -0.8), (0.8, 0.8), (-0.8, 0.8))])
            axis.fill(ground[:, 0], ground[:, 1], color='#efeee9', zorder=0, linewidth=0)
            for a, b in BONES:
                colour = mix(INK, SURFACE, 0.55) if (a, b) in LEFT_LEG else INK
                colour = mix(SERIES, INK, 0.45) if (a, b) in RIGHT_LEG else colour
                axis.plot(flat[[a, b], 0], flat[[a, b], 1], color=colour, lw=4.0, solid_capstyle='round', zorder=2)
            axis.scatter(flat[:, 0], flat[:, 1], s=34, color=SERIES, zorder=3, linewidth=0)
            axis.scatter(*flat[0], s=150, color=SERIES, zorder=3, linewidth=0)
            ball = ball_at(times, balls, t)
            if ball is not None:
                draw_ball(axis, ball, floor, radius)
            axis.set_xlim(*XLIM)
            axis.set_ylim(*YLIM)
            axis.set_aspect(1)
        clock.set_text('reception' if abs(t) < SPEED / FPS / 2 else f'{t:+.1f} s')
        return []

    animation = FuncAnimation(figure, draw, frames=len(sequence), blit=False)
    animation.save(OUT, writer=FFMpegWriter(fps=FPS, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '20']),
                   dpi=100, savefig_kwargs={'facecolor': SURFACE})
    plt.close(figure)
    print('written', OUT.name, len(sequence), 'frames', [p[0] for p in panels])


if __name__ == '__main__':
    main()
