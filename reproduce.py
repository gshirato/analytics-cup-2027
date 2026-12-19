"""Rerun the analyses behind the talk: tests, numbers and figures.

Needs the 20 matches' event files from `download.py`. The pose analyses start from the committed feature
tables. With --full it first rebuilds those tables from the body-pose archives fetched by
`download.py --pose`, then redraws the report figures and the clips (needs unzip and ffmpeg).
"""
import argparse
import subprocess
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parent / 'analysis'
OVERVIEW, FACING, STANCE = ANALYSIS / 'pass-overview', ANALYSIS / 'reception-orientation', ANALYSIS / 'squaring-up'
MATCHES = ('1925299', '1996435')
TESTS = ('-m', 'unittest', 'discover', '-p', 'test_*.py')
EXTRACT = [(FACING, 'reception_frames.py', match) for match in MATCHES] + [(FACING, 'features.py')] \
    + [(STANCE, 'possession_frames.py', match) for match in MATCHES] + [(STANCE, 'stance.py')]
ANALYSE = [(OVERVIEW, *TESTS), (OVERVIEW, 'overview.py'), (OVERVIEW, 'final_figures.py'),
           (FACING, *TESTS), (FACING, 'audit.py'), (FACING, 'model.py'), (FACING, 'groups.py'),
           (FACING, 'figures.py'), (FACING, 'source_facing.py'), (FACING, 'coordinated.py'), (FACING, 'group_effects.py'),
           (STANCE, *TESTS), (STANCE, 'counts.py'), (STANCE, 'compare.py'), (STANCE, 'stance_figures.py')]
REPORT = [(FACING, 'facing_noise.py'), (FACING, 'example_frames.py'), (FACING, 'report_figures.py'),
          (FACING, 'report.py'), (FACING, 'progression_clip.py'), (FACING, 'pattern_clip.py'),
          (FACING, 'group_scenes_clip.py')]


def run(folder, *arguments):
    print('>', folder.name, *arguments, flush=True)
    subprocess.run([sys.executable, *arguments], cwd=folder, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--full', action='store_true', help='rebuild from the body-pose archives first')
    full = parser.parse_args().full
    for step in (EXTRACT if full else []) + ANALYSE + (REPORT if full else []):
        run(*step)
    print('done')


if __name__ == '__main__':
    main()
