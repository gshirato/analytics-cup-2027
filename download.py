"""Download the SkillCorner open data used here. No credentials are needed.

By default: match.json and Dynamic Events of the 20 A-League matches (about 90 MB), used by the overview.
With --pose: also the event files and body-pose archives of the two pose matches (about 1.3 GB),
used to rebuild the pose feature tables and the clips.
"""
import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'raw'
COMMIT = '4340d274572876239c154c90bc507a9b3250a656'
OPEN_DATA = f'https://raw.githubusercontent.com/SkillCorner/opendata/{COMMIT}/data/matches'
POSE = 'https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw'
MATCHES = ('1874553', '1886347', '1899585', '1925299', '1927964', '1953632', '1959846', '1986691', '1996435',
           '1996436', '2006229', '2006363', '2007448', '2007721', '2010085', '2011166', '2013725', '2015213',
           '2016236', '2017461')
POSE_MATCHES = ('1925299', '1996435')
KINDS = ('match.json', 'dynamic_events.csv')
# The pose analyses read these two matches' files from raw/; the first match keeps unprefixed names.
POSE_NAMES = {'1925299': ('match.json', 'dynamic_events.csv'),
              '1996435': ('1996435_match.json', '1996435_dynamic_events.csv')}


def fetch(url, path):
    if path.exists():
        print('have', path.relative_to(ROOT), flush=True)
        return
    print('downloading', url, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    urllib.request.urlretrieve(url, part)
    part.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pose', action='store_true', help='also fetch the two body-pose archives (1.3 GB)')
    pose = parser.parse_args().pose
    for match in MATCHES:
        for kind in KINDS:
            fetch(f'{OPEN_DATA}/{match}/{match}_{kind}', RAW / 'events' / match / f'{match}_{kind}')
    if not pose:
        return
    for match in POSE_MATCHES:
        for kind, name in zip(KINDS, POSE_NAMES[match]):
            fetch(f'{OPEN_DATA}/{match}/{match}_{kind}', RAW / name)
        fetch(f'{POSE}/{match}.jsonl.zip', RAW / f'{match}.jsonl.zip')


if __name__ == '__main__':
    main()
