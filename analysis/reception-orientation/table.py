"""Shared loader for the reception table."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TEXT = ['exclusion', 'phase', 'provider_direction', 'end_type', 'event_id']


def load():
    table = pd.read_csv(HERE / 'cache' / 'receptions.csv', dtype={name: str for name in TEXT})
    table[TEXT] = table[TEXT].fillna('')
    table['match'] = table['match'].astype(str)
    return table
