"""Passes and pass receptions from the Dynamic Events of every downloaded A-League match."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / 'raw' / 'events'
FORWARD_DEGREES = 45.0
LINES = ('first_line_break', 'second_last_line_break', 'last_line_break')
PASS, LOSS, RECEPTION, SUCCESSFUL = 'pass', 'possession_loss', 'pass_reception', 'successful'
POSITION_GROUPS = {
    'GK': ('GK',), 'CB': ('CB', 'LCB', 'RCB'), 'FB': ('LB', 'RB', 'LWB', 'RWB'), 'DM': ('DM', 'LDM', 'RDM'),
    'WM': ('LM', 'RM'), 'W': ('LW', 'RW'), 'AM': ('AM',), 'CF': ('CF', 'LF', 'RF'),
}
COLUMNS = [
    'match_id', 'event_id', 'event_type', 'player_id', 'player_position', 'minute_start', 'duration',
    'start_type', 'end_type', 'x_start', 'y_start', 'third_start', 'x_end', 'y_end', 'third_end',
    'player_targeted_x_pass', 'player_targeted_y_pass', 'player_targeted_x_reception',
    'player_targeted_y_reception', 'pass_outcome', 'lead_to_shot', 'overall_pressure_start',
    'pass_direction_received', *LINES,
]


def pass_angle(x, y, target_x, target_y):
    """Unsigned angle in degrees between the pass and the attack direction (+x)."""
    return np.degrees(np.arctan2(np.abs(target_y - y), target_x - x))


def possessions():
    """Every player possession; event coordinates already have the team in possession attacking +x."""
    files = sorted(RAW.glob('*/*_dynamic_events.csv'))
    if not files:
        raise FileNotFoundError(f'No Dynamic Events under {RAW}')
    frames = [pd.read_csv(path, usecols=COLUMNS, low_memory=False) for path in files]
    table = pd.concat(frames, ignore_index=True)
    table = table[table.event_type == 'player_possession'].reset_index(drop=True)
    table['angle'] = pass_angle(table.x_end, table.y_end, table.player_targeted_x_pass,
                                table.player_targeted_y_pass)
    is_pass = table.end_type == PASS
    table['forward'] = is_pass & (table.angle <= FORWARD_DEGREES)
    table['completed'] = is_pass & (table.pass_outcome == SUCCESSFUL)
    crossed = np.zeros(len(table), dtype=bool)
    for name in LINES:
        crossed |= table[name].fillna(False).astype(bool).to_numpy()
    table['line_break'] = crossed & table.completed
    table['shot'] = table.lead_to_shot.astype(bool)
    lookup = {raw: group for group, members in POSITION_GROUPS.items() for raw in members}
    table['position'] = table.player_position.map(lookup)
    if table.position.isna().any():
        raise ValueError('Unmapped player position')
    return table


def passes(table):
    return table[table.end_type == PASS].reset_index(drop=True)


def receptions(table):
    """Possessions that began with a pass reception and ended in a pass or a loss (PROTOCOL.md population)."""
    kept = (table.start_type == RECEPTION) & table.end_type.isin([PASS, LOSS])
    return table[kept].reset_index(drop=True)
