"""A sortable player grid with local minutes comparisons for Team Projections."""
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st

from edge_rating_table import minutes_source_detail
from player_navigation import queue_player_selection


def player_table_payload(rows, columns):
    # Keep each source with its original, game-specific projection, even for
    # saved pregame snapshots. A player may appear in more than one game.
    fields = ['FG3M' if name == '3PM' else name for name in columns]
    result = []
    for row in rows.to_dict('records'):
        values = [row.get(field) for field in fields]
        # Use the same rounding as the tooltip, including quarter-minute blends.
        minutes = row.get('Projected minutes')
        result.append(dict(values=[None if pd.isna(v) else v for v in values],
                           minutesLabel=f'{minutes:.1f}' if pd.notna(minutes) else '—',
                           minutesDetail=minutes_source_detail(row, include_gap=True)))
    return dict(columns=columns, rows=result)


@lru_cache(maxsize=1)
def _component(runtime):
    return st.components.v2.component('team_player_minutes', html='<section></section>',
        css=Path(__file__).with_suffix('.css').read_text(),
        js=Path(__file__).with_suffix('.mjs').read_text())


def render_player_grid(rows, columns, game, book, widget_key):
    key = widget_key + '_minutes'
    _component(st.runtime.get_instance())(data=player_table_payload(rows, columns), key=key,
        on_selection_change=lambda: queue_player_selection(key, rows, game, book))
