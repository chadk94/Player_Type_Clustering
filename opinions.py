"""Public slate and roster only. Research notes stay in the browser."""
from functools import lru_cache
from pathlib import Path

import streamlit as st

from sportsbook_lines import SPORTSBOOK_PLAYER_ALIASES
from live_projections import name_key


def slate_players(roster, schedule):
    if schedule is None or schedule.empty:
        return []
    games = {int(r.TEAM_ID): (r.Opponent, r.Venue) for r in schedule.itertuples()}
    players = []
    for row in roster.itertuples():
        if int(row.TEAM_ID) not in games:
            continue
        opponent, venue = games[int(row.TEAM_ID)]
        team = row.TEAM_ABBREVIATION
        game = f'{opponent} @ {team}' if venue == 'home' else f'{team} @ {opponent}'
        aliases = [key for key, value in SPORTSBOOK_PLAYER_ALIASES.items()
                   if value == name_key(row.PLAYER_NAME)]
        players.append(dict(id=int(row.PLAYER_ID), name=row.PLAYER_NAME,
                            aliases=aliases, team=team, game=game))
    return sorted(players, key=lambda p: p['name'])


@lru_cache(maxsize=1)
def _component(runtime):
    path = Path(__file__)
    return st.components.v2.component('player_opinions_v1',
        html=path.with_suffix('.html').read_text(), css=path.with_suffix('.css').read_text(),
        js='\n'.join(path.with_name(f).read_text() for f in
                     ('opinion_storage.mjs', 'opinion_import.mjs', 'opinions.mjs')))


def render_opinions(day, roster, schedule):
    _component(st.runtime.get_instance())(
        data=dict(day=day.isoformat(), players=slate_players(roster, schedule)),
        key='opinions_' + day.isoformat())
