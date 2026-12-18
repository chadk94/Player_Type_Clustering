"""Public slate and roster only. Research notes stay in the browser."""
from functools import lru_cache
from hashlib import sha256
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
def _component(runtime, html, css, js):
    # A running dashboard can pick up new controls without a server restart.
    version = sha256('\0'.join((html, css, js)).encode()).hexdigest()[:12]
    return st.components.v2.component(f'player_opinions_{version}', html=html, css=css, js=js)


def render_opinions(day, roster, schedule):
    path = Path(__file__)
    js = '\n'.join(path.with_name(f).read_text() for f in
                   ('opinion_storage.mjs', 'opinion_import.mjs', 'opinion_timeline.mjs', 'opinions.mjs'))
    _component(st.runtime.get_instance(), path.with_suffix('.html').read_text(),
               path.with_suffix('.css').read_text(), js)(
        data=dict(day=day.isoformat(), players=slate_players(roster, schedule)),
        key='opinions_' + day.isoformat())
