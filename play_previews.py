"""On-demand, game-level lookup for saved plays. Never submit a pick or fetch new odds."""
from datetime import date
from functools import lru_cache
from pathlib import Path
import re

import pandas as pd
import requests
import streamlit as st

from edge_rating_table import player_projection_cards
from import_minutes import TEAM_IDS
from saved_sportsbook_lines import cached_feed
from sportsbook_edges import scheduled_book_games
from sportsbook_lines import BOOKS, OddsFeedError


def preview_game(query, api_key, schedule_on, project, adjust, *, now, starters=None):
    day = date.fromisoformat(query['day'])
    event_id, book = query['event'], BOOKS[query['book']]
    if (not re.fullmatch('[a-zA-Z0-9_-]{1,120}', event_id)
            or not 0 <= (day - now.tz_convert('America/Denver').date()).days <= 2):
        return {}
    params = dict(bookmakers=book, markets='spreads,totals', oddsFormat='american')
    # Use the same game/book order as Sportsbook Edges, with no new paid reads.
    path = f'/events/{event_id}/odds'
    lines = cached_feed(path, api_key, max_age_seconds=3600, **params) if api_key else None
    if api_key and lines is None:
        slate = cached_feed('/odds', api_key, **params) or []
        lines = next((e for e in slate if e['id'] == event_id), None)
    if api_key and lines is None:
        lines = cached_feed(path, api_key, **params)
    events = [lines] if lines else (api_key and cached_feed('/events', api_key)) or []
    schedule = schedule_on(day)
    games = scheduled_book_games(events, schedule, now=now)
    game = next((g for g in games if g['id'] == event_id and
                 f"{g['Away']} @ {g['Home']}" == query['game'] and
                 g['GameTimeUTC'].tz_convert('America/Denver').date() == day), None)
    # A cold dashboard can have no saved odds yet. Only use an unambiguous,
    # still-scheduled matchup, with no prices or totals borrowed from another event.
    # A saved event list can belong entirely to yesterday. Don't let an
    # unrelated slate suppress today's matchup-only view.
    if game is None and not lines and not schedule.empty and not any(
            e['id']==event_id for e in events) and not any(
            f"{g['Away']} @ {g['Home']}" == query['game'] for g in games):
        away, home = query['game'].split(' @ ')
        if away not in TEAM_IDS or home not in TEAM_IDS or away == home:
            return {}
        starts = [pd.Timestamp(r.GameTimeUTC) for r in schedule.itertuples()
                  if r.TEAM_ID == TEAM_IDS[home] and r.Opponent == away and r.Venue == 'home'
                  and str(r.GameStatus).strip().lower() == 'scheduled']
        if (len(starts) == 1 and starts[0].tzinfo and starts[0] > now
                and starts[0].tz_convert('America/Denver').date() == day):
            game = dict(Away=away, Home=home, GameTimeUTC=starts[0])
    if game is None:
        return {}
    _, before = project(game['Away'], game['Home'], game['GameTimeUTC'])
    event = {**game, 'commence_time': game['GameTimeUTC'].isoformat()}
    final = before
    if lines:
        try:
            final = adjust(before, event, book, lines)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, OddsFeedError):
            # A missing spread or team rate cannot erase the player projection.
            final = before
    groups = starters(game) if starters else {}
    cards = {}
    unique = final[~final['PLAYER_ID'].duplicated(keep=False)]
    for identity, card in player_projection_cards(unique).items():
        if len(identity)==4 and identity[0]!=event_id:
            continue
        pid, team, opp = identity[-3:]
        if {team,opp} != {game['Away'],game['Home']}:
            continue
        card.pop('minutesDetail', None)
        if team in groups:
            source, ids = groups[team]
            card['lineup'] = ('Starter' if pid in ids else 'Bench') + ' · ' + source
        card['basis'] = 'Current projection' if 'Game lines source' in final else 'Matchup only · no team totals'
        cards[str(int(pid))] = card
    return cards


@lru_cache(maxsize=1)
def _bridge(runtime):
    return st.components.v2.component('saved_play_previews_v2',
        js=Path(__file__).with_suffix('.mjs').read_text())


@st.fragment
def render_previews(fetch, revision):
    # Only this small component reruns on a hover. The send queue stays mounted.
    key = 'play_preview_lookup'
    def requested():
        q = st.session_state.get(key, {}).get('query')
        if not isinstance(q, dict) or q.get('revision') != revision:
            return
        try:
            cards = fetch(q, pd.Timestamp.now(tz='UTC'))
            issue = None if cards else 'No matching upcoming game on this slate.'
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, OddsFeedError, requests.RequestException):
            cards = {}
            issue = 'Current game data unavailable. Check the schedule and approved rotation.'
        st.session_state[key+'_reply'] = dict(revision=revision, nonce=q.get('nonce'), cards=cards, issue=issue)
    reply = st.session_state.get(key+'_reply', {})
    _bridge(st.runtime.get_instance())(key=key,height=0,on_query_change=requested,
        data=dict(revision=revision,reply=reply if reply.get('revision')==revision else None))
