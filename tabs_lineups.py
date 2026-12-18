"""Read-only starter designations. The signed minutes bundle is never rewritten."""
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st

from import_minutes import TEAM_IDS
from live_projections import name_key
from sportsbook_injuries import _approved_records
from tabs_minutes import ALIASES


@lru_cache(maxsize=1)
def _reader(runtime):
    return st.components.v2.component('tabs_starting_fives_v2',
        js=Path(__file__).with_suffix('.mjs').read_text())


def browser_lineups():
    if st.session_state.get('tabs_minutes_mode') != 'Browser connection':
        return []
    result = _reader(st.runtime.get_instance())(
        key='tabs_starters', height=0, on_lineups_change=lambda: None,
        data={'previous': st.session_state.get('tabs_starters', {}).get('lineups') or []})
    return result.lineups or []


def match_lineups(cards, bundle, roster, today):
    """Match an entire team or none. A player's absence never implies someone else starts."""
    if not isinstance(cards, list) or len(cards) > 30 or not bundle or not cards:
        return {}
    aliases = {}
    for row in roster.itertuples():
        aliases[int(row.PLAYER_ID)] = {name_key(n) for n in
            (row.PLAYER_NAME, getattr(row,'WorkbookPlayerName',None)) if pd.notna(n)}
    matches = {}
    for rec in bundle.get('approvals', []):
        if rec['game_date'] != today or rec.get('starters_confirmed') or rec.get('conditional_result'):
            continue
        team = rec['team']
        group = [c for c in cards if isinstance(c,dict) and c.get('day')==today
                 and c.get('team')==team and isinstance(c.get('opponent'),str)
                 and TEAM_IDS.get(c['opponent'])==rec['opponent_id']
                 and c.get('status') in ('confirmed','projected')]
        candidates = [c for c in group if c['status']=='confirmed'] or group
        if len(candidates) != 1:
            continue
        card = candidates[0]
        names = card.get('names')
        if not isinstance(names,list) or len(names)!=5 or not all(
                isinstance(n,str) and 0<len(n)<=80 and name_key(n) for n in names):
            continue
        lookup = {}
        for p in rec['players']:
            pid = p['player_id']
            for key in aliases.get(pid,set()) | {name_key(p['player_name'])}:
                lookup.setdefault(key,set()).add(pid)
        ids = [lookup.get(ALIASES.get((team,name_key(n)),name_key(n)),set()) for n in names]
        if any(len(group)!=1 for group in ids):
            continue
        chosen = set.union(*ids)
        available = {p['player_id'] for p in rec['players'] if p['minutes']>0
                     and p.get('injury_status') not in ('Out','Doubtful')}
        if len(chosen)==5 and chosen <= available:
            matches[rec['game_key'],team] = (card['status'], chosen)
    return matches


def starting_fives(game, bundle, matches):
    groups = {}
    for team, rec in _approved_records(game,bundle).items():
        source = 'Confirmed' if rec.get('starters_confirmed') else 'Approved rotation'
        ids = {p['player_id'] for p in rec['players'] if p['starter']}
        hit = matches.get((rec['game_key'],team))
        if rec.get('conditional_result'):
            source = 'Approved ' + rec['conditional_result']['side']
        elif hit:
            status, ids = hit
            source = 'TabsNBA ' + status
        groups[team] = (source, ids)
    return groups


def show_starters(ui, games, bundle, matches, now):
    rows = []
    for game in games:
        if game['GameTimeUTC'] <= now:
            continue
        groups = starting_fives(game,bundle,matches)
        for team, rec in _approved_records(game,bundle).items():
            source, ids = groups[team]
            rows.append(dict(Team=team, Source=source, Starters=' · '.join(
                p['player_name'] for p in rec['players'] if p['player_id'] in ids)))
    if rows:
        count = sum(r['Source'].startswith('TabsNBA') for r in rows)
        with ui.expander(f'Starting lineups · TabsNBA {count}/{len(rows)} teams'):
            ui.caption('Lineup checks use the five starters below. Approved minutes stay unchanged.')
            if count < len(rows):
                ui.caption('Teams without five matching TabsNBA starters use the approved rotation. '
                           'Live lineups require the Chrome connector v0.5.5 or later.')
            ui.dataframe(pd.DataFrame(rows).sort_values('Team'), hide_index=True, width='stretch')
