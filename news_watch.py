"""Supply game-scoped availability to the private, browser-only watch ledger."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st

from sportsbook_injuries import ET, STATUSES, compact
from tabs_news import MAX_AGE, recent_news

ROOT = Path(__file__).parent


def watch_games(games, roster_on, report, events, now):
    """Join explicit recent reports only, using the game-day roster and unambiguous aliases."""
    tabs = recent_news(events, now)
    official, stamp = {}, None
    if report and report[0] and pd.Timestamp(report[0]).tzinfo is not None:
        stamp = pd.Timestamp(report[0])
        if pd.Timedelta(0) <= now - stamp < MAX_AGE:
            official = report[2]
    result = {}
    teams = {}
    for game in games:
        away, home = game['Away'], game['Home']
        tip = pd.Timestamp(game['GameTimeUTC'])
        if tip.tzinfo is None or pd.isna(tip) or tip <= now:
            continue
        day = tip.tz_convert(ET).date()
        slate = tip.tz_convert('America/Denver').date().isoformat()
        key = (slate, away, home)
        if key in result:
            continue
        matchup = f'{away} @ {home}'
        players = []
        if day not in teams:
            teams[day] = {t: list(rows.itertuples()) for t, rows in roster_on(day).groupby('TEAM_ABBREVIATION')}
        for team, opponent in ((away, home), (home, away)):
            people = teams[day].get(team, [])
            aliases = defaultdict(set)
            for p in people:
                for alias in (p.PLAYER_NAME, getattr(p, 'WorkbookPlayerName', None)):
                    if pd.notna(alias) and compact(alias):
                        aliases[compact(alias)].add(int(p.PLAYER_ID))
            evidence = defaultdict(list)

            def add(name, at, status, source):
                ids = aliases.get(compact(name), ())
                if len(ids) == 1:
                    evidence[next(iter(ids))].append((at, status, source))

            entry = official.get((day, f'{away}@{home}', team), {})
            if entry.get('submitted'):
                for name, status in entry.get('players', {}).items():
                    if status in STATUSES:
                        add(name, stamp, status, 'NBA')
            for (code, _), (at, name, status, opp) in tabs.items():
                if team == code and at.astimezone(ET).date() == day and (not opp or opp == opponent):
                    add(name, at, status or 'Conflicting reports', 'TabsNBA')
            for p in people:
                pid = int(p.PLAYER_ID)
                person = dict(id=pid, team=team, name=p.PLAYER_NAME)
                facts = evidence.get(pid)
                if facts:
                    newest = max(t for t, _, _ in facts)
                    statuses = {s for t, s, _ in facts if t == newest}
                    sources = {s for t, _, s in facts if t == newest}
                    status = next(iter(statuses)) if len(statuses) == 1 else 'Conflicting reports'
                    source = next(iter(sources)) if len(sources) == 1 else 'Both'
                    person['news'] = dict(id=pid, team=team, day=slate, game=matchup, status=status,
                                          source=source, at=int(newest.timestamp()*1000))
                players.append(person)
        result[key] = dict(game=matchup, day=slate, tip=int(tip.timestamp()*1000), players=players)
    return list(result.values())


@lru_cache(maxsize=1)
def _component(runtime, version):
    js = '\n'.join((ROOT / file).read_text() for file in ('play_storage.mjs','news_watch.mjs'))
    return st.components.v2.component('play_news_watch_' + version, js=js,
        html='<section></section>', css=(ROOT / 'news_watch.css').read_text() + (ROOT / 'play_projection.css').read_text())


@lru_cache(maxsize=1)
def watch_component(runtime):
    assets = ('play_storage.mjs', 'news_watch.mjs', 'news_watch.css', 'play_projection.css')
    version = sha256(b''.join((ROOT / f).read_bytes() for f in assets)).hexdigest()[:10]
    return _component(runtime, version)


def _watch_view(key, previews, **data):
    def on_matchups():
        st.session_state[key+'_matchups'] = st.session_state.get(key, {}).get('matchups')

    watch_component(st.runtime.get_instance())(key=key, height='content',
        data=dict(data, previews=previews(key) if previews else None),
        on_matchups_change=on_matchups, **({'on_active_change':_interest} if data['mode']=='monitor' else {}))


def _interest():
    st.session_state['news_watch_active'] = st.session_state.get('private_watch_monitor', {}).get('active') is True


@st.fragment
def render_watch_ledger(day, previews=None):
    _watch_view('private_watch_ledger', previews, mode='ledger', day=day.isoformat())


@st.fragment(run_every='15s')
def monitor_watches(games, roster_on, get_report, previews=None):
    # Matchups and update interest only. Picks and conditions stay local.
    now = pd.Timestamp.now(tz='UTC')
    _, selected = st.session_state.get('edges_alert_context', (None, []))
    active = st.session_state.get('news_watch_active', False)
    events = st.session_state.get('tabs_news_last', []) if active else []
    data = watch_games([*selected, *games], roster_on, get_report() if active else None, events, now)

    _watch_view('private_watch_monitor', previews, mode='monitor', games=data, active=active)
