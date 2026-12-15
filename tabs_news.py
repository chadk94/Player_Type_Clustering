"""Session-only early injury notices. No projection or rotation inputs are written here."""
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
import re

import pandas as pd
import streamlit as st

from sportsbook_injuries import ET, STATUSES, _approved_records, compact, game_injuries

NEWS_STATUSES = STATUSES | {'Game-time decision'}
MAX_AGE = timedelta(minutes=30)


@lru_cache(maxsize=1)
def _news_component(runtime):
    return st.components.v2.component('tabs_injury_news',
        html='<small role="status">Checking TabsNBA · The Feed…</small>',
        js=Path(__file__).with_name('tabs_news_bridge.mjs').read_text())


def render_tabs_news():
    previous = st.session_state.get('tabs_news_last', [])
    component = _news_component(st.runtime.get_instance())(
        key='tabs_injury_reader', data={'previous': previous}, on_result_change=lambda: None)
    value = component.result
    if isinstance(value, list) and len(value) <= 60:
        st.session_state['tabs_news_last'] = value
        return value
    return previous


def recent_news(events, now):
    """Keep the latest unambiguous status per tagged player on today's Eastern slate."""
    day = str(now.astimezone(ET).date())
    latest = {}
    if not isinstance(events, list) or len(events) > 60:
        return latest
    for item in events:
        if not isinstance(item, dict) or item.get('day') != day:
            continue
        team, player, status = (item.get(k) for k in ('team', 'player', 'status'))
        opponent = item.get('opponent')
        if not (isinstance(player, str) and 0 < len(player) <= 80 and compact(player)
                and isinstance(team, str) and re.fullmatch('[A-Z]{2,3}', team)
                and isinstance(status, str) and status in NEWS_STATUSES
                and (opponent is None or (isinstance(opponent, str) and re.fullmatch('[A-Z]{2,3}', opponent)))):
            continue
        try:
            at = datetime.fromisoformat(item.get('at', '').replace('Z', '+00:00'))
            if (at.tzinfo is None or str(at.astimezone(ET).date()) != day
                    or not timedelta(0) <= now - at < MAX_AGE):
                continue
        except (TypeError, AttributeError, ValueError, OverflowError):
            continue
        key = (team, compact(player))
        earlier = latest.get(key)
        if not earlier or at > earlier[0]:
            latest[key] = (at, player, status, opponent)
        elif at == earlier[0] and (status, opponent) != earlier[2:]:
            latest[key] = (at, player, None, None)
    return latest


def _candidates(game, news, roster, automatic, bundle):
    """Use the same team-specific aliases, approved rotations and 15-minute test as NBA alerts."""
    day = pd.Timestamp(game['GameTimeUTC']).tz_convert(ET).date()
    away, home = game['Away'], game['Home']
    opponents = {away: home, home: away}
    entries, times = {}, {}
    for (team, normalized), (at, player, status, opponent) in news.items():
        if (not status or team not in opponents or (opponent and opponents[team] != opponent)
                or at.astimezone(ET).date() != day):
            continue
        entry = entries.setdefault((day, f'{away}@{home}', team),
                                   dict(submitted=True, partial=True, players={}))
        entry['players'][player] = status
        times[team, normalized] = at
    if not entries:
        return
    # This temporary match is never combined with the NBA report.
    matched = game_injuries(game, entries, roster, automatic, bundle)
    approvals = _approved_records(game, bundle)
    for team, info in matched.items():
        if not info.statuses:
            continue
        record = approvals.get(team, {})
        try:
            approved = pd.Timestamp(record.get('approved_at'))
        except (TypeError, ValueError, OverflowError):
            approved = pd.NaT
        rows = roster.loc[roster.TEAM_ABBREVIATION.eq(team)]
        aliases = {row.PLAYER_NAME: compact(row.WorkbookPlayerName) for row in rows.itertuples()
                   if pd.notna(getattr(row, 'WorkbookPlayerName', None))}
        by_id = rows.set_index('PLAYER_ID').PLAYER_NAME.to_dict()
        previous = {by_id.get(p['player_id'], p['player_name']): p.get('injury_status')
                    for p in record.get('players', [])}
        for player, status in info.statuses.items():
            minutes = info.key_minutes.get(player)
            at = times.get((team, compact(player))) or times.get((team, aliases.get(player)))
            if not minutes or not at or (approved.tzinfo is not None and approved >= at):
                continue
            yield (team, player), (at, status, minutes[0]), previous.get(player)


def reconcile_news(game, news, roster, automatic, bundle, now, stamp, official, changes, history):
    """Compare without mutating official observations. Keep the prior alert across book switches."""
    new_alerts, pending = [], []
    if game['GameTimeUTC'] <= now:
        return changes, new_alerts, pending
    for key, alert, approved in _candidates(game, news, roster, automatic, bundle):
        team, player = key
        at, status, minutes = alert
        old = history.get(key)
        if old and old[0] >= at:
            continue
        info = official.get(team)
        current = info.statuses.get(player) if info and info.submitted else None
        if current and stamp and stamp >= at:
            continue
        # A new reversal on The Feed can match the *previous* NBA edition.
        # Treat that differently from opening an already-confirmed item.
        if old is None and (current == status or
                            (not current and (approved == status or
                             (status == 'Available' and approved not in NEWS_STATUSES)))):
            continue
        history[key] = alert
        if not old or old[1] != status:
            new_alerts.append((team, player, *alert))
    # Confirmations retire the early notice silently. A different official update
    # still gets its own notification, even if it returns to the earlier NBA status.
    changes = list(changes)
    for key, (at, status, minutes) in list(history.items()):
        team, player = key
        info = official.get(team)
        current = info.statuses.get(player) if info and info.submitted else None
        if now - at >= MAX_AGE:
            del history[key]
        elif stamp and stamp >= at and current:
            if current == status:
                changes = [row for row in changes if row[:2] != key or row[3] != status]
            elif not any(row[:2] == key for row in changes):
                changes.append((team, player, status, current))
            del history[key]
        else:
            pending.append((team, player, at, status, minutes))
    return changes, new_alerts, pending
