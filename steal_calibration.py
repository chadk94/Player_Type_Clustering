"""Expanding, earlier-slate-only steals calibration. No sportsbook selection filter."""
import csv
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import json
import math
from pathlib import Path

import pandas as pd
from import_minutes import TEAM_IDS
from matchup_projections import blend_matchup_effect

VERSION = 'league-steals-v1'
EAST = 'America/New_York'
CUTOFF = pd.Timedelta(minutes=10)
PRIOR = 500.


@dataclass(frozen=True)
class Calibration:
    appearances: int = 0
    actual: int = 0
    uncalibrated: float = 0.
    through: str = ''

    @property
    def factor(self):
        return (PRIOR + self.actual) / (PRIOR + self.uncalibrated)

    def apply(self, frame):
        # Only called on freshly built baselines, before any game/odds caches.
        return frame.assign(STL=frame.STL * self.factor)


@lru_cache(maxsize=4)
def history(season):
    # Aggregate-only pregame replay. Never initialize a new season from the old one.
    if season != '2026-27':
        return ()
    path = Path(__file__).with_name('data') / 'steals_calibration_2026-27.csv'
    with path.open() as src:
        return tuple(Calibration(int(r['appearances']), int(r['actual']),
                                 float(r['uncalibrated']), r['day']) for r in csv.DictReader(src))


def capture(day, now, games, bundle, rates, matches, roster, teams, prior, current):
    """Freeze raw approved-minute forecasts, independent of Tabs and manual edits.

    The dashboard passes its validated approval bundle and scheduled ESPN tips.
    Defensive roles are unchanged by the optional offensive role overrides.
    """
    if not bundle or not games:
        return {}
    approvals = {(r['game_key'], r['team']): r for r in bundle['approvals']}
    clusters = roster.set_index('PLAYER_ID').DefCluster.to_dict()
    counts = teams.set_index('TEAM_ABBREVIATION').GAMES_PLAYED.to_dict()
    snapshots = {}
    for game in games:
        away, home = game['Away'], game['Home']
        start = pd.Timestamp(game['GameTimeUTC'])
        if start.tzinfo is None or start.tz_convert(EAST).date() != day or now > start - CUTOFF:
            continue
        key = f'{day}_{TEAM_IDS[away]}_{TEAM_IDS[home]}'
        pair = [approvals.get((key, t)) for t in (away, home)]
        if not all(pair):
            continue
        try:
            stamps = [pd.Timestamp(a['approved_at']) for a in pair]
            if any(t.tzinfo is None or t > now for t in stamps):
                continue
        except (ValueError, TypeError, OverflowError):
            continue
        rows = []
        for approval, opponent in zip(pair, (home, away)):
            for p in approval['players']:
                pid, minutes = p['player_id'], float(p['minutes'])
                rate = rates.get(pid)
                observed = matches.get(pid)
                if minutes < 20 or rate is None or not math.isfinite(rate) or observed is None:
                    continue
                espn_id = str(observed.get('ESPN_PLAYER_ID', ''))
                if not espn_id.isdigit():
                    continue
                cluster = clusters.get(pid)
                lookup = ('Def', int(cluster), opponent) if pd.notna(cluster) else None
                pct, _, _ = blend_matchup_effect(prior.get(lookup, {}), current.get(lookup, {}),
                                                  'STL', counts.get(opponent, 0))
                mu = rate * minutes * (1 + pct/100 if math.isfinite(pct) else 1.)
                rows.append([approval['team'], espn_id, max(0., float(mu))])
        if rows and len({r[1] for r in rows}) == len(rows):
            snapshots[f'{day}/{away}/{home}'] = dict(start=start.isoformat(), captured=now.isoformat(),
                approved=[t.isoformat() for t in stamps], rows=rows)
    return snapshots


def _grade(record, box, day, away, home):
    """A verified final can replace a missing result, never a missing forecast."""
    try:
        start, captured = pd.Timestamp(record['start']), pd.Timestamp(record['captured'])
        approved = [pd.Timestamp(t) for t in record['approved']]
        rows = record['rows']
        if (len(approved) != 2 or any(pd.isna(t) or t.tzinfo is None for t in [*approved, start, captured])
                or max(approved) > captured or captured > start - CUTOFF
                or str(start.tz_convert(EAST).date()) != day
                or not 1 <= len(rows) <= 24 or len({r[1] for r in rows}) != len(rows)):
            return None
        actual, estimates = 0, []
        for team, pid, mu in rows:
            if (team not in (away, home) or not isinstance(pid, str) or not pid.isdigit()
                    or type(mu) not in (int, float) or not 0 <= mu <= 15):
                return None
            result = box.get((team, pid))
            if result is None:
                continue  # Did not participate, or no verified identity.
            minutes, steals = result
            if minutes > 0 and math.isfinite(minutes) and steals >= 0 and steals.is_integer():
                actual += int(steals)
                estimates.append(mu)
        if estimates:
            return Calibration(len(estimates), actual, math.fsum(estimates), day)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return None


def automatic_days(season, day, summary):
    """Accept only dated aggregate results beyond the same verified replay."""
    anchor = history(season)
    if not summary or not anchor:
        return [], None
    try:
        if (summary['version'] != VERSION or summary['season'] != season
                or summary['anchor'] != anchor[-1].through or len(summary['days']) > 250):
            return [], None
        past = []
        last = anchor[-1].through
        for stamp, n, actual, predicted in summary['days']:
            if (date.fromisoformat(stamp).isoformat() != stamp or not last < stamp < str(day)
                    or type(n) is not int or not 1 <= n <= 360 or type(actual) is not int
                    or not 0 <= actual <= n*15 or type(predicted) not in (int,float)
                    or not 0 < predicted <= n*15):
                return [], None
            past.append(Calibration(n, actual, predicted, stamp))
            last = stamp
        return past, summary.get('prepared')
    except (TypeError, KeyError, ValueError, OverflowError):
        return [], None


def calculate(season, day, saved, logs, automatic=None):
    """Reconcile once per dated pairing against the app's verified final player logs."""
    past = [x for x in history(season) if x.through < str(day)]
    cutoff = past[-1].through if past else f'{season[:4]}-09-30'
    synced, _ = automatic_days(season, day, automatic)
    # A complete, audit-based slate supersedes all browser captures on that
    # date. Preserve local fallback for days awaiting an automatic final.
    covered = {x.through for x in synced}
    past.extend(synced)
    if saved and not logs.empty:
        # Use the final box as the unique game index, so duplicate browser
        # snapshots and home/away reversals cannot add an observation twice.
        boxes = {}
        invalid = set()
        # One Eastern-day conversion per distinct tip instead of per player.
        tips = logs.GAME_DATE.drop_duplicates()
        stamps = pd.to_datetime(tips, utc=True, errors='coerce', format='mixed')
        dates = logs.GAME_DATE.map(dict(zip(tips, stamps.dt.tz_convert(EAST).dt.strftime('%Y-%m-%d'))))
        mask = dates.gt(cutoff) & dates.lt(str(day)) & ~dates.isin(covered)
        fields = ['GAME_ID','Team','Opponent','ESPN_PLAYER_ID','MIN','STL']
        for d, row in zip(dates[mask], logs.loc[mask, fields].itertuples(index=False)):
            game = (d, *sorted((row.Team, row.Opponent)))
            event, box = boxes.setdefault(game, (row.GAME_ID, {}))
            player = (row.Team, str(row.ESPN_PLAYER_ID))
            if event != row.GAME_ID or player in box:
                invalid.add(game)
            try:
                box[player] = (float(row.MIN), float(row.STL))
            except (ValueError, TypeError, OverflowError):
                invalid.add(game)
        for key, (_, box) in boxes.items():
            d, a, b = key
            if key in invalid or {t for t, _ in box} != {a,b}:
                continue
            record = saved.get(f'{d}/{a}/{b}') or saved.get(f'{d}/{b}/{a}')
            result = _grade(record, box, d, a, b) if record else None
            if result:
                past.append(result)
    return Calibration(sum(x.appearances for x in past), sum(x.actual for x in past),
                       math.fsum(x.uncalibrated for x in past),
                       max((x.through for x in past), default=''))


@lru_cache(maxsize=1)
def _storage(runtime):
    import streamlit as st
    return st.components.v2.component('steals_history',
        js=Path(__file__).with_suffix('.mjs').read_text())


def live_calibration(ui, season, day, snapshots, logs):
    """Keep prospective player forecasts private to this dashboard browser."""
    import streamlit as st
    from edge_calculation_cache import GameCalculationCache
    data = dict(namespace=f'nba-props.{VERSION}.{season}', day=str(day), snapshots=snapshots)
    reply = _storage(st.runtime.get_instance())(data=data, key='steals_history_' + season,
        height=1, default={'reply': None}, on_reply_change=lambda: None).reply
    saved = {}
    if reply:
        try:
            saved = json.loads(reply)
            if not isinstance(saved, dict) or len(saved) > 1500:
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            saved = {}
            ui.warning('Browser backup unavailable. Verified replay and linked steals results still apply.')
    automatic = st.session_state.get('nba_minutes_link', {}).get('steals_calibration')
    synced, prepared = automatic_days(season, day, automatic)
    if saved:
        cache = st.session_state.setdefault('_steals_rollup', GameCalculationCache(limit=2))
        stats = cache.get((season, day, reply, logs, automatic), day,
                          lambda: calculate(season, day, saved, logs, automatic))
    else:
        stats = calculate(season, day, {}, logs, automatic)
    through = f' through {stats.through}' if stats.through else ''
    if prepared == str(day):
        status = 'Automatic · pregame rates ready for ' + prepared
    elif synced:
        status = 'Automatic · last completed slate ' + synced[-1].through
    else:
        status = 'Browser backup · automatic update pending' if automatic else 'Browser backup'
    ui.caption(f'Steals calibration · ×{stats.factor:.5f} ({stats.factor-1:+.2%}) · '
               f'{stats.appearances:,} player-games{through} · {status}.')
    return stats
