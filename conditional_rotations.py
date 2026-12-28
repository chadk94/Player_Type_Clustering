"""Read game-specific NBA model alternatives. No approvals, storage or betting actions."""
from dataclasses import dataclass
from datetime import date
import json
import math

import pandas as pd

from approved_minutes import digest
from import_minutes import TEAM_IDS
from live_projections import name_key
import role_changes as roles
from sportsbook_injuries import game_injuries


@dataclass
class Case:
    key: str
    game: dict
    player_id: int
    name: str
    play_pct: float
    shared: pd.Timestamp
    tip: pd.Timestamp
    teams: dict

    def rotation(self, side):
        offset = {'IN': 2, 'OUT': 4}[side]
        return {team: [dict(player_id=row[0], player_name=row[1], minutes=row[offset],
                            starter=row[offset+1]) for row in rows]
                for team, rows in self.teams.items()}


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError('The scenario is missing a timestamp.')
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError('The scenario needs a verified time zone.')
    return stamp


def _number(value, maximum):
    return type(value) in (int, float) and 0 <= value <= maximum and math.isfinite(value)


def _validate(raw, games, season, now, approved):
    if (raw['schema'] != 'nba_conditional_v1' or
            raw['case_id'] != digest({k:v for k,v in raw.items() if k != 'case_id'})):
        raise ValueError('Conditional file or checksum is invalid. Export the scenario again.')
    day = date.fromisoformat(raw['game_date'])
    year = day.year - (day.month < 7)
    away, home = raw['away_team_id'], raw['home_team_id']
    target, subject = raw['team_id'], raw['player_id']
    if (not all(type(v) is int and v > 0 for v in (away, home, target, subject))
            or away == home or target not in (away, home) or f'{year}-{(year+1)%100:02d}' != season
            or raw['game_key'] != f'{day}_{away}_{home}' or not _number(raw['play_pct'], 100)):
        raise ValueError('Invalid game, player or play percentage.')
    shared, tip = _timestamp(raw['shared_at']), _timestamp(raw['tipoff_at'])
    if not shared <= now < tip or tip.tz_convert(roles.EAST).date() != day:
        raise ValueError('Scenario expired, future-dated or for a different game day.')
    # The NBA editor can use the advertised :10 / :40 tip while ESPN lists :00 / :30.
    matches = [g for g in games if (TEAM_IDS[g['Away']], TEAM_IDS[g['Home']]) == (away, home)
               and g['GameTimeUTC'].tz_convert(roles.EAST).date() == day
               and (tip == g['GameTimeUTC'] or (g['GameTimeUTC'].minute in (0, 30)
                    and not g['GameTimeUTC'].second and tip - g['GameTimeUTC'] == pd.Timedelta(minutes=10)))]
    if len(matches) != 1:
        raise ValueError('Select the scheduled game date or share an updated scenario after a schedule change.')
    for record in (approved or {}).get('approvals', []):
        if record['game_key'] == raw['game_key'] and _timestamp(record['approved_at']) > shared:
            raise ValueError('A newer rotation was approved. Share the scenario again after reviewing it.')
    teams, ids, name = {}, set(), None
    if not isinstance(raw['teams'], list) or len(raw['teams']) != 2:
        raise ValueError('A scenario needs both full rotations.')
    for team in raw['teams']:
        tid, label, rows = team['team_id'], team['team'], team['players']
        if (type(tid) is not int or tid not in (away, home) or TEAM_IDS.get(label) != tid
                or label in teams or not isinstance(rows, list)):
            raise ValueError('Invalid scenario team or roster.')
        teams[label] = rows
        for row in rows:
            if not isinstance(row, list) or len(row) != 6:
                raise ValueError('Invalid player entry.')
            pid, player, mi, si, mo, so = row
            if type(pid) is not int or pid <= 0 or pid in ids or not isinstance(player, str) or not name_key(player):
                raise ValueError('Invalid or duplicate player identity.')
            ids.add(pid)
            if tid != target and (mi, si) != (mo, so):
                raise ValueError('Opponent rotations differ between scenarios.')
            if pid == subject:
                if tid != target or not mi > 0 or mo != 0 or so:
                    raise ValueError('The selected player must play in IN and sit in OUT.')
                name = player
            for minutes, starter in ((mi,si),(mo,so)):
                if not _number(minutes, 48) or type(starter) is not bool or (starter and minutes < 8):
                    raise ValueError('Invalid minutes or starters in the scenario.')
        for i in (2,4):
            if abs(sum(row[i] for row in rows)-240) > 1e-6 or sum(row[i+1] for row in rows) != 5:
                raise ValueError(f'{label} needs 240 minutes and five starters in each scenario.')
    if name is None:
        raise ValueError('The conditional player is missing from this rotation.')
    return Case(raw['case_id'], matches[0], subject, name, raw['play_pct'], shared, tip, teams)


def validate(raw, games, season, now, approved=None):
    try:
        if isinstance(raw, bytes):
            if len(raw) > 180000:
                raise ValueError('Upload one IN / OUT file from the NBA model.')
            raw = json.loads(raw)
        return _validate(raw, games, season, now, approved)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError, RecursionError, UnicodeError,
            json.JSONDecodeError) as exc:
        raise ValueError('Use a conditional rotation file from the NBA model.') from exc


def scenario_roster(case, roster, *, linked):
    """Match NBA identities. Private linked cases can supply traded players' new teams."""
    if roster.PLAYER_ID.duplicated().any():
        raise ValueError('Duplicate player IDs in prop roster.')
    known = roster.set_index('PLAYER_ID')
    destinations = {}
    for team, rows in case.teams.items():
        for pid, player, mi, _, mo, _ in rows:
            if pid not in known.index:
                if mi or mo:
                    raise ValueError(f'{team} · {player} ({pid}) needs a matching prop profile.')
                continue
            aliases = {name_key(known.at[pid, col]) for col in ('PLAYER_NAME','WorkbookPlayerName')
                       if col in known.columns and pd.notna(known.at[pid,col])}
            if name_key(player) not in aliases:
                raise ValueError(f'{team} · {player} ({pid}) does not match the prop roster.')
            if not linked and known.at[pid, 'TEAM_ID'] != TEAM_IDS[team]:
                raise ValueError(f'{player} needs verified {team} membership. Use the private NBA model link.')
            destinations[pid] = team
    # Use only the two supplied rosters. Prop-only rows have zero minutes and no effect.
    result = roster.loc[roster.PLAYER_ID.isin(destinations)].copy()
    result['TEAM_ABBREVIATION'] = result.PLAYER_ID.map(destinations)
    result['TEAM_ID'] = result.TEAM_ABBREVIATION.map(TEAM_IDS)
    return result


def scenario_roles(case, side, rules, roster, base, history, passing, report, now):
    """Recheck existing owner rules on these minutes and starters, only in this preview."""
    changes = {}
    if not rules or case.tip <= now or not roles.fresh(report, now):
        return changes
    day = case.tip.tz_convert(roles.EAST).date()
    infos = game_injuries(case.game, report[2], roster,
                         base.set_index('PLAYER_ID')['Projected minutes'].to_dict(), None)
    for team, rotation in case.rotation(side).items():
        info = infos[team]
        if any(p['player_id'] == case.player_id for p in rotation):
            # This local status belongs only to the hypothesis. Never write it into an injury feed.
            player = roster.loc[roster.PLAYER_ID.eq(case.player_id), 'PLAYER_NAME'].item()
            info.statuses[player] = 'Available' if side == 'IN' else 'Out'
        review = roles._review(team, day, rotation, info, base, roster, history.get(team), passing)
        review.matchup = f"{case.game['Away']}@{case.game['Home']}"
        options = [resolved for r in rules if r['team'] == team
                   for resolved, _ in [roles.resolve(r,review)] if resolved]
        if len(options) == 1:
            changes.update(options[0])
    return changes
