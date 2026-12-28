"""Temporary, opt-in offensive matchup roles, isolated from season assignments."""
from dataclasses import dataclass, field
from datetime import date, timedelta
import json
import math

import pandas as pd

from import_minutes import TEAM_IDS
from sportsbook_injuries import game_injuries, _approved_rotations

ROLES = {2: 'Primary Ball Handler', 6: 'Secondary Playmaker', 5: 'High Usage Wing',
         0: 'Catch & Shoot Wing', 4: 'Spot-Up Role Player'}
WINGS = tuple(ROLES)
MIN_PROJECTED_MINUTES = 24
MIN_SUGGESTION_MINUTES = 60
LINEUP = 'Matching lineups'
ABSENCE = 'This absence'
EAST = 'America/New_York'

# Recognize the retired starter rule so unrelated browser approvals survive.
LEGACY_FEARS = dict(scope='Starting group', team='NOP', day='2026-12-16', season='2026-27',
                    pid=1642847, old=2, new=6, teammates=[1630224, 1629008, 1629627])


def fixture(bundle, first, second, start):
    """Player previews supply the selected team first, regardless of venue."""
    when = pd.Timestamp(start)
    if not bundle or when.tzinfo is None:
        return None
    day = when.tz_convert(EAST).date().isoformat()
    ids = {TEAM_IDS.get(first), TEAM_IDS.get(second)}
    games = [g for g in bundle.get('games', []) if g['game_date'] == day
             and {g['away_team_id'], g['home_team_id']} == ids]
    if len(games) != 1:
        return None
    away, home = (first, second) if games[0]['away_team_id'] == TEAM_IDS[first] else (second, first)
    return dict(Away=away, Home=home, GameTimeUTC=when)


def fresh(report, now):
    if not report:
        return False
    stamp = pd.Timestamp(report[0])
    return stamp.tzinfo is not None and pd.Timedelta(0) <= now - stamp <= pd.Timedelta(minutes=30)


def history_for_roles(logs, matches, day):
    """Identity-verified appearances. Unmatched players still contribute to team possessions."""
    ids = pd.Series({int(p): str(row.ESPN_PLAYER_ID) for p, row in matches.items()}, dtype=str)
    ids = ids[~ids.duplicated(keep=False)]
    cols = ['Team', 'GAME_DATE', 'GAME_ID', 'ESPN_PLAYER_ID', 'MIN', 'FGA', 'FTA', 'TOV', 'AST']
    if not set(cols).issubset(logs):
        return {}
    history = logs[cols].copy()
    history['day'] = pd.to_datetime(history.GAME_DATE, utc=True).dt.tz_convert(EAST).dt.date
    history = history[history.day.lt(day)].sort_values(['day','GAME_ID'])
    history['pid'] = history.ESPN_PLAYER_ID.astype(str).map(dict(zip(ids, ids.index)))
    history['volume'] = history.FGA + .44 * history.FTA + history.TOV
    return {team: group for team, group in history.groupby('Team')}


@dataclass(frozen=True)
class Change:
    pid: int
    name: str
    old: int
    usual: str
    new: int
    minutes: float
    exposure: float
    starter: bool

    def record(self):
        return dict(pid=self.pid, old=self.old, new=self.new, starter=self.starter)


@dataclass(frozen=True)
class Candidate:
    pid: int
    name: str
    old: int
    usual: str
    minutes: float
    exposure: float
    starter: bool

    def change(self, new):
        if type(new) is not int or new not in ROLES or new == self.old:
            raise ValueError('Choose a different offensive role.')
        return Change(self.pid, self.name, self.old, self.usual, new,
                      self.minutes, self.exposure, self.starter)


@dataclass
class Review:
    team: str
    day: date
    reason: str = ''
    star: int = 0
    name: str = ''
    usage: float = 0.
    changes: list = field(default_factory=list)
    guards: list = field(default_factory=list)
    appearances: dict = field(default_factory=dict)
    available: set = field(default_factory=set)
    out: set = field(default_factory=set)
    starters: set = field(default_factory=set)
    active: set = field(default_factory=set)
    old: dict = field(default_factory=dict)
    minutes: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    pending_status: str = ''
    rotation_conflicts: list = field(default_factory=list)
    matchup: str = ''

    @property
    def game_key(self):
        return f'{self.day.isoformat()}/{self.matchup}' if self.matchup else ''

    def can_change_role(self, pid):
        minutes = self.minutes.get(pid, 0)
        return (pid in self.active and self.old.get(pid) in WINGS
                and math.isfinite(minutes) and minutes >= MIN_PROJECTED_MINUTES)

    def approval(self, selected, scope, *, custom=None):
        if custom is None:
            rows = [c.record() for c in self.changes if c.pid in selected]
        else:
            if set(custom) != set(selected):
                raise ValueError('Review the selected players.')
            rows = [c.change(custom[c.pid]).record() for c in self.candidates if c.pid in custom]
        if not 1 <= len(rows) <= 2 or len(rows) != len(selected) or scope not in (LINEUP, ABSENCE):
            raise ValueError('Select one or two eligible players.')
        return dict(team=self.team, star=self.star, scope=scope, day=self.day.isoformat(),
                    changes=rows, guards=[p for p in self.guards if p != self.star])


def _review(team, day, rotation, info, base, roster, history, passing, *, awaiting_report=False):
    view = Review(team, day)
    # A zero in the approved rotation can open a conditional review on the second
    # night. Only a complete, confirmed report may populate the actual Out set.
    back_end = (history is not None and 'day' in history
                and history.day.eq(day - timedelta(days=1)).any())
    awaiting = awaiting_report and not info.submitted and back_end
    if not rotation or (not awaiting and (not info.submitted or not info.complete)):
        view.reason = 'Waiting for a complete injury report and approved rotation.'
        return view
    names = roster.loc[roster.TEAM_ABBREVIATION.eq(team)].set_index('PLAYER_ID')
    base = base[base.Team.eq(team)].set_index('PLAYER_ID')
    expected = base['Team games completed'].dropna()
    if (history is None or expected.empty or history.GAME_ID.nunique() != int(expected.iloc[0])
            or history.GAME_ID.nunique() < 10 or history.groupby('GAME_ID').MIN.sum().lt(228).any()
            or history[['MIN','volume']].isna().any().any()):
        view.reason = 'Waiting for complete game logs and at least 10 team games.'
        return view

    players = {p['player_id']: p for p in rotation}
    view.starters = {pid for pid,p in players.items() if p['starter']}
    view.minutes = base['Projected minutes'].to_dict()
    view.old = names.OffCluster.dropna().astype(int).to_dict()
    official = {int(pid):None if awaiting else info.statuses.get(name)
                for pid,name in names.PLAYER_NAME.items()}
    for pid, status in official.items():
        p = players.get(pid)
        if status == 'Out':
            if p is None or p['minutes'] != 0 or view.minutes.get(pid) != 0:
                if p is not None or view.minutes.get(pid, 0) > 0:
                    # Flag the mismatch and pause Auto. A manual role choice
                    # must never reallocate minutes or activate this player.
                    minutes = p['minutes'] if p and p['minutes'] else view.minutes.get(pid)
                    detail = f'{minutes:g} min' if pd.notna(minutes) else 'minutes unverified'
                    view.rotation_conflicts.append(f"{names.at[pid,'PLAYER_NAME']} ({detail})")
                continue
            view.out.add(pid)
        elif p and p['minutes'] > 0 and view.minutes.get(pid, 0) > 0 and status in (None, 'Available', 'Probable'):
            view.active.add(pid)
            if not awaiting and status != 'Probable':
                view.available.add(pid)
    games = list(history.GAME_ID.drop_duplicates())
    recent = set(games[-10:])
    team_volume = history.volume.sum() / len(games) / 48
    if team_volume <= 0:
        view.reason = 'Team usage is unavailable.'
        return view
    played = history[history.MIN.gt(0)]
    samples = {int(pid):h for pid,h in played.groupby('pid')}
    stars, pending = [], []
    for pid,h in samples.items():
        view.appearances[pid] = h.day.max()
        if pid not in official or len(h) < 6:
            continue
        usage = h.volume.sum() / h.MIN.sum() / team_volume
        mpg = h.MIN.tail(10).mean()
        if mpg >= 18 and (usage >= .25 or h.AST.sum()*36/h.MIN.sum() >= 5 or view.old.get(pid) == 2):
            if pid not in view.active:
                view.guards.append(pid)
        if mpg >= 26 and usage >= .25 and h.GAME_ID.isin(recent).sum() >= 4:
            if pid in view.out:
                stars.append((usage, pid))
            elif (back_end and (awaiting or official[pid] in ('Questionable', 'Doubtful'))
                  and pid in players and players[pid]['minutes'] == 0 and view.minutes.get(pid) == 0):
                pending.append((usage, pid))
    view.guards.sort()
    if view.rotation_conflicts:
        view.reason = 'Out with conflicting minutes · ' + ', '.join(view.rotation_conflicts)
    if not stars and not pending:
        if view.rotation_conflicts:
            return view
        if awaiting:
            view.reason = 'Waiting for a complete injury report.'
            return view
        view.reason = 'No new qualifying absence.'
        return view
    view.usage, view.star = max(stars or pending)
    if not stars:
        view.pending_status = official[view.star] or 'Report pending'
    view.name = names.at[view.star,'PLAYER_NAME']
    star_games = samples[view.star]
    # Count observed games without a teammate after his debut. Never infer today's
    # injury from a missing box, Q tag, or zero-minute projection.
    without = set(games[games.index(star_games.GAME_ID.iloc[0])+1:]) - set(star_games.GAME_ID)
    for pid in sorted(view.active):
        if not view.can_change_role(pid):
            continue
        h = samples.get(pid)
        exposure = float(h.loc[h.GAME_ID.isin(without), 'MIN'].sum()) if h is not None else 0.
        view.candidates.append(Candidate(pid, names.at[pid,'PLAYER_NAME'], int(view.old[pid]),
            names.at[pid,'OffArchetype'], float(view.minutes[pid]), exposure, pid in view.starters))
    if not view.candidates:
        view.reason = view.reason or f'No eligible wing or guard with {MIN_PROJECTED_MINUTES}+ projected minutes.'
        return view

    # Rank the same leaders as before, then apply the history cutoff to their
    # suggestions. A short sample must not promote a different player.
    leaders = [c.pid for c in view.candidates if c.pid in samples
               and all(k in base and pd.notna(base.at[c.pid,k]) and math.isfinite(base.at[c.pid,k])
                       for k in ('AST','FGA'))]

    def lead_score(pid):
        s = passing.get(pid, {})
        potential = (s.get('potential', 0.) + 200 * s.get('prior_potential_rate', 0.)) / (s.get('box_min', 0.) + 200)
        return .5 * base.at[pid,'AST'] + .25 * potential * view.minutes[pid]

    proposed = {}
    if leaders:
        lead = max(leaders, key=lead_score)
        shooter = max(leaders, key=lambda pid:base.at[pid,'FGA'])
        if star_games.AST.sum()*36/star_games.MIN.sum() >= 5 and base.at[lead,'AST']*36/view.minutes[lead] >= 4:
            proposed[lead] = 2
        if proposed.get(shooter, view.old[shooter]) != 2 and base.at[shooter,'FGA']*36/view.minutes[shooter] >= 15:
            proposed[shooter] = 5
    eligible = {c.pid:c for c in view.candidates if c.exposure >= MIN_SUGGESTION_MINUTES}
    view.changes = [eligible[pid].change(role) for pid,role in proposed.items()
                    if pid in eligible and role != view.old[pid]]
    if view.rotation_conflicts:
        return view
    if view.pending_status:
        view.reason = f'B2B · {view.name} at 0 min · {view.pending_status} · Conditional review'
    elif not view.changes:
        view.reason = 'No automatic suggestion. Choose roles manually.'
    return view


def review_game(game, bundle, roster, base, history, passing, report, now, *, starters=None):
    day = game['GameTimeUTC'].tz_convert(EAST).date()
    teams = (game['Away'],game['Home'])
    matchup = '@'.join(teams)
    if not fresh(report, now) or game['GameTimeUTC'] <= now:
        reason = 'Game started.' if game['GameTimeUTC'] <= now else 'Waiting for a fresh NBA injury report.'
        return {t: Review(t,day,reason,matchup=matchup) for t in teams}
    rotations = _approved_rotations(game, bundle)
    for team, (_, ids) in (starters or {}).items():
        if team in rotations:
            rotations[team] = [dict(p, starter=p['player_id'] in ids) for p in rotations[team]]
    injuries = game_injuries(game, report[2], roster, base.set_index('PLAYER_ID')['Projected minutes'].to_dict(), bundle)
    result = {}
    for t in teams:
        entry = report[2].get((day, matchup, t), {})
        awaiting = entry.get('submitted') is False and not entry.get('partial') and not entry.get('players')
        result[t] = _review(t, day, rotations.get(t), injuries[t], base, roster, history.get(t),
                            passing, awaiting_report=awaiting)
        result[t].matchup = matchup
    return result


def game_mode(rule, view):
    return rule.get('game_modes', {}).get(view.game_key, 'Auto')


def with_game_mode(rule, view, mode):
    """Keep the approved players, scope and other games independent of this switch."""
    if not view.game_key or rule['team'] != view.team or mode not in ('Auto', 'On', 'Off'):
        raise ValueError('Select a game and role mode.')
    updated = dict(rule)
    modes = dict(updated.pop('game_modes', {}))
    if mode == 'Auto':
        modes.pop(view.game_key, None)
    else:
        modes[view.game_key] = mode
    if modes:
        updated['game_modes'] = modes
    return updated


def resolve(rule, view):
    """Recheck saved conditions, never substitute today's proposed players for approved IDs."""
    if view is None:
        return {}, 'Waiting for an approved game'
    star = rule['star']
    start = date.fromisoformat(rule['day'])
    if rule['team'] != view.team or start > view.day:
        return {}, 'Outside the approved dates'
    mode = game_mode(rule, view)
    if mode == 'Off':
        return {}, 'Off for this game'
    if view.rotation_conflicts and mode != 'On':
        return {}, 'Paused · ' + view.reason
    if rule['scope'] == ABSENCE and (view.appearances.get(star, date.min) >= start or star in view.available):
        return {}, 'Expired after return'
    # Only an explicit user choice may bridge a late team filing. _review
    # verifies both zeroes and a fresh, explicitly unsubmitted B2B report.
    # Never add a player to the official Out set or override a reported status.
    manual = (mode == 'On' and view.pending_status == 'Report pending'
              and star == view.star and view.minutes.get(star) == 0)
    if view.pending_status and star == view.star and not manual:
        return {}, 'Waiting for confirmed Out'
    if (star not in view.out and not manual) or star not in view.appearances:
        return {}, view.reason if not view.old else 'Paused · no confirmed absence'
    if [pid for pid in view.guards if pid != star] != rule['guards']:
        return {}, 'Review needed · other key availability changed'
    changes = {}
    for row in rule['changes']:
        pid = row['pid']
        if not view.can_change_role(pid) or view.old.get(pid) != row['old']:
            return {}, 'Review needed · player role or minutes changed'
        if (pid in view.starters) != row['starter']:
            return {}, 'Paused · lineup differs' if rule['scope'] == LINEUP else 'Review needed · starter changed'
        changes[pid] = row['new']
    if manual:
        return changes, 'Active · manual while report pending'
    if view.rotation_conflicts:
        return changes, 'Active · using your saved minutes'
    return changes, 'Active'


def decode_rules(raw, season):
    """A damaged or obsolete browser record cannot change a matchup."""
    try:
        rules = json.loads(raw) if raw else []
        if type(rules) is not list or len(rules)>100:
            return []
        seen = set()
        for rule in rules:
            if rule == LEGACY_FEARS and season == rule['season']:
                continue
            if set(rule) - {'game_modes'} != {'team','star','scope','day','guards','changes'} or rule['team'] not in TEAM_IDS:
                return []
            day = date.fromisoformat(rule['day'])
            if day.year - int(day.month < 7) != int(season[:4]) or rule['scope'] not in (ABSENCE,LINEUP):
                return []
            for key, mode in rule.get('game_modes', {}).items():
                stamp, matchup = key.split('/')
                away, home = matchup.split('@')
                game_day = date.fromisoformat(stamp)
                if (mode not in ('On', 'Off') or away == home or rule['team'] not in (away, home)
                        or away not in TEAM_IDS or home not in TEAM_IDS or game_day < day
                        or game_day.year - int(game_day.month < 7) != int(season[:4])):
                    return []
            ids = [rule['star'], *rule['guards']]
            if not isinstance(rule['guards'],list) or not isinstance(rule['changes'],list) or not 1<=len(rule['changes'])<=2:
                return []
            if (rule['team'],rule['star']) in seen:
                return []
            seen.add((rule['team'],rule['star']))
            for item in rule['changes']:
                if set(item) != {'pid','old','new','starter'} or type(item['starter']) is not bool:
                    return []
                if (type(item['old']) is not int or item['old'] not in WINGS or type(item['new']) is not int
                        or item['new'] not in ROLES or item['new'] == item['old']):
                    return []
                ids.append(item['pid'])
            if any(type(p) is not int or p<=0 for p in ids) or len({rule['star'],*[r['pid'] for r in rule['changes']]})!=1+len(rule['changes']):
                return []
        return rules
    except (TypeError, KeyError, ValueError, AttributeError, OverflowError):
        return []


def apply_roles(frame, roster, changes):
    if not changes:
        return frame, roster
    frame, roster = frame.copy(), roster.copy()
    for pid, role in changes.items():
        mask = frame.PLAYER_ID.eq(pid)
        if not mask.any():
            continue
        frame.loc[mask,'Offensive archetype'] = ROLES[role]
        frame.loc[mask,'Approved role'] = role
        which = roster.PLAYER_ID.eq(pid)
        roster.loc[which, 'OffCluster'] = role
        roster.loc[which, 'OffArchetype'] = ROLES[role]
    return frame, roster
