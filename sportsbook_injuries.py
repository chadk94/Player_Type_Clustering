"""Game-scoped questionable players from the NBA's quarter-hour injury reports."""
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from io import BytesIO
import re
from zoneinfo import ZoneInfo

import pandas as pd
import pdfplumber
import requests

from approved_minutes import for_matchup
from import_minutes import TEAM_IDS
from live_projections import name_key
from sportsbook_lines import TEAM_NAMES

ET = ZoneInfo('America/New_York')
REPORT_BASE = 'https://ak-static.cms.nba.com/referee/injury/Injury-Report_'
KEY_MINUTES = 15
HEADERS = ('GameDate', 'GameTime', 'Matchup', 'Team', 'PlayerName', 'CurrentStatus', 'Reason')
STATUSES = {'Available', 'Probable', 'Questionable', 'Doubtful', 'Out'}


def compact(name):
    return name_key(name).replace(' ', '')


TEAM_CODES = {compact(name): code for name, code in TEAM_NAMES.items()}


def report_cells(page, words, columns, body_top):
    """Use the published row dividers for wrapped names and multipage reports."""
    boundaries = sorted({e['top'] for e in page.lines if abs(e['top'] - e['bottom']) < 1
                         and e['x0'] <= columns[-1] < e['x1']})
    groups = {}
    last_top = None
    for word in sorted(words, key=lambda w: (w['top'], w['x0'])):
        top = word['top']
        if top <= body_top or top > page.height - 40:
            continue
        if boundaries:
            group = bisect_right(boundaries, top)
        else:
            if last_top is None or top - last_top > 3:
                last_top = top
            group = last_top
        cells = groups.setdefault(group, [''] * len(columns))
        col = max(0, bisect_right(columns, word['x0']) - 1)
        cells[col] = (cells[col] + ' ' + word['text']).strip()
    for cells in groups.values():
        if not re.fullmatch(r'page\d+of\d+', compact(''.join(cells))):
            yield cells


def parse_report(content, stamp):
    reports = {}
    columns = None
    day = matchup = team = None
    with pdfplumber.open(BytesIO(content)) as pdf:
        if not pdf.pages or stamp.strftime('%m/%d/%y %I:%M %p') not in pdf.pages[0].extract_text():
            raise ValueError('Unexpected NBA report timestamp')
        for page in pdf.pages:
            words = page.extract_words()
            heads = {w['text']: w for w in words if w['text'] in HEADERS}
            if len(heads) == len(HEADERS):
                columns = [heads[k]['x0'] - 2 for k in HEADERS]
                top = heads['PlayerName']['bottom']
            elif columns:
                top = next((w['bottom'] for w in words if w['text'] == 'Report:'), 35)
            else:
                raise ValueError('Missing injury report columns')
            for date, _, pair, club, name, status, reason in report_cells(page, words, columns, top):
                if date:
                    day = datetime.strptime(date, '%m/%d/%Y').date()
                if pair:
                    matchup = pair.replace(' ', '')
                if club:
                    team = TEAM_CODES.get(compact(club))
                if not day or not matchup or team not in matchup.split('@'):
                    continue
                entry = reports.setdefault((day, matchup, team), {'submitted': False, 'players': {}, 'partial': False})
                if 'notyetsubmitted' in compact(name + status + reason):
                    entry['submitted'] = False
                elif name and status in STATUSES:
                    last, comma, first = name.partition(',')
                    display = (first.strip() + ' ' + last.strip()) if comma else name
                    entry['players'][display] = status
                    entry['submitted'] = True
                elif compact(name + status + reason) in ('none', 'noinjuries', 'na'):
                    entry['submitted'] = True
                elif name or status:
                    entry['partial'] = True
    if not reports:
        raise ValueError('No team reports found')
    return reports


def latest_report(now=None):
    now = now or datetime.now(timezone.utc)
    slot = datetime.fromtimestamp(int(now.timestamp()) // 900 * 900, timezone.utc)
    for offset in range(4):
        stamp = (slot - timedelta(minutes=15 * offset)).astimezone(ET)
        url = REPORT_BASE + stamp.strftime('%Y-%m-%d_%I_%M%p') + '.pdf'
        response = requests.get(url, timeout=(2, 4))
        if response.status_code in (403, 404):
            continue
        response.raise_for_status()
        if not response.content.startswith(b'%PDF-'):
            raise ValueError('Unexpected NBA report format')
        try:
            return stamp, url, parse_report(response.content, stamp)
        except pdfplumber.utils.exceptions.PdfminerException as exc:
            raise ValueError('Unreadable NBA injury report') from exc
    raise ValueError('No recent official report found')


@dataclass
class TeamInjuries:
    submitted: bool
    complete: bool
    statuses: dict = field(default_factory=dict)
    key_minutes: dict = field(default_factory=dict)
    questionables: list = field(default_factory=list)
    unverified: list = field(default_factory=list)
    coverage_notes: list = field(default_factory=list)


def pending_key_players(observations):
    """Key unresolved players, including excluded players who could return."""
    rows = []
    for team, info in observations.items():
        listed = {q[2]: (q[3], q[4]) for q in info.questionables}
        minutes = {**listed, **info.key_minutes}
        for name, values in minutes.items():
            status = info.statuses.get(name, 'Questionable' if name in listed else None)
            if status in ('Questionable', 'Doubtful'):
                rows.append(dict(Team=team, Player=name, Status=status,
                                 Minutes=values[0] if values is not None else None))
    return sorted(rows, key=lambda row: (row['Team'], row['Player']))


def _approved_records(game, bundle):
    """Full, validated approvals for this exact game, including profile-less rows."""
    if not bundle:
        return {}
    day = str(pd.Timestamp(game['GameTimeUTC']).tz_convert(ET).date())
    away, home = game['Away'], game['Home']
    away_id, home_id = TEAM_IDS.get(away), TEAM_IDS.get(home)
    matches = [g for g in bundle.get('games', []) if g['game_date'] == day
               and g['away_team_id'] == away_id and g['home_team_id'] == home_id]
    if len(matches) != 1:
        return {}
    key = matches[0]['game_key']
    rotations = {}
    for team, tid, opponent in ((away, away_id, home_id), (home, home_id, away_id)):
        records = [r for r in bundle.get('approvals', []) if r['game_key'] == key
                   and r['game_date'] == day and r['team'] == team
                   and r['team_id'] == tid and r['opponent_id'] == opponent]
        if len(records) == 1:
            players = records[0]['players']
            if abs(sum(p['minutes'] for p in players) - 240) < 1e-6:
                rotations[team] = records[0]
    return rotations


def _approved_rotations(game, bundle):
    return {team: rec['players'] for team, rec in _approved_records(game, bundle).items()}


def changes_since_approval(game, bundle, roster, observations, stamp, now):
    """Catch actionable first-read changes without inferring a return from an omitted row."""
    if not bundle or not timedelta(0) <= now - stamp < timedelta(minutes=30):
        return []
    changes = []
    for team, record in _approved_records(game, bundle).items():
        info = observations.get(team)
        if not info or not info.submitted:
            continue
        try:
            approved = pd.Timestamp(record['approved_at'])
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
        if approved.tzinfo is None or not approved < stamp:
            continue
        names = roster.loc[roster.TEAM_ABBREVIATION.eq(team)].set_index('PLAYER_ID').PLAYER_NAME.to_dict()
        prior = {}
        for p in record['players']:
            name = names.get(p['player_id'], p['player_name'])
            prior.setdefault(compact(name), []).append(p.get('injury_status'))
        for name, status in info.statuses.items():
            matches = prior.get(compact(name), [])
            if len(matches) != 1 or info.key_minutes.get(name) is None:
                continue
            before = matches[0]
            important = {'Questionable', 'Doubtful', 'Out'}
            if (status in STATUSES and status != before and
                    (status in important or before in important)):
                changes.append((team, name, before if before in STATUSES else None, status))
    return sorted(changes)


def injury_check_delay(report, now):
    """Wake at quarter-hour boundaries. Retry a missing edition while the app is open."""
    seconds = now.timestamp()
    until_next = 900 - (seconds % 900)
    current_slot = seconds - (seconds % 900)
    if not report or report[0].timestamp() < current_slot:
        return min(30, until_next)
    return min(240, until_next)


def _excluded_from_rotation(name, rotation, automatic):
    """An omitted player is inactive in a complete approved 240-minute rotation."""
    if rotation is None:
        return False
    matches = [p for p in rotation if compact(p['player_name']) == compact(name)]
    if not matches:
        return True
    return (len(matches) == 1 and matches[0]['minutes'] == 0
            and automatic.get(matches[0]['player_id'], 0) == 0)


def game_injuries(game, reports, roster, automatic, bundle):
    """Match each official status to this game's roster, approvals and minutes."""
    away, home, tip = game['Away'], game['Home'], game['GameTimeUTC']
    day = pd.Timestamp(tip).tz_convert(ET).date()
    pair = f'{away}@{home}'
    approved = for_matchup(bundle, roster, away, home, tip)
    rotations = _approved_rotations(game, bundle)
    observations = {}
    for team in (away, home):
        entry = reports.get((day, pair, team), {})
        submitted = entry.get('submitted', False)
        info = TeamInjuries(submitted, submitted and not entry.get('partial', False))
        observations[team] = info
        if not submitted:
            continue
        if entry['partial']:
            info.unverified.append(f'{team} report incomplete')
        names = {}
        for player in roster[roster.TEAM_ABBREVIATION.eq(team)].itertuples():
            for alias in (player.PLAYER_NAME, getattr(player, 'WorkbookPlayerName', None)):
                if pd.notna(alias):
                    names.setdefault(compact(alias), set()).add(player.PLAYER_NAME)
            minutes = approved.get(player.PLAYER_ID, automatic.get(player.PLAYER_ID))
            known = [m for m in (minutes, player.PROJECTED_MIN) if pd.notna(m)]
            if known and max(known) >= KEY_MINUTES:
                info.key_minutes[player.PLAYER_NAME] = (minutes, max(known))
            elif len(known) < 2:
                info.key_minutes[player.PLAYER_NAME] = None
        for reported, status in entry['players'].items():
            matches = names.get(compact(reported), set())
            if len(matches) != 1:
                rotation = rotations.get(team)
                approved_matches = [p for p in (rotation or [])
                                    if compact(p['player_name']) == compact(reported)]
                if not matches and len(approved_matches) == 1:
                    # Identity and role importance can be checked from the full
                    # approval without requiring a prop-model statistical profile.
                    player = approved_matches[0]
                    minutes = automatic.get(player['player_id'], player['minutes'])
                    known = [m for m in (minutes, player['minutes']) if pd.notna(m)]
                    info.statuses[reported] = status
                    if known and max(known) >= KEY_MINUTES:
                        info.key_minutes[reported] = (minutes, max(known))
                    elif not known:
                        info.key_minutes[reported] = None
                    if status == 'Out' and any(m > 0 for m in known):
                        info.complete = False
                        info.unverified.append(f'{reported} ({team})')
                    if status == 'Questionable' and info.key_minutes.get(reported) is not None:
                        info.questionables.append((pair, team, reported, *info.key_minutes[reported]))
                    info.coverage_notes.append(f'{reported} ({team}): status matched using approved rotation')
                    continue
                if not matches and not approved_matches and status in ('Available', 'Probable'):
                    info.statuses[reported] = status
                    info.coverage_notes.append(f'{reported} ({team}): {status.lower()}; roster profile pending')
                    continue
                # Unknown is not generally zero. Only a confirmed Out plus the
                # exact game's complete approval establishes exclusion. Q and
                # Doubtful players can still return, even with zero minutes.
                if (not matches and status == 'Out'
                        and _excluded_from_rotation(reported, rotations.get(team), automatic)):
                    info.statuses[reported] = status
                    continue
                info.complete = False  # Ambiguous identity or unresolved availability without rotation evidence.
                info.unverified.append(f'{reported} ({team})')
                continue
            name = next(iter(matches))
            info.statuses[name] = status
            if status == 'Questionable' and name in info.key_minutes:
                if info.key_minutes[name] is None:
                    info.unverified.append(f'{name} ({team})')
                else:
                    info.questionables.append((pair, team, name, *info.key_minutes[name]))
    return observations


def slate_questionables(games, reports, roster, projections, bundle):
    rows, pending, unverified = [], [], []
    automatic = projections.set_index('PLAYER_ID')['Projected minutes'].to_dict()
    for game in games:
        for team, info in game_injuries(game, reports, roster, automatic, bundle).items():
            rows.extend(info.questionables)
            unverified.extend(info.unverified)
            if not info.submitted:
                pending.append(team)
    return rows, pending, unverified


def injury_alert_changes(previous, stamp, observations):
    """Compare verified editions for one game. First sighting establishes a quiet baseline."""
    if previous is not None and stamp <= previous[0]:
        return previous, []
    old_teams = previous[1] if previous else {}
    updated, changes = {}, []
    for team, info in observations.items():
        old = old_teams.get(team, {})
        if not info.submitted:
            updated[team] = old
            continue
        current = info.statuses
        if previous is not None:
            for name, status in current.items():
                before = old.get(name)
                if (info.key_minutes.get(name) is not None and before != status
                        and (before is not None or status != 'Available')):
                    changes.append((team, name, before, status))
            if info.complete:
                for name in old.keys() - current.keys():
                    if info.key_minutes.get(name) is not None and old[name] != 'Available':
                        changes.append((team, name, old[name], 'Off report'))
        updated[team] = current.copy() if info.complete else {**old, **current}
    return (stamp, updated), sorted(changes)
