"""Public opportunity counts and strictly pregame season totals; contains no bets."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matchup_data import load_game_logs, bundled_box_rows, verified_box
from live_projections import ESPN, fetch_json, parse_standings, match_player_stats
from assist_opportunities import fetch_passing_day
from public_rebound_chances import enrich_boxes

CACHE = ROOT.parent / 'public-opportunity-cache'


class CompletedSchedules:
    """Collect the actual IDs from load_game_logs' schedule hook without caching responses."""
    def __init__(self):
        self.by_team = {}

    def get(self, key, games, fetch, validate):
        ids = fetch()
        self.by_team[key[2]] = frozenset(ids)
        return ids

    def require_complete(self, year, boxes, meta):
        scheduled = set().union(*self.by_team.values())
        loaded = set(boxes.GAME_ID)
        missing = scheduled - loaded
        if (meta['errors'] or len(scheduled) != meta['scheduled_completed_games']
                or len(loaded) != meta['loaded_games'] or loaded - scheduled):
            raise ValueError('Season history incomplete: ' + '; '.join(meta['errors'])[:500])
        if not missing:
            return
        # ESPN counts the Cup final as type 2, while verified_box deliberately
        # omits it from season rates. The daily grading file still includes it.
        if len(missing) == 1:
            event, = missing
            raw = fetch_json(f'{ESPN}/site/v2/sports/basketball/nba/summary?event={event}')
            header = raw['header']
            note = header.get('gameNote', '').strip().lower()
            status = header['competitions'][0]['status']['type']
            if ('cup' in note and ('championship' in note or note.endswith('cup final'))
                    and status.get('completed') is True and status.get('name', '').startswith('STATUS_FINAL')
                    and verified_box(raw, year, event) == []):
                print(f'Verified NBA Cup final {event} excluded from regular-season rates.', flush=True)
                return
        raise ValueError('Missing completed season boxes: ' + ', '.join(sorted(missing))[:500])


def reconcile_passing(rows, boxes):
    # Pandas treats missing join keys as equal. Two unmatched players in the
    # same game must not look like one duplicated NBA tracking identity.
    keys = ['PLAYER_ID', 'GAME_ID']
    known = boxes.dropna(subset=keys)
    joined = rows.dropna(subset=keys).merge(
        known[keys + ['day', 'AST', 'MIN']], on=keys,
        suffixes=('', '_box'), validate='one_to_one')
    return joined[joined.GP.eq(1) & joined.GAME_DATE.eq(joined.day)
                  & joined.AST.eq(joined.AST_box)
                  & (joined.MIN-joined.MIN_box).abs().le(.5+1/60)]


def passing_matches(boxes):
    """Resolve only public roster identities. No betting or dashboard inputs."""
    roster = pd.read_csv(ROOT / 'preseason_archetypes.csv')[['PLAYER_ID', 'PLAYER_NAME', 'WorkbookPlayerName']]
    extra = pd.read_csv(ROOT / 'data/roster_additions.csv')[['PLAYER_ID', 'PLAYER_NAME']]
    roster = pd.concat([roster, extra], ignore_index=True).drop_duplicates('PLAYER_ID')
    roster.WorkbookPlayerName = roster.WorkbookPlayerName.fillna(roster.PLAYER_NAME)
    identities = boxes.sort_values('GAME_DATE').drop_duplicates('ESPN_PLAYER_ID', keep='last')
    return match_player_stats(roster, identities)


def prepare(year, refresh_days=()):
    """Refresh public season boxes once per run; keep verified passing on failures."""
    CACHE.mkdir(exist_ok=True)
    saved = CACHE / f'boxes-{year}.csv.gz'
    archive = pd.read_csv(saved, dtype={'GAME_ID': str, 'ESPN_PLAYER_ID': str}) if saved.exists() else bundled_box_rows(year)
    # Re-fetch the publication window so official scoring corrections reach season totals.
    if refresh_days and archive is not None and not archive.empty:
        dates = pd.to_datetime(archive.GAME_DATE, utc=True).dt.tz_convert('America/New_York')
        archive = archive.loc[~dates.dt.strftime('%Y-%m-%d').isin(refresh_days)]
    teams = parse_standings(fetch_json(f'{ESPN}/v2/sports/basketball/nba/standings?season={year}&seasontype=2'), year)
    schedules = CompletedSchedules()
    counts = dict(zip(teams.ESPN_TEAM_ID, teams.GAMES_PLAYED))
    boxes, meta = load_game_logs(year, teams.ESPN_TEAM_ID, archive=archive,
                                 game_counts=counts, team_cache=schedules)
    schedules.require_complete(year, boxes, meta)
    boxes.to_csv(saved, index=False)
    boxes['day'] = pd.to_datetime(boxes.GAME_DATE, utc=True).dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d')
    matches = passing_matches(boxes)
    boxes['PLAYER_ID'] = boxes.ESPN_PLAYER_ID.map({str(v.ESPN_PLAYER_ID): int(k) for k, v in matches.items()})
    passing_path = CACHE / f'passing-{year}.csv.gz'
    source = passing_path if passing_path.exists() else ROOT / f'data/review_passing_{year-1}-{year%100:02d}.csv.gz'
    prior = pd.read_csv(source, dtype={'GAME_ID': str}) if source.exists() else pd.DataFrame(
        columns=['PLAYER_ID','GAME_ID','GAME_DATE','GP','MIN','AST','POTENTIAL_AST','PASSES_MADE'])
    # Retry recent days and dates absent from the verified checkpoint. A timeout
    # retains old verified records; absent records remain explicitly unavailable.
    days = sorted(set(boxes.day))
    previous_dates = set(prior.GAME_DATE)
    refresh = [d for d in days if d not in previous_dates or d in days[-3:]]
    season = f'{year-1}-{year%100:02d}'
    def passing(day):
        try:
            frame = fetch_passing_day(season, date.fromisoformat(day))
            day_boxes = boxes[boxes.day.eq(day) & boxes.PLAYER_ID.notna()]
            result = []
            for b in day_boxes.itertuples():
                if b.PLAYER_ID not in frame.index: continue
                p = frame.loc[b.PLAYER_ID]
                if p.GP != 1 or p.AST != b.AST or abs(p.MIN-b.MIN) > .5+1/60: continue
                result.append(dict(PLAYER_ID=int(b.PLAYER_ID), GAME_ID=b.GAME_ID, GAME_DATE=day,
                                   GP=1, MIN=p.MIN, AST=p.AST, POTENTIAL_AST=p.POTENTIAL_AST, PASSES_MADE=p.PASSES_MADE))
            return result
        except Exception as exc:
            print(f'{day}: passing unavailable ({type(exc).__name__}); retaining verified rows', flush=True)
            return []
    with ThreadPoolExecutor(max_workers=4) as pool:
        fresh = [r for rows in pool.map(passing, refresh) for r in rows]
    tracked = pd.concat([prior, pd.DataFrame(fresh)], ignore_index=True).drop_duplicates(['PLAYER_ID', 'GAME_ID'], keep='last')
    tracked.to_csv(passing_path, index=False)
    # Independently reconcile both current and prior tracking to official boxes.
    verified = reconcile_passing(tracked, boxes)
    print(f'Opportunity history: {len(boxes)} boxes, {len(verified)} verified passing rows', flush=True)
    return enrich_boxes(boxes, year, CACHE), verified


def for_day(day, context):
    boxes, passing = context
    result = {}
    for b in boxes[boxes.day.eq(day)].itertuples():
        history = boxes[boxes.ESPN_PLAYER_ID.eq(b.ESPN_PLAYER_ID) & boxes.day.lt(day)]
        totals = history[['FGM','FGA','FG3M','FG3A','FTM','FTA']].sum()
        old_pass = passing[passing.PLAYER_ID.eq(b.PLAYER_ID) & passing.day.lt(day)]
        current = passing[passing.PLAYER_ID.eq(b.PLAYER_ID) & passing.GAME_ID.eq(b.GAME_ID)]
        reb_history = history[history.REB_CHANCES.notna()] if 'REB_CHANCES' in history else history.iloc[:0]
        chances = getattr(b, 'REB_CHANCES', None)
        record = dict(version=1, date=day, game_id=b.GAME_ID, espn_id=b.ESPN_PLAYER_ID,
                      prior_games=len(history), prior_through=history.day.max() if len(history) else None,
                      fg2_attempts=int(b.FGA-b.FG3A), fg3_attempts=int(b.FG3A), ft_attempts=int(b.FTA),
                      prior_fg2_made=int(totals.FGM-totals.FG3M), prior_fg2_attempts=int(totals.FGA-totals.FG3A),
                      prior_fg3_made=int(totals.FG3M), prior_fg3_attempts=int(totals.FG3A),
                      prior_ft_made=int(totals.FTM), prior_ft_attempts=int(totals.FTA),
                      potential_assists=int(current.iloc[0].POTENTIAL_AST) if len(current)==1 else None,
                      prior_passing_games=len(old_pass), prior_assists=int(old_pass.AST.sum()),
                      prior_potential_assists=int(old_pass.POTENTIAL_AST.sum()),
                      rebound_chances=int(chances) if chances is not None and pd.notna(chances) else None,
                      prior_rebounding_games=len(reb_history), prior_rebounds=int(reb_history.REB.sum()),
                      prior_rebound_chances=int(reb_history.REB_CHANCES.sum()) if len(reb_history) else 0)
        result[(b.GAME_ID,b.ESPN_PLAYER_ID)] = record
    return result
