"""Independent public box input for the passing review. Never writes grading data."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd

from matchup_data import verified_box
from live_projections import ESPN, fetch_json

BASE = f'{ESPN}/site/v2/sports/basketball/nba/'
ET = ZoneInfo('America/New_York')


def recent_boxes(through, history, fetch=fetch_json, days=14, verified=None):
    """Check recent finals independently. Retain old games on partial outages."""
    year = through.year + (through.month >= 9)
    dates = [through - timedelta(days=i) for i in range(days)]
    dates = [d for d in dates if d >= through.replace(year=year-1, month=9, day=1)]
    # Recheck missing identities and corrections without re-downloading every
    # completed game every hour. Use only rows previously checked against boxes.
    complete = set()
    if verified is not None and not history.empty:
        from public_opportunities import passing_matches, reconcile_passing
        from edge_review_sources import matched_review_boxes
        known = matched_review_boxes(history, passing_matches(history))
        known['day'] = known.day.astype(str)
        checked = reconcile_passing(verified, known)
        count = known.groupby('GAME_ID').size()
        complete = set(count.index[count.eq(checked.groupby('GAME_ID').size().reindex(count.index))])

    missing_days = set()
    known_games = set(history.GAME_ID) if not history.empty else set()

    def finish(frame):
        # Failed events never enter the row denominator. Report them separately
        # so a mostly complete slate cannot hide a missing game.
        frame.attrs['incomplete_days'] = sorted(missing_days)
        return frame

    def slate(day):
        try:
            events = fetch(BASE + 'scoreboard?dates=' + day.strftime('%Y%m%d') + '&limit=100')['events']
            return [(str(e['id']), day) for e in events if str(e['id']).isdecimal()
                    and e['competitions'][0]['status']['type']['completed'] is True
                    and e['competitions'][0]['status']['type']['name'].startswith('STATUS_FINAL')]
        except Exception as exc:
            missing_days.add(day.isoformat())
            print(f'::warning::{day} scoreboard unavailable ({type(exc).__name__})')
            return []

    def game(item):
        gid, day = item
        try:
            rows = verified_box(fetch(BASE + 'summary?event=' + gid), year, gid)
            if rows and datetime.fromisoformat(rows[0]['GAME_DATE']).astimezone(ET).date() != day:
                raise ValueError('Unexpected game date')
            return rows
        except Exception as exc:
            if gid not in known_games:
                missing_days.add(day.isoformat())
            print(f'::warning::{day} game {gid} unavailable ({type(exc).__name__})')
            return []

    with ThreadPoolExecutor(max_workers=4) as pool:
        games = {gid: day for result in pool.map(slate, dates) for gid, day in result}
        pending = [(gid, day) for gid, day in games.items() if gid not in complete or day == through]
        if games and not pending:
            return finish(history.copy())
        rows = [row for result in pool.map(game, pending) for row in result]
    if not rows:
        raise ValueError('No fresh regular-season boxes in the review window')
    fresh = pd.DataFrame(rows)
    if not history.empty:
        fresh = pd.concat([history[~history.GAME_ID.isin(fresh.GAME_ID)], fresh], ignore_index=True)
    if fresh.duplicated(['GAME_ID','ESPN_PLAYER_ID']).any():
        raise ValueError('Ambiguous box identities')
    return finish(fresh)
