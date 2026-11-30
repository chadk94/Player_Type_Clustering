"""Schedule-only back-to-back labels; no projection or ranking adjustments."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import streamlit as st

from background_feed import BackgroundFeed
from import_minutes import TEAM_IDS
from live_projections import ESPN, fetch_json
from schedule_feed import validate_daily_schedule


def teams_playing(payload, season, day):
    frame = validate_daily_schedule(payload, int(season[:4]) + 1, day, include_completed=True)
    # Finals count as yesterday's game; games that did not take place do not.
    frame = frame.loc[~frame.GameStatus.str.contains('postpon|cancel|suspend', case=False, na=False)]
    return {team for team, team_id in TEAM_IDS.items() if team_id in set(frame.TEAM_ID)}


def load_b2b_context(season, day, fetcher=fetch_json):
    def read(offset):
        adjacent = day + timedelta(days=offset)
        payload = fetcher(f'{ESPN}/site/v2/sports/basketball/nba/scoreboard?dates={adjacent:%Y%m%d}')
        return teams_playing(payload, season, adjacent)
    with ThreadPoolExecutor(max_workers=2) as pool:
        previous, following = list(pool.map(read, (-1, 1)))
    return {'previous': previous, 'following': following}


def b2b_label(team, context):
    if not context:
        return ''
    back, front = team in context['previous'], team in context['following']
    if back and front:
        return 'B2B back & front end'
    return 'B2B back end' if back else 'B2B front end' if front else ''


@st.cache_resource(show_spinner=False)
def schedule_worker(season, day):
    return BackgroundFeed()


@st.fragment(run_every=10)
def render_team_edge_heading(ui, team, count, season, day):
    # Both teams share one cached slate read. Network delays never block the
    # table; only these small headings rerender when the schedule arrives.
    snapshot = schedule_worker(season, day).read(
        lambda: load_b2b_context(season, day), refresh_after=300)
    label = b2b_label(team, snapshot.value)
    ui.subheader(f'{team}{" · " + label if label else ""} — {count} edges')
    if snapshot.value is None:
        ui.caption('Checking B2B schedule…' if snapshot.pending else 'B2B schedule temporarily unavailable.')
    elif snapshot.error:
        ui.caption('B2B status uses the last verified schedule; refresh pending.')
