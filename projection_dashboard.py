"""Streamlit player-stat projections, opponent previews and sportsbook comparison."""
from datetime import datetime, timezone
from functools import lru_cache, partial
from edge_calculation_cache import GameCalculationCache, source_deadlines, fingerprint, game_references
from edge_precompute import IdleEdges, saved_game_inputs, yield_to_dashboard
from background_feed import BackgroundFeed
from injury_audio import voice_clip
import steal_calibration
import threes_volume as volume
import rebound_assignments as assignments
from steal_deflections import StealDeflectionFeed, POLICY_VERSION as STEAL_POLICY_VERSION
from block_history import prior_samples as block_prior_samples, POLICY_VERSION as BLOCK_POLICY_VERSION
from pathlib import Path
import tempfile
import hashlib
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

from live_projections import (CompletedTeamCache, ESPN, STAT_NAMES, build_projections, fetch_json, load_live_state, match_player_stats, name_key, regular_season_matchups, next_from_matchups, round_projected_minutes)
from archetype_fallback import build_archetype_priors
from roster_membership import roster_on_date, roster_for_approved_games, add_roster_profiles
from season_pipeline import ROOT, SEASON, OPENING_GAMES, apply_roster_rules
from matchup_data import bundled_box_rows, load_game_logs
from league_snapshot import LeagueSnapshot, FEED_ERRORS
from matchup_projections import (assign_game_archetypes, matchup_effects, apply_matchup, HEAT_STATS,
                                 prior_season_profiles, matchup_prior_games, MATCHUP_PRIOR_GAMES, MATCHUP_POLICY_VERSION)
from rotowire_fallback import normalize_rotowire, read_rotowire_csv
from FanduelScrape import get_odds_api_key
from market_points import market_targets, apply_market_points
from saved_sportsbook_lines import (read_saved_feed, cached_feed, render_source, uses_saved_lines, edge_price_summary,
                                    source_notice, SOURCE, SAVED)
from edge_minutes import add_minutes_cushion
from edge_minutes_flags import forecast_index
from team_assists import apply_team_assists
from assist_opportunities import adjusted_assist_samples, DailyPassingFeed, POLICY_VERSION as ASSIST_POLICY_VERSION
from team_threes import apply_team_threes
from career_shooting import SHOOTING_POLICY_VERSION
from player_rate_priors import PLAYER_RATE_POLICY_VERSION
from team_rebounds import apply_team_rebounds, lineup_rebound_shares, REBOUND_METADATA
from team_rate_blend import (season_rates, blend_team_rates, PRIOR_GAMES, POLICY_VERSION,
                            DEFENSIVE_PRIOR_GAMES, DEFENSIVE_FULL_CURRENT_GAMES)
from team_projection_view import upcoming_team_games, team_projection_tables, TEAM_STATS, TEAM_GAME_RETENTION
from defensive_recency import comparison_rates
from defensive_recency_view import render_trial as render_defensive_trial
from slate_player_view import PLAYER_SORTS, rank_slate_players
from sportsbook_edges import scheduled_book_games, game_edges, filter_game_edges, add_play_ev, EDGE_STATS, EVENT_TIME_TOLERANCE
from sportsbook_injuries import (KEY_MINUTES, game_injuries, injury_alert_changes, latest_report,
                                 pending_key_players, changes_since_approval, injury_check_delay)
from edge_rating_table import group_player_edges, render_edge_table
from team_player_minutes import render_player_grid
from edge_review import assess_edges, filter_review, unavailable_review, reference_lookup, REVIEW_VIEWS, CONFIG as REVIEW_CONFIG
from opponent_history import history_index, add_opponent_history
from edge_review_sources import (MinutesReferenceFeed, parse_minutes, review_passing,
                                 fetch_review_backup, review_backup_status)
from tabs_minutes import render_tabs_comparison, export_day
from tabs_lineups import browser_lineups, match_lineups, starting_fives, show_starters
from tabs_news import render_tabs_news, recent_news, reconcile_news
from tabs_minutes_status import render_tabs_minutes_status
from tabs_projection_review import add_tabs_projection_review, tabs_projection_coverage
from minutes_blend import minutes_plan
from todays_plays import render_shortlist
from news_watch import monitor_watches, render_watch_ledger
from play_previews import preview_frames, preview_cards, preview_batch, recheck_saved_plays
from projection_tabs import LABELS, PAGE_KEY, render_projection_pages
from opinions import render_opinions
import role_changes as roles
from role_changes_view import render_roles, saved_rules
from projection_presentation import (over_line_label, player_matchup_rating,
                                     PROJECTION_GAP_LABEL, PROJECTION_GAP_HELP)
from recent_role import recent_role_comparison, add_recent_columns, DISPLAY_COLUMNS as RECENT_COLUMNS, CAPTION as RECENT_CAPTION
from points_probability import (game_quote_probabilities, PROBABILITY_COLUMNS)
from prop_distributions import COUNT_STATS, prop_quote
from points_tracking import snapshot as probability_snapshot, render_probability_tracking
from opponent_selection import render_opponent_selector
from player_navigation import (apply_pending_navigation, selected_game_context,
                               render_player_navigation, queue_player_selection, send_player_navigation)
from approved_minutes import (WAITING_FOR_BROWSER, render_import, for_matchup, approved_absences_for_matchup, activated_rotations,
                              projection_gaps, game_minutes_caption, unmatched_minutes_message, blocked_matchup_message)
from import_minutes import TEAM_IDS
from schedule_feed import load_daily_schedule, ScheduleMemory
from b2b_schedule import render_team_edge_heading
from sportsbook_lines import (BOOKS, SELECTABLE_BOOKS, MARKETS, projection_markets, OVER_ONLY_QUOTE_BASES, OddsFeedError, read_feed, next_matchup,
                              game_quotes, player_quotes, compare_with_book, comparison_style, TEAM_NAMES)


@st.cache_resource(show_spinner=False)
def verified_league():
    # Kept outside the refreshable ESPN caches, like verified_schedules().
    return LeagueSnapshot()


@st.cache_resource
def public_team_cache():
    return CompletedTeamCache()


@st.cache_data(ttl=300, show_spinner=False)
def live_state(season):
    return load_live_state(season, public_team_cache())


@st.cache_resource
def steal_feed(season):
    return StealDeflectionFeed(season, Path(tempfile.gettempdir()) / "nba-steal-deflections")


@st.cache_resource
def passing_feed():
    return DailyPassingFeed(cache_dir=Path(tempfile.gettempdir()) / 'nba-passing-days')


@st.cache_resource(show_spinner=False)
def review_backup_feed(season):
    return BackgroundFeed()


def review_backup_interval(backup, checked_at):
    """Retry a cold or lagging review source sooner without blocking a render."""
    if backup is None or backup.empty:
        return 60
    today = checked_at.astimezone(ZoneInfo('America/New_York')).date()
    last = datetime.fromisoformat(backup.GAME_DATE.max()).date()
    return 120 if (today-last).days > 1 else 600


def review_backup(season, *, cached_only=False):
    feed = review_backup_feed(season)
    if cached_only:
        return feed.peek()
    return feed.read(partial(fetch_review_backup, season), refresh_after=review_backup_interval).value


@st.cache_resource
def minutes_review_feed():
    return MinutesReferenceFeed()


def edge_review_inputs(game, roster, game_projections, bundle, logs, matches, *, cached_only=False):
    """Optional sources are read only on Edges; background fetches never block."""
    if st.session_state.get('edges_minutes_source','TabsNBA')=='TabsNBA':
        references=st.session_state.get('tabs_minutes_reference')
    elif not cached_only:
        page=minutes_review_feed().read()
        references=parse_minutes(page[0],roster,[game],page[1]) if page else None
    else:
        references=None
    report=edge_injury_report(cached_only=True) if cached_only else edge_injury_report()
    info=game_injuries(game,report[2],roster,game_projections.set_index('PLAYER_ID')['Projected minutes'].to_dict(),bundle) if report else None
    ids=set(game_projections.PLAYER_ID)
    selected_matches={pid:p for pid,p in matches.items() if pid in ids}
    def read_days(season, days):
        feed = passing_feed()
        return feed.peek(season, days) if cached_only else feed.read(season, days, timeout=0)
    passing=review_passing(SEASON,logs,selected_matches,read_days,
                           backup=review_backup(SEASON,cached_only=cached_only)) if not logs.empty else None
    return references,info,report[0] if report else None,passing


@st.cache_data(ttl=300, max_entries=3, show_spinner=False)
def dashboard_assist_samples(season, roster, players, logs):
    matches = match_player_stats(roster, players)
    ids = pd.Series({pid: str(row.ESPN_PLAYER_ID) for pid, row in matches.items()}, dtype=str)
    unique = ids[~ids.duplicated(keep=False)]
    return adjusted_assist_samples(season, logs, dict(zip(unique, unique.index)), passing_feed().read)


@st.cache_resource(show_spinner=False)
def injury_report_feed():
    return BackgroundFeed()


def edge_injury_report(*, cached_only=False):
    if cached_only:
        return injury_report_feed().peek()
    return injury_report_feed().read(latest_report, refresh_after=injury_check_delay).value


@lru_cache(maxsize=1)
def injury_voice_component(runtime):
    # Register the generic test clip once. Quiet polls carry no audio.
    preview = voice_clip('Voice test. Spoken alerts are on.')
    return st.components.v2.component('injury_alert_voice_v3',
        html=f'<div><button type="button" class="preview" data-clip="{preview}">Test voice</button> '
             '<button type="button" class="mute">Mute voice</button> '
             '<span role="status"></span></div>',
        css='button { font: inherit; color: var(--st-text-color); background: var(--st-background-color); '
            'border: 1px solid var(--st-border-color, #8888); border-radius: .4rem; padding: .3rem .65rem; cursor: pointer }'
            'span { font-size: .875rem }',
        js=Path(__file__).with_name('injury_alert_voice.mjs').read_text())


def render_injury_voice(game_ids, report=None, messages=(), *, events=()):
    injury_voice_component(st.runtime.get_instance())(key='injury_voice_control',
        data={'games': sorted(game_ids), 'report': report, 'messages': list(messages), 'events': list(events),
              'clips': [voice_clip(message) for message in messages]},
        height='content' if game_ids else 0)


@st.fragment(run_every='15s')
def render_edge_injuries(ui, game, games, roster, projections, bundle):
    now = pd.Timestamp.now(tz='UTC')
    upcoming = [g for g in games if g['GameTimeUTC'] > now]
    watching = st.session_state.get('news_watch_active', False)
    if not upcoming:
        st.session_state.pop('injury_alert_history', None)
        st.session_state.pop('tabs_news_history', None)
        if watching:
            render_tabs_news()
        else:
            st.session_state.pop('tabs_news_last', None)
        render_injury_voice(())
        return
    selected = game if game is not None and game['GameTimeUTC'] > now else None
    summary_panel, settings = ui.columns([2, 1], vertical_alignment='center')
    controls = settings.expander('Injury alerts & voice', expanded=False)
    with controls:
        scope = ui.radio('Injury alerts', ['All games on this slate', 'Selected game', 'Off'],
                         key='injury_alert_scope', horizontal=True, label_visibility='collapsed')
        ui.caption(f'{KEY_MINUTES} minutes or more in either rotation. TabsNBA gives early alerts. Only NBA reports confirm status. Checks continue while the app is open.')
    history = st.session_state.setdefault('injury_alert_history', {})
    # The schedule and the different sportsbooks can give one game different IDs.
    def alert_key(g):
        day = pd.Timestamp(g['GameTimeUTC']).tz_convert('America/New_York').date()
        return (day, g['Away'], g['Home'])
    seen = st.session_state.setdefault('injury_alert_seen_games', set())
    seen.intersection_update(alert_key(g) for g in upcoming)
    active_ids = {g['id'] for g in upcoming if scope == 'All games on this slate'
                  or (scope == 'Selected game' and g == selected)}
    active_keys = {alert_key(g) for g in upcoming if g['id'] in active_ids}
    for old_id in history.keys() - active_keys:
        del history[old_id]
    if not selected and not active_ids:
        with controls:
            if watching:
                render_tabs_news()
            render_injury_voice(())
        return
    use_tabs = bool(active_ids) and st.session_state.get('tabs_minutes_mode') != 'CSV upload'
    with controls:
        news = recent_news(render_tabs_news(), now) if use_tabs or watching else {}
    news_history = st.session_state.setdefault('tabs_news_history', {})
    for old_key in news_history.keys() - {alert_key(g) for g in upcoming}:
        del news_history[old_key]
    pending_news = []
    report = edge_injury_report()
    stamp, url, teams_reported = report or (None, None, {})
    automatic = projections.set_index('PLAYER_ID')['Projected minutes'].to_dict()
    selected_teams = {}
    spoken, voice_events = [], []
    def announce(text, game_key, team, player, status, when):
        day, away, home = game_key
        spoken.append(text)
        voice_events.append(dict(key=f'{day}:{away}@{home}:{team}:{player}',
                                 status=status, at=int(when.timestamp()*1000)))
    team_names = {code: name for name, code in TEAM_NAMES.items()}
    for fixture in upcoming:
        game_id = fixture['id']
        if game_id not in active_ids and fixture != selected:
            continue
        observations = game_injuries(fixture, teams_reported, roster, automatic, bundle)
        if fixture == selected:
            selected_teams = observations
        if game_id not in active_ids:
            continue
        key = alert_key(fixture)
        changes = []
        if stamp and now - stamp < pd.Timedelta(minutes=30):
            history[key], changes = injury_alert_changes(history.get(key), stamp, observations)
            if key not in seen and (bundle or changes):
                if not changes:
                    changes = changes_since_approval(fixture, bundle, roster, observations, stamp, now)
                seen.add(key)
        if use_tabs and (news or news_history.get(key)):
            changes, fresh, pending = reconcile_news(
                fixture, news, roster, automatic, bundle, now, stamp, observations,
                changes, news_history.setdefault(key, {}))
            for team, name, at, status, minutes in pending:
                local = at.astimezone(ZoneInfo('America/Denver'))
                mins = f' · {minutes:g} min' if pd.notna(minutes) else ''
                line = f"{name} ({team}) · {status}{mins} · {fixture['Away']} @ {fixture['Home']} · {local:%I:%M %p %Z}"
                pending_news.append((at, line))
                if (team, name, at, status, minutes) in fresh:
                    ui.toast('TabsNBA · Early alert — ' + line, icon='🔔', duration='long')
                    announce(f"Tabs early alert. {team_names.get(team, team)}. {name} is now {status.lower()}.",
                             key, team, name, status, at)
        if changes:
            updates = [f"{name} ({team}) · {before + ' → ' if before else 'Reported '}{after}"
                     for team, name, before, after in changes]
            local = stamp.astimezone(ZoneInfo('America/Denver'))
            title = f"NBA · {local:%I:%M %p %Z} · {fixture['Away']} @ {fixture['Home']}"
            ui.toast(title + ' — ' + ' / '.join(updates), icon='🏀', duration='long')
            for team, name, _, after in changes:
                status = 'off the injury report' if after == 'Off report' else after.lower()
                announce(f"{team_names.get(team, team)}. {name} is now {status}.",
                         key, team, name, after, stamp)
    if pending_news:
        with summary_panel:
            ui.warning('**TabsNBA · Awaiting NBA confirmation**\n\n' +
                       '\n\n'.join(line for _, line in sorted(pending_news, reverse=True)))
    voice_stamp = max([at for at, _ in pending_news] + ([stamp] if stamp else []), default=None)
    with controls:
        # Switching books or tabs should not cancel a queued announcement.
        voice_games = [f'{day}:{away}@{home}' for day, away, home in active_keys]
        render_injury_voice(voice_games, voice_stamp.isoformat() if voice_stamp else None, spoken, events=voice_events)
    if report is None:
        with summary_panel:
            ui.warning(f'Current NBA injury status unavailable. [NBA injury reports](https://official.nba.com/nba-injury-report-{SEASON}-season/)')
        return
    report_link = f'[NBA report · {stamp:%I:%M %p %Z}]({url})'
    if not selected:
        summary_panel.caption(report_link)
        return
    rows = pending_key_players(selected_teams)
    pending = [team for team, info in selected_teams.items() if not info.submitted]
    unverified = [text for info in selected_teams.values() for text in info.unverified]
    older = now - stamp >= pd.Timedelta(minutes=30)
    with summary_panel:
        if rows:
            names = [f"**{r['Player']} ({r['Team']}) — {r['Status']}**"
                     + (f" · {r['Minutes']:g} projected min" if pd.notna(r['Minutes']) else ' · minutes unknown')
                     for r in rows]
            ui.warning(f"**{game['Away']} @ {game['Home']}** · " + ' · '.join(names))
        elif not pending and not unverified and not older:
            if not pending_news:
                ui.caption(f"{game['Away']} @ {game['Home']} · No questionable or doubtful players at {KEY_MINUTES}+ min · {report_link}")
                return
        else:
            ui.warning('Injury coverage is not fully verified for this game. Check the report details below.')
        if pending:
            ui.caption('Awaiting a verified team report · ' + ', '.join(pending))
        if unverified:
            ui.caption('Coverage to verify · ' + ' · '.join(unverified))
        coverage_notes = [note for info in selected_teams.values() for note in info.coverage_notes]
        if coverage_notes:
            with ui.expander('Injury roster notes'):
                for note in coverage_notes:
                    ui.caption(note)
        if older:
            ui.caption('Latest quarter-hour update unconfirmed. Statuses above may be stale.')
        ui.caption(report_link)


@st.cache_data(ttl=300, show_spinner=False)
def today_schedule(season, date):
    return load_daily_schedule(season, date)


@st.cache_resource(show_spinner=False)
def verified_schedules():
    return ScheduleMemory()


def schedule_for_view(ui, date, key):
    """Keep a recently verified slate visible while its live refresh is down."""
    memory = verified_schedules()
    using_backup = False
    try:
        schedule = today_schedule(SEASON, date)
        memory.remember(SEASON, date, schedule)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        schedule = memory.recover(SEASON, date)
        using_backup = True
        if schedule is None:
            ui.warning(f'The schedule for {date:%b %d, %Y} is temporarily unavailable. Retry the schedule below.')
        else:
            checked = pd.Timestamp(schedule.attrs['schedule_checked_at']).tz_convert('America/Denver')
            ui.warning(f'Live schedule refresh is temporarily unavailable. Showing the schedule verified at '
                       f'{checked:%I:%M %p %Z} for {date:%b %d}. Recent schedule changes may not appear. '
                       'This backup expires after 30 minutes.')
    ui.button('Retry schedule' if using_backup else 'Reload schedule', key=key,
              on_click=today_schedule.clear, args=(SEASON, date),
              help='Refresh only this date’s schedule, without reloading player stats or your minutes.')
    if schedule is not None and not using_backup and schedule.attrs.get('schedule_checked_at'):
        checked = pd.Timestamp(schedule.attrs['schedule_checked_at']).tz_convert('America/Denver')
        ui.caption(f'Schedule verified: {checked:%b %d at %I:%M %p %Z} · ESPN')
    return schedule


@st.cache_data(ttl=300, show_spinner=False)
def team_schedule(season, espn_team_id, abbreviation):
    year = int(season[:4])+1
    payload = fetch_json(f'{ESPN}/site/v2/sports/basketball/nba/teams/{espn_team_id}/schedule?season={year}&seasontype=2')
    if str(payload.get('team',{}).get('id')) != str(espn_team_id):
        raise ValueError('Schedule returned the wrong team')
    return regular_season_matchups(payload, year, abbreviation)


def next_team_game(season, espn_team_id, abbreviation):
    # Recheck the selection window on every render, even for cached schedules.
    # Keep the current matchup for the same first hour as Team Projections.
    return next_from_matchups(team_schedule(season, espn_team_id, abbreviation),
                              post_tip_window=TEAM_GAME_RETENTION.to_pytimedelta())


@st.cache_data(ttl=300, show_spinner=False)
def current_matchup_logs(year, team_records):
    """Use final boxes with verified team totals or full NBA corroboration (v3)."""
    cache = Path(tempfile.gettempdir()) / f'nba-matchup-boxes-{year}'
    cache.mkdir(exist_ok=True)
    counts = dict(team_records)
    return load_game_logs(year, counts, cache, game_counts=counts, team_cache=public_team_cache(),
                          archive=bundled_box_rows(year))


@st.cache_data(show_spinner=False)
def prior_matchup_effects(roster, role_policy_version):
    logs = pd.read_csv(ROOT / 'data' / 'game_logs_2026.csv.gz', dtype={'GAME_ID':str,'ESPN_PLAYER_ID':str})
    return matchup_effects(assign_game_archetypes(logs, roster))


@st.cache_data(max_entries=2, show_spinner=False)
def opponent_history_index(logs, prior_version):
    """Public history only; no extra API calls or per-player box-score downloads."""
    prior = pd.read_csv(ROOT / 'data' / 'game_logs_2026.csv.gz', dtype={'GAME_ID':str,'ESPN_PLAYER_ID':str})
    return history_index(logs, prior)


@st.cache_data(max_entries=4, show_spinner=False)
def current_matchup_effects(logs, roster, role_policy_version):
    """Reuse matchup effects and display-only peer games across all edge filters."""
    from matchup_evidence import recent_peer_games
    assigned = assign_game_archetypes(logs, roster)
    effects = matchup_effects(assigned, include_recent=True)
    peers = recent_peer_games(assigned)
    for key, result in effects.items():
        result['performances'] = peers.get(key, [])
    return effects


def sportsbook_selector(ui, label, *, key):
    # Old browser sessions and saved-play navigation may retain a retired book.
    # Reset before creating the widget, including on a fragment-only rerun.
    if st.session_state.get(key) not in SELECTABLE_BOOKS:
        st.session_state[key] = 'FanDuel'
    return ui.selectbox(label, list(SELECTABLE_BOOKS), key=key)


def heat_color(value):
    if pd.isna(value):
        return ''
    color = '#1f9d45' if value >= 10 else '#b9efbc' if value >= 0 else '#d92f45' if value <= -10 else '#f8d7da'
    foreground = 'white' if abs(value) >= 10 else '#202124'
    return f'background-color: {color}; color: {foreground}'


@st.cache_data(ttl=300, show_spinner=False)
def sportsbook_events(_api_key):
    events = read_saved_feed('/events', _api_key, read_feed)
    if not isinstance(events,list):
        raise OddsFeedError('Sportsbook event list is unavailable.')
    return events


# Paid responses are shared across sessions and reused for a full hour.
SPORTSBOOK_REFRESH_SECONDS = 3600


def sportsbook_props(event_id, bookmaker, _api_key, *, force=False):
    payload = read_saved_feed(f'/events/{event_id}/odds', _api_key, read_feed,
                        refresh_after=SPORTSBOOK_REFRESH_SECONDS, force=force,
                        bookmakers=bookmaker,markets=projection_markets(bookmaker),oddsFormat='american')
    if not isinstance(payload,dict):
        raise OddsFeedError('Sportsbook prices are unavailable.')
    return payload


def sportsbook_slate_lines(bookmaker, _api_key):
    try:
        return read_saved_feed('/odds', _api_key, read_feed, refresh_after=SPORTSBOOK_REFRESH_SECONDS,
                               bookmakers=bookmaker, markets='spreads,totals', oddsFormat='american')
    except OddsFeedError:
        return []


def sportsbook_game_lines(event_id, bookmaker, _api_key, *, force=False):
    return read_saved_feed(f'/events/{event_id}/odds', _api_key, read_feed,
                     refresh_after=SPORTSBOOK_REFRESH_SECONDS, force=force,
                     bookmakers=bookmaker,markets='spreads,totals',oddsFormat='american')


def render_sportsbook_refresh(ui, event, book, api_key, key, *, props=True, prominent=False):
    """An explicit paid refresh is scoped to this game/book, never the whole slate."""
    start = pd.Timestamp(event.get('commence_time', event.get('GameTimeUTC')))
    if pd.isna(start) or start.tzinfo is None or start <= pd.Timestamp.now(tz='UTC'):
        return False
    style = dict(type='primary', icon=':material/refresh:', width='stretch') if prominent else {}
    if not ui.button('Refresh sportsbook edges' if prominent else 'Refresh sportsbook lines', key=key, **style,
                     help=('Fetch this game and sportsbook only. Up to 17 credits for FanDuel props/alternates plus spread/total.'
                           if props else 'Fetch this game’s spread/total only. Up to 2 credits.')):
        return False
    failures = []
    if props:
        try:
            result = sportsbook_props(event['id'], book, api_key, force=True)
            if result.get(SOURCE, {}).get('fallback'):
                failures.append('props')
        except OddsFeedError:
            failures.append('props')
    try:
        result = sportsbook_game_lines(event['id'], book, api_key, force=True)
        if result.get(SOURCE, {}).get('fallback'):
            failures.append('spread/total')
    except OddsFeedError:
        failures.append('spread/total')
    if failures:
        ui.warning('Could not refresh ' + ' and '.join(failures) + '. Keeping any verified saved lines.')
    else:
        ui.caption('Sportsbook refresh completed for this game and book.')
    return True


def render_edge_price_status(target, payload, book_name, combined):
    """Use the selected game's loaded prices, including their original saved times."""
    note = edge_price_summary(payload, book_name,
        game_saved='Saved game lines' in combined and combined['Saved game lines'].any(),
        game_time=combined['Game lines saved UTC'].iloc[0] if not combined.empty and 'Game lines saved UTC' in combined else None)
    if note:
        target.caption(note)


def edge_inputs(combined, payload, game, book, now):
    """Reparse prices and their freshness on every visit, including cache hits."""
    if any(payload.get(k) != game[k] for k in ('id', 'home_team', 'away_team')):
        raise OddsFeedError('Sportsbook matchup could not be verified.')
    quotes = game_quotes(payload, combined.get('Player', []), book, now=now)
    prices = pd.concat(quotes) if quotes else pd.DataFrame()
    signature = hashlib.sha256()
    # The human-readable elapsed time changes every minute. Retain the actual
    # source timestamps, saved/live flags, markets and projection inputs.
    for frame in (combined.drop(columns=['Game lines source'], errors='ignore'), prices):
        signature.update(repr(tuple(frame.columns)).encode())
        signature.update(pd.util.hash_pandas_object(frame).to_numpy().tobytes())
    key = (game['id'], game['GameTimeUTC'], game['Away'], game['Home'], book, signature.digest())
    return key, quotes


def calculate_game_edges(combined, payload, game, book, now, quotes, context, yield_control=None):
    """The same calculation for a requested game and a saved-price preview."""
    ranked, _ = game_edges(combined, payload, game, book, now=now, plays_only=False,
                           quotes_by_player=quotes, ev_candidates=True, yield_control=yield_control)
    if yield_control is not None:
        yield_control()
    probabilities = game_quote_probabilities(combined, payload, book, context,
        prop_quote, ('PTS', *COUNT_STATS), now=now, quotes_by_player=quotes)
    ranked = ranked.merge(probabilities[['PLAYER_ID', 'Team', 'Stat', *PROBABILITY_COLUMNS]],
                          on=['PLAYER_ID', 'Team', 'Stat'], how='left', validate='many_to_one', sort=False)
    if yield_control is not None:
        yield_control()
    ranked = add_minutes_cushion(add_play_ev(ranked), combined, context) if not ranked.empty else ranked
    observations = []
    event = {**game, 'commence_time': game['GameTimeUTC'].isoformat()}
    for row in probabilities.to_dict('records'):
        saved = probability_snapshot(row, event, book, context, 'Top Sportsbook Edges', now=now)
        if saved:
            observations.append(saved)
    return ranked, observations


def calculate_reviewed_edges(cache, edges, *, combined, game, logs, matches, refs, info,
                             stamp, passing, cases, tabs, now, history, history_version):
    """Identical review path on a click or in an isolated saved-price worker."""
    def calculate():
        lookup = reference_lookup(refs, game, now)
        result = assess_edges(edges, combined, game, logs, matches, refs, info, stamp,
                              now, passing=passing, minutes_cases=cases, lookup=lookup)
        deadline = min(now, pd.Timestamp(game['GameTimeUTC']))
        result = add_opponent_history(result, history(), matches, deadline)
        return add_tabs_projection_review(result, tabs, game, now, lookup if tabs is refs else None)

    def deadlines():
        dates = () if logs.empty else pd.to_datetime(
            logs.GAME_DATE, utc=True, errors='coerce', format='mixed').dropna().dt.as_unit('ns').astype('int64').unique()
        extra = () if tabs is refs else source_deadlines(tabs)
        return (*source_deadlines(refs, stamp), *extra,
                *dates, pd.Timestamp(game['GameTimeUTC']).value)

    # Day-only meetings roll over at Eastern midnight, role seasons in July UTC.
    # Fingerprint separately. Rebuilt frames can share equal strings with a
    # different set of objects than a cached frame (pickle tracks aliases).
    key = tuple(map(fingerprint, (REVIEW_CONFIG['version'], edges, combined, game, refs, info, stamp, passing, cases,
                                 'same references' if tabs is refs else tabs, history_version,
                                 now.tz_convert('America/New_York').date(), now.year, now.month < 7)))
    result = cache.get(key, now, calculate, deadlines)
    result['Review captured UTC'] = now.isoformat()
    return result


def prepare_saved_game(calculate, review):
    """This worker owns its inputs. Never call a feed or Streamlit from here."""
    ranked, observations = calculate()
    prepared = GameCalculationCache(limit=1)
    if review is not None:
        try:
            eligible, _ = filter_game_edges(ranked, True, 'Both', EDGE_STATS, '')
            if not eligible.empty:
                yield_to_dashboard()
                review(prepared, eligible)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            # Missing optional inputs must not discard the saved-price work.
            pass
    return ranked, observations, prepared


def history_version():
    paths = ('historical_player_data.csv', 'data/prior_stat_supplements.csv', 'data/game_logs_2026.csv.gz')
    return tuple((ROOT / p).stat().st_mtime_ns if (ROOT / p).exists() else None for p in paths)


@st.cache_data(max_entries=2, show_spinner=False)
def historical_baselines(roster, version):
    history = pd.read_csv(ROOT / 'historical_player_data.csv')
    supplement_path = ROOT / 'data' / 'prior_stat_supplements.csv'
    if supplement_path.exists():
        supplement = pd.read_csv(supplement_path)
        if not supplement.SEASON_ID.eq(int(SEASON[:4]) + 19999).all():
            raise ValueError('Prior-stat supplement has the wrong source season')
        history = pd.concat([history,supplement[~supplement.PLAYER_ID.isin(history.PLAYER_ID)]],ignore_index=True)
    full_prior = prior_season_profiles(pd.read_csv(ROOT / 'data' / 'game_logs_2026.csv.gz',dtype={'ESPN_PLAYER_ID':str}),roster)
    history = pd.concat([full_prior,history[~history.PLAYER_ID.isin(full_prior.PLAYER_ID)]],ignore_index=True)
    return history, build_archetype_priors(roster, history)


@st.cache_data(max_entries=2, show_spinner=False)
def block_baselines(roster, version, role_policy_version, season):
    """Reuse bundled history and approved roles; no extra live feed or slider work."""
    history = pd.read_csv(ROOT / 'data/block_history_2025_26.csv')
    return block_prior_samples(assign_game_archetypes(history, roster), roster, season)


@st.cache_data(show_spinner=False)
def prior_team_rates():
    logs = pd.read_csv(ROOT / 'data' / 'game_logs_2026.csv.gz', dtype={'GAME_ID':str})
    return season_rates(logs, expected_games=82)


def load_team_game_lines(event, book, api_key):
    try:
        # Prefer an explicitly refreshed game over an older saved whole-slate response.
        direct = cached_feed(f"/events/{event['id']}/odds", api_key,
                             max_age_seconds=SPORTSBOOK_REFRESH_SECONDS, bookmakers=book,
                             markets='spreads,totals', oddsFormat='american')
        if direct is not None:
            return direct
        slate = sportsbook_slate_lines(book, api_key)
        matches = [row for row in slate if isinstance(row, dict) and row.get('id') == event['id']] if isinstance(slate, list) else []
        if len(matches) == 1:
            try:
                market_targets(matches[0], event, book, allow_saved=True)
                return matches[0]
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
        return sportsbook_game_lines(event['id'], book, api_key)
    except (OddsFeedError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def player_market_snapshot(team, opponent, scheduled_start, book, *, ui=None):
    """Load this selection once. Slider reruns only read these timestamped markets."""
    event, game_lines, props = None, {}, {}
    try:
        api_key = get_odds_api_key()
        if not api_key:
            raise OddsFeedError('Sportsbook feed access is not configured.')
        event = next_matchup(sportsbook_events(api_key), team, opponent,
                             scheduled_start=scheduled_start, time_tolerance=EVENT_TIME_TOLERANCE)
        if event:
            if ui is not None:
                render_sportsbook_refresh(ui, event, book, api_key, 'player_sportsbook_refresh')
            game_lines = load_team_game_lines(event, book, api_key)
            payload = sportsbook_props(event['id'], book, api_key)
            if (payload.get('id') != event['id'] or
                    {payload.get('home_team'), payload.get('away_team')} != {event['home_team'], event['away_team']}):
                raise OddsFeedError('Sportsbook matchup could not be verified.')
            props = payload
        return event, game_lines, props, ''
    except OddsFeedError as exc:
        return event, game_lines, props, str(exc)


@st.cache_data(max_entries=4, show_spinner=False)
def three_references(logs, identities, day, forecasts, version):
    return volume.references(logs, identities, day, forecasts)


def team_projection_preview(ui, frame, event, book, api_key, team_rates):
    return team_projection_from_lines(ui, frame, event, book, team_rates, load_team_game_lines(event, book, api_key))


def team_projection_from_lines(ui, frame, event, book, team_rates, game_lines, *, lineup_shares=None):
    try:
        targets = market_targets(game_lines, event, book, allow_saved=True)
    except (OddsFeedError,ValueError,KeyError,TypeError,AttributeError):
        ui.caption('Team points, assist, three-point and rebound adjustments unavailable: no usable current or saved spread/total for this sportsbook and game. Existing model estimates are retained.')
        return volume.apply(frame)
    render_source(ui, game_lines, 'Game spread/total')
    # Prices and provenance are checked before reusing any team calculations.
    memo = st.session_state.get('team_adjustments_cache')
    if memo is None or len(memo) != 3 or memo[0] is not team_rates:
        revision = fingerprint(team_rates)
        previous = memo[1] if memo and len(memo) == 3 and memo[2] == revision else {}
        memo = (team_rates, previous, revision)
        st.session_state['team_adjustments_cache'] = memo
    cache = memo[1]
    values = pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    # Single-team previews also depend on the opposing rotation.
    lineup_key = None if lineup_shares is None else tuple(sorted(lineup_shares.items()))
    cache_key = (POLICY_VERSION, volume.VERSION, lineup_key, event['id'], book, tuple(sorted(targets.items())), tuple(frame.columns),
                 hashlib.sha256(values).digest())
    if cache_key not in cache:
        notes = ProjectionNotes()
        adjusted = calculate_team_adjustments(notes, frame, targets, event, team_rates, lineup_shares)
        if len(cache) >= 64:
            del cache[next(iter(cache))]
        cache[cache_key] = adjusted, notes.messages
    adjusted, messages = cache[cache_key]
    for message in messages:
        ui.caption(message)
    result = adjusted.copy()
    result['Saved game lines'] = uses_saved_lines(game_lines)
    result['Game lines saved UTC'] = game_lines.get(SOURCE, {}).get('saved_at', '')
    result['Game lines source'] = source_notice(game_lines)
    return result


def calculate_team_adjustments(ui, frame, targets, event, team_rates, lineup_shares=None):
    adjusted,summary,issues = apply_market_points(frame,targets)
    coverage = team_rates['coverage']
    home,away = TEAM_NAMES[event['home_team']],TEAM_NAMES[event['away_team']]
    opponents = {home:away,away:home}
    details = []
    for team in adjusted.Team.unique():
        if team not in coverage.index:
            continue
        row = coverage.loc[team]
        mask = adjusted.Team.eq(team)
        for field, source in [('Team rate current weight','Current weight'),('Team rate games','Verified games'),
                              ('Team rate prior games','Prior games'),('Team rate status','Status')]:
            adjusted.loc[mask,field] = row[source]
        opponent = opponents[team]
        allowed = coverage.loc[opponent]
        for field,source in [('Opponent allowed current weight','Defensive current weight'),
                             ('Opponent allowed prior games','Defensive prior games'),
                             ('Opponent allowed rate status','Defensive status')]:
            adjusted.loc[mask,field] = allowed[source]
        details.append(f"{team} own/conversion rates: {row['Current weight']:.1%} this season; "
                       f"{opponent} allowed AST/3PA/OREB rates: {allowed['Defensive current weight']:.1%} "
                       f"({allowed['Verified games']:g} verified games; {allowed['Defensive status']})")
    ui.caption('Season weights · ' + '; '.join(details) + '.')
    if not summary.empty:
        details = [f"{r.Team}: {r['Original PTS']:.2f} → {r['Market team total']:.2f} points ({(r.Factor-1)*100:+.2f}%)" for _,r in summary.iterrows()]
        ui.caption('Full market points adjustment · '+'; '.join(details)+'.')
    if issues:
        ui.caption('Points kept at model estimates for incomplete coverage: '+'; '.join(issues))
    try:
        home,away = TEAM_NAMES[event['home_team']],TEAM_NAMES[event['away_team']]
        adjusted,assist_summary,assist_issues = apply_team_assists(adjusted,targets,team_rates['assists'],{home:away,away:home})
        if not assist_summary.empty:
            details = [f"{r.Team}: {r['Original AST']:.2f} → {r['Team AST target']:.2f} assists ({(r.Factor-1)*100:+.2f}%)" for _,r in assist_summary.iterrows()]
            ui.caption('Team assist adjustment · '+'; '.join(details)+'. Uses a 50/50 mix of the progressively blended team and opponent assist rates. Player shares preserve relative archetype effects and sum to the team target.')
        if assist_issues:
            ui.caption('Assists kept at model estimates for incomplete coverage: '+'; '.join(assist_issues))
    except (ValueError,KeyError,TypeError,OSError):
        ui.caption('Team assist adjustment unavailable: historical team rates could not be verified. Existing assist estimates are retained.')
    try:
        home,away = TEAM_NAMES[event['home_team']],TEAM_NAMES[event['away_team']]
        adjusted,three_summary,three_issues = apply_team_threes(adjusted,targets,team_rates['threes'],{home:away,away:home})
        if not three_summary.empty:
            details = [f"{r.Team}: {r['Original 3PM']:.2f} → {r['Team 3PM target']:.2f} threes ({(r.Factor-1)*100:+.2f}%)" for _,r in three_summary.iterrows()]
            ui.caption('Team three-point adjustment before player volume and minutes risk · '+'; '.join(details)+'. Uses progressively blended 3PA/FGA rates to target attempts. Normalized archetype attempt shares and each player’s shooting percentage determine makes; changing minutes recalculates both.')
        if three_issues:
            ui.caption('Threes kept at model estimates: '+'; '.join(three_issues))
    except (ValueError,KeyError,TypeError,OSError):
        ui.caption('Team three-point adjustment unavailable: historical team rates could not be verified. Existing three-point estimates are retained.')
    try:
        home,away = TEAM_NAMES[event['home_team']],TEAM_NAMES[event['away_team']]
        own,allowed = team_rates['rebounds_own'],team_rates['rebounds_allowed']
        adjusted,rebound_summary,rebound_issues = apply_team_rebounds(
            adjusted, targets, own, allowed, opponents, lineup_shares=lineup_shares)
        if not rebound_summary.empty:
            details = [f"{r.Team}: {r['Original REB']:.2f} → {r['Team REB target']:.2f} rebounds ({(r['Team REB target']/r['Original REB']-1)*100:+.2f}%)" for _,r in rebound_summary.iterrows()]
            split = ('50% matchup rates and 50% lineup rebounding' if rebound_summary['Lineup weight'].gt(0).all()
                     else 'Matchup rates only because complete rebound estimates for both rotations are unavailable')
            ui.caption('Team rebound adjustment · '+'; '.join(details)+'. '+split+'.')
        if rebound_issues:
            ui.caption('Rebounds kept at model estimates: '+'; '.join(rebound_issues))
    except (ValueError,KeyError,TypeError,OSError):
        ui.caption('Team rebound adjustment unavailable: historical team rates could not be verified. Existing rebound estimates are retained.')
    adjusted = volume.apply(adjusted, abs(targets[home]-targets[away]))
    if volume.EXPOSURE in adjusted:
        ui.caption('Threes use 50% matchup and 50% historical attempt rates with short-game risk. Points retain the original scoring mix.')
    ui.caption('PRA uses updated points + updated rebounds + updated assists. Matchup ratings show the original opponent effect before team adjustments.')
    return adjusted


def mark_manual_minutes(key, slider_key):
    st.session_state[key] = st.session_state[slider_key]


def reset_manual_minutes(flag_key, slider_key):
    st.session_state.pop(flag_key, None)
    st.session_state.pop(slider_key, None)


@st.fragment
def render_ranked_edges(ui, ranked, columns, roster, effects, game, book, day, projections, games=None):
    extra = ui.toggle('Show extra columns', value=False, key='edges_extra_columns',
                      help='Show projection gap, reference minutes, minutes cushion, implied totals, both odds and push probability. Players stay grouped by their best EV.')
    secondary = {'Edge %', 'Reference minutes', 'Minutes cushion', 'Book implied total', 'Over odds', 'Exp. P(push)'}
    columns = [column for column in columns if extra or column not in secondary]
    ordered = ranked.sort_values('EV %', ascending=False, na_position='last', kind='stable')
    groups = ([('All games', ordered)] if games is not None else
              [(team, ordered.loc[ordered.Team.eq(team)]) for team in (game['Away'], game['Home'])])

    if 'Approved role' in projections:
        changed = projections.dropna(subset=['Approved role'])
        if not changed.empty:
            ui.caption('Approved roles · ' + ' · '.join(
                f"{p['Player']} → {p['Offensive archetype']}" for p in changed.to_dict('records')))
    exports = []
    for group, rows in groups:
        if games is None:
            game_day = pd.Timestamp(game['GameTimeUTC']).tz_convert('America/New_York').date()
            render_team_edge_heading(ui, group, len(rows), SEASON, game_day)
        else:
            ui.subheader(f'{group} — {len(rows)} edges')
        if rows.empty:
            ui.info('No eligible edges for this team match the current filters.')
            continue
        rows = group_player_edges(rows)
        exports.append(rows.drop(columns='PLAYER_ID'))
        render_edge_table(rows, columns, roster, effects, group, game, book, day, projections, games)
    ui.caption('Experimental probabilities use each player’s final projection and the saved line, conditional on playing. '
               'Players are ranked by their best EV, with their props grouped together, highest EV first. Extra columns include push probability.')
    ui.caption('Hover over minutes to compare your projection with TabsNBA. Hover over a player’s name or photo for their full game projection. Hover over a matchup rating for 3 recent same-archetype performances; click to expand to 10. Ratings range from 1 (poor) to 5 (excellent).')
    ui.caption('To take the opposite side, click ⇄ beside the save controls, then choose Lo, Med or Hi. Your override uses that side’s quoted odds. Table rankings and flags continue to describe the model’s pick.')
    label = 'Download full-slate robust plays' if games is not None else 'Download all edges for this game'
    filename = f'robust-plays-{day}.csv' if games is not None else f"{game['Away']}_{game['Home']}_edges.csv"
    ui.download_button(label, pd.concat(exports, ignore_index=True).to_csv(index=False),
                       filename, 'text/csv', key='edges_download')


def set_edge_stats(selected):
    for stat in EDGE_STATS:
        st.session_state[f'edges_stat_{stat}'] = selected


def team_game_projection(ui, game, book_name, schedule, now, snapshots, team_rates, game_frames, approved_bundle=None, *, allow_refresh=False):
    blocked = blocked_matchup_message(approved_bundle, game['Away'], game['Home'], game['GameTimeUTC'])
    if blocked:
        ui.warning(blocked)
        return
    snapshot_key = (game['key'], BOOKS[book_name], POLICY_VERSION, MATCHUP_POLICY_VERSION, SHOOTING_POLICY_VERSION, PLAYER_RATE_POLICY_VERSION, ASSIST_POLICY_VERSION, STEAL_POLICY_VERSION, steal_calibration.VERSION, BLOCK_POLICY_VERSION, volume.VERSION)
    order = [game['Away'], game['Home']]
    base, before = game_frames(*order, game['GameTimeUTC'])
    if 'Approved role' in before:
        snapshot_key += (tuple(before.dropna(subset=['Approved role'])[['PLAYER_ID','Approved role']].itertuples(index=False,name=None)),)
    ui.caption(game_minutes_caption(base, order))
    notice = unmatched_minutes_message(approved_bundle, game['Away'], game['Home'], game['GameTimeUTC'])
    if notice:
        ui.warning(notice)
    if base.Team.nunique() != 2:
        ui.warning('Both teams need roster projections before a game total can be shown.')
        return
    final = before.copy()
    try:
        api_key = get_odds_api_key()
        if not api_key:
            raise OddsFeedError('Sportsbook feed access is not configured.')
        verified = scheduled_book_games(sportsbook_events(api_key), schedule)
        matches = [event for event in verified if event['Home'] == game['Home'] and event['Away'] == game['Away']
                   and abs(event['GameTimeUTC'] - game['GameTimeUTC']) <= EVENT_TIME_TOLERANCE]
        if len(matches) != 1:
            raise OddsFeedError('No unique sportsbook event matches this scheduled game.')
        event = {**matches[0], 'commence_time': matches[0]['GameTimeUTC'].isoformat()}
        if allow_refresh:
            render_sportsbook_refresh(ui, event, BOOKS[book_name], api_key,
                                      f'team_sportsbook_refresh_{game["key"]}_{book_name}', props=False)
        final = team_projection_preview(ui, before, event, BOOKS[book_name], api_key, team_rates)
        if 'Market team total' not in final or not final['Market team total'].notna().any():
            raise OddsFeedError('Pregame team targets are unavailable.')
        snapshots[snapshot_key] = {'base': base.copy(deep=True), 'before': before.copy(deep=True),
                                   'final': final.copy(deep=True), 'saved_at': now,
                                   'expires': game['GameTimeUTC'] + TEAM_GAME_RETENTION}
    except (OddsFeedError, requests.RequestException, ValueError, KeyError, TypeError):
        saved = snapshots.get(snapshot_key) if game['GameTimeUTC'] <= now else None
        if saved is not None:
            base, before, final = (saved[name].copy(deep=True) for name in ['base', 'before', 'final'])
            ui.caption(f"Showing the pregame projection saved at {saved['saved_at'].tz_convert('America/Denver'):%I:%M %p %Z}. In-game odds are not used.")
        else:
            final = volume.apply(before)
            ui.caption('Pregame lines are unavailable and no pregame projection is saved in this session. Showing model projections without team-target adjustments.')
    return base, before, final


class ProjectionNotes:
    """Collect the shared model's explanations without drawing a panel per game."""
    def __init__(self):
        self.messages = []

    def caption(self, message):
        self.messages.append(message)

    warning = caption


def readable_projection_style(frame, formats=None):
    """Keep native grid interactions, with readable identity columns and stripes."""
    styles = pd.DataFrame('', index=frame.index, columns=frame.columns)
    styles.iloc[1::2, :] = 'background-color: rgba(110, 140, 170, 0.16)'
    for column in ['Player', 'Team']:
        if column in styles:
            styles[column] += '; font-weight: bold'
    return frame.style.apply(lambda _: styles, axis=None).format(
        formats or {}, precision=2, na_rep='—')


def player_projection_columns():
    return {**{stat: st.column_config.NumberColumn(width='small', format='%.2f')
               for stat in TEAM_STATS},
            'Rank': st.column_config.NumberColumn('#', width='small', format='%d'),
            'Player': st.column_config.TextColumn(pinned=True, width='medium'),
            'Team': st.column_config.TextColumn(width='small'),
            'Opponent': st.column_config.TextColumn('Opp', width='small'),
            'Projected minutes': st.column_config.NumberColumn('Min', width='small', format='%.1f')}


def show_player_projections(ui, rows, display, game, book, widget_key):
    visible = ['Rank', 'Player', 'Team', 'Opponent', 'Projected minutes', *TEAM_STATS]
    columns = [name for name in visible if name in display]
    ui.caption('Hover over or tap Min to compare your minutes with TABS. Select a player to open Player vs Opponent.')
    render_player_grid(rows, columns, game, book, widget_key)
    # Retain the native grid for custom columns, source details, full screen and export.
    with ui.expander('Full player data and export'):
        ui.dataframe(readable_projection_style(display.round(2), {'Rank': '{:.0f}', 'Projected minutes': '{:.1f}'}),
                     hide_index=True, width='stretch', height=500, row_height=36, key=widget_key,
                     column_config=player_projection_columns(),
                     on_select=lambda: queue_player_selection(widget_key, rows, game, book),
                     selection_mode=['single-row', 'single-cell'])
    send_player_navigation()


@st.fragment
def render_slate_player_table(ui, frame, by_key, book_name, date, notes):
    # Searching, sorting and row clicks reuse this captured frame. They never fetch odds,
    # rebuild the slate, or rerun any other dashboard tab.
    ui.subheader('All player projections')
    player_search = ui.text_input(
        'Filter by player', key='team_players_search', placeholder='Type a player’s name…',
        help='Search any part of a name across all games, then press Enter. Clear the field to show all players. Sorting and the zero-minute filter still apply.')
    sort_col, zero_col = ui.columns([2, 1])
    with sort_col:
        sort_label = ui.selectbox('Rank players by', list(PLAYER_SORTS), key='team_players_sort')
    with zero_col:
        include_zero = ui.checkbox('Include zero-minute players', key='team_players_include_zero')
    ranked = rank_slate_players(frame, PLAYER_SORTS[sort_label], include_zero)
    if ranked.empty:
        ui.info('No players remain in the selected games. Games stay available until one hour after tip-off.')
        return
    if player_search.strip():
        query = name_key(player_search)
        ranked = ranked.loc[ranked['Player'].map(name_key).str.contains(query, regex=False) if query
                            else pd.Series(False, index=ranked.index)].reset_index(drop=True)
        if ranked.empty:
            ui.info('No players match your search. Try another name or clear the search to show all players.')
            return
    count = ranked['Game key'].nunique()
    ui.caption(f'{len(ranked)} players across {count} games · {date:%b %d, %Y} · {book_name}. '
               'Highest projections first. Click any column heading to sort.')
    missing = ranked[PLAYER_SORTS[sort_label]].isna().sum()
    if missing:
        ui.caption(f'{missing} players lack a projection for this category and appear at the bottom.')
    model_only = ranked.loc[ranked['Projected minutes'].gt(0) &
                            ranked['Projection source'].eq('Player model — no team target'), 'Game'].unique()
    if len(model_only):
        ui.info('Team targets are unavailable for some players in ' + ', '.join(model_only) +
                '. Those rows retain their player-model projections. See Projection coverage and sources.')
    columns = ['Rank', 'Player', 'Team', 'Opponent', 'Game', 'Projected minutes',
               *TEAM_STATS.values(), 'OREB', 'DREB', 'PF', 'Minutes source',
               'Projection source', 'Stat baseline', 'Status', 'Matchup status', 'Fallback details']
    display = ranked[[c for c in columns if c in ranked]].rename(columns={'FG3M': '3PM'})
    identity = ranked[['Game key', 'PLAYER_ID']].to_csv(index=False) + book_name + sort_label
    token = hashlib.sha256(identity.encode()).hexdigest()[:16]
    widget_key = f'all_game_players_{token}_{st.session_state.get("contribution_selection_revision", 0)}'
    show_player_projections(ui, ranked, display, by_key, book_name, widget_key)
    ui.caption('Uses each game’s saved minutes and the same team adjustments as the single-game view. '
               'Unknown stats stay blank; zero-minute players are hidden unless included above. '
               'Rank uses unrounded values and keeps each player’s place across the slate when searching. Refresh live data updates projections; Refresh sportsbook lines updates the selected game’s prices.')
    ui.download_button('Download filtered player projections' if player_search.strip() else 'Download all player projections', display.to_csv(index=False),
                       f'all_player_projections_{date.isoformat()}.csv', 'text/csv', key='all_player_projections_download')
    with ui.expander('Projection coverage and sources'):
        ui.dataframe(pd.DataFrame(notes), hide_index=True, width='stretch')


def render_all_team_players(ui, games, book_name, date, schedule, now, snapshots,
                            team_rates, game_frames, approved_bundle):
    frames, notes = [], []
    with ui.spinner('Loading player projections across all games…'):
        for game in games:
            messages = ProjectionNotes()
            result = team_game_projection(messages, game, book_name, schedule, now, snapshots,
                team_rates, game_frames, approved_bundle)
            label = f"{game['Away']} @ {game['Home']}"
            if result is None:
                notes.append({'Game': label, 'Coverage': 'Unavailable', 'Details': ' '.join(messages.messages)})
                continue
            base, before, final = result
            _, _, issues = team_projection_tables(base, before, final, [game['Away'], game['Home']])
            rows = final.copy()
            rows['Game key'], rows['Game'], rows['GameTimeUTC'] = game['key'], label, game['GameTimeUTC']
            rows['Opponent'] = rows.Team.map({game['Home']: game['Away'], game['Away']: game['Home']})
            market = rows.get('Market team total', pd.Series(float('nan'), index=rows.index)).notna()
            rows['Projection source'] = market.map({True: 'Market + team model', False: 'Player model — no team target'})
            frames.append(rows)
            notes.append({'Game': label, 'Coverage': 'Review data gaps' if issues else 'Available',
                          'Details': ' '.join([*issues, *messages.messages])})
    if not frames:
        ui.warning('Player projections could not be built for these games.')
        ui.dataframe(pd.DataFrame(notes), hide_index=True, width='stretch')
        return
    unavailable = [row['Game'] for row in notes if row['Coverage'] == 'Unavailable']
    if unavailable:
        ui.warning('Missing game projections: ' + ', '.join(unavailable))
    render_slate_player_table(ui, pd.concat(frames, ignore_index=True),
                             {g['key']: g for g in games}, book_name, date, notes)


def render_team_projections(ui, team_rates, game_frames, approved_bundle=None, trial_context=None, *, conditional=None):
    ui.html('<style>' + Path(__file__).with_name('team_projection_readability.css').read_text() + '</style>')
    with ui.container(key='team_projection_readable'):
        _render_team_projections(ui, team_rates, game_frames, approved_bundle, trial_context, conditional=conditional)


def _render_team_projections(ui, team_rates, game_frames, approved_bundle=None, trial_context=None, *, conditional=None):
    ui.subheader('🏀 Team Projections')
    ui.caption('One game and All games use the same minutes and adjustments as Sportsbook Edges. Conditional IN / OUT previews are separate and close at tip-off.')
    now = pd.Timestamp(datetime.now(timezone.utc))
    snapshots = st.session_state.setdefault('team_projection_snapshots', {})
    for key in list(snapshots):
        if snapshots[key]['expires'] <= now:
            del snapshots[key]
    date_col, book_col = ui.columns(2)
    with date_col:
        date = ui.date_input('Team projection date', value=datetime.now(ZoneInfo('America/Denver')).date(), key='team_projection_date')
    with book_col:
        book_name = sportsbook_selector(ui, 'Sportsbook for team projections', key='team_projection_book')
    schedule = schedule_for_view(ui, date, 'team_schedule_reload')
    if schedule is None:
        return
    try:
        games = upcoming_team_games(schedule, now=now)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        ui.warning('The game schedule could not be loaded. Use Refresh live data to retry.')
        return
    if not games:
        ui.info('No upcoming games or games within one hour of scheduled tip-off were found for this date. Choose another date.')
        return
    views = ['One game', 'All games — player projections']
    if conditional:
        views.append('Conditional IN / OUT')
        if 'conditional_watching' in st.session_state:
            from conditional_preview import follow_activation
            follow_activation(st.session_state, games, approved_bundle)
    view = ui.radio('Projection view', views, horizontal=True, key='team_projection_view')
    if view == 'Conditional IN / OUT':
        from conditional_preview import render
        # The normal view also keeps just-started games. Hypotheses are pregame only.
        scheduled = schedule[schedule.GameStatus.str.strip().str.lower().eq('scheduled')]
        pending = upcoming_team_games(scheduled, now=now)
        if schedule.attrs.get('schedule_is_backup'):
            pending = [g for g in pending if g['GameTimeUTC'] > now]
        render(ui, pending, schedule, date, book_name, now, SEASON, approved_bundle, conditional)
        return
    if approved_bundle:
        uncovered = [f"{g['Away']} @ {g['Home']}" for g in games
                     if unmatched_minutes_message(approved_bundle, g['Away'], g['Home'], g['GameTimeUTC'])]
        ui.caption(f'Saved rotations cover {len(games)-len(uncovered)} of {len(games)} games on this slate. Open tabs sync when the saved file changes.')
        if uncovered:
            ui.warning('Games without an approved rotation in this file: '+', '.join(uncovered)+
                       '. Import the full slate to use your saved minutes for these games.')
    by_key = {game['key']: game for game in games}
    if view == 'All games — player projections':
        render_all_team_players(ui, games, book_name, date, schedule, now, snapshots,
            team_rates, game_frames, approved_bundle)
        return
    if st.session_state.get('team_projection_game') not in by_key:
        st.session_state['team_projection_game'] = games[0]['key']
    selected = ui.pills('Team matchup', list(by_key), selection_mode='single', key='team_projection_game',
                        format_func=lambda key: f"{by_key[key]['Away']} @ {by_key[key]['Home']} · {by_key[key]['GameTimeUTC'].tz_convert('America/Denver'):%I:%M %p %Z}")
    if selected is None:
        ui.info('Select a game to view its team projections.')
        return
    game = by_key[selected]
    ui.subheader(f"{game['Away']} @ {game['Home']} — {book_name}")
    active = activated_rotations(approved_bundle, game['Away'], game['Home'], game['GameTimeUTC'])
    for team, source in active.items():
        ui.success(f'{team} · {source} · Using the exact preapproved lineup.')
    with ui.expander('Adjustment details'):
        result = team_game_projection(ui, game, book_name, schedule, now, snapshots,
            team_rates, game_frames, approved_bundle, allow_refresh=True)
    if result is None:
        return
    base, before, final = result
    for message in assignments.descriptions(final):
        ui.caption(message + ' · Team rebound totals held fixed.')
    order = [game['Away'], game['Home']]
    totals, breakdown, issues = team_projection_tables(base, before, final, order)
    for issue in issues:
        ui.warning(issue)
    fallback = final.loc[final['Projected minutes'].gt(0) &
                         final.get('Matchup fallback stats', pd.Series('', index=final.index)).ne('')]
    if not fallback.empty:
        details = '; '.join(f"{row['Player']} ({row['Matchup fallback stats']})" for _, row in fallback.iterrows())
        ui.info('Missing archetype matchup history: ' + details +
                '. These categories retain player baseline rates before team adjustments. No opponent effect is assumed.')
    calibrated = breakdown['Team target'].notna()
    if not calibrated.all():
        ui.info('Some team targets are unavailable. Those rows retain the existing model projection; missing player data stays blank. See Adjustment details.')
    ui.subheader('Team totals')
    ui.dataframe(readable_projection_style(totals, {'Minutes': '{:.1f}'}),
                 hide_index=True, width='stretch', row_height=38,
                 column_order=['Team', 'Minutes', *TEAM_STATS],
                 column_config={'Team': st.column_config.TextColumn(pinned=True, width='small'),
                                'Minutes': st.column_config.NumberColumn('Min', format='%.1f', width='small'),
                                **{stat: st.column_config.NumberColumn(width='small', format='%.2f') for stat in TEAM_STATS}})
    if totals.PTS.notna().all():
        ui.caption(f"Combined projected points: {totals.PTS.sum():.2f}. Team totals sum the unrounded player projections.")
    if trial_context is not None:
        render_defensive_trial(ui, final, game, book_name, trial_context['rates'], trial_context['logs'])
    with ui.expander('How the team adjustments change projections'):
        ui.caption('Baseline uses player stat rates and saved minutes. After archetypes adds opponent effects. Team adjustment % compares the final projection with After archetypes.')
        ui.dataframe(readable_projection_style(breakdown, {'Team adjustment %': '{:+.2f}%'}),
                     hide_index=True, width='stretch', row_height=36)
        ui.caption('PTS targets come from the selected sportsbook’s spread and total. Allowed assist, three-attempt and offensive-rebound shares use a 5-game prior that phases out by 20 completed games; other team rates keep a 10-game prior. 3PM uses the roster’s shooting percentages. Steals, blocks and turnovers retain their player matchup projections. PRA = final PTS + REB + AST.')
    with ui.expander('Player contributions and minutes', expanded=True):
        active = final['Projected minutes'].gt(0) | final['Projected minutes'].isna()
        columns = ['Player', 'Team', 'Projected minutes', *TEAM_STATS.values(), 'OREB', 'DREB', 'Minutes source', 'Stat baseline', 'Fallback details', 'Status', 'Matchup status', 'Matchup fallback stats']
        player_rows = final.loc[active].sort_values(['Team', 'Projected minutes'], ascending=[True, False])
        display = player_rows[[c for c in columns if c in final]].rename(columns={'FG3M': '3PM'})
        # Include row identity in the key so changing games/rotations cannot
        # apply an old selection to a different player. A navigation revision
        # clears the selection, allowing the same player to be opened again.
        row_ids = ','.join(player_rows.PLAYER_ID.astype(str))
        table_key = hashlib.sha256(f'{selected}:{row_ids}'.encode()).hexdigest()[:16]
        widget_key = f'contribution_players_{table_key}_{st.session_state.get("contribution_selection_revision", 0)}'
        show_player_projections(ui, player_rows, display, game, book_name, widget_key)
        ui.caption('Activated IN / OUT lineups use your exact minutes and starters. Other complete rotations blend 50/50 with fresh TabsNBA minutes. Healthy zeroes are included and explicit Tabs OUT statuses stay at zero. Missing or stale Tabs data retains your minutes.')
    with ui.expander('Where the assist and three-point targets come from'):
        inputs = ['Market team total', 'Expected team FGM', 'Expected team FGA', 'Team 3PA target', 'Team assist rate', 'Team three attempt rate']
        if set(inputs).issubset(final):
            drivers = final.loc[final['Projected minutes'].gt(0), ['Team', *inputs]].drop_duplicates()
            drivers = drivers.rename(columns={'Market team total': 'Market points', 'Expected team FGM': 'Expected FGM', 'Expected team FGA':'Expected FGA',
                                              'Team assist rate': 'Blended assist rate', 'Team three attempt rate': 'Blended 3PA/FGA'})
            ui.dataframe(drivers.style.format({'Market points': '{:.2f}', 'Expected FGM': '{:.2f}',
                                               'Blended assist rate': '{:.1%}', 'Blended 3PA/FGA': '{:.1%}', 'Expected FGA':'{:.2f}', 'Team 3PA target':'{:.2f}'}, na_rep='—'),
                         hide_index=True, width='stretch')
        ui.write('Expected made field goals = sportsbook team points ÷ the 50/50 average of progressively blended team points per made field goal and opponent points allowed per made field goal. Points include free throws.')
        ui.write('Assist target = expected field goals × the average of team AST/FGM and opponent AST allowed/FGM allowed. Expected attempts = market points ÷ blended PTS/FGA. Team three-point attempts = expected attempts × blended 3PA/FGA; player makes retain individual shooting percentages.')
        ui.write('Each target is distributed using the roster’s minutes and normalized archetype effects. The final player totals add up to the team target. Threes change the scoring mix within the points projection; they do not add points again.')
    with ui.expander('Rebound targets and opportunity pools'):
        fields = ['Team OREB target', 'Team DREB target', 'Team REB target', 'Expected FG misses',
                  'Expected FT misses', 'Player credited fraction', 'Player rebound pool', 'Offensive rebound share']
        if set(fields).issubset(final):
            rebound_inputs = final.loc[final['Projected minutes'].gt(0), ['Team', *fields]].drop_duplicates()
            ui.dataframe(rebound_inputs.style.format({field: '{:.1%}' if field in ['Player credited fraction', 'Offensive rebound share'] else '{:.2f}' for field in fields}, na_rep='—'),
                         hide_index=True, width='stretch')
        ui.write('Each row’s misses belong to that shooting team. Its credited rebound pool splits into its own offensive rebounds and the opponent’s defensive rebounds. A team’s defensive target therefore comes from the other team’s missed-shot pool.')
        ui.write('Each rebound pool uses the same expected misses and credited fraction as before. With two complete rotations, the offensive share weights historical matchup rates and lineup rebounding equally. The lineup compares the offense’s baseline OREB with the defense’s baseline DREB at projected minutes. Player shares still use separate offensive and defensive archetype adjustments.')
    ui.download_button('Download team projections', totals.to_csv(index=False),
                       f"{game['Away']}_{game['Home']}_team_projections.csv", 'text/csv', key='team_projection_download')
    ui.download_button('Download team adjustment breakdown', breakdown.to_csv(index=False),
                       f"{game['Away']}_{game['Home']}_team_adjustments.csv", 'text/csv', key='team_adjustment_download')


@st.fragment
def render_matchup_rankings(ui, matchups):
    rank_col, sample_col = ui.columns(2)
    with rank_col:
        ranked_stat = ui.selectbox('Rank matchups by',HEAT_STATS,key='matchup_rank')
    with sample_col:
        minimum = ui.number_input('Minimum samples per archetype',min_value=1,max_value=500,value=1,step=1,key='matchup_samples')
    include_negative = ui.checkbox('Show negative matchups too',value=True,key='negative_matchups')
    eligible = matchups[matchups['Off samples'].ge(minimum) & matchups['Def samples'].ge(minimum)]
    eligible = eligible[eligible[f'{ranked_stat} %'].notna()]
    if not include_negative:
        eligible = eligible[eligible[f'{ranked_stat} %'].gt(0)]
    eligible = eligible.sort_values(f'{ranked_stat} %',ascending=False)
    ui.success(f'Found {len(eligible)} players with matchup history')
    ui.caption('Home/away and opponent come from the selected day’s schedule. Percentages compare archetype production against that opponent with the archetype’s usual production. An attractive matchup is not an availability confirmation.')
    columns = ['Player','Team','Venue','Opponent','Offensive archetype','Defensive archetype',*[f'{x} %' for x in HEAT_STATS],'Off samples','Def samples','Matchup data']
    display = eligible[columns]
    formats = {f'{x} %':'{:+.1f}%' for x in HEAT_STATS}
    ui.dataframe(display.style.map(heat_color,subset=list(formats)).format(formats,na_rep='—'),hide_index=True,width='stretch')
    with ui.expander('Projected stat lines for these matchups',expanded=True):
        ui.caption('Uses the same team adjustments as Player vs Opponent, Top Sportsbook Edges and Team Projections when the selected sportsbook has a verified game total. Matchup percentages above remain archetype effects.')
        ui.dataframe(eligible[['Player','Team','Opponent','Projected minutes','PTS','REB','AST','FG3M','STL','BLK','TOV','PRA','Stat baseline','Status','Team rate status']].rename(columns={'FG3M':'3PM'}).round(2),hide_index=True,width='stretch')
    ui.download_button('Download matchup opportunities CSV',eligible.to_csv(index=False),'matchup_opportunities.csv','text/csv')


@st.fragment
def render_archetypes_page(ui, roster):
    with ui.expander('Review the 100 corrected players'):
        audit = pd.read_csv(ROOT / 'data/audit/reviewed_100_players.csv')
        ui.write('All 100 previously uncategorized or unnamed assignments have been reviewed. Your manual overrides take precedence. Developing roles remain provisional.')
        ui.dataframe(audit[['Player','Team','Offense','Defense','Confidence']],hide_index=True,width='stretch')
        ui.download_button('Download the full 100-player audit',audit.to_csv(index=False),'archetype_audit_100_players.csv','text/csv')
    with ui.expander('Review the 33 additional rotation players'):
        rotation_audit = pd.read_csv(ROOT / 'data/audit/low_minute_33_players.csv')
        ui.write('Roles are available even at 10 minutes or fewer. Existing manual assignments take precedence; developing roles remain provisional.')
        ui.dataframe(rotation_audit[['PLAYER_NAME','TEAM_ABBREVIATION','OffArchetype','DefArchetype','Confidence']],hide_index=True,width='stretch')
        ui.download_button('Download the 33-player assignments',rotation_audit.to_csv(index=False),'additional_33_archetypes.csv','text/csv')
    ui.caption('Approved 2026–27 archetypes and projected minutes rounded to the nearest 0.5. Manual overrides remain authoritative.')
    team = ui.selectbox('Team', ['All'] + sorted(roster.TEAM_ABBREVIATION.unique()), key='archetype_team')
    selected = roster if team == 'All' else roster[roster.TEAM_ABBREVIATION.eq(team)]
    if ui.checkbox('Only players with projected minutes', value=True, key='archetype_rotation'):
        selected = selected[selected.PROJECTED_MIN.gt(0)]
    columns = ['PLAYER_NAME','TEAM_ABBREVIATION','PROJECTED_MIN','OffArchetype','DefArchetype',
               'OffAssignmentSource','DefAssignmentSource','HasHistoricalProfile']
    ui.dataframe(selected[columns], hide_index=True, width='stretch')
    ui.download_button('Download archetypes CSV', selected.to_csv(index=False), 'preseason_archetypes.csv', 'text/csv')


@st.fragment(key='projection_dashboard')
def render_live_dashboard(ui, roster):
    ui.html('<style>.st-key-props_banner h1 {font-size: clamp(1.1rem, 2vw, 1.5rem); '
            'line-height: 1.25; margin: 0; padding: 0;}</style>')
    with ui.container(key='props_banner'):
        ui.title(f'🏀 Player Stat Projections ({SEASON})', anchor=False)
    source_roster = apply_roster_rules(add_roster_profiles(roster, SEASON))
    today = datetime.now(ZoneInfo('America/New_York')).date()
    roster = roster_on_date(source_roster, SEASON, today).copy()
    roster['PROJECTED_MIN'] = roster.PROJECTED_MIN.map(round_projected_minutes)
    # Reserve the space under the banner for the tabs, but build their inputs first. The footer
    # stays mounted while collapsed so both minutes connections keep running.
    pages_panel = ui.container()
    loading = pages_panel.empty()
    with ui.expander('Data & connections', expanded=False):
        approved_bundle = render_import(ui, roster, SEASON, blocking_panel=pages_panel)
        if approved_bundle is WAITING_FOR_BROWSER:
            # Let the first render finish so the browser and the minutes timer
            # stay mounted. Never calculate with defaults while restoring.
            loading.caption('Restoring saved minutes… This page retries automatically.')
            return
        def opinions_page():
            ui.subheader('Opinions')
            date_col, status_col = ui.columns([1, 3])
            with date_col:
                day = ui.date_input('Slate date', value=st.session_state.get('edges_date', today),
                                    key='opinions_date')
            with status_col:
                with ui.expander('Schedule & sources'):
                    ui.caption('This private feed is saved in this browser. Copy posts, matchup text or video transcripts into Opinions to review them. Nothing here changes projections, rankings or saved picks.')
                    schedule = schedule_for_view(ui, day, 'opinions_schedule_reload')
            if schedule is None:
                ui.warning('No verified schedule. Saved opinions are still available. Retry under Schedule & sources.')
            elif schedule.empty:
                ui.caption('No remaining games on this date. Saved opinions are still available.')
            render_opinions(day, roster_for_approved_games(source_roster, SEASON, day, approved_bundle), schedule)

        role_state = saved_rules(SEASON)
        linked = st.session_state.get('nba_minutes_link', {})
        if linked.get('pending') and not linked.get('bundle'):
            def waiting_for_minutes():
                ui.info('Loading your approved minutes. Projections will appear when the first sync is verified.')
            with pages_panel:
                render_projection_pages(ui, roster, [waiting_for_minutes, waiting_for_minutes,
                    waiting_for_minutes, lambda: render_shortlist(ui), waiting_for_minutes,
                    lambda: render_archetypes_page(ui, roster), waiting_for_minutes, opinions_page])
            return
        roster = roster_for_approved_games(source_roster, SEASON, today, approved_bundle).copy()
        roster['PROJECTED_MIN'] = roster.PROJECTED_MIN.map(round_projected_minutes)
        # The connection belongs to the shared parent, so a changed snapshot
        # invalidates every page's game frames, never just the Edges fragment.
        tabs_day = today
        previous_tabs = st.session_state.get('tabs_browser_last_result') or {}
        try:
            upload = st.session_state.get('tabs_minutes_csv')
            if st.session_state.get('tabs_minutes_mode') == 'CSV upload' and upload is not None:
                tabs_day = export_day(upload.name)
            elif previous_tabs.get('ok'):
                tabs_day = pd.Timestamp(previous_tabs['snapshot']['slate_date']).date()
        except (ValueError, TypeError, KeyError):
            pass
        def scheduled_games(day):
            try:
                slate = today_schedule(SEASON, day)
                codes = {value: key for key, value in TEAM_IDS.items()}
                if not slate.empty:
                    return [dict(Home=codes[r.TEAM_ID], Away=r.Opponent, GameTimeUTC=pd.Timestamp(r.GameTimeUTC))
                            for r in slate.loc[slate.Venue.eq('home')].itertuples()]
            except (requests.RequestException, ValueError, KeyError, TypeError):
                pass
            return []

        loading.caption('Checking the schedule and lineups…')
        tabs_games = scheduled_games(tabs_day)
        st.session_state['tabs_minutes_reference'] = render_tabs_comparison(
            ui, roster_for_approved_games(source_roster, SEASON, tabs_day, approved_bundle), tabs_games)
        lineup_day = pd.Timestamp.now(tz=roles.EAST).date()
        lineup_matches = match_lineups(browser_lineups(), approved_bundle,
            roster_for_approved_games(source_roster, SEASON, lineup_day, approved_bundle), lineup_day.isoformat())
        ui.caption('Hourly sportsbook updates run while the app is open. Use Refresh sportsbook lines for an early update on one game. Refresh live data updates stats, injuries and the schedule.')
        if ui.button('Refresh live data'):
            public_team_cache.clear()
            live_state.clear()
            today_schedule.clear()
            team_schedule.clear()
            current_matchup_logs.clear()
            dashboard_assist_samples.clear()
            review_backup_feed(SEASON).invalidate()
            steal_feed(SEASON).feed.invalidate()
            sportsbook_events.clear()
            injury_report_feed().invalidate()
        # Warm the review-only fallback while normal projections load. Never wait on GitHub.
        review_backup(SEASON)
        loading.caption('Loading team records and player stats…')
        with ui.spinner('Loading team records, player averages and matchup history…'):
            try:
                state, logs, partial_history, using_backup = verified_league().load(
                    SEASON, live_state, current_matchup_logs)
            except FEED_ERRORS as exc:
                ui.warning('ESPN season data is unavailable and no recent backup is usable. '
                           'Select Refresh live data to retry.')
                with ui.expander('Data refresh details'):
                    ui.write(f'{type(exc).__name__}: {exc}')

                def waiting_for_stats():
                    ui.info('Waiting for season stats. Retry with Refresh live data in Data & connections below. Saved plays and archetypes are still available.')

                loading.empty()
                with pages_panel:
                    render_projection_pages(ui, roster, [waiting_for_stats, waiting_for_stats,
                        waiting_for_stats, lambda: render_shortlist(ui), waiting_for_stats,
                        lambda: render_archetypes_page(ui, roster), waiting_for_stats, opinions_page])
                return
            teams, players = state['teams'], state['players']
            if using_backup:
                checked = pd.Timestamp(state['as_of']).tz_convert('America/Denver')
                ui.warning(f'ESPN refresh failed. Using team and player stats and matchup history '
                           f'from {checked:%b %d at %I:%M %p %Z}. Select Refresh live data to retry.')
            else:
                ui.caption(f"Live data checked: {state['as_of']} · ESPN regular-season data · Teams with the same game count can reuse verified data for 30 minutes. Refresh live data rechecks all teams.")
            if state['errors']:
                ui.warning('Some current-season player summaries could not be loaded. Affected players may lack season-average minutes; unavailable values stay blank.')
                with ui.expander('Data refresh details'):
                    ui.write(state['errors'])
            if partial_history:
                ui.warning('Some current-season matchup games could not be loaded. Sample counts may be incomplete.')
        loading.caption('Calculating projections…')
        # Historical rates and opponent profiles depend on identities/roles, not
        # today's minute edits or roster-source status strings.
        role_roster = roster[[c for c in ('PLAYER_ID', 'PLAYER_NAME', 'WorkbookPlayerName',
            'OffCluster', 'DefCluster', 'OffArchetype', 'DefArchetype') if c in roster]].copy()
        history, archetype_priors = historical_baselines(role_roster, history_version())
        fallback = None
        stored_fallback = ROOT / 'data' / 'rotowire_fallback.csv'
        if stored_fallback.exists():
            fallback = pd.read_csv(stored_fallback)
        with ui.expander('RotoWire baseline for players without historical stats'):
            ui.write('Verified current-season stats replace RotoWire and archetype estimates from a player’s first regular-season appearance. RotoWire fills only players or stat categories without usable actuals. Your approved minutes take priority for matching games; otherwise workbook/season-average minutes apply. Unassigned archetype sides use the baseline without an opponent multiplier. An uploaded CSV applies to this session and is not saved publicly.')
            upload = ui.file_uploader('RotoWire 2026–27 season projections CSV',type=['csv'],key='rotowire_csv')
            if upload is not None:
                units = ui.selectbox('Export stat units',['Per game','Season totals','Per 36 minutes'],key='rotowire_units')
                try:
                    fallback, unmatched = normalize_rotowire(read_rotowire_csv(upload),roster,
                        {'Per game':'per_game','Season totals':'season_totals','Per 36 minutes':'per_36'}[units])
                    ui.caption(f'{len(fallback)} player rows matched; {len(unmatched)} unmatched rows ignored. Estimates are used only where actual stats are unavailable.')
                except (ValueError, KeyError) as exc:
                    ui.error(str(exc))
                    fallback = None
            elif fallback is not None:
                ui.caption(f'{len(fallback)} RotoWire baseline rows loaded from the October 16, 2026 export; verified actual stats take priority.')
            elif fallback is None:
                ui.caption('No RotoWire export has been loaded yet. Players without individual profiles can use a flagged archetype-average estimate when both assigned roles have enough historical coverage.')
        role_policy_version = hashlib.sha256(b''.join((ROOT / p).read_bytes() for p in ['archetype_reviews.csv','archetype_reference_reviews.csv','archetype_rotation_reviews.csv','archetype_league_reviews.csv','archetype_overrides.json','archetype_model.py','matchup_projections.py','matchup_data.py'])).hexdigest()
        prior_effects = prior_matchup_effects(role_roster, role_policy_version)
        current_effects = {}
        if not logs.empty:
            with ui.spinner('Refreshing current-season team rates and matchup history…'):
                try:
                    current_effects = current_matchup_effects(logs, role_roster, role_policy_version)
                except FEED_ERRORS as exc:
                    ui.warning(f'Current-season matchup data unavailable: {exc}')
        try:
            block_samples = block_baselines(role_roster, (ROOT / 'data/block_history_2025_26.csv').stat().st_mtime_ns, role_policy_version, SEASON)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            block_samples = {}
            ui.warning(f'Blocks history could not be verified; retaining existing block baselines. {exc}')
        steal_samples = steal_feed(SEASON).read()
        assist_samples, missing_days = dashboard_assist_samples(SEASON, roster, players, logs)
        ui.caption(review_backup_status(SEASON, review_backup(SEASON), missing_days))
        if missing_days:
            ui.caption('Some NBA passing updates are unavailable. Those games use recorded assists alongside the verified passing sample.')
        matched_players = match_player_stats(roster, players)
        projections = build_projections(roster, history, teams, players, matched_players=matched_players, opening_games=OPENING_GAMES, fallback=fallback,
                                        archetype_priors=archetype_priors, assist_samples=assist_samples, steal_samples=steal_samples, block_samples=block_samples,
                                        include_steal_rate=True)
        raw_steal_rates = dict(zip(projections.PLAYER_ID, projections.pop('Raw STL per minute')))
        # The comparison tab may be displaying a different slate. Freeze today's
        # approved pairings regardless of which view or book the user opened.
        games_for_capture = scheduled_games(today) if approved_bundle and tabs_day != today else tabs_games
        forecasts = steal_calibration.capture(today, pd.Timestamp.now(tz='UTC'), games_for_capture,
            approved_bundle, raw_steal_rates, matched_players, roster, teams, prior_effects, current_effects)
        calibration = steal_calibration.live_calibration(ui, SEASON, today, forecasts, logs)
        projections = calibration.apply(projections)
        gaps = projection_gaps(approved_bundle, projections)
        if not gaps.empty:
            ui.info(f'{len(gaps)} active player entries need projection data. Where flagged below, temporary archetype averages keep team totals available until individual stats arrive. Players without archetypes retain available individual baseline rates without an adjustment for the unassigned role. Unresolved statistical gaps still leave affected totals blank.')
            with ui.expander('Players needing projection data'):
                ui.dataframe(gaps, hide_index=True, width='stretch')
        game_projection_cache = {}
        @lru_cache(maxsize=16)
        def game_roster_on(day):
            return roster_for_approved_games(source_roster, SEASON, day, approved_bundle)

        minute_projections = st.session_state.setdefault('_minute_projections', GameCalculationCache(limit=64))

        @lru_cache(maxsize=1)
        def projection_inputs():
            # One immutable set of baselines per render. Resolve the approved
            # minutes and the active roles from the current inputs separately.
            return tuple(map(fingerprint, (SEASON, OPENING_GAMES, history, teams, players, fallback,
                archetype_priors, assist_samples, steal_samples, block_samples, calibration.factor, role_policy_version,
                (ROOT / 'data/current_season_baselines.json').read_bytes(),
                (ROOT / 'data/career_three_point_totals.json').stat().st_mtime_ns,
                (ROOT / 'data/player_rate_prior_minutes.json').stat().st_mtime_ns)))

        def project_exact_minutes(game_roster, minutes):
            return minute_projections.get((projection_inputs(), game_roster, minutes), today,
                lambda: calibration.apply(build_projections(game_roster, history, teams, players, opening_games=OPENING_GAMES,
                    fallback=fallback, approved_minutes=minutes, archetype_priors=archetype_priors,
                    assist_samples=assist_samples, steal_samples=steal_samples, block_samples=block_samples)))

        @lru_cache(maxsize=64)
        def own_projections_for_game(team, opponent, start):
            blocked = blocked_matchup_message(approved_bundle, team, opponent, start)
            if blocked:
                raise ValueError(blocked)
            day = pd.Timestamp(start).tz_convert('America/New_York').date()
            game_roster = game_roster_on(day)
            minutes = for_matchup(approved_bundle, game_roster, team, opponent, start)
            current_teams = roster.set_index('PLAYER_ID').TEAM_ID
            moved = game_roster.loc[game_roster.TEAM_ID.ne(game_roster.PLAYER_ID.map(current_teams)), ['PLAYER_ID', 'TEAM_ID']]
            # A temporary approval can disappear entirely on the next slate.
            # Those IDs never occur in 'moved', which starts from the new roster.
            base = projections if day == today else projections.loc[projections.PLAYER_ID.isin(game_roster.PLAYER_ID)]
            if not minutes and moved.empty:
                return base
            changed_ids = set(minutes).union(moved.PLAYER_ID)
            key = (day, tuple(sorted(minutes.items())), tuple(moved.itertuples(index=False, name=None)))
            if key not in game_projection_cache:
                changed = project_exact_minutes(game_roster[game_roster.PLAYER_ID.isin(changed_ids)], minutes)
                game_projection_cache[key] = pd.concat(
                    [base[~base.PLAYER_ID.isin(changed_ids)], changed], ignore_index=True)
            return game_projection_cache[key]

        rotation_plan_cache = st.session_state.setdefault('_rotation_plans', GameCalculationCache())
        def game_minutes_plan(team, opponent, start):
            own = own_projections_for_game(team, opponent, start)
            own = own.loc[own.Team.isin((team, opponent))].copy()
            game = dict(Home=team, Away=opponent, GameTimeUTC=pd.Timestamp(start))
            refs = game_references(st.session_state.get('tabs_minutes_reference'), game)
            now = pd.Timestamp.now(tz='UTC')
            absences = approved_absences_for_matchup(approved_bundle, team, opponent, start)
            active = activated_rotations(approved_bundle, team, opponent, start)
            for code, source in active.items():
                own.loc[own.Team.eq(code), 'Minutes source'] = source
            plan = rotation_plan_cache.get((own, refs, game, absences, active), now,
                lambda: minutes_plan(own, refs, game, now, approved_absences=absences, activated=active),
                lambda: source_deadlines(refs))
            return own, *plan

        def project_for_game(team, opponent, start, mode='blended'):
            own, plans, metadata = game_minutes_plan(team, opponent, start)
            minutes = plans[mode]
            key = ('tabs_blend_v1', mode, team, opponent, str(start), tuple(sorted(minutes.items())))
            if key not in game_projection_cache:
                frame = own
                if minutes:
                    day = pd.Timestamp(start).tz_convert('America/New_York').date()
                    game_roster = game_roster_on(day)
                    changed = project_exact_minutes(game_roster[game_roster.PLAYER_ID.isin(minutes)], minutes)
                    changed['Minutes source'] = {'blended':'50/50 your + TabsNBA', 'yours':'Your rotation scenario', 'tabs':'TabsNBA rotation scenario'}[mode]
                    frame = pd.concat([own[~own.PLAYER_ID.isin(minutes)], changed], ignore_index=True)
                game_projection_cache[key] = frame
            return game_projection_cache[key].merge(metadata, on=['PLAYER_ID','Team'], how='left', validate='one_to_one')

        @lru_cache(maxsize=2)
        def role_history(day):
            return roles.history_for_roles(logs, matched_players, day)

        review_memo = GameCalculationCache()
        def role_reviews(game, report):
            now = pd.Timestamp.now(tz='UTC')
            away, home, start = game['Away'], game['Home'], game['GameTimeUTC']
            day = start.tz_convert(roles.EAST).date()
            frame = project_for_game(home, away, start)
            starters = starting_fives(game, approved_bundle, lineup_matches)
            return review_memo.get((game, frame, report, roles.fresh(report, now), start > now, starters), now,
                lambda: roles.review_game(game, approved_bundle, game_roster_on(day), frame,
                                          role_history(day), assist_samples, report, now, starters=starters))

        def approved_roles(away, home, start, *, cached_only=False):
            applicable = [r for r in role_state['rules'] if r['team'] in (away, home)]
            if not applicable:
                return {}
            game = roles.fixture(approved_bundle, away, home, start)
            if not game:
                return {}
            try:
                report = edge_injury_report(cached_only=True) if cached_only else edge_injury_report()
                reviews = role_reviews(game, report)
            except (KeyError, TypeError, ValueError, IndexError):
                return {}
            active = {}
            for rule in applicable:
                changes, _ = roles.resolve(rule, reviews[rule['team']])
                if changes:
                    active.setdefault(rule['team'], []).append(changes)
            # Multiple simultaneous approvals can conflict. Do not stack them.
            return {p:r for options in active.values() if len(options)==1 for p,r in options[0].items()}

        @lru_cache(maxsize=3)
        def volume_inputs(day):
            ids = {int(pid): str(row.ESPN_PLAYER_ID) for pid, row in matched_players.items()
                   if pd.notna(row.get('ESPN_PLAYER_ID'))}
            forecasts = forecast_index(st.session_state.get('nba_minutes_link', {}).get('forecast_review'), day)
            return three_references(logs, ids, day, forecasts, volume.VERSION)

        matchup_frame_cache = {}
        def game_frames(away, home, start, mode='blended', *, preview=None, cached_only=False):
            frame = project_for_game(home, away, start, mode)
            base = frame.loc[frame.Team.isin((home, away))].reset_index(drop=True)
            changes = approved_roles(away, home, start, cached_only=cached_only) if preview is None else preview
            key = (away, home, str(start), mode, tuple(sorted(changes.items())),
                   hashlib.sha256(pd.util.hash_pandas_object(base).to_numpy().tobytes()).digest())
            if key not in matchup_frame_cache:
                opponents = base.Team.map({away: home, home: away})
                game_roster = game_roster_on(pd.Timestamp(start).tz_convert(roles.EAST).date())
                labeled, effective = roles.apply_roles(base, game_roster, changes)
                before = apply_matchup(labeled.assign(Opponent=opponents), effective, teams, prior_effects, current_effects)
                before = assignments.attach(before, approved_bundle, away, home, start)
                before = volume.attach(before, volume_inputs(pd.Timestamp(start).tz_convert(roles.EAST).date()))
                if len(matchup_frame_cache) >= 96:
                    del matchup_frame_cache[next(iter(matchup_frame_cache))]
                matchup_frame_cache[key] = base, before
            return matchup_frame_cache[key]

        @lru_cache(maxsize=128)
        def manual_player_unit(player_id, day):
            source = roster if day == today else game_roster_on(day)
            return calibration.apply(build_projections(source[source.PLAYER_ID.eq(player_id)], history, teams, players,
                opening_games=OPENING_GAMES, fallback=fallback, minutes_overrides={player_id:1.},
                archetype_priors=archetype_priors, assist_samples=assist_samples, steal_samples=steal_samples,
                block_samples=block_samples, matched_players=matched_players if day == today else None))

        def manual_player_baseline(player_id, minutes, day):
            # Individual rates are linear in minutes before opponent and team allocation.
            # Build the same manual model at one minute, including for inactive players.
            unit = manual_player_unit(player_id, day)
            frame = unit.copy()
            if frame.iloc[0]['Minutes source'] != 'Manual adjustment':
                return frame
            frame['Projected minutes'] = minutes
            stats = list(STAT_NAMES)
            frame[stats] = unit[stats] * minutes
            if pd.notna(frame['Career 3P weight'].iat[0]) and pd.notna(frame.FG3A.iat[0]):
                frame['FG3M'] = frame.FG3A * frame['Expected 3P%']
            elif minutes == 0:
                frame['Expected 3P%'] = float('nan')
            frame['PRA'] = frame.PTS + frame.REB + frame.AST
            return frame

        def player_team_matchups(team, opponent, scheduled_start):
            if scheduled_start is not None:
                return game_frames(opponent, team, scheduled_start)[1].loc[lambda f: f.Team.eq(team)]
            return apply_matchup(projections.loc[projections.Team.eq(team)], roster, teams, prior_effects, current_effects, opponent)

        team_rates = blend_team_rates(prior_team_rates(), logs, teams)
        @lru_cache(maxsize=1)
        def defensive_trial_rates():
            # Only evaluated when the comparison is opened; no extra feed calls.
            return comparison_rates(prior_team_rates(), team_rates, logs)
        probability_context = {int(pid): row.to_dict() for pid, row in matched_players.items()}
        ui.caption(f'Allowed assist, three-attempt and offensive-rebound shares use a {DEFENSIVE_PRIOR_GAMES:g}-game prior through eight completed games, then phase out last season by {DEFENSIVE_FULL_CURRENT_GAMES:g}. Other team rates keep a {PRIOR_GAMES:g}-game prior. Threes preserve individual shooting percentages; PRA uses final points + rebounds + assists.')
        ui.caption('Three-point accuracy blends prior-career NBA shooting with this season using a 200-attempt prior. Career weight never falls below 50%. Threes blend matchup and historical attempts per minute equally, with a short-game allowance for threes only. Players without prior NBA attempts retain their existing baseline.')
        ui.caption(f"Archetype matchups count last season as {matchup_prior_games('PTS'):g} games for points, three-point attempts, assists and rebounds, "
                   f"{matchup_prior_games('STL'):g} for steals and blocks, and {MATCHUP_PRIOR_GAMES:g} for the other stat components. Three-point makes follow attempts.")
        with ui.expander('Team rate weights and data coverage'):
            coverage = team_rates['coverage'].reset_index().rename(columns={
                'Current weight':'Other rates: this season', 'Prior games':'Other prior games',
                'Defensive current weight':'Allowed rates: this season',
                'Defensive prior games':'Allowed prior games','Defensive status':'Allowed rate status'})
            ui.dataframe(coverage.style.format({'Other rates: this season':'{:.1%}', 'Completed games':'{:.0f}',
                                                'Verified games':'{:.0f}', 'Other prior games':'{:.1f}',
                                                'Allowed rates: this season':'{:.1%}','Allowed prior games':'{:.2f}'},na_rep='—'),
                         hide_index=True,width='stretch')
            ui.caption('Allowed rates means assisted baskets, three-point attempt share and offensive-rebound share allowed. Each team uses its own completed regular-season game count. Incomplete current box scores retain last-season team rates, even after game 20; no missing games are invented. All projection pages share this snapshot; Refresh live data updates it.')
        ui.caption(f'{SEASON} · Approved minutes take priority. Otherwise, each team uses workbook minutes for its first {OPENING_GAMES} regular-season games and season averages from game {OPENING_GAMES + 1}.')
        ui.caption('Most player baselines reach 100% this season after 20 appearances. Blocks retain at least 500 minutes of history, smoothed toward defensive role, including a role prior for rookies. Career three-point accuracy keeps at least 50% career weight.')
    # Each tab owns its reruns. Player/slider changes reuse this shared snapshot
    # and cannot trigger league-wide ESPN refreshes or hidden-tab calculations.
    # Imports refresh the shared snapshot; only the selected page renders.
    @st.fragment(run_every='1h')
    def render_player_page():
        apply_pending_navigation(st.session_state, roster)
        team_col, player_col, opponent_col = ui.columns(3)
        with team_col:
            team = ui.selectbox('Player team', sorted(roster.TEAM_ABBREVIATION.unique()), key='projection_team')
        team_players = projections[projections.Team.eq(team)]
        upcoming = selected_game_context(st.session_state, team, st.session_state.get('projection_opponent'))
        try:
            team_record = teams[teams.TEAM_ABBREVIATION.eq(team)] if 'TEAM_ABBREVIATION' in teams else teams.iloc[:0]
            if upcoming is None and not team_record.empty:
                upcoming = next_team_game(SEASON,str(team_record.iloc[0].ESPN_TEAM_ID),team)
        except (requests.RequestException,ValueError,KeyError,TypeError):
            pass
        opponents = [t for t in sorted(roster.TEAM_ABBREVIATION.unique()) if t != team]
        with opponent_col:
            opponent = render_opponent_selector(ui, team, opponents, upcoming)
        selected_game = selected_game_context(st.session_state, team, opponent)
        if selected_game:
            upcoming = selected_game
        scheduled_start = upcoming['GameTimeUTC'] if upcoming and upcoming['Opponent'] == opponent else None
        player_day = pd.Timestamp(scheduled_start).tz_convert(roles.EAST).date() if scheduled_start is not None else today
        player_roster = roster if player_day == today else game_roster_on(player_day)
        # Keep the usual ordering for returning players and include game-only additions.
        members = player_roster.loc[player_roster.TEAM_ABBREVIATION.eq(team)]
        minutes_by_id = team_players.set_index('PLAYER_ID')['Projected minutes']
        order = members.PLAYER_ID.map(minutes_by_id).sort_values(ascending=False)
        names = members.loc[order.index, 'PLAYER_NAME'].tolist()
        if not names:
            ui.warning(f'No roster is available for {team} on {player_day}.')
            return
        with player_col:
            if st.session_state.get('projection_player') not in names:
                st.session_state.pop('projection_player', None)
            player_name = ui.selectbox('Player', names, key='projection_player')
        if upcoming:
            next_time = pd.Timestamp(upcoming['GameTimeUTC']).tz_convert('America/Denver')
            game_label = 'Selected game' if selected_game else 'Current matchup' if next_time <= pd.Timestamp.now(tz='UTC') else 'Next scheduled game'
            ui.caption(f'{game_label}: {team} vs {upcoming["Opponent"]} · {next_time:%b %d at %I:%M %p %Z}. The default keeps this matchup until one hour after scheduled tip-off. You can change the opponent for any preview.')
        else:
            ui.caption('The next regular-season opponent could not be verified. Choose an opponent manually.')
        @st.fragment
        def render_minutes_preview():
            probability_observations = []
            baseline = team_players[team_players.Player.eq(player_name)]
            player_id = int(baseline.iloc[0].PLAYER_ID)
            automatic_minutes = baseline.iloc[0]['Projected minutes']
            default_minutes = min(48.,max(0.,float(automatic_minutes))) if pd.notna(automatic_minutes) else 0.
            slider_key = f'player_minutes_{SEASON}_{player_id}'
            flag_key = f'custom_minutes_{SEASON}_{player_id}'
            selected_minutes = round_projected_minutes(st.session_state.get(flag_key, default_minutes))
            if st.session_state.get(slider_key) != selected_minutes:
                st.session_state[slider_key] = selected_minutes
            custom_minutes = ui.slider('Projected minutes',min_value=0.,max_value=48.,step=0.5,
                                       key=slider_key,format='%.1f min',on_change=mark_manual_minutes,args=(flag_key,slider_key),
                                       help='Recalculates this player using the loaded game and prices. Use Refresh sportsbook lines for new prices.')
            ui.button('Use automatic minutes',key=f'reset_minutes_{player_id}',on_click=reset_manual_minutes,
                      args=(flag_key,slider_key))
            if flag_key in st.session_state:
                baseline = manual_player_baseline(player_id, custom_minutes, player_day)
                ui.caption('Custom minutes apply to this player’s projection in your current session. Use automatic minutes to return to approved game minutes when imported, otherwise the workbook/season-average setting.')
            if pd.isna(automatic_minutes):
                ui.caption('Automatic minutes are unavailable. Adjust the slider to set your own minutes.')
            else:
                ui.caption(f'Automatic setting: {automatic_minutes:.1f} minutes ({team_players.loc[team_players.Player.eq(player_name),"Minutes source"].iloc[0]}).')
            def custom_matchup(source):
                changes = {}
                if 'Approved role' in team_matchups:
                    changes = team_matchups.set_index('PLAYER_ID')['Approved role'].dropna().astype(int).to_dict()
                labeled, effective = roles.apply_roles(source, player_roster, changes)
                return apply_matchup(labeled, effective, teams, prior_effects, current_effects, opponent)
            if flag_key in st.session_state:
                adjusted = custom_matchup(baseline)
                if adjusted_on and assignments.RATE in team_matchups:
                    edited = assignments.replace_player(team_matchups, adjusted, player_id)
                    adjusted = edited.loc[edited.PLAYER_ID.eq(player_id)]
            else:
                adjusted = team_matchups.loc[team_matchups.PLAYER_ID.eq(player_id)]
            row = adjusted.iloc[0]
            ui.subheader(f'{player_name} vs {opponent}', anchor='selected-player-projection')
            ui.caption(f"{row['Offensive archetype']} · {row['Defensive archetype']} · {row['Projected minutes']:.1f} projected minutes ({row['Minutes source']})")
            if 'Minutes blend status' in row:
                if str(row['Minutes blend status']).startswith('50/50'):
                    ui.caption(f"Your minutes: {row['Your minutes']:.1f} · TabsNBA: {row['Tabs minutes']:.1f}. Healthy zeroes are averaged; approved injury absences and Tabs OUT stay at zero. Team minutes stay at 240. A manual slider setting overrides the blend for this preview.")
                    if row.get('Tabs minutes saved',False):
                        ui.caption('Using the last saved Tabs minutes while the live comparison reconnects.')
                else:
                    ui.caption(str(row['Minutes blend status']) + '. Retaining your model minutes.')
            ui.caption(f"Stat baseline: {row['Stat baseline']} · Opponent history: {row['Matchup data']} · Offensive samples: {row['Off prior samples']} prior / {row['Off current samples']} current · Defensive samples: {row['Def prior samples']} prior / {row['Def current samples']} current")
            ui.caption(f"Player rates: {row['Player current weight']:.1%} this season · Steals baseline: {row['STL/BLK current weight']:.1%} this season · Blocks: {row['Blocks current weight']:.1%} this season · {row['Season appearances']:g} appearances. Three-point accuracy uses its separate career blend; missing actual categories retain labeled fallbacks.")
            if row['Steals learned baseline']:
                ui.caption(f"Steals use the tested learned combination of past steals and deflections. Deflections through {row['Deflections through']}. League calibration ×{calibration.factor:.5f}.")
            if row['Blocks history/role baseline']:
                ui.caption(f"Blocks use the 500-minute history-plus-role model: {row['Blocks effective prior minutes']:g} prior minutes retained. Missing roles use player history only. Matchup effects and the probability distribution are unchanged.")
            if row['Passing games used']:
                ui.caption(f"Assist baseline uses 50% potential assists and 50% passes made, with a 200-minute conversion prior. Verified passing sample: {row['Passing games used']} games.")
            else:
                ui.caption('Assist baseline uses the available player stat rate until verified passing data is available.')
            if pd.notna(row.get('Career 3P weight')):
                shooting = (f"3P accuracy: {row['Expected 3P%']:.1%} · "
                            f"Career {row['Career 3P%']:.1%} at {row['Career 3P weight']:.1%} weight")
                if pd.notna(row['Season 3P%']):
                    shooting += (f" · This season {row['Season 3P%']:.1%} on "
                                 f"{row['Season 3PA sample']:g} attempts")
                ui.caption(shooting + '. Career excludes the current season; 200-attempt prior, 50% career minimum.')
            else:
                ui.caption('3P accuracy: ' + row.get('3P accuracy source', 'Existing baseline'))
            with ui.expander('Archetype matchup blend details'):
                blend_stats = [('PTS','PTS'),('AST','AST'),('OREB','OREB'),('DREB','DREB'),('3PA / 3PM','FG3A'),('STL','STL'),('BLK','BLK'),('TOV','TOV'),('PF','PF')]
                detail = pd.DataFrame([{'Stat':label,'Prior games':int(matchup_prior_games(stat)),'Last-season effect %':row[f'Prior {stat} %'],
                    'Current-season effect %':row[f'Current {stat} %'],'Current-season weight':row[f'{stat} matchup current weight'],
                    'Blended effect %':row[f'{stat} %']} for label,stat in blend_stats])
                ui.dataframe(detail.style.format({'Last-season effect %':'{:+.2f}%', 'Current-season effect %':'{:+.2f}%',
                    'Current-season weight':'{:.1%}', 'Blended effect %':'{:+.2f}%'},na_rep='—'),hide_index=True,width='stretch')
                ui.caption('Weights count distinct games with usable observations for this archetype and opponent. Samples above count player appearances. Missing current history retains last season; missing both seasons retains the player baseline. Without a historical effect, current evidence is shrunk toward an average matchup. Team adjustments then normalize player shares as before.')
            if str(row['Stat baseline']).startswith('Current season'):
                ui.caption(f"Actual stat sample: {row['Season appearances']:g} regular-season appearances · "
                           f"{row['Actual sample minutes']:.1f} minutes. Per-minute rates scale to your projected minutes.")
            if row.get('Estimate fallback stats', ''):
                ui.caption('Actual stats are unavailable for these categories; estimates remain: ' + row['Estimate fallback stats'])
            if row['Status'] != 'Available':
                ui.warning(row['Status'])
            if row.get('Estimated stat profile', False):
                ui.caption(row['Fallback details'] + ' This temporary estimate is excluded from the top-edge rankings.')
            if row['Matchup status'] == 'Baseline fallback — missing archetype':
                ui.info('Using baseline rates for the unassigned archetype, then the normal team adjustments. No archetype has been assigned. Matchup ratings stay blank, and this player is excluded from the top-edge rankings until classified.')
            elif row['Matchup status'] == 'Baseline fallback — missing matchup history':
                ui.info('No usable archetype matchup history for: ' + row['Matchup fallback stats'] +
                        '. These categories retain baseline rates, then normal team adjustments apply. Matchup ratings stay blank and this player is excluded from top-edge rankings until matchup coverage is available.')
            elif row['Matchup status'] != 'Available':
                ui.warning(row['Matchup status'] + '. Unavailable adjustments stay blank; turn off matchup adjustments to view the baseline.')
            stats = ['PTS','REB','AST','FG3M','STL','BLK','TOV','PF','PRA']
            preview = pd.DataFrame({'Stat':['3PM' if x=='FG3M' else x for x in stats],
                'Baseline':[baseline.iloc[0][x] for x in stats],
                'Projected':[row[x] if adjusted_on else baseline.iloc[0][x] for x in stats]})
            rating_enabled = adjusted_on and row['Matchup status'] == 'Available'
            preview['Matchup rating'] = [player_matchup_rating(row, stat, rating_enabled) for stat in preview.Stat]
            show_recent = ui.toggle('Show recent-role comparison', value=False, key='player_recent_role',
                                    help='Optional 10-appearance shot-volume/assist model. The current projection still drives edges and probabilities.')
            recent_source = None
            # Even when feeds are slow, slider edits need only the loaded markets.
            # Recheck tip-off and both quote timestamps against the current clock.
            event = market_event if market_event and pd.Timestamp(market_event['commence_time']) > pd.Timestamp.now(tz='UTC') else None
            quotes = player_quotes(props if event else {}, player_name, book_key)
            if event:
                render_source(ui, props, book_name)
            if market_error:
                ui.caption(market_error)
            if event is None:
                standalone = volume.apply(volume.attach(adjusted if adjusted_on else baseline, volume_inputs(player_day)))
                preview.loc[preview.Stat.eq('3PM'), 'Projected'] = standalone.iloc[0].FG3M
                if adjusted_on:
                    adjusted = standalone
                else:
                    baseline = standalone
                if not market_error:
                    ui.caption(f'No matching pregame sportsbook event is available for {team} vs {opponent}. Lines stay blank after tip-off; prices from a later rematch are not substituted.')
            else:
                full_team = team_matchups if adjusted_on else team_players
                if flag_key in st.session_state:
                    # Only this player's rates/minutes changed. Keep every teammate
                    # in the same order for the normal team-target allocation.
                    position = full_team.PLAYER_ID.tolist().index(player_id)
                    replacement = adjusted if adjusted_on else baseline
                    full_team = pd.concat([full_team.iloc[:position], replacement, full_team.iloc[position+1:]],
                                          ignore_index=True)
                full_team = volume.attach(full_team, volume_inputs(player_day))
                market_team = team_projection_from_lines(ui, full_team, event, book_key, team_rates, game_lines,
                                                         lineup_shares=player_lineup_shares)
                recent_source = market_team
                market_player = market_team[market_team.PLAYER_ID.eq(player_id)].iloc[0]
                updated_stats = ['PTS','AST','FG3M','FG3A','OREB','DREB','REB','PRA']
                market_values = market_player[updated_stats].astype(float).rename(index={'FG3M':'3PM'})
                mapped = preview.Stat.map(market_values)
                preview['Projected'] = mapped.where(preview.Stat.isin(market_values.index), preview.Projected)
                # Market allocation returns a complete copy of the selected model
                # row, including its matchup fields and adjustment provenance.
                destination = market_team.loc[market_team.PLAYER_ID.eq(player_id)].copy()
                if adjusted_on:
                    adjusted = destination
                else:
                    baseline = destination
                if props:
                    game_time = pd.Timestamp(event['commence_time']).tz_convert('America/Denver')
                    ui.caption(f'{book_name} via The Odds API · {team} vs {opponent} · {game_time:%b %d, %Y at %I:%M %p %Z}. Use Refresh sportsbook lines to retry live prices. Saved quotes are labeled with their original timestamps.')
            preview['Change'] = preview.Projected - preview.Baseline
            comparison = compare_with_book(preview,quotes)
            final_player = (adjusted if adjusted_on else baseline).iloc[0].copy()
            final_player['PTS'] = float(preview.loc[preview.Stat.eq('PTS'), 'Projected'].iloc[0])
            final_player['Opponent'] = opponent
            if adjusted_on:
                for message in assignments.descriptions(adjusted):
                    ui.caption(message + ' · Team rebound totals held fixed.')
            with ui.expander('Personal fouls probability'):
                foul_line = ui.number_input('Your fouls line', min_value=0., max_value=6., value=None,
                    step=.5, key=f'foul_line_{player_id}_{opponent}', placeholder='Enter a whole or half foul')
                ui.caption('Optional manual line. The sportsbook feed has no personal fouls market.')
            if foul_line is not None:
                comparison.loc[comparison.Stat.eq('PF'), ['Book line', 'Market status']] = [foul_line, 'Manual line']
            mode = ('Manual minutes + opponent adjustment off' if flag_key in st.session_state and not adjusted_on
                    else 'Manual minutes' if flag_key in st.session_state
                    else 'Opponent adjustment off' if not adjusted_on else 'Standard')
            probability_status = {}
            probability_values = []
            player_record = final_player.to_dict()
            for quote in comparison.to_dict('records'):
                probability = prop_quote(player_record, quote, probability_context.get(player_id))
                probability_values.append([probability[c] for c in PROBABILITY_COLUMNS])
                probability_status[quote['Stat']] = probability['Probability status']
                if event is not None and quote.get('Market status') == 'Current':
                    saved = probability_snapshot({**player_record, **quote, **probability},
                        event, book_key, probability_context, 'Player vs Opponent', mode)
                    if saved:
                        probability_observations.append(saved)
            comparison[PROBABILITY_COLUMNS] = probability_values
            comparison['Book line (Over)'] = [over_line_label(line,price) for line,price in zip(comparison['Book line'],comparison['Over odds'])]
            if foul_line is not None:
                comparison.loc[comparison.Stat.eq('PF'), 'Book line (Over)'] = f'{foul_line:g} (manual)'
            display_columns = ['Stat','Baseline','Matchup rating','Projected','Book line (Over)','Book implied total','Edge %','Play', *PROBABILITY_COLUMNS]
            if show_recent:
                if recent_source is None:
                    recent_source = team_players.copy()
                    for column in baseline.columns:
                        if column in recent_source:
                            recent_source.loc[recent_source.PLAYER_ID.eq(player_id),column] = baseline.iloc[0][column]
                    if adjusted_on:
                        recent_source = (edited if assignments.RATE in team_matchups and flag_key in st.session_state
                                         else team_matchups if assignments.RATE in team_matchups
                                         else custom_matchup(recent_source))
                recent = recent_role_comparison(recent_source, player_roster, players, logs, SEASON,
                                                matched_players=matched_players if player_day == today else None)
                comparison = add_recent_columns(comparison, recent, player_id)
                display_columns[4:4] = RECENT_COLUMNS
                ui.caption(RECENT_CAPTION)
            display = comparison[display_columns]
            ui.caption('Projection gap measures the percentage difference from the book-implied average; it is not expected return. Plays require a gap above 5%. Steals and blocks Unders also require an Under price of −160 or better. Darker shading indicates a larger projection gap.')
            fallback_stats = comparison.loc[comparison['Quote basis'].isin(OVER_ONLY_QUOTE_BASES), 'Stat'].tolist()
            if fallback_stats:
                ui.caption(', '.join(fallback_stats) + ' uses FanDuel’s alternate / X+ offer because no main line is posted. Only the Over is used; its implied total retains the book margin. No Under price is assumed.')
            ui.dataframe(display.style.apply(comparison_style,axis=1).format(
                {**{column:'{:.2f}' for column in display_columns if column not in ['Stat','Play','Edge %','Matchup rating','Book line (Over)','Recent role status']},
                 **{column:'{:.1%}' for column in PROBABILITY_COLUMNS},'Edge %':'{:+.2f}%', 'Recent change %':'{:+.1f}%'},na_rep='—'),
                column_config={'Edge %':st.column_config.NumberColumn(PROJECTION_GAP_LABEL, help=PROJECTION_GAP_HELP)},
                hide_index=True,width='stretch')
            ui.caption('Experimental probabilities use the displayed projection and line, conditional on playing. An Over wins above the line, an Under wins below it, and a tie on a whole-number line is a push.')
            for stat in comparison.loc[comparison['Market status'].isin(['Current',SAVED,'Manual line']), 'Stat']:
                if probability_status[stat] != 'Experimental':
                    ui.caption(f"{stat} probability unavailable · {probability_status[stat]}")
            ui.caption('Matchup ratings measure opponent lift versus baseline. 1 ⬇️⬇️ poor (−10% or worse), 2 ⬇️ below average, 3 ↔️ average (within ±3%), 4 ⬆️ good, 5 ⬆️⬆️ excellent (+10% or better). The 3PM rating uses three-point attempts. Fewer turnovers or fouls rate higher. Ratings are blank when adjustments are off or data is unavailable. Book line (Over) includes the Over price.')
            ui.caption('PF = personal fouls committed. Enter a line under Personal fouls probability to see its chances.')
            unavailable = comparison.loc[comparison['Book implied total'].isna(),'Stat'].tolist()
            if unavailable:
                ui.caption('No usable current or saved line for: '+', '.join(unavailable)+'. Unavailable comparisons stay blank.')
            with ui.expander('Sportsbook prices and implied-total calculation'):
                ui.dataframe(comparison[['Stat','Book line','Over odds','Under odds','Fair over probability','Book implied total','Quote basis','Updated UTC','Saved UTC','Market status']],hide_index=True,width='stretch')
                ui.write('American odds convert to implied probabilities. Fair P(over) = raw P(over) / [raw P(over) + raw P(under)]. The implied total is the Poisson mean whose over probability matches that fair probability; integer lines account for a push. One line and its prices do not uniquely identify the real stat distribution, so this is an explicitly modeled mean, not a sportsbook-published forecast. Minutes changes update your projection; the market estimate remains tied to the book’s game and prices.')
                ui.write('For illustration only: over 2.5 threes at -150 with under +120 implies a mean above 2.5. Both prices are needed to remove margin; the over price alone is insufficient.')
                ui.download_button('Download stat and sportsbook comparison',comparison.to_csv(index=False),'player_sportsbook_comparison.csv','text/csv')
            effect_cols = [f'{stat} %' for stat in HEAT_STATS]
            ui.dataframe(adjusted[effect_cols].style.map(heat_color).format('{:+.1f}%',na_rep='—'),hide_index=True,width='stretch')
            ui.download_button('Download this projection CSV',(adjusted if adjusted_on else baseline).to_csv(index=False),'player_opponent_projection.csv','text/csv')
            with ui.expander('How matchup projections work'):
                ui.write('Steals and blocks use stronger smoothing toward an average matchup, reducing the impact of small or noisy samples while retaining archetype differences.')
                ui.write('Each archetype’s per-36 production against the selected opponent is compared with its league-wide per-36 average. Percent changes are weighted toward recent player-games and shrunk toward zero with 20 neutral samples for steals and blocks, and three for other stats. Offensive archetypes drive points, assists, offensive rebounds and shooting; defensive archetypes drive defensive rebounds, steals and blocks. Projected rebounds equal offensive plus defensive rebounds. Three-point makes use the attempts adjustment to preserve the player’s own shooting rate.')
                ui.write('Minutes use your workbook for team games 1–3, then observed season minutes per appearance from game 4. Approved game minutes take priority. Rookies and other players using estimates switch to actual rates after their first verified appearance. Historical player rates start blending after four completed team games. The starting prior is 200 minutes, or 1,000 for steals/blocks when a player logged at least 500 actual minutes last season. These priors stay intact through eight player appearances, then decrease linearly to zero at 20 appearances. Current weight is actual season minutes divided by actual minutes plus the remaining prior. Missed team games do not advance this transition. Missing actual categories retain labeled fallbacks. Career three-point accuracy keeps its 200-attempt prior and 50% career minimum.')
                ui.write('Team assists keep a 10-game prior for own rates and points-to-field-goals conversion. The opponent’s assisted-basket rate uses a 5-game prior through eight completed games, then tapers to zero prior games at 20. Team and opponent rates still combine equally. The team assist total is allocated in proportion to existing archetype-adjusted player assists, so shared defensive penalties cancel while relative archetype differences remain. No second assist multiplier is applied. PRA combines the final points, rebounds and assists.')
                ui.write('Team threes use expected FGA times a 50/50 mix of progressively blended team and opponent 3PA/FGA. Team attempts are allocated using normalized archetype-adjusted player attempt shares. Makes scale equally to preserve each player’s expected shooting percentage. Points and PRA already include the threes; no extra points are added. The player slider recalculates this preview, while game edges use the saved automatic team minutes. Changes to an external workbook must be imported and published before the app can use them.')
                ui.write('Team rebounds use both teams’ expected misses, derived from market points and conversion rates with a 10-game prior. The opponent’s allowed offensive-rebound share uses the faster 5-game prior, phased out by 20 completed games. Own rebound shares retain 10. When both rotations are complete, matchup rates and lineup rebounding each carry 50% of the split between offensive rebounds and opposing defensive rebounds. The minutes slider changes individual shares within those targets. PRA includes updated rebounds. Player matchup ratings retain the original archetype effect.')
                ui.write('These are matchup estimates, not confirmed lineups or availability. The model does not adjust for pace, injuries, starters or home court. Last season’s box scores are assigned the approved current archetypes, preserving manual overrides. Only players with matched archetype labels contribute to the matchup samples; sample counts show that coverage.')
            render_probability_tracking(ui, probability_observations, logs, 'player')

        if opponent is None:
            ui.info('Choose an opponent to view this player’s projection.')
            render_probability_tracking(ui, [], logs, 'player')
        else:
            matched_projections = projections.loc[projections.Team.isin((team, opponent))]
            if upcoming and upcoming['Opponent'] == opponent:
                blocked = blocked_matchup_message(approved_bundle, team, opponent, upcoming['GameTimeUTC'])
                if blocked:
                    ui.warning(blocked)
                    return
                matched_projections = project_for_game(team, opponent, upcoming['GameTimeUTC'])
                team_players = matched_projections[matched_projections.Team.eq(team)]
                notice = unmatched_minutes_message(approved_bundle, team, opponent, upcoming['GameTimeUTC'])
                if notice:
                    ui.warning(notice)
            # Use the same two full game rotations as the slate. A one-player
            # slider edit changes allocation within the targets, not the rotation.
            player_lineup_shares = lineup_rebound_shares(
                matched_projections, {team: opponent, opponent: team}, raw=True)
            adjusted_on = ui.toggle('Apply opponent matchup adjustments',value=True,key='opponent_adjustments')
            book_name = sportsbook_selector(ui, 'Sportsbook', key='projection_sportsbook')
            book_key = BOOKS[book_name]
            team_matchups = player_team_matchups(team, opponent, scheduled_start)
            market_event, game_lines, props, market_error = player_market_snapshot(
                team, opponent, scheduled_start, book_key, ui=ui)
            render_minutes_preview()


    @st.fragment(run_every='1h')
    def render_best_matchups_page():
        ui.subheader("🔥 Today's Best Matchup Opportunities")
        date = ui.date_input('Slate date',value=datetime.now(ZoneInfo('America/Denver')).date(),key='matchup_date')
        schedule = schedule_for_view(ui, date, 'matchup_schedule_reload')
        if schedule is None:
            return
        if schedule.empty:
            ui.info(f'No upcoming regular-season games were found for {date:%b %d, %Y}. Choose another date to preview its matchups.')
        else:
            matchup_book = sportsbook_selector(ui, 'Sportsbook for matchup projections', key='matchup_book')
            frames, uncovered = [], []
            abbreviations = {team_id: name for name, team_id in TEAM_IDS.items()}
            with ui.expander('Team projection adjustments'):
                key = get_odds_api_key()
                try:
                    events = scheduled_book_games(sportsbook_events(key), schedule) if key else []
                except (OddsFeedError, requests.RequestException, ValueError, KeyError, TypeError):
                    events = []
                if not events:
                    ui.caption('Verified game totals are unavailable; retaining matchup projections.')
                for fixture in schedule.loc[schedule.Venue.eq('home')].itertuples():
                    home, away = abbreviations[fixture.TEAM_ID], fixture.Opponent
                    start = pd.Timestamp(fixture.GameTimeUTC)
                    blocked = blocked_matchup_message(approved_bundle, away, home, start)
                    if blocked:
                        ui.warning(blocked)
                        continue
                    _, before = game_frames(away, home, start)
                    if before.empty:
                        continue
                    notice = unmatched_minutes_message(approved_bundle, away, home, start)
                    if notice:
                        uncovered.append(notice)
                    matches = [g for g in events if (g['Home'], g['Away']) == (home, away)
                               and abs(g['GameTimeUTC'] - start) <= EVENT_TIME_TOLERANCE]
                    final = before
                    if len(matches) == 1:
                        event = {**matches[0], 'commence_time': matches[0]['GameTimeUTC'].isoformat()}
                        try:
                            final = team_projection_preview(ui, before, event, BOOKS[matchup_book], key, team_rates)
                        except (OddsFeedError, requests.RequestException, ValueError, KeyError, TypeError):
                            ui.caption(f'{away} @ {home}: game team adjustments unavailable; retaining matchup projections.')
                    frames.append(volume.apply(final))
            if uncovered:
                extra = f' {len(uncovered)-1} other scheduled games are also not covered.' if len(uncovered)>1 else ''
                ui.warning(uncovered[0] + extra)
            if not frames:
                ui.info('No players with roster projections were found for the scheduled games.')
                return
            matchups = pd.concat(frames, ignore_index=True).merge(schedule, on=['TEAM_ID','Opponent'],
                                                                 how='inner', validate='many_to_one')
            if 'Team rate status' not in matchups:
                matchups['Team rate status'] = 'No verified game total'
            else:
                matchups['Team rate status'] = matchups['Team rate status'].fillna('No verified game total')
            matchups = matchups[matchups['Projected minutes'].gt(0)]
            render_matchup_rankings(ui, matchups)

    # Bounded session-local results survive refreshes. Recheck sources, prices
    # and eligibility before lookup. Futures never leave the current dashboard.
    edge_cache = st.session_state.setdefault('_ranked_game_edges', {})
    prepared = IdleEdges()
    review_cache = st.session_state.setdefault('_reviewed_game_edges', GameCalculationCache(limit=32))
    @lru_cache(maxsize=1)
    def meetings(prior):
        return opponent_history_index(logs, prior)

    def edge_alerts(game=None, games=None):
        if games is not None:
            st.session_state['edges_alert_context'] = (game, games)
        else:
            fallback = [{**g, 'id': f"{g['Away']}@{g['Home']}:{g['GameTimeUTC']}"}
                        for g in tabs_games] if tabs_day == today else []
            game, games = st.session_state.get('edges_alert_context', (None, fallback))
        render_edge_injuries(ui, game, games, roster, projections, approved_bundle)

    def review_task(combined, game, base, book, api_key, *, cached_lines=None, idle=False):
        ids = set(map(int, base.PLAYER_ID))
        matches = {i: matched_players[i] for i in ids if i in matched_players}
        espn = {str(p.ESPN_PLAYER_ID) for p in matches.values()}
        boxes = logs.loc[logs.ESPN_PLAYER_ID.astype(str).isin(espn)].copy() if not logs.empty else logs
        refs, info, stamp, passing = edge_review_inputs(
            game, roster, base, approved_bundle, boxes, matches, cached_only=idle)
        tabs = st.session_state.get('tabs_minutes_reference')
        shared = tabs is refs
        refs = game_references(refs, game)
        tabs = refs if shared else game_references(tabs, game)
        cases = source_minutes_cases(game, book, api_key, cached_lines, idle=idle)
        prior = (ROOT / 'data' / 'game_logs_2026.csv.gz').stat().st_mtime_ns

        # The time-ago caption changes every minute, independently of prices.
        def without_caption(frame):
            return frame.drop(columns='Game lines source', errors='ignore')
        cases = {name: without_caption(frame) for name, frame in cases.items()}
        version = (prior, fingerprint(boxes), fingerprint({i: probability_context[i] for i in sorted(matches)}))
        if idle:
            index = meetings(prior)
            subset = {key: rows.copy() for key, rows in index.items() if key[0] in espn}
            matches = {i: row.copy() for i, row in matches.items()}
            def history():
                return subset
        else:
            history = partial(meetings, prior)
        return partial(calculate_reviewed_edges, combined=without_caption(combined),
                       game=game.copy(), logs=boxes, matches=matches, refs=refs, info=info,
                       stamp=stamp, passing=passing, cases=cases, tabs=tabs, now=pd.Timestamp.now(tz='UTC'),
                       history=history, history_version=version)

    def reviewed_game(edges, combined, game, base, book, api_key, *, cached_lines=None):
        # Today's Plays uses a saved price with the same current review sources.
        task = review_task(combined, game, base, book, api_key, cached_lines=cached_lines)
        return task(review_cache, edges)

    def source_minutes_cases(game, book, api_key, cached_lines, *, idle):
        cases = {}
        event = {**game, 'commence_time':game['GameTimeUTC'].isoformat()}
        for mode in ('yours','tabs'):
            base, before = game_frames(game['Away'], game['Home'], game['GameTimeUTC'], mode,
                                       cached_only=idle)
            valid_teams = base.loc[base['Minutes comparison available'], 'Team'].unique()
            if len(valid_teams):
                if cached_lines is None:
                    final = team_projection_preview(ProjectionNotes(), before, event, book, api_key, team_rates)
                else:
                    final = team_projection_from_lines(ProjectionNotes(), before, event, book, team_rates, cached_lines)
                cases[mode] = final.loc[final.Team.isin(valid_teams)].copy()
        return cases

    def snapshot_inputs(combined, payload, game, book, now):
        key, quotes = edge_inputs(combined, payload, game, book, now)
        context = {int(p): probability_context[int(p)] for p in combined.get('PLAYER_ID', ())
                   if int(p) in probability_context}
        return (key, REVIEW_CONFIG['version'], fingerprint(context), now < game['GameTimeUTC']), quotes, context

    def edge_snapshot(combined, payload, game, book, now):
        key, quotes, context = snapshot_inputs(combined, payload, game, book, now)
        if key not in edge_cache:
            ready = prepared.take(key)
            if ready is None:
                result = calculate_game_edges(combined, payload, game, book, now, quotes, context)
            else:
                ranked, observations, reviews = ready
                result = ranked, observations
                review_cache.adopt(reviews)
            if len(edge_cache) >= 32:
                del edge_cache[next(iter(edge_cache))]
            edge_cache[key] = result
        return edge_cache[key]

    def prepare_remaining_games(games, selected, book, api_key):
        remaining = [g for g in games if g['id'] != selected]
        if not remaining:
            return
        # A change to the game, filters or tab replaces/removes this fragment.
        # The initial render only arms the timer. Do no work on the user's click.
        initial = True
        @st.fragment(key='prepare_saved_edges', run_every='4s')
        def idle_game():
            nonlocal initial
            if initial:
                initial = False
                return
            if (not remaining or any(not job.done() for job in prepared.jobs.values())
                    or st.session_state.get(PAGE_KEY) != LABELS[2]
                    or st.session_state.get('jae_action_job')):
                return
            game = remaining.pop(0)
            now = datetime.now(timezone.utc)
            if game['GameTimeUTC'] <= now:
                return
            try:
                saved = saved_game_inputs(game, book, api_key, SPORTSBOOK_REFRESH_SECONDS)
                if not saved:
                    return
                payload, lines = saved
                base, before = game_frames(game['Away'], game['Home'], game['GameTimeUTC'], cached_only=True)
                if before.empty:
                    return
                event = {**game, 'commence_time': game['GameTimeUTC'].isoformat()}
                combined = team_projection_from_lines(ProjectionNotes(), before, event, book, team_rates, lines)
                key, quotes, context = snapshot_inputs(combined, payload, game, book, now)
                if key in edge_cache or key in prepared.jobs:
                    return
                if any(q['Market status'].eq('Current').any() for q in quotes.values()):
                    return
                try:
                    review = review_task(combined, game, base, book, api_key, cached_lines=lines, idle=True)
                except (ValueError, KeyError, TypeError, IndexError, OSError, AttributeError):
                    review = None
                calculate = partial(calculate_game_edges, combined.copy(), payload, game.copy(),
                                    book, now, quotes, context, yield_to_dashboard)
                prepared.submit(key, prepare_saved_game, calculate, review)
            except (OddsFeedError, ValueError, KeyError, TypeError, IndexError, OSError, AttributeError):
                # Unavailable games still go through the normal checks on demand.
                return
        idle_game()

    def render_robust_slate(games, book_name, api_key, day, direction, stats, search, show_recent,
                            *, refresh_id, refresh_target):
        """Review every verified upcoming event; keep per-event quotes and save IDs."""
        reviews, projections_by_game, observations, coverage = [], [], [], []
        saved_prop_games, saved_total_games = 0, 0
        progress = ui.progress(0., text='Checking the full slate…')
        for index, game in enumerate(games):
            label = f"{game['Away']} @ {game['Home']}"
            progress.progress(index / len(games), text=f'Checking {label} · {index + 1} of {len(games)} games')
            row = {'Game': label, 'Lines': '', 'Spread/total': '', 'Eligible plays': 0, 'More robust': 0,
                   'Minutes unchecked': 0, 'Role unchecked': 0, 'Injury unchecked': 0, 'Status': 'Checked'}
            blocked = blocked_matchup_message(approved_bundle, game['Away'], game['Home'], game['GameTimeUTC'])
            if blocked:
                row['Status'] = blocked
                coverage.append(row)
                continue
            try:
                base, combined = game_frames(game['Away'], game['Home'], game['GameTimeUTC'])
                payload = sportsbook_props(game['id'], BOOKS[book_name], api_key)
                row['Lines'] = source_notice(payload)
                saved_prop_games += int(uses_saved_lines(payload))
                if not combined.empty:
                    event = {**game, 'commence_time': game['GameTimeUTC'].isoformat()}
                    combined = team_projection_preview(ProjectionNotes(), combined, event, BOOKS[book_name], api_key, team_rates)
                if not combined.empty and 'Game lines source' in combined:
                    row['Spread/total'] = combined['Game lines source'].iloc[0]
                if 'Saved game lines' in combined and combined['Saved game lines'].any():
                    saved_total_games += 1
                if game['id'] == refresh_id:
                    render_edge_price_status(refresh_target, payload, book_name, combined)
                edges, captured = edge_snapshot(combined, payload, game, BOOKS[book_name], datetime.now(timezone.utc))
                # Count all qualifying categories/directions, independent of display filters.
                edges, _ = filter_game_edges(edges, True, 'Both', EDGE_STATS, '')
                observations.extend(captured)
                if edges.empty:
                    row['Status'] = 'No eligible current or saved quotes / projections'
                else:
                    try:
                        reviewed = reviewed_game(edges, combined, game, base, BOOKS[book_name], api_key)
                    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
                        reviewed = unavailable_review(edges)
                    row['Eligible plays'] = len(reviewed)
                    row['More robust'] = int(reviewed['Robust play'].sum())
                    for check in ('Minutes', 'Role', 'Injury'):
                        row[check + ' unchecked'] = int(reviewed[check + ' flag'].eq('Unchecked').sum())
                    if show_recent and row['More robust']:
                        recent = recent_role_comparison(combined, roster, players, logs, SEASON, matched_players=matched_players)
                        reviewed = add_recent_columns(reviewed, recent)
                    reviews.append(reviewed.assign(**{'Event ID': game['id'], 'Game': label}))
                    projections_by_game.append(combined.assign(**{'Event ID': game['id']}))
            except (OddsFeedError, requests.RequestException, ValueError, KeyError, TypeError, IndexError):
                row['Status'] = 'Unavailable — refresh to retry'
            coverage.append(row)
        progress.empty()
        ui.subheader(f'More robust plays — all games · {book_name}')
        render_tabs_minutes_status(games, 'edges_slate_tabs_status')
        review = pd.concat(reviews, ignore_index=True) if reviews else pd.DataFrame()
        total = sum(row['More robust'] for row in coverage)
        eligible = sum(row['Eligible plays'] for row in coverage)
        unavailable = [row['Game'] for row in coverage if row['Status'] != 'Checked']
        ui.success(f'{total} more robust plays across {len(games)} upcoming games · {eligible} eligible plays checked')
        ui.caption('Full-slate count before player, stat and direction filters. Missing inputs never count as passes.')
        if saved_prop_games or saved_total_games:
            ui.caption(f'Saved prices in use: props in {saved_prop_games} games · spread/total in {saved_total_games} games. Current availability is unconfirmed. Per-game timestamps are in Slate coverage and review details below.')
        if unavailable:
            ui.warning('No verified qualifying results from: ' + ', '.join(unavailable) + '. See slate coverage below; these games are not assumed to have passed.')
        if not review.empty:
            ui.caption(tabs_projection_coverage(review))
            pending = review[['Minutes flag', 'Role flag', 'Injury flag']].eq('Unchecked').any(axis=1) | review.get('Tabs projection flag', pd.Series('Unavailable', index=review.index)).eq('Unavailable')
            if pending.any():
                ui.info(f'{int(pending.sum())} plays still have an unfinished check. Missing or stale comparison data can keep plays out of this list.')
            robust = filter_review(review, 'More robust plays')
            shown, _ = filter_game_edges(robust, True, direction, stats, search)
            if shown.empty:
                ui.info('No more robust plays match your filters.' if total else
                        'No plays currently pass every robustness check across the slate.')
            else:
                ui.caption(f'Showing {len(shown)} of {total} more robust plays. Players are grouped by their best EV across all games.')
                shown['Book line (Over)'] = [over_line_label(line, price) for line, price in zip(shown['Book line'], shown['Over odds'])]
                columns = ['Rank', 'Player', 'Team', 'Game', 'Stat', 'Play', 'EV %', 'Edge %', 'Projected',
                           'Book line (Over)', 'Under odds', 'Market status', 'Projected minutes', 'Good-to minutes',
                           'Matchup rating', 'Review flags', 'Reference minutes', 'Minutes cushion',
                           'Book implied total', 'Over odds', *PROBABILITY_COLUMNS]
                if show_recent:
                    columns[columns.index('Projected') + 1:columns.index('Projected') + 1] = RECENT_COLUMNS
                    ui.caption(RECENT_CAPTION)
                render_ranked_edges(ui, shown, columns, roster, current_effects, None, book_name, day,
                                    pd.concat(projections_by_game, ignore_index=True), {g['id']: g for g in games})
        with ui.expander('Slate coverage and review details'):
            ui.dataframe(pd.DataFrame(coverage), hide_index=True, width='stretch')
            ui.caption('Unchecked counts can overlap. More robust uses the same minutes, role, injury and >5% stress-test requirements as the individual-game view. Projections and probabilities are unchanged.')
            ui.caption('History badges are a separate informational check of recent results against today’s line. They do not change the More robust filter.')
            if not review.empty:
                ui.download_button('Download full-slate review', review.to_csv(index=False),
                                   f'slate-review-{day}.csv', 'text/csv', key='edge_review_slate_download')
        return observations

    @st.fragment(run_every='1h')
    def render_edges_page():
        probability_observations = []
        title, refresh_target, refresh_button = ui.columns([12, 13, 10], vertical_alignment='center')
        refresh_target = refresh_target.container(gap=None)
        title.subheader('💰 Sportsbook Edges')
        # All plays stays game-scoped; only the opt-in robust view loads the slate.
        try:
            edge_key = get_odds_api_key()
            if not edge_key:
                raise OddsFeedError('Sportsbook feed access is not configured.')
            edge_events = sportsbook_events(edge_key)
            now = datetime.now(timezone.utc)
            future_dates = []
            for item in edge_events:
                try:
                    start = pd.Timestamp(item['commence_time'])
                    if start.tzinfo is not None and start > pd.Timestamp(now):
                        future_dates.append(start.tz_convert('America/Denver').date())
                except (KeyError,ValueError,TypeError):
                    continue
            date_col, book_col, direction_col = ui.columns(3)
            with date_col:
                edge_date = ui.date_input('Game date',value=min(future_dates) if future_dates else datetime.now(ZoneInfo('America/Denver')).date(),key='edges_date')
            with book_col:
                edge_book_name = sportsbook_selector(ui, 'Sportsbook for edges', key='edges_book')
            with direction_col:
                edge_direction = ui.selectbox('Edge direction',['Both','Over','Under'],key='edges_direction')
            player_search = ui.text_input(
                'Filter by player',key='edges_player_search',placeholder='Type a player’s name…',
                help='Search any part of a name, then press Enter. More robust plays searches all games; other views search the selected game. Your stat and edge filters still apply.')
            ui.write('Stats to show')
            select_col,clear_col,_ = ui.columns([1,1,6])
            with select_col:
                ui.button('Select all',key='edges_select_all',on_click=set_edge_stats,args=(True,))
            with clear_col:
                ui.button('Clear all',key='edges_clear_all',on_click=set_edge_stats,args=(False,))
            selected_stats = []
            for stat_col,stat in zip(ui.columns(len(EDGE_STATS)),EDGE_STATS):
                with stat_col:
                    if ui.checkbox(stat,value=True,key=f'edges_stat_{stat}'):
                        selected_stats.append(stat)
            plays_only = ui.checkbox('Only show positive-EV plays',value=True,key='edges_plays_only')
            review_view = ui.pills('Play review',REVIEW_VIEWS,default='All plays',selection_mode='single',key='edges_review_view') or 'All plays'
            if review_view == 'Waiting on news':
                render_watch_ledger(edge_date, saved_cards)
                ui.caption('Automatic injury flags for the selected game appear below. Your watchlist covers every game.')
            with ui.expander('Display options & flag guide', expanded=False):
                ui.caption('Prices refresh hourly while the app is open. Refresh sportsbook edges checks only the game and sportsbook shown at the top. Game projection details shows the quote times.')
                ui.caption('Positive EV qualifies a play. We compare both quoted sides and rank players by their highest expected return per $100 risked. Pushes return the stake. Projection gap is under Show extra columns. More robust plays retains the minutes, role, injury and Tabs checks across all games. Steals and blocks Unders still require −160 or better.')
                ui.caption('🔴 Negative EV: the modeled win/loss probabilities and quoted price imply a negative expected return. Excluded by the positive-EV filter; visible when showing all plays.')
                ui.caption('🟠 Minutes risk: negative EV or zero minutes with your rotation or TabsNBA’s · Gray Minutes unverified: rotation or pricing data is incomplete · 🔵 Q: availability could hurt this bet. Click a badge for details. More robust requires more than 5% projection gap under both sources and the role checks.')
                ui.caption('🟢 ROLE + supports the bet · 🟣 ROLE works against it · Gray ROLE? means the check is incomplete. ROLE + requires a favorable trend of at least 10% (20% for rebounds) and an improved estimate for that side at the same minutes.')
                ui.caption('Blowout risk · Overs with 30+ minutes and a 10+ point spread. Forecast volatility · past minutes errors have a standard deviation of 5+ minutes. Both are informational and leave EV, rankings and More robust unchanged.')
                forecast_history = forecast_index(st.session_state.get('nba_minutes_link', {}).get('forecast_review'), edge_date)
                if any(forecast_history.values()):
                    ui.caption(f'Forecast history · {sum(x is not None for x in forecast_history.values())} players with at least 5 matched forecasts in their last 10 appearances.')
                else:
                    ui.caption('Volatility flags are unavailable until the private NBA minutes connection supplies recent forecast history.')
                ui.caption('🟢 History +: recent results support the pick · 🔴 History −: recent results oppose it. Informational only; projections and filters are unchanged.')
                ui.caption('🟢 Tabs agrees: more than 5% projection gap on our side · 🟡 Tabs disagrees: more than 5% against · Gray Tabs neutral: within ±5%. Tabs checks use the price-adjusted market projection. More robust requires green plus the existing checks. Missing data shows no Tabs flag; our projections and rankings stay unchanged.')
                if ui.button('Refresh review checks', key='edges_review_refresh',
                             on_click=review_backup_feed(SEASON).invalidate,
                             help='Recheck the passing backup and read completed minutes updates. Your model projections stay unchanged.'):
                    prepared.jobs.clear()
                    review_cache.clear()
                    rotation_plan_cache.clear()
                show_recent = ui.toggle('Show recent-role comparison', value=False, key='edges_recent_role',
                                        help='Compare recent shot volume and assists beside the current model. Current projections and EV rankings stay unchanged.')
                edge_schedule = schedule_for_view(ui, edge_date, 'edges_schedule_reload')
                ui.caption('Minutes use your rotation + TabsNBA when a fresh full rotation is available. Manage TabsNBA in Data & connections at the bottom of the page.')
            if edge_schedule is None:
                return
            games = scheduled_book_games(edge_events,edge_schedule,now=now)
            st.session_state['edges_minutes_source'] = 'TabsNBA'
            def refresh_game(game):
                book = BOOKS[edge_book_name]
                key = f"edges_sportsbook_refresh_{book}_{game['id']}"
                with refresh_button:
                    if render_sportsbook_refresh(ui, game, book, edge_key, key, prominent=True):
                        load_play_frames.cache_clear()
                        load_play_preview.cache_clear()
            if not games:
                ui.info('No upcoming regular-season games with a verified sportsbook event were found for this date. Choose another date. Lines are never substituted from a different game.')
            elif review_view == 'More robust plays':
                by_id = {g['id']:g for g in games}
                selected = st.session_state.get('edges_last_game')
                game_id = refresh_target.selectbox('Game to refresh', list(by_id),
                    index=list(by_id).index(selected) if selected in by_id else 0,
                    format_func=lambda i: f"{by_id[i]['Away']} @ {by_id[i]['Home']} · {edge_book_name}",
                    key='edges_refresh_game', label_visibility='collapsed')
                st.session_state['edges_last_game'] = game_id
                refresh_game(by_id[game_id])
                edge_alerts(None, games)
                probability_observations = render_robust_slate(games, edge_book_name, edge_key, edge_date,
                    edge_direction, selected_stats, player_search, show_recent,
                    refresh_id=game_id, refresh_target=refresh_target)
            else:
                by_id = {game['id']:game for game in games}
                labels = {game['id']:f"{game['Away']} @ {game['Home']} · {game['GameTimeUTC'].tz_convert('America/Denver'):%I:%M %p %Z}" for game in games}
                if st.session_state.get('edges_game') not in by_id:
                    last = st.session_state.get('edges_last_game')
                    st.session_state['edges_game'] = last if last in by_id else games[0]['id']
                game_id = ui.pills('Choose a game',list(by_id),format_func=lambda value:labels[value],selection_mode='single',key='edges_game')
                edge_alerts(by_id.get(game_id), games)
                if game_id is None:
                    ui.info('Select a game to see its top edges.')
                else:
                    game = by_id[game_id]
                    # Streamlit cleans up the pills while the slate view is open.
                    # Remember the last explicit target separately across views.
                    st.session_state['edges_last_game'] = game_id
                    blocked = blocked_matchup_message(approved_bundle, game['Away'], game['Home'], game['GameTimeUTC'])
                    if blocked:
                        ui.warning(blocked)
                        return
                    refresh_target.markdown(f"**{game['Away']} @ {game['Home']}** · {edge_book_name}")
                    refresh_game(game)
                    game_projections, combined = game_frames(game['Away'], game['Home'], game['GameTimeUTC'])
                    notice = unmatched_minutes_message(approved_bundle, game['Away'], game['Home'], game['GameTimeUTC'])
                    if notice:
                        ui.warning(notice)
                    payload = sportsbook_props(game_id,BOOKS[edge_book_name],edge_key)
                    with ui.expander('Game projection details', expanded=False):
                        render_source(ui, payload, edge_book_name)
                        ui.caption('Paired prices where available. X+ marks an Over-only fallback. Saved and Over-only quotes are excluded from live probability tracking. Projection gap compares averages and does not measure win probability or expected return.')
                        ui.caption(game_minutes_caption(game_projections, [game['Away'], game['Home']]))
                        ui.dataframe(game_projections[['Player','Team','Your minutes','Tabs minutes','Tabs minutes basis','Projected minutes','Minutes blend status']],
                                     hide_index=True,width='stretch')
                        if not combined.empty:
                            market_event = {**game,'commence_time':game['GameTimeUTC'].isoformat()}
                            combined = team_projection_preview(ui,combined,market_event,BOOKS[edge_book_name],edge_key,team_rates)
                    render_edge_price_status(refresh_target, payload, edge_book_name, combined)
                    ranked, probability_observations = edge_snapshot(combined, payload, game, BOOKS[edge_book_name], datetime.now(timezone.utc))
                    ranked, total_edges = filter_game_edges(ranked, plays_only, edge_direction, selected_stats, player_search)
                    reviewed = ranked
                    if not ranked.empty:
                        try:
                            reviewed = reviewed_game(ranked, combined, game, game_projections, BOOKS[edge_book_name], edge_key)
                        except (requests.RequestException,ValueError,KeyError,TypeError,IndexError):
                            reviewed = unavailable_review(ranked)
                        ranked = filter_review(reviewed,review_view)
                    ui.subheader(f"{game['Away']} @ {game['Home']} — {edge_book_name}")
                    render_tabs_minutes_status([game], 'edges_game_tabs_status')
                    if not reviewed.empty:
                        ui.caption(tabs_projection_coverage(reviewed))
                    if not selected_stats:
                        ui.info('Check at least one stat category to show edges.')
                    elif ranked.empty:
                        if not reviewed.empty:
                            ui.info('No plays pass this review filter. Choose All plays to inspect the flags and unchecked inputs.')
                        elif player_search.strip():
                            ui.info('No eligible edges match this player search in the selected game. Check the name, clear the search, or turn off the positive-EV filter.')
                        else:
                            ui.info('No eligible edges meet these filters. Props may not be posted yet, quotes may be stale, or projections may lack matchup history. Try another game/book or turn off the positive-EV filter.')
                    else:
                        ui.success(f'Showing {len(ranked)} of {total_edges} eligible player-stat edges · {int(reviewed["Robust play"].sum())} pass all robustness checks')
                        ranked['Book line (Over)'] = [over_line_label(line,price) for line,price in zip(ranked['Book line'],ranked['Over odds'])]
                        display_columns = ['Rank','Player','Stat','Play','EV %','Edge %','Projected','Book line (Over)','Under odds','Market status','Projected minutes','Good-to minutes','Matchup rating','Review flags','Reference minutes','Minutes cushion','Book implied total','Over odds', *PROBABILITY_COLUMNS]
                        ui.caption('Players ordered by their best EV within each team. Each player’s plays stay together, highest EV first. Click a flag or matchup rating for details.')
                        if show_recent:
                            recent = recent_role_comparison(combined, roster, players, logs, SEASON, matched_players=matched_players)
                            ranked = add_recent_columns(ranked, recent)
                            after_projection = display_columns.index('Projected') + 1
                            display_columns[after_projection:after_projection] = RECENT_COLUMNS
                            ui.caption(RECENT_CAPTION)
                        render_ranked_edges(ui, ranked, display_columns, roster, current_effects, game,
                                            edge_book_name, edge_date, combined)
                    with ui.expander('Review assumptions and scenario comparisons'):
                        ui.write('Activated IN / OUT teams use your exact approved rotation. Other teams use a 50/50 average of your complete rotation and fresh TabsNBA minutes. Healthy zeroes are averaged and explicit Tabs OUT statuses stay at zero. An omitted player counts as zero only in a fresh, fully matched 240-minute browser rotation. Active allocations are adjusted to keep 240 minutes. Good-to min changes only this player’s minutes in half-minute steps at the displayed price. It stops at the last positive EV before break-even or a loss. Minutes risk checks each full rotation separately and warns if either gives negative EV or zero minutes. Missing or stale Tabs data retains your minutes and stays unchecked. Your saved rotation is never overwritten.')
                        ui.write('Role: compare up to 5 recent appearances with up to 10 preceding appearances, holding shooting conversion and minutes fixed. Points use shot/free-throw volume; threes use attempts; assists use verified potential assists and passes made. At least 3 recent and 5 preceding games are required. Rebounds compare the last 5 appearances with the preceding 5–10, using rebounds per minute; a 20% decline flags Overs and a 20% increase flags Unders. The rebound comparison uses the recent rate at your projected minutes, without changing the main model. Steal and block role checks remain unchecked. Other role scenarios retain team targets and normalized archetype effects.')
                        ui.write('Q flags: a key questionable or doubtful teammate flags Unders. For Overs, it flags when that teammate is excluded (0 minutes) or their rotation minutes are unknown; positive projected minutes count as already included. The player’s own questionable/doubtful status, opponent uncertainty and Out players still assigned minutes flag both directions. The game banner keeps all key unresolved players visible, including those that do not flag a particular bet. This is a screening rule, not an estimated injury boost.')
                        ui.write('More robust: the main pick must have positive EV and pass the minutes risk check. The blended projection, each source rotation, recent-role projection and both source-plus-role scenarios must each retain more than 5% directional projection gap. Both teams need complete injury reports no older than 30 minutes and no adverse availability warning. A fresh Tabs stat projection must also clear more than 5% projection gap on our side against the price-adjusted market projection; neutral, opposing and missing comparisons do not qualify. Missing branches are not guessed. These are sensitivity checks, not a backtested selection rule.')
                        ui.write('History: up to 5 recent meetings from this season and last season, playing for the player’s current team with at least 10 minutes. Both colors require at least 3 meetings. Green means 75% or more support today’s recommended side and the average also supports it; red uses the same rule in the opposite direction. Pushes count in the sample but support neither side. Sparse or missing history creates no flag. Compact popups show MM/DD/YY, abbreviated stats and minutes; O/U/P mean over/under/push against today’s line. This informational check does not change projections, ratings, rankings or the More robust filter.')
                        if not reviewed.empty:
                            detail_cols=['Player','Team','Stat','Play','Review group','Projected','Projected minutes','Reference minutes','Minutes difference','Reference source','Minutes test projection','Minutes test edge %','Recent test projection','Recent test edge %','Rebound trend %','Combined test projection','Combined test edge %','Minutes detail','Role detail','Injury detail','Review detail']
                            detail_cols += [c for c in ['Your minutes EV %','Tabs minutes EV %','Minutes test EV %'] if c in reviewed]
                            detail_cols += [c for c in ['History flag','History games','History detail','History technical'] if c in reviewed]
                            detail_cols += [c for c in ['Tabs projection flag','Tabs stat projection','Tabs edge %','Tabs projection detail','Tabs projection technical'] if c in reviewed]
                            ui.dataframe(reviewed[detail_cols],hide_index=True,width='stretch')
                            ui.download_button('Download review snapshot',reviewed.to_csv(index=False),file_name=f'edge-review-{edge_date}-{game["Away"]}-{game["Home"]}.csv',mime='text/csv',key='edge_review_download')
                    with ui.expander('Game projection coverage'):
                        if not combined.empty:
                            ui.dataframe(combined[['Player','Team','Opponent','Projected minutes','Minutes source','Off samples','Def samples','Stat baseline','Matchup data','Status','Matchup status']],hide_index=True,width='stretch')
                        ui.caption('Players with zero/unavailable minutes, incomplete statistical profiles, or missing archetype matchup history do not enter the rankings. Manual minutes on Player vs Opponent affect that preview only.')
                    prepare_remaining_games(games, game_id, BOOKS[edge_book_name], edge_key)
        except OddsFeedError as exc:
            ui.info(str(exc))
        except (requests.RequestException,ValueError,KeyError,TypeError):
            ui.warning('Game edge rankings are temporarily unavailable. Refresh live data to retry.')
        render_probability_tracking(ui, probability_observations, logs, 'edges')

    def conditional_frames(case, linked, schedule, book_name):
        """Independent paired preview. No approvals, picks or team snapshots are written."""
        from conditional_rotations import scenario_roles, scenario_roster
        day = case.tip.tz_convert(roles.EAST).date()
        current = scenario_roster(case, game_roster_on(day), linked=linked)
        a, h = case.game['Away'], case.game['Home']
        rules = [r for r in role_state['rules'] if r['team'] in (a,h)]
        report = edge_injury_report() if rules else None
        now = pd.Timestamp.now(tz='UTC')
        frames = {}
        for side in ('IN', 'OUT'):
            minutes = {p['player_id']:p['minutes'] for rows in case.rotation(side).values() for p in rows}
            base = project_exact_minutes(current.copy(), minutes)
            base['Minutes source'] = 'Conditional ' + side
            changes = scenario_roles(case, side, rules, current, base,
                role_history(day) if rules else {}, assist_samples, report, now)
            labeled, effective = roles.apply_roles(base, current, changes)
            opponents = base.Team.map({a:h, h:a})
            before = apply_matchup(labeled.assign(Opponent=opponents), effective, teams, prior_effects, current_effects)
            before = assignments.attach(before, approved_bundle, a, h, case.tip)
            before = volume.attach(before, volume_inputs(day))
            frames[side] = base, before, volume.apply(before)
        # Match exactly once. Both alternatives use the same line or both stay uncalibrated.
        api_key = get_odds_api_key()
        if api_key and book_name in BOOKS:
            try:
                events = scheduled_book_games(sportsbook_events(api_key), schedule)
                matched = [e for e in events if (e['Home'],e['Away']) == (h,a)
                           and abs(e['GameTimeUTC'] - case.game['GameTimeUTC']) <= EVENT_TIME_TOLERANCE]
                if len(matched) == 1:
                    event = {**matched[0], 'commence_time':matched[0]['GameTimeUTC'].isoformat()}
                    book = BOOKS[book_name]
                    lines = load_team_game_lines(event, book, api_key)
                    targets = market_targets(lines, event, book, allow_saved=True)
                    adjusted = {side:(base, before, calculate_team_adjustments(
                        ProjectionNotes(), before.copy(), targets, event, team_rates))
                        for side,(base,before,_) in frames.items()}
                    if all('Market team total' in f and f['Market team total'].notna().all()
                           for _,_,f in adjusted.values()):
                        basis = ('Saved ' if uses_saved_lines(lines) else '') + book_name
                        return adjusted, basis + ' team targets held constant for both scenarios.'
            except (OddsFeedError, requests.RequestException, ValueError, TypeError, KeyError, AttributeError):
                pass
        return frames, 'No matching team targets. Both scenarios use matchup projections before market adjustments.'

    @st.fragment(run_every='1h')
    def render_team_page():
        render_team_projections(ui, team_rates, game_frames, approved_bundle,
                                {'rates': defensive_trial_rates, 'logs': logs}, conditional=conditional_frames)

    # Only monitor teams with saved approvals. Rebuild the visible page if a
    # relevant status changes or the report expires while it is already open.
    if role_state['rules'] and approved_bundle:
        watched = {r['team'] for r in role_state['rules']}
        def role_signal():
            report = edge_injury_report()
            if not roles.fresh(report, pd.Timestamp.now(tz='UTC')):
                return {}
            return {k:v for k,v in report[2].items() if k[2] in watched}
        initial_signal = role_signal()

        @st.fragment(run_every='30s')
        def monitor_roles():
            if role_signal() != initial_signal:
                st.rerun()
        monitor_roles()

    @st.fragment(run_every='30s')
    def render_roles_page():
        games = []
        schedule = None
        bundle_games = (approved_bundle or {}).get('games', [])
        today_et = pd.Timestamp.now(tz=roles.EAST).date()
        days = sorted({pd.Timestamp(g['game_date']).date() for g in bundle_games
                       if g['game_date'] >= today_et.isoformat()})
        day = today_et
        if days:
            day = (ui.selectbox('Approved slate', days, format_func=lambda d:f'{d:%a, %b %d}',
                                key='role_review_day') if len(days)>1 else days[0])
            try:
                schedule = today_schedule(SEASON, day)
            except FEED_ERRORS:
                ui.warning('Schedule unavailable. Refresh live data to retry.')
            if schedule is not None and not schedule.empty:
                codes = {v:k for k,v in TEAM_IDS.items()}
                for row in schedule.loc[schedule.Venue.eq('home')].itertuples():
                    game = roles.fixture(approved_bundle, row.Opponent, codes[row.TEAM_ID], row.GameTimeUTC)
                    if game and game['Away'] == row.Opponent:
                        games.append(game)

        report = edge_injury_report() if games else None

        def preview(game, team, selection):
            a,h,start = game['Away'],game['Home'],game['GameTimeUTC']
            current = game_roster_on(day)
            same_team = set(current.loc[current.TEAM_ABBREVIATION.eq(team),'PLAYER_ID'])
            other = {p:r for p,r in approved_roles(a,h,start).items() if p not in same_team}
            pair = [game_frames(a,h,start,preview=changes)[1] for changes in (other,{**other,**selection})]
            basis = 'Matchup projections before team targets'
            api_key = get_odds_api_key()
            book_name = st.session_state.get('edges_book', 'FanDuel')
            if api_key and book_name in BOOKS:
                try:
                    events = scheduled_book_games(sportsbook_events(api_key), schedule)
                    matched = [e for e in events if (e['Home'], e['Away']) == (h, a)
                               and abs(e['GameTimeUTC'] - start) <= EVENT_TIME_TOLERANCE]
                    if len(matched)==1:
                        event = {**matched[0], 'commence_time':matched[0]['GameTimeUTC'].isoformat()}
                        book = BOOKS[book_name]
                        lines = load_team_game_lines(event, book, api_key)
                        adjusted = [team_projection_from_lines(ProjectionNotes(), f, event, book, team_rates, lines) for f in pair]
                        if all('Market team total' in f and f['Market team total'].notna().any() for f in adjusted):
                            pair = adjusted
                            basis = f'{book_name} team targets'
                except (OddsFeedError, requests.RequestException, ValueError, TypeError, KeyError):
                    pass
            return volume.apply(pair[0]).set_index('PLAYER_ID'), volume.apply(pair[1]).set_index('PLAYER_ID'), basis
        render_roles(ui, role_state, game_roster_on(day), games, role_reviews, preview,
                     report, injury_report_feed().invalidate,
                     lineup_summary=lambda: show_starters(ui, games, approved_bundle, lineup_matches,
                                                          pd.Timestamp.now(tz='UTC')))

    loading.empty()
    with pages_panel:
        @lru_cache(maxsize=48)
        def load_play_frames(event, day, game, book, minute):
            query = dict(event=event, day=day, game=game, book=book)
            return preview_frames(query, get_odds_api_key(), lambda day: today_schedule(SEASON,day),
                game_frames, lambda before,event,book,lines: team_projection_from_lines(
                    ProjectionNotes(),before,event,book,team_rates,lines), now=pd.Timestamp.now(tz='UTC'))
        card_cache = GameCalculationCache()
        @lru_cache(maxsize=48)
        def load_play_preview(event, day, game, book, minute):
            frames = load_play_frames(event, day, game, book, minute)
            if not frames:
                return {}
            starters = starting_fives(frames['game'], approved_bundle, lineup_matches)
            # Still validate the schedule and update underlying projections each
            # minute. The relative price age caption is never shown on a card.
            final = frames['final'].drop(columns=['Game lines source'], errors='ignore')
            inputs = (event, day, game, book, 'Game lines source' in frames['final'], final, starters)
            return card_cache.get(inputs, pd.Timestamp.now(tz='UTC'),
                lambda: preview_cards(event, frames, starters=lambda _: starters))
        def recheck_plays(picks):
            now = pd.Timestamp.now(tz='UTC')
            return recheck_saved_plays(picks, lambda *args: load_play_frames(*args, int(now.timestamp() // 60)),
                reviewed_game, get_odds_api_key(), st.session_state.get('nba_minutes_link', {}).get('forecast_review'),
                probability_context, now)
        def saved_cards(key):
            minute = int(pd.Timestamp.now(tz='UTC').timestamp() // 60)
            return preview_batch(st.session_state.get(key + '_matchups'),
                                 lambda q: load_play_preview(**q, minute=minute))
        monitor_watches(tabs_games, game_roster_on, edge_injury_report, saved_cards)
        render_projection_pages(ui, roster, [
            render_player_page, render_best_matchups_page, render_edges_page,
            # Leave the component, callbacks and delivery polling mounted on
            # hidden tabs. Only its visible player hovers need projection cards.
            lambda: render_shortlist(ui, saved_cards if st.session_state.get(PAGE_KEY) == LABELS[3] else None,
                                     recheck_plays), render_team_page,
            lambda: render_archetypes_page(ui, roster), render_roles_page, opinions_page,
        ], background_edges=edge_alerts)
