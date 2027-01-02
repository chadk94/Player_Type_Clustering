"""On-demand, game-level lookup for saved plays. Never submit a pick or fetch new odds."""
from collections import defaultdict
from datetime import date
from math import isfinite
import re

import pandas as pd
import requests
import threes_volume as volume

from edge_minutes_flags import forecast_index, minute_context, minutes_badges
from edge_rating_table import player_projection_cards, review_badges, warning_snapshot
from edge_review import SCENARIO_STATS
from import_minutes import TEAM_IDS
from live_projections import name_key
from prop_distributions import prop_quote
from saved_sportsbook_lines import SAVED, cached_feed
from sportsbook_edges import scheduled_book_games
from sportsbook_lines import BOOKS, OddsFeedError, game_quotes, projection_markets


def preview_frames(query, api_key, schedule_on, project, adjust, *, now):
    day = date.fromisoformat(query['day'])
    event_id, book = query['event'], BOOKS[query['book']]
    if (not re.fullmatch('[a-zA-Z0-9_-]{1,120}', event_id)
            or not 0 <= (day - now.tz_convert('America/Denver').date()).days <= 2):
        return {}
    params = dict(bookmakers=book, markets='spreads,totals', oddsFormat='american')
    # Use the same game/book order as Sportsbook Edges, with no new paid reads.
    path = f'/events/{event_id}/odds'
    lines = cached_feed(path, api_key, max_age_seconds=3600, **params) if api_key else None
    if api_key and lines is None:
        slate = cached_feed('/odds', api_key, **params) or []
        lines = next((e for e in slate if e['id'] == event_id), None)
    if api_key and lines is None:
        lines = cached_feed(path, api_key, **params)
    events = [lines] if lines else (api_key and cached_feed('/events', api_key)) or []
    schedule = schedule_on(day)
    games = scheduled_book_games(events, schedule, now=now)
    game = next((g for g in games if g['id'] == event_id and
                 f"{g['Away']} @ {g['Home']}" == query['game'] and
                 g['GameTimeUTC'].tz_convert('America/Denver').date() == day), None)
    # A cold dashboard can have no saved odds yet. Only use an unambiguous,
    # still-scheduled matchup, with no prices or totals borrowed from another event.
    # A saved event list can belong entirely to yesterday. Don't let an
    # unrelated slate suppress today's matchup-only view.
    if game is None and not lines and not schedule.empty and not any(
            e['id']==event_id for e in events) and not any(
            f"{g['Away']} @ {g['Home']}" == query['game'] for g in games):
        away, home = query['game'].split(' @ ')
        if away not in TEAM_IDS or home not in TEAM_IDS or away == home:
            return {}
        starts = [pd.Timestamp(r.GameTimeUTC) for r in schedule.itertuples()
                  if r.TEAM_ID == TEAM_IDS[home] and r.Opponent == away and r.Venue == 'home'
                  and str(r.GameStatus).strip().lower() == 'scheduled']
        if (len(starts) == 1 and starts[0].tzinfo and starts[0] > now
                and starts[0].tz_convert('America/Denver').date() == day):
            game = dict(Away=away, Home=home, GameTimeUTC=starts[0])
    if game is None:
        return {}
    base, before = project(game['Away'], game['Home'], game['GameTimeUTC'])
    event = {**game, 'commence_time': game['GameTimeUTC'].isoformat()}
    final = before
    if lines:
        try:
            final = adjust(before, event, book, lines)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, OddsFeedError):
            # A missing spread or team rate cannot erase the player projection.
            final = before
    return dict(game=game, base=base, final=volume.apply(final), lines=lines or {})


def preview_game(query, api_key, schedule_on, project, adjust, *, now, starters=None):
    frames = preview_frames(query, api_key, schedule_on, project, adjust, now=now)
    return preview_cards(query['event'], frames, starters)


def preview_cards(event_id, frames, starters=None):
    if not frames:
        return {}
    game, final = frames['game'], frames['final']
    groups = starters(game) if starters else {}
    cards = {}
    unique = final[~final['PLAYER_ID'].duplicated(keep=False)]
    for identity, card in player_projection_cards(unique).items():
        if len(identity)==4 and identity[0]!=event_id:
            continue
        pid, team, opp = identity[-3:]
        if {team,opp} != {game['Away'],game['Home']}:
            continue
        card.pop('minutesDetail', None)
        if team in groups:
            source, ids = groups[team]
            card['lineup'] = ('Starter' if pid in ids else 'Bench') + ' · ' + source
        card['basis'] = 'Current projection' if 'Game lines source' in final else 'Matchup only · no team totals'
        cards[str(int(pid))] = card
    return cards


def preview_batch(queries, fetch):
    """Return only game projections. Never echo pick, watch or connection fields."""
    if not isinstance(queries, list) or len(queries) > 32:
        return []
    seen = set()
    results = []
    for row in queries:
        if not isinstance(row, dict):
            continue
        q = {name: row.get(name) for name in ('event', 'day', 'game', 'book')}
        if not all(isinstance(v, str) and 0 < len(v) <= 120 for v in q.values()):
            continue
        key = tuple(q.values())
        if key in seen:
            continue
        seen.add(key)
        try:
            cards = fetch(q)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, OddsFeedError, requests.RequestException):
            cards = {}
        results.append(dict(q, cards=cards))
    return results


def recheck_saved_plays(picks, load_frames, review, api_key, forecasts, probability_context, now):
    """One-time review for older picks without saved flags, using only saved prices."""
    by_game = defaultdict(list)
    for p in picks:
        by_game[p['event'], p['day'], p['game'], p['book']].append(p)
    result = {}
    for key, group in list(by_game.items())[:32]:
        event, day, matchup, label = key
        try:
            frames = load_frames(*key)
            if not frames:
                continue
            game, final = frames['game'], frames['final']
            book = BOOKS[label]
            players = final[~final.PLAYER_ID.duplicated(keep=False)].set_index('PLAYER_ID', drop=False)
            # A different market or moving line must never supply the price-adjusted checks.
            payload = cached_feed(f'/events/{event}/odds', api_key, bookmakers=book,
                                  markets=projection_markets(book), oddsFormat='american') if api_key else None
            prices = {}
            if payload and all(payload.get(k) == game.get(k) and game.get(k)
                               for k in ('id','home_team','away_team')):
                prices = game_quotes(payload, final.Player, book, now=now)
            rows = []
            for p in group:
                pid, stat, side = p['player_id'], p['stat'], p['side']
                if pid not in players.index:
                    continue
                player = players.loc[pid]
                if ({player.Team, player.Opponent} != set(matchup.split(' @ '))
                        or player.get('Event ID', event) != event or player.Player != p['player']):
                    continue
                mean = player[SCENARIO_STATS[stat]]
                if not isfinite(mean) or not player['Projected minutes'] > 0:
                    continue
                implied = float('nan')
                quotes = prices.get(name_key(player.Player))
                if quotes is not None:
                    matching = quotes.loc[quotes.Stat.eq(stat) & quotes['Book line'].eq(p['line'])
                        & quotes[side+' odds'].eq(p['odds']) & quotes['Market status'].isin(['Current', SAVED])]
                    if len(matching) == 1:
                        implied = matching['Book implied total'].iloc[0]
                row = dict(PLAYER_ID=pid, Team=player.Team, Opponent=player.Opponent, Player=player.Player,
                           Stat=stat, Play=side, Projected=mean, pick_id=p['id'], **{
                           'Projected minutes':player['Projected minutes'], 'Book line':p['line'],
                           'Book implied total':implied, side+' odds':p['odds'], 'Market status':SAVED})
                row.update(prop_quote(player, row, probability_context.get(pid)))
                rows.append(row)
            if not rows:
                continue
            reviewed = review(pd.DataFrame(rows), final, game, frames['base'], book, api_key,
                              cached_lines=frames['lines'])
            context = minute_context(final)
            history = forecast_index(forecasts, day)
            for _, row in reviewed.iterrows():
                badges, personal = review_badges(row)
                if not isfinite(row['Book implied total']):
                    # The saved side and price suffice for minutes EV. Gap checks need the paired market.
                    badges = [b for b in badges if b['color'] not in ('role','tabs')]
                    badges.append(dict(label='Price checks pending', color='unchecked',
                        detail='No matching saved market for this price. Role and Tabs gaps are unavailable.'))
                blowout, volatility = minutes_badges(row, context, history, label)
                result[row.pick_id] = dict(at=int(now.timestamp()*1000), odds=row[row.Play+' odds'],
                    warnings=warning_snapshot([*personal, volatility, *badges, blowout]))
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError,
                OddsFeedError, requests.RequestException):
            continue
    return result
