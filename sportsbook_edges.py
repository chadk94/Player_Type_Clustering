"""Per-game edge rankings using verified events and existing prop comparisons."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from import_minutes import TEAM_IDS
from saved_sportsbook_lines import SAVED
from live_projections import name_key
from points_probability import PROBABILITY_COLUMNS
from projection_presentation import player_matchup_rating
from team_rebounds import REBOUND_METADATA
from matchup_projections import MATCHUP_METADATA, PRIOR_FIELD_BY_STAT
from sportsbook_lines import TEAM_NAMES, STAT_ORDER, OddsFeedError, player_quotes, compare_with_book, EVENT_TIME_TOLERANCE, MIN_STEALS_BLOCKS_UNDER_ODDS

EDGE_STATS = [stat for stat in STAT_ORDER if stat != 'TOV']
EV_EPSILON = 1e-9  # Percentage units, to ignore floating-point residue at break-even.


def expected_return_pct(win, loss, odds):
    """Profit per $100 risked at valid American odds. Pushes earn and lose zero."""
    profit = np.where(odds > 0, odds / 100, 100 / abs(odds))
    return 100 * (win * profit - loss)


def add_play_ev(edges):
    """Select the higher-EV available side, qualifying only positive expected return.

    EV is net profit per $100 risked. Pushes return the stake. Projections,
    probabilities and the signed projection gap remain unchanged.
    """
    result = edges.copy()
    probabilities = result.reindex(columns=PROBABILITY_COLUMNS).apply(pd.to_numeric, errors='coerce')
    p_over, p_under, _ = PROBABILITY_COLUMNS
    valid = (probabilities.notna() & probabilities.ge(0) & probabilities.le(1)).all(axis=1)
    valid &= (probabilities.sum(axis=1) - 1).abs().le(1e-8)
    candidates, prices = {}, {}
    for side, win, loss in [('Over', p_over, p_under), ('Under', p_under, p_over)]:
        odds = pd.to_numeric(result[f'{side} odds'], errors='coerce')
        allowed = valid & np.isfinite(odds) & odds.abs().ge(100)
        if side == 'Under':
            stocks = result.get('Stat', pd.Series('', index=result.index)).isin(['STL', 'BLK'])
            allowed &= ~stocks | odds.ge(MIN_STEALS_BLOCKS_UNDER_ODDS)
        odds = odds.where(allowed)
        prices[side] = odds
        candidates[side] = expected_return_pct(probabilities[win], probabilities[loss], odds)
    over_ev, under_ev = candidates['Over'], candidates['Under']
    over = over_ev.notna() & (under_ev.isna() | over_ev.ge(under_ev))
    under = under_ev.notna() & ~over
    result['EV side'] = np.select([over, under], ['Over', 'Under'], default='')
    result['EV odds'] = prices['Over'].where(over, prices['Under']).where(over | under)
    result['EV %'] = over_ev.where(over, under_ev).where(over | under)
    # Ignore floating-point residue at exact break-even; do not round eligibility.
    result['Play'] = result['EV side'].where(result['EV %'].gt(EV_EPSILON), '')
    return result

EDGE_COLUMNS = ['Rank','Player','PLAYER_ID','Team','Opponent','Stat','Play','Projected minutes',
                'Baseline','Matchup rating','Projected','Book line','Book implied total','Edge %','Signed edge %','Over odds',
                'Under odds','Updated UTC','Market status','Saved UTC','Quote basis','Off samples','Def samples','Stat baseline','Matchup data',*MATCHUP_METADATA,'Pre-market PTS','Pre-market PRA','Market PTS factor','Market team total','Saved game lines','Game lines saved UTC','Pre-team AST','Team AST factor','Team AST target','Team assist rate','Expected team FGM','Assist share','Pre-team 3PM','Pre-team 3PA','Team 3PM factor','Team 3PM target','Team three rate','Three-point share',*REBOUND_METADATA]


def scheduled_book_games(events, schedule, now=None):
    """Only future book events matching an ESPN regular-season pair and tip time."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    games = []
    if schedule.empty:
        return games
    for event in events:
        try:
            home,away = TEAM_NAMES[event['home_team']],TEAM_NAMES[event['away_team']]
            start = pd.Timestamp(event['commence_time'])
            if start.tzinfo is None or start <= now:
                continue
            matched = schedule[schedule.TEAM_ID.map({value:abbr for abbr,value in TEAM_IDS.items()}).eq(home) &
                               schedule.Opponent.eq(away) & schedule.Venue.eq('home')]
            if matched.empty:
                continue
            matched = matched[matched.GameTimeUTC.map(lambda value: abs(pd.Timestamp(value)-start) <= EVENT_TIME_TOLERANCE)]
            # A later book tip must never keep an already-started game eligible.
            matched = matched[matched.GameStatus.str.strip().str.lower().eq('scheduled')]
            if schedule.attrs.get('schedule_is_backup'):
                # A backup cannot verify a late tip or a still-scheduled status.
                matched = matched[matched.GameTimeUTC.map(lambda value: pd.Timestamp(value) > now)]
            if matched.empty:
                continue
            games.append({'id':event['id'],'Home':home,'Away':away,'GameTimeUTC':start,
                          'home_team':event['home_team'],'away_team':event['away_team']})
        except (KeyError,ValueError,TypeError):
            continue
    # A duplicate event ID must not create a second game selector option.
    return sorted({g['id']:g for g in games}.values(),key=lambda g:(g['GameTimeUTC'],g['Away']))


def game_edges(matchups, payload, event, bookmaker, now=None, plays_only=True, direction='Both', stats=None, player_search='', quotes_by_player=None, ev_candidates=False, *, yield_control=None):
    """All eligible distinct player-stat edges in one event/book, strongest % first.

    Legacy consumers use the projection/implied-mean gap. The dashboard requests
    ev_candidates without gap-based exclusions, then adds probabilities and uses
    add_play_ev before filtering. The signed projection gap remains in exports.
    """
    if payload.get('id') != event['id'] or (payload.get('home_team'),payload.get('away_team')) != (event['home_team'],event['away_team']):
        raise OddsFeedError('Sportsbook matchup could not be verified.')
    rows = []
    for _,player in matchups.iterrows():
        expected = event['Away'] if player.Team == event['Home'] else event['Home'] if player.Team == event['Away'] else None
        if expected is None or player.get('Opponent') != expected:
            continue
        if not np.isfinite(player['Projected minutes']) or player['Projected minutes'] <= 0:
            continue
        if player.get('Status') != 'Available' or player.get('Matchup status') != 'Available':
            continue
        if yield_control is not None:
            yield_control()
        preview = pd.DataFrame({'Stat':STAT_ORDER,
            'Projected':[player.get('FG3M' if stat=='3PM' else stat,np.nan) for stat in STAT_ORDER]})
        preview['Baseline'] = [sum(player.get(f'Baseline {part}',np.nan) for part in ['PTS','REB','AST']) if stat=='PRA' else player.get('Baseline '+('FG3M' if stat=='3PM' else stat),np.nan) for stat in STAT_ORDER]
        preview['Matchup rating'] = [player_matchup_rating(player, stat) for stat in STAT_ORDER]
        quotes = (quotes_by_player[name_key(player.Player)] if quotes_by_player is not None else
                  player_quotes(payload,player.Player,bookmaker,now=now))
        comparison = compare_with_book(preview, quotes, apply_play_rules=not ev_candidates)
        comparison = comparison[comparison.Stat.isin(EDGE_STATS) & comparison['Market status'].isin(['Current', SAVED]) & comparison['Edge %'].notna()]
        for field in ['Player','PLAYER_ID','Team','Opponent','Projected minutes','Off samples','Def samples','Stat baseline','Matchup data',*MATCHUP_METADATA,'Pre-market PTS','Pre-market PRA','Market PTS factor','Market team total','Saved game lines','Game lines saved UTC','Pre-team AST','Team AST factor','Team AST target','Team assist rate','Expected team FGM','Assist share','Pre-team 3PM','Pre-team 3PA','Team 3PM factor','Team 3PM target','Team three rate','Three-point share',*REBOUND_METADATA]:
            comparison[field] = player.get(field,np.nan)
        # Older saved rows have only the default and possibly the PTS/3PA override.
        default_prior = player.get('Matchup prior games', np.nan)
        comparison['Matchup prior games'] = [
            np.nan if stat == 'PRA' else player.get(PRIOR_FIELD_BY_STAT.get(stat, 'Matchup prior games'), default_prior)
            for stat in comparison.Stat
        ]
        rows.append(comparison)
    if not rows:
        return filter_game_edges(pd.DataFrame(columns=EDGE_COLUMNS), plays_only, direction, stats, player_search)
    ranked = pd.concat(rows,ignore_index=True).drop_duplicates(['Player','Stat'])
    ranked['_magnitude'] = ranked['Edge %'].abs()
    ranked = ranked.sort_values(['_magnitude','Player','Stat'],ascending=[False,True,True],kind='stable')
    ranked['Rank'] = range(1, len(ranked)+1)
    return filter_game_edges(ranked[EDGE_COLUMNS], plays_only, direction, stats, player_search)


def filter_game_edges(rows, plays_only, direction, stats, player_search):
    if direction not in ['Both','Over','Under']:
        raise ValueError('Invalid edge direction')
    selected_stats = set(EDGE_STATS if stats is None else stats)
    if not selected_stats.issubset(EDGE_STATS):
        raise ValueError('Unknown stat category')
    query = name_key(player_search)
    selected = rows.Stat.isin(selected_stats)
    if plays_only:
        selected &= rows['EV %'].gt(EV_EPSILON) if 'EV %' in rows else rows.Play.ne('')
    if direction == 'Over':
        selected &= rows['EV side'].eq('Over') if 'EV side' in rows else rows['Signed edge %'].gt(0)
    elif direction == 'Under':
        selected &= rows['EV side'].eq('Under') if 'EV side' in rows else rows['Signed edge %'].lt(0)
    if player_search.strip():
        selected &= rows.Player.map(name_key).str.contains(query, regex=False) if query and len(rows) else False
    filtered = rows.loc[selected].copy()
    if 'EV %' in filtered:
        filtered = filtered.sort_values(['EV %', 'Player', 'Stat'], ascending=[False, True, True], na_position='last', kind='stable')
    filtered['Rank'] = range(1, len(filtered)+1)
    return filtered, len(filtered)
