"""How far a single player's minutes can move while a posted play still qualifies."""
import numpy as np
import rebound_assignments as assignments
import threes_volume as volume
import pandas as pd

from points_probability import points_scenario_tails, PROBABILITY_COLUMNS
from prop_distributions import count_tails, prop_quote
from saved_sportsbook_lines import SAVED
from sportsbook_edges import EV_EPSILON, expected_return_pct
from team_threes import exceeds_projected_points


def _minutes_projections(team, index, minutes):
    """One scenario per row, one active teammate per column; vary only index."""
    scale = np.ones((len(minutes), len(team)))
    scale[:, index] = minutes / team.iloc[index]['Projected minutes']
    player = team.iloc[index]

    def scaled(stat):
        if stat not in team:
            return np.full(scale.shape, np.nan)
        return scale * team[stat].to_numpy(dtype=float)

    def allocate(stat, before, target_field):
        target = player.get(target_field, np.nan)
        if pd.isna(target):
            return scaled(stat)
        raw = scaled(before)
        return raw * (target / raw.sum(axis=1, keepdims=True))

    points = allocate('PTS', 'Pre-market PTS', 'Market team total')
    assists = allocate('AST', 'Pre-team AST', 'Team AST target')[:, index]
    if pd.notna(player.get('Team REB target')):
        dreb = allocate('DREB', 'Pre-team DREB', 'Team DREB target')
        rebounds = (allocate('OREB', 'Pre-team OREB', 'Team OREB target')[:, index]
                    + assignments.allocate(team, dreb, scale)[:, index])
    elif assignments.RATE in team:
        rebounds = scaled('OREB')[:, index] + assignments.allocate(team, scaled(assignments.RAW), scale)[:, index]
    else:
        rebounds = scaled('REB')[:, index]

    threes = scaled(volume.BASE_M if volume.BASE_M in team else 'FG3M')[:, index]
    attempt_target = player.get('Candidate team 3PA', np.nan)
    if pd.notna(attempt_target):
        raw_makes = scaled('Pre-team 3PM')
        attempts = scaled('Pre-team 3PA').sum(axis=1, keepdims=True)
        makes = raw_makes * (attempt_target / attempts)
        # The production model falls back for the whole team if any shooter
        # would score more points from threes than their points projection.
        fallback = exceeds_projected_points(makes, points).any(axis=1)
        threes = np.where(fallback, raw_makes[:, index], makes[:, index])

    scoring = {'Scoring 3PM': threes} if volume.BASE_M in team else {}
    return {**scoring, 'PTS': points[:, index], 'AST': assists, 'REB': rebounds,
            '3PM': volume.grid(player, minutes, threes),
            'PRA': points[:, index] + rebounds + assists,
            'STL': scaled('STL')[:, index], 'BLK': scaled('BLK')[:, index]}


def _terms(row, side):
    """Keep the original side, even if the other side becomes better in a scenario."""
    if side not in ('Over', 'Under') or row.get('Market status', 'Current') not in ('Current', SAVED):
        raise ValueError('Unavailable side or market')
    odds, line = float(row[side+' odds']), float(row['Book line'])
    if not np.isfinite(odds) or abs(odds) < 100 or not 0 <= line <= 2048 or not (line*2).is_integer():
        raise ValueError('Invalid line or price')
    return odds, line


def rotation_ev(row, side, player, observed):
    """Price a single full-rotation rerun, including its revised points/three mix."""
    try:
        odds, line = _terms(row, side)
        stat = row['Stat']
        quote = {'Stat':stat, 'Projected':player['FG3M' if stat == '3PM' else stat],
                 'Book line':line, 'Market status':row.get('Market status', 'Current')}
        result = prop_quote(player, quote, observed)
        over, under, push = (result[key] for key in PROBABILITY_COLUMNS)
        if not all(0 <= p <= 1 for p in (over, under, push)) or abs(over + under + push - 1) > 1e-8:
            return np.nan
        win, loss = (over, under) if side == 'Over' else (under, over)
        return float(expected_return_pct(win, loss, odds))
    except (KeyError, ValueError, TypeError, OverflowError):
        return np.nan


def _grid_ev(row, player, observed, forecasts):
    """Batch the same quote over the half-minute grid without changing the ranked row."""
    odds, line = _terms(row, row.Play)
    if player.get('Estimated stat profile', False):
        raise ValueError('Individual baseline unavailable')
    means = forecasts[row.Stat]
    if row.Stat == 'PTS':
        over, under = points_scenario_tails(player, observed, means, forecasts.get('Scoring 3PM', forecasts['3PM']), line)
    else:
        over, under, _, _ = count_tails(player.PLAYER_ID, row.Stat, means, line)
    win, loss = (over, under) if row.Play == 'Over' else (under, over)
    return np.where(np.isfinite(means) & (means >= 0), expected_return_pct(win, loss, odds), np.nan)


def add_minutes_cushion(ranked, matchups, context=None):
    result = ranked.copy()
    result['Good-to minutes'] = np.nan
    result['Minutes cushion'] = np.nan
    plays = result[result.Play.isin(['Over', 'Under'])]
    if plays.empty:
        return result
    context = context or {}
    active = matchups[matchups['Projected minutes'].gt(0)]
    grid = np.arange(0.5, 48.5, 0.5)
    for team_name, team_plays in plays.groupby('Team', sort=False):
        team = active[active.Team.eq(team_name)].set_index('PLAYER_ID', drop=False, verify_integrity=True)
        for player_id, edges in team_plays.groupby('PLAYER_ID', sort=False):
            if player_id not in team.index:
                continue
            index = team.index.get_loc(player_id)
            player = team.iloc[index]
            current = player['Projected minutes']
            if not 0 < current <= 48:
                continue
            # Include exact imported minutes even when they fall between slider steps.
            minutes = np.union1d(grid, [current])
            anchor = minutes.searchsorted(current)
            forecasts = _minutes_projections(team, index, minutes)
            for row_id, row in edges.iterrows():
                if row.Stat not in forecasts or not np.isclose(forecasts[row.Stat][anchor], row.Projected):
                    continue
                try:
                    ev = _grid_ev(row, player, context.get(int(player_id)), forecasts)
                except (KeyError, ValueError, TypeError, OverflowError):
                    continue
                if 'EV %' in row and not np.isclose(ev[anchor], row['EV %'], atol=1e-7, rtol=0):
                    continue
                over = row.Play == 'Over'
                steps = np.arange(anchor, -1, -1) if over else np.arange(anchor, len(minutes))
                passes = np.isfinite(ev[steps]) & (ev[steps] > EV_EPSILON)
                # Stop at the first failure, even if the 3PM fallback creates
                # another qualifying interval farther from today's projection.
                stop = np.flatnonzero(~passes)
                count = stop[0] if stop.size else len(steps)
                if count:
                    limit = minutes[steps[count - 1]]
                    result.loc[row_id, ['Good-to minutes', 'Minutes cushion']] = limit, abs(limit - current)
    return result
