"""Pregame steals reference for the private minutes publisher, independent of Streamlit.

All observations use NBA IDs and exact player minutes, as in the pregame replay.
No picks, prices, current-game results or adjusted steals enter this reference.
"""
from datetime import date
import math

import pandas as pd

from archetype_fallback import build_archetype_priors
from import_minutes import TEAM_IDS
from live_projections import build_projections, STAT_NAMES
from matchup_projections import (assign_game_archetypes, blend_matchup_effect,
                                 matchup_effects, prior_season_profiles)
from roster_membership import add_roster_profiles, roster_on_date
from season_pipeline import apply_roster_rules, ROOT, SEASON, OPENING_GAMES
from steal_deflections import bundled_snapshot
from steal_calibration import history, VERSION


def checked_games(raw, through):
    """Reject partial games and duplicate participants before computing any rates."""
    g = raw.rename(columns={'TEAM_ABBREVIATION': 'Team'}).copy()
    g['day'] = g.GAME_DATE.str[:10]
    g['Opponent'] = g.MATCHUP.str.split().str[-1]
    g['ESPN_PLAYER_ID'] = g.PLAYER_ID.astype(str)  # matchup code uses this as a stable sort key only
    g = g.loc[g.GAME_ID.astype(str).str.startswith('002') & g.day.le(through)].copy()
    if (g.empty or not g.SEASON_YEAR.eq(SEASON).all() or g.duplicated(['GAME_ID','PLAYER_ID']).any()
            or not g.Team.map(TEAM_IDS).eq(g.TEAM_ID).all() or not g.Opponent.isin(TEAM_IDS).all()
            or not g.WL.isin(['W','L']).all() or not g.MIN.ge(0).all()
            or not g.STL.between(0, 15).all() or not g.STL.mod(1).eq(0).all()):
        raise ValueError('Invalid player game history')
    sums = g.groupby(['GAME_ID','TEAM_ID']).MIN.sum()
    clocks = 240 + 25*((sums-240)/25).round()
    by_game = clocks.groupby(level=0)
    if (clocks.lt(240).any() or (sums-clocks).abs().gt(.25).any()
            or not by_game.size().eq(2).all() or not by_game.nunique().eq(1).all()):
        raise ValueError('Incomplete team minutes in historical boxes')
    return g


def reference(day, games, hustle):
    """Freeze uncalibrated per-minute rates and defensive matchup multipliers separately."""
    past = games.loc[games.day.lt(day)].copy()
    if past.empty or hustle['as_of'] >= day or hustle['season'] != SEASON:
        raise ValueError('Missing or forward-looking reference data')
    roster = add_roster_profiles(pd.read_csv(ROOT/'preseason_archetypes.csv'), SEASON)
    roster = roster_on_date(apply_roster_rules(roster), SEASON, date.fromisoformat(day)).copy()
    roles = roster[['PLAYER_ID','PLAYER_NAME','WorkbookPlayerName','OffCluster','DefCluster',
                    'OffArchetype','DefArchetype']]
    prior = pd.read_csv(ROOT/'data/game_logs_2026.csv.gz', dtype={'ESPN_PLAYER_ID':str, 'GAME_ID':str})
    old = matchup_effects(assign_game_archetypes(prior, roles))
    # Prefer the exact ID to the name lookup for active players.
    assigned = assign_game_archetypes(past, roles)
    for side in ['OffCluster','DefCluster']:
        assigned[side] = assigned.PLAYER_ID.map(roles.set_index('PLAYER_ID')[side]).fillna(assigned[side])
    recent = matchup_effects(assigned)
    full = prior_season_profiles(prior, roles)
    hist = pd.concat([full, pd.read_csv(ROOT/'historical_player_data.csv'),
                      pd.read_csv(ROOT/'data/prior_stat_supplements.csv')],ignore_index=True).drop_duplicates('PLAYER_ID')
    prior_steals = bundled_snapshot('2025-26')['players']
    new = hustle['players']
    samples = {int(pid):dict(prior=prior_steals.get(pid),current=new.get(pid),as_of=hustle['as_of'])
               for pid in prior_steals.keys() | new.keys()}
    counts = past.groupby('Team').GAME_ID.nunique().to_dict()
    teams = pd.DataFrame([dict(TEAM_ID=tid, GAMES_PLAYED=counts.get(t,0)) for t,tid in TEAM_IDS.items()])
    grouped = past.groupby('PLAYER_ID')
    observed = grouped[['MIN',*STAT_NAMES]].mean()
    observed['GP'] = grouped.size()
    observed['ESPN_PLAYER_ID'] = observed.index.astype(str)
    matched = {pid:row for pid,row in observed.iterrows()}
    frame = build_projections(roster, hist, teams, observed, opening_games=OPENING_GAMES,
        matched_players=matched, steal_samples=samples, include_steal_rate=True,
        archetype_priors=build_archetype_priors(roles, hist), fallback=pd.read_csv(ROOT/'data/rotowire_fallback.csv'))
    multipliers = {}
    for cluster in roles.DefCluster.dropna().unique():
        factors = {}
        for code, tid in TEAM_IDS.items():
            key = ('Def',int(cluster),code)
            pct, _, _ = blend_matchup_effect(old.get(key,{}),recent.get(key,{}),'STL',counts.get(code,0))
            factors[str(tid)] = max(0.,1+pct/100) if math.isfinite(pct) else 1.
        multipliers[str(int(cluster))] = factors
    players = {}
    clusters = roles.set_index('PLAYER_ID').DefCluster.to_dict()
    for pid, rate in zip(frame.PLAYER_ID, frame['Raw STL per minute']):
        if math.isfinite(rate) and rate >= 0:
            cluster = clusters.get(pid)
            players[str(pid)] = [float(rate), str(int(cluster)) if pd.notna(cluster) else '']
    return dict(day=day, through=past.day.max(), deflections=hustle['as_of'], games=int(past.GAME_ID.nunique()),
                players=players, multipliers=multipliers)


def grade(day, ref, plans, games):
    """Use complete approved pairs. A missing result never counts as zero."""
    if ref['day'] != day or max(ref['through'],ref['deflections']) >= day:
        raise ValueError('Unverified reference date')
    eligible = {(team, opp): plan for (d, team, opp),plan in plans.items()
                if d == day and (d, opp, team) in plans}
    rows = games.loc[games.day.eq(day)]
    pairs = {(r.TEAM_ID,TEAM_IDS[r.Opponent]) for r in rows.itertuples()}
    if not eligible or not set(eligible) <= pairs:
        return None
    if rows.duplicated(['TEAM_ID','PLAYER_ID']).any():
        raise ValueError('Ambiguous final')
    estimates, actual = [], 0
    for r in rows.itertuples():
        opp = TEAM_IDS[r.Opponent]
        minutes = eligible.get((r.TEAM_ID,opp),{}).get(r.PLAYER_ID,0)
        player = ref['players'].get(str(r.PLAYER_ID))
        if r.MIN <= 0 or minutes < 20 or player is None:
            continue
        rate, cluster = player
        effect = ref['multipliers'][cluster][str(opp)] if cluster else 1.
        estimates.append(rate*minutes*effect)
        actual += int(r.STL)
    return [day,len(estimates),actual,math.fsum(estimates)] if estimates else None
