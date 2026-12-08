"""Holdout-tested block baseline: a 500-minute history and defensive-role prior.

Only the per-minute block mean changes. Minutes, opponent multipliers and the
count distribution belong to the existing shared projection pipeline.
"""
import math

import pandas as pd

POLICY_VERSION = 'blocks-history500-role500-league5000-v1'
HISTORY_FLOOR = 500.
ROLE_MINUTES = 500.
LEAGUE_MINUTES = 5000.


def prior_samples(history, roster, season):
    """Exact previous-season NBA totals and leave-player-out defensive-role rates.

    History contains one row per NBA player, assigned the same approved roles as
    matchup history. Unknown roles never receive a guessed assignment.
    """
    if history.empty:
        return {}
    if not history.SEASON_ID.eq(int(season[:4]) + 19999).all():
        raise ValueError('Blocks history has the wrong source season')
    if history.PLAYER_ID.duplicated().any():
        raise ValueError('Duplicate players in blocks history')
    if not history[['MIN', 'BLK']].map(_nonnegative).all().all() or not history.MIN.gt(0).all():
        raise ValueError('Incomplete minutes or blocks in history')
    totals = history.set_index('PLAYER_ID')
    roles = history.groupby('DefCluster')[['MIN', 'BLK']].sum()
    league = history[['MIN', 'BLK']].sum()
    zero = pd.Series({'MIN': 0., 'BLK': 0., 'DefCluster': None})
    output = {}
    for player in roster.itertuples():
        own = totals.loc[player.PLAYER_ID] if player.PLAYER_ID in totals.index else zero
        role = player.DefCluster
        role_rate = None
        if pd.notna(role):
            group = roles.loc[role] if role in roles.index else zero
            own_role = own if pd.notna(own.DefCluster) and own.DefCluster == role else zero
            lm, lb = league.MIN - own.MIN, league.BLK - own.BLK
            rm, rb = group.MIN - own_role.MIN, group.BLK - own_role.BLK
            if lm > 0:
                role_rate = float((rb + LEAGUE_MINUTES * lb / lm) / (rm + LEAGUE_MINUTES))
        output[player.PLAYER_ID] = dict(minutes=float(own.MIN), blocks=float(own.BLK),
                                       role_rate=role_rate)
    return output


def _nonnegative(value):
    try:
        return math.isfinite(value) and value >= 0
    except (TypeError, ValueError):
        return False


def adjusted_rate(baseline, sample, *, appearances, current_minutes, current_blocks, current_ok):
    """Return (rate, applied, effective prior minutes, current-season weight).

Missing/invalid inputs preserve the existing baseline. Observed zero blocks are
real evidence. The 500-minute floor continues after appearance 20, including
known-role rookies; this does not change any other stat's prior policy.
    """
    unchanged = (baseline, False, 0., 0.)
    if not isinstance(sample, dict):
        return unchanged
    pm, pb, role = (sample.get(k) for k in ('minutes', 'blocks', 'role_rate'))
    if not all(_nonnegative(v) for v in (pm, pb, appearances)) or (pm == 0 and pb != 0):
        return unchanged
    has_role = _nonnegative(role)
    if not has_role and pm == 0:
        return unchanged
    target = (pb + ROLE_MINUTES * role) / (pm + ROLE_MINUTES) if has_role else pb / pm
    taper = min(1., max(0., (20. - appearances) / 12.))
    prior = max(HISTORY_FLOOR, (1000. if pm >= 500. else 200.) * taper)
    if not current_ok:
        return target, True, prior, 0.
    if not all(_nonnegative(v) for v in (current_minutes, current_blocks)) or current_minutes <= 0:
        return unchanged
    rate = (current_blocks + prior * target) / (current_minutes + prior)
    return rate, True, prior, current_minutes / (current_minutes + prior)
