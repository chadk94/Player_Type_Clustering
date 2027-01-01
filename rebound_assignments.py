"""Game-specific primary defenders. All rates are conditional on the team's DREB pool."""
import numpy as np
import pandas as pd

# Magnitudes per 36 from the Jan 1 primary-assignment study, 2023-24 to Dec 31, 2026.
# Measure the rebounder's DREB while guarding this offensive player, never the reverse.
DREB_LOSS = {
    1627750: .447852,  # Jamal Murray
    203999: .295520,   # Nikola Jokic
    1631099: .264414,  # Keegan Murray
    1641705: .471413,  # Victor Wembanyama
    203954: .544472,   # Joel Embiid
    1626157: .541395,  # Karl-Anthony Towns
    201939: .451040,   # Stephen Curry
    203994: .395901,   # Jusuf Nurkic
    1628378: .496160,  # Donovan Mitchell
    201935: .448535,   # James Harden
}
WEIGHT = .50
RAW = 'DREB before assignment'
CHANGE = 'Assignment DREB change'
NAME = 'Guarding'
RATE = 'Assignment DREB loss per 36'
CAP = 'Assignment opponent minutes'


def allocate(team, dreb, scale=1.):
    """Reallocate one vector or a minutes grid, preserving each row's current total."""
    if RATE not in team or not team[RATE].gt(0).any():
        return dreb
    rate = team[RATE].fillna(0.).to_numpy(float)
    minutes = team['Projected minutes'].to_numpy(float) * scale
    exposure = np.minimum(minutes, team[CAP].fillna(0.).to_numpy(float))
    desired = rate * exposure / 36
    # Compare shares at the SAME target, so a smaller team total never
    # becomes a second player penalty. Credit existing archetype suppression.
    base = team['Baseline DREB'].to_numpy(float)
    neutral = np.where(minutes > 0, base * scale, 0.)
    total = neutral.sum(axis=-1, keepdims=True)
    ok = np.isfinite(total) & (total > 0) & (neutral >= 0).all(axis=-1, keepdims=True)
    neutral = neutral * dreb.sum(axis=-1, keepdims=True) / np.where(ok, total, 1.)
    credit = np.maximum(neutral - dreb, 0.)
    loss = np.minimum(dreb, np.maximum(desired - credit, 0.))
    # Each primary defender is charged once and never takes any of the pool back.
    recipients = np.where(rate == 0., dreb, 0.)
    pool = recipients.sum(axis=-1, keepdims=True)
    delta = recipients * (loss.sum(axis=-1, keepdims=True) / np.where(pool > 0, pool, 1.)) - loss
    return np.where(ok & (pool > 0), dreb + delta, dreb)


def apply_unscaled(frame):
    """Apply within an uncalibrated team. Keep raw weights to reprice with market totals."""
    if RATE not in frame:
        return frame
    out = frame.copy()
    out[CHANGE] = 0.
    for team in out.loc[out[RATE].gt(0), 'Team'].unique():
        mask = out.Team.eq(team) & out['Projected minutes'].gt(0)
        rows = out.loc[mask]
        d = rows[RAW].to_numpy(float)
        if not len(rows) or not np.isfinite(d).all() or (d < 0).any():
            continue
        values = allocate(rows, d)
        out.loc[mask, CHANGE] = values - d
        out.loc[mask, 'DREB'] = values
        out.loc[mask, 'REB'] = rows.OREB + values
        out.loc[mask, 'PRA'] = rows.PTS + rows.AST + out.loc[mask, 'REB']
    return out


def attach(frame, bundle, away, home, start):
    """Bind explicit choices to two matching approved teams and the current scenario."""
    from approved_minutes import _matchup_approvals
    records = _matchup_approvals(bundle, away, home, start)
    if len(records) != 2 or not any(r.get('primary_defenders') for r in records):
        return frame
    out = frame
    for own, opp in (records, records[::-1]):
        pairs = own.get('primary_defenders')
        if not isinstance(pairs, dict) or not pairs:
            continue
        if (own['opponent_id'] != opp['team_id'] or opp['opponent_id'] != own['team_id']
                or set((own['team'], opp['team'])) != {away, home}):
            continue
        def active(record):
            return {p['player_id'] for p in record['players'] if p['minutes'] > 0
                    and p.get('injury_status') not in ('Out','Doubtful')}
        defenders, opponents = active(own), active(opp)
        for pid in opponents & DREB_LOSS.keys():
            defender = pairs.get(str(pid))
            if (type(defender) is not int or defender not in defenders
                    or list(pairs.values()).count(defender) != 1):
                continue
            def valid(team, other, player):
                return (frame.Team.eq(team) & frame.Opponent.eq(other) & frame.PLAYER_ID.eq(player)
                        & frame['Projected minutes'].gt(0))
            who = valid(own['team'], opp['team'], defender)
            target = valid(opp['team'], own['team'], pid)
            if who.sum() != 1 or target.sum() != 1:
                continue
            if out is frame:
                out = frame.copy()
                out[RAW] = out.get(RAW, out.DREB)
                out[NAME] = ''
                out[RATE] = out[CAP] = 0.
            out.loc[who, NAME] = frame.loc[target, 'Player'].iat[0]
            out.loc[who, RATE] = WEIGHT * DREB_LOSS[pid]
            out.loc[who, CAP] = frame.loc[target, 'Projected minutes'].iat[0]
    return apply_unscaled(out) if out is not frame else frame


def replace_player(team, replacement, pid):
    """Rebuild a one-player slider preview using the same approved assignments."""
    team = team.copy()
    ix = team.PLAYER_ID.eq(pid)
    if not ix.any() or len(replacement) != 1:
        return team
    edit = replacement.copy()
    for col in (NAME, RATE, CAP):
        edit[col] = team.loc[ix, col].iat[0]
    edit[RAW] = edit.DREB
    pos = team.PLAYER_ID.tolist().index(pid)
    return apply_unscaled(pd.concat([team.iloc[:pos], edit, team.iloc[pos+1:]], ignore_index=True))


def descriptions(frame):
    if NAME not in frame or CHANGE not in frame:
        return []
    return [f"{r['Player']} guarding {r[NAME]} · {r[CHANGE]:+.2f} DREB"
            for _, r in frame[frame[NAME].fillna('').ne('')].iterrows()]
