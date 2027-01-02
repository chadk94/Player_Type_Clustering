"""Post-allocation 3PA and 3PM forecasts. Never feed these back into scoring."""
from datetime import date
from functools import lru_cache
from pathlib import Path
import gzip
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from import_minutes import TEAM_IDS

VERSION = 'threes-volume-2026-12-26-v1'
THROUGH = date(2026, 12, 26)
BASE_M = 'Scoring model 3PM'
BASE_A = 'Scoring model 3PA'
RATE = 'History 3PA per minute'
EXPOSURE = '3PM effective minutes'
SPREAD = '3PM absolute spread'
FIELDS = [RATE, '3PM recent games', '3PM forecast SD', '3PM minutes SD', '3PM typical minutes']


@lru_cache(maxsize=1)
def model():
    # Numeric trees only. Fits use 2018-19 through 2025-26, with 2017-18 warmup.
    with gzip.open(Path(__file__).parent / 'data/threes_volume_v1.json.gz') as src:
        data = json.load(src)
    if data['version'] != 1 or data['season'] != 2026:
        raise ValueError('Unexpected threes volume model')
    data['risk'] = np.asarray(data['risk'])
    return data


def _predict(ensemble, x):
    offset, trees = ensemble
    out = np.full(len(x), offset, dtype=float)
    for tree in trees:
        for i, row in enumerate(x):
            j = 0
            while True:
                col, split, missing_left, left, right, value = tree[j]
                if left == right:
                    out[i] += value
                    break
                v = row[col]
                j = left if (missing_left if v != v else v <= split) else right
    return np.exp(out)


def _features(seed, games, day, team):
    n, att, made, previous, last, old = seed or (0, 0, 0, '', '', [])
    new = games[['MIN', 'FGA', 'FG3A', 'FG3M']].to_numpy(float)
    recent = np.vstack((np.asarray(old).reshape(-1, 4), new))[-120:]
    if len(new):
        last = games.day.iat[-1].isoformat()
        previous = games.Team.iat[-1]
    n += len(new)
    att += new[:, 2].sum()
    made += new[:, 3].sum()
    values = [n, float(previous == team), (day - date.fromisoformat(last)).days, 9, len(new)]
    history = np.column_stack((recent[:, 0], recent[:, 1]-recent[:, 2],
                               recent[:, 2:], recent[:, 2] == 0))
    for h in (3, 12, 40, 120):
        values.extend(history[-h:].mean(axis=0))
        if h in (12, 40):
            values.append(history[-h:, 0].std(ddof=1) if n > 1 else np.nan)
    return [*values, att, made, (made + 36)/(att + 100)]


def references(logs, identities, day, forecasts):
    """Unique ESPN to NBA ID matches and completed appearances before the slate."""
    required = ['GAME_DATE', 'Team', 'ESPN_PLAYER_ID', 'MIN', 'FGA', 'FG3A', 'FG3M']
    if not THROUGH < day < date(2027, 7, 1) or not set(required).issubset(logs):
        return {}
    data = model()
    ids = pd.Series(identities, dtype=str)
    ids = ids[~ids.duplicated(keep=False)]
    z = logs[required].copy()
    if z.empty:
        return {}
    dates = pd.to_datetime(z.GAME_DATE, utc=True, errors='coerce', format='mixed')
    if not dates.notna().any():
        return {}
    z['day'] = dates.dt.tz_convert('America/New_York').dt.date
    z['pid'] = z.ESPN_PLAYER_ID.astype(str).map(dict(zip(ids, ids.index)))
    z = z[z.pid.notna() & z.day.lt(day) & z.day.ge(date(2026, 10, 1)) & z.MIN.gt(0)].sort_values('day')
    invalid = (z.duplicated(['pid', 'day'], keep=False) | ~np.isfinite(z[required[3:]]).all(axis=1)
               | (z.FG3M < 0) | (z.FG3A < z.FG3M) | (z.FGA < z.FG3A))
    z = z[~z.pid.isin(z.loc[invalid, 'pid'])]
    refs = {}
    for pid, games in z.groupby('pid'):
        team = games.Team.iat[-1]
        features = _features(data['history'].get(str(int(pid))), games, day, team)
        att, mp = (_predict(data[k], [features])[0] for k in ('att', 'mp'))
        if not np.isfinite([att, mp]).all() or mp <= 0:
            continue
        prior = forecasts.get((TEAM_IDS.get(team), int(pid)))
        m = games.loc[games.Team.eq(team), 'MIN'].tail(10)
        # Missing private forecast summaries carry neutral forecast volatility.
        refs[int(pid)] = (team, att/mp, prior[0] if prior else len(m),
                          prior[1] if prior else 5.5, m.std() if len(m)>1 else 5.5, m.mean())
    return refs


def attach(frame, refs):
    if not refs or frame.empty:
        return frame
    frame = frame.copy()
    values = []
    for pid, team in zip(frame.PLAYER_ID, frame.Team):
        r = refs.get(int(pid))
        values.append(r[1:] if r and r[0] == team else [np.nan]*len(FIELDS))
    frame[FIELDS] = np.asarray(values)
    return frame


def exposure(mp, spread, n, sd, minsd, typical, centers=None):
    """Weighted historical loss from games at least eight minutes short.

    Each anonymous center stores the six kernel inputs, sample size, short
    count and total minutes lost on short games. Use the same 15-game prior.
    """
    mp, spread, n, sd, minsd, typical = np.broadcast_arrays(mp, spread, n, sd, minsd, typical)
    frac = n/(n+5)
    x = np.column_stack((mp/4.5, spread/5, np.clip(sd-5.5, -5, 8)*frac/1.8,
                         np.clip(minsd-5.5, -5, 8)*frac/2.6,
                         np.minimum(abs(typical-mp), 12)*frac/3, frac*1.5))
    centers = model()['risk'] if centers is None else centers
    missing = ~np.isfinite(x[:, 1])
    x[missing, 1] = 0
    dist = cdist(x, centers[:, :6], 'sqeuclidean')
    dist[missing] -= centers[:, 1]**2
    w = np.exp(-.5*dist) + 15/centers[:, 6].sum()
    count, short, lost = (w @ centers[:, 6:]).T
    return mp - np.minimum(lost, short*np.maximum(mp-.01, 0))/count


def original(frame):
    if BASE_M not in frame:
        return frame
    result = frame.copy()
    result['FG3M'], result['FG3A'] = frame[BASE_M], frame[BASE_A]
    return result.drop(columns=[BASE_M, BASE_A, EXPOSURE, SPREAD], errors='ignore')


def apply(frame, spread=np.nan):
    """Use per-minute rates after existing team adjustments. No reallocation."""
    if frame is None or RATE not in frame or BASE_M in frame or frame.empty:
        return frame
    mp = frame['Projected minutes']
    ok = (mp.gt(0) & frame.FG3A.gt(0) & frame.FG3M.between(0, frame.FG3A)
          & np.isfinite(frame[[*FIELDS, 'Projected minutes', 'FG3A', 'FG3M']]).all(axis=1))
    if 'Estimated stat profile' in frame:
        ok &= ~frame['Estimated stat profile'].eq(True)
    if not ok.any():
        return frame
    result = frame.copy()
    result[BASE_M], result[BASE_A] = frame.FG3M, frame.FG3A
    result[['FG3M', 'FG3A']] = frame[['FG3M', 'FG3A']].astype(float)
    result[SPREAD] = spread
    result[EXPOSURE] = np.nan
    a = result.loc[ok]
    rate, n, sd, minsd, typical = a[FIELDS].to_numpy(float).T
    minutes = mp[ok].to_numpy(float)
    effective = exposure(minutes, a[SPREAD].to_numpy(float), n, sd, minsd, typical)
    attempts = .5*(a.FG3A/minutes + rate)*effective
    result.loc[ok, EXPOSURE] = effective
    result.loc[ok, 'FG3A'] = attempts
    result.loc[ok, 'FG3M'] = attempts*(a.FG3M/a.FG3A)
    return result


def grid(player, minutes, threes):
    if not np.isfinite(player.get(EXPOSURE, np.nan)):
        return threes
    rate, n, sd, minsd, typical = (player[k] for k in FIELDS)
    effective = exposure(minutes, player[SPREAD], n, sd, minsd, typical)
    return .5*(threes/minutes + rate*player[BASE_M]/player[BASE_A])*effective
