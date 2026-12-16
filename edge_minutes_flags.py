"""Read-only Sportsbook Edges annotations, after qualification and ranking."""
from datetime import date
from math import isfinite

from import_minutes import TEAM_IDS

BLOWOUT_SPREAD = 10
BLOWOUT_MINUTES = 30
VOLATILITY_MINUTES = 5
MIN_SAMPLES = 5
WINDOW = 10


def _number(x):
    try:
        if not isinstance(x, bool) and isfinite(float(x)):
            return float(x)
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def forecast_index(review, day):
    """Accept only the private summary from before this slate, keyed by team and NBA ID."""
    if not isinstance(review, dict) or not isinstance(review.get('rows'), list):
        return {}
    try:
        through = date.fromisoformat(review['through'])
        # Today's approvals may also contain tomorrow's games.
        if (date.fromisoformat(str(day)) - through).days not in (1, 2):
            return {}
    except (KeyError, TypeError, ValueError):
        return {}
    result = {}
    for record in review['rows']:
        if not isinstance(record, list) or len(record) != 5:
            continue
        team, player, n, sd, avg = record
        if (any(type(x) is not int for x in (team, player, n)) or team not in TEAM_IDS.values()
                or player <= 0 or not MIN_SAMPLES <= n <= WINDOW):
            continue
        key = team, player
        sd, avg = _number(sd), _number(avg)
        if key in result or sd is None or sd < 0 or avg is None or avg <= 0:
            result[key] = None
        else:
            result[key] = n, sd, avg, through
    return result


def minute_context(projections):
    """Recover the signed spread from the book's paired, verified implied totals."""
    if projections is None or projections.empty:
        return {}
    events = projections.groupby('Event ID', sort=False) if 'Event ID' in projections else [(None, projections)]
    context = {}
    for event_id, frame in events:
        totals = {}
        if 'Market team total' in frame:
            for team, group in frame.groupby('Team', sort=False):
                values = group['Market team total'].dropna().unique()
                if len(values) == 1 and (_number(values[0]) or 0) > 0:
                    totals[team] = float(values[0])
        fields = ['PLAYER_ID', 'Team', 'Opponent', 'Your minutes', 'Saved game lines']
        for row in frame[[name for name in fields if name in frame]].to_dict('records'):
            team, opponent = row['Team'], row['Opponent']
            key = (event_id, row['PLAYER_ID'], team, opponent)
            if key in context:
                context[key] = None
                continue
            spread = None
            if len(totals) == 2 and team != opponent and team in totals and opponent in totals:
                spread = totals[opponent] - totals[team]
            own = _number(row.get('Your minutes'))
            context[key] = (own, spread, row.get('Saved game lines') is True)
    return context


def minutes_badges(row, context, forecasts, book):
    """Return the prop's blowout badge and the player's volatility badge, if applicable."""
    pid, team = int(row.PLAYER_ID), row.Team
    data = context.get((row.get('Event ID'), pid, team, row.Opponent))
    own, spread, saved = data or (None, None, False)
    minutes = own if own is not None else _number(row.get('Projected minutes'))
    label = 'Your minutes' if own is not None else 'Projected minutes'
    side = row.get('EV side') or row.get('Play')
    blowout = volatility = None
    if (side == 'Over' and spread is not None and abs(spread) >= BLOWOUT_SPREAD
            and minutes is not None and minutes >= BLOWOUT_MINUTES):
        source = 'saved spread' if saved else 'spread'
        blowout = dict(label='Blowout risk', color='blowout',
            detail=f'{team} {spread:+g} · {book} {source}\n{label} {minutes:g}\n'
                   'A lopsided game could cut fourth-quarter minutes for this Over.',
            technical='Overs only · spread of 10+ in either direction · 30+ minutes before the Tabs blend. '
                      'This warning leaves minutes and rankings unchanged.')
    forecast = forecasts.get((TEAM_IDS.get(team), pid))
    if forecast and forecast[1] >= VOLATILITY_MINUTES:
        n, sd, avg, through = forecast
        projection = f'{label} {minutes:g} · ' if minutes is not None else ''
        volatility = dict(label='Forecast volatility', color='volatility',
            detail=f'{row.Player} · forecast volatility {sd:.1f} min\n'
                   f'{projection}Last 5 played {avg:.1f} min\n'
                   'Minutes have been hard to predict in either direction.',
            technical=f'Sample standard deviation of minutes played minus your approved minutes one hour before tip. '
                      f'{n} matched forecasts in up to 10 recent appearances with {team} through {through:%b %d}. '
                      'DNPs and missing or zero forecasts are excluded. Minimum 5 games · cutoff 5.0 minutes. '
                      'Review only. Projections, EV and ranking stay unchanged.')
    return blowout, volatility
