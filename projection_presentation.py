"""Display helpers; leave numeric model inputs and sportsbook calculations intact."""
import math

PROJECTION_GAP_LABEL = 'Projection gap'
PROJECTION_GAP_HELP = ('Percentage difference between our projected average and the price-implied market average. '
                       'This is not win probability or expected return. Rankings still use this gap.')


def negative_ev_badge(row):
    """Display-only warning for the model's side; never alter screening or sorting."""
    side = row.get('Play')
    if side not in ('Over', 'Under'):
        side = row.get('EV side')
    if side not in ('Over', 'Under'):
        return None
    try:
        over, under, push = [float(row.get(key)) for key in ('Exp. P(over)', 'Exp. P(under)', 'Exp. P(push)')]
        odds, line = float(row.get(side + ' odds')), float(row.get('Book line'))
    except (ValueError, TypeError):
        return None
    if (not all(math.isfinite(p) and 0 <= p <= 1 for p in (over, under, push))
            or abs(over + under + push - 1) > 1e-8
            or not math.isfinite(odds) or abs(odds) < 100
            or not math.isfinite(line) or line < 0):
        return None
    win, loss = (over, under) if side == 'Over' else (under, over)
    profit = odds / 100 if odds > 0 else 100 / abs(odds)
    ev = win * profit - loss
    if ev >= -1e-10:  # Ignore floating-point noise at exact break-even.
        return None
    expected = f'{ev * 100:+.2f}%' if ev <= -.00005 else 'negative, less than 0.01%'
    detail = (f'{row.get("Player", "Model pick")} · {side} {line:g} {row.get("Stat", "")} at {odds:+g}.\n'
              f'Model win chance: {win:.1%}. ')
    if push > 1e-8:
        detail += f'Push: {push:.1%}; win chance excluding pushes: {win / (win + loss):.1%}.\n'
        detail += f'Break-even excluding pushes: {1 / (1 + profit):.1%}.\n'
    else:
        detail += f'Break-even: {1 / (1 + profit):.1%}.\n'
    detail += f'Expected return: {expected} per unit risked.\n'
    if win > 0:
        fair_profit = loss / win
        fair_odds = 100 * fair_profit if fair_profit >= 1 else -100 / fair_profit
        detail += f'Model break-even price: about {fair_odds:+.0f}.'
    else:
        detail += 'No finite break-even price at a 0% modeled win chance.'
    return dict(label='Negative EV', color='negative-ev', detail=detail,
                technical=('Uses the displayed experimental probabilities and this side’s quoted odds, conditional on playing. '
                           'EV = P(win) × profit per unit risked − P(loss); pushes return the stake. '
                           'Projection gap compares averages and can be positive while EV is negative. '
                           'This flag does not change projections, ranking order, or play eligibility. '
                           'Like the other table flags, it describes the model’s side, not a reversed save choice.'))


def over_line_label(line, price):
    if not all(math.isfinite(value) for value in (line,price)):
        return '—'
    return f'{line:g} {price:+.0f}'


def matchup_rating(baseline, projected, stat, enabled=True):
    """Five-point opponent lift scale; fewer turnovers/fouls mean favorable."""
    if not enabled or not all(math.isfinite(value) for value in (baseline,projected)) or baseline <= 0:
        return '—'
    lift = round((projected/baseline-1)*100,8)
    if stat in ['TOV','PF']:
        lift = -lift
    if lift >= 10:
        return '5 ⬆️⬆️'
    if lift > 3:
        return '4 ⬆️'
    if lift >= -3:
        return '3 ↔️'
    if lift > -10:
        return '2 ⬇️'
    return '1 ⬇️⬇️'


def player_matchup_rating(player, stat, enabled=True):
    """Grade the archetype effect before team calibration. Threes use shot volume."""
    field = 'FG3A' if stat == '3PM' else stat
    baseline = player.get('Baseline ' + field, math.nan)
    if stat == 'PRA':
        baseline = sum(player.get('Baseline ' + part, math.nan) for part in ('PTS', 'REB', 'AST'))
    adjusted = player.get(field, math.nan)
    if stat == '3PM':
        adjusted = player.get('Pre-team 3PA', adjusted)
    elif stat in ('AST', 'REB'):
        adjusted = player.get('Pre-team ' + stat, adjusted)
    elif stat in ('PTS', 'PRA'):
        adjusted = player.get('Pre-market ' + stat, adjusted)
    return matchup_rating(baseline, adjusted, stat, enabled)
