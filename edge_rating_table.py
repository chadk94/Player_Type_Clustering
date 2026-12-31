"""Edge-ranked tables with one-click confidence controls and matchup evidence."""
from collections import defaultdict
from functools import lru_cache
from math import isfinite
from pathlib import Path

import pandas as pd
import streamlit as st

from edge_calculation_cache import GameCalculationCache
from edge_minutes_flags import forecast_index, minute_context, minutes_badges
from matchup_projections import RECENT_OPPONENT_GAMES
from matchup_evidence import peer_panels
from points_probability import PROBABILITY_COLUMNS
from projection_presentation import PROJECTION_GAP_LABEL, PROJECTION_GAP_HELP, negative_ev_badge
from sportsbook_edges import EV_EPSILON
from sportsbook_lines import comparison_style, PLAY_THRESHOLD_PCT, OVER_ONLY_QUOTE_BASES, MILESTONE_UNITS
from todays_plays import edge_pick

EDGE_TABLE_UI_VERSION = 'minutes_ev_v4'

PLAYER_PREVIEW_STATS = {'PTS': 'PTS', 'REB': 'REB', 'AST': 'AST', '3PM': 'FG3M',
                        'STL': 'STL', 'BLK': 'BLK', 'TOV': 'TOV', 'PF': 'PF', 'PRA': 'PRA'}
PLAY_DETAILS = {'3PA':'FG3A', 'OREB':'OREB', 'DREB':'DREB',
                'FGM':'FGM', 'FGA':'FGA', 'FTM':'FTM', 'FTA':'FTA'}

# Match the component statistics used by apply_matchup, including the attempts
# effect on made threes. Keep the two rebound populations separate.
ROLE_STATS = {
    'PTS': {'Off': ('PTS',)}, 'AST': {'Off': ('AST',)},
    '3PM': {'Off': ('FG3A',)}, 'STL': {'Def': ('STL',)}, 'BLK': {'Def': ('BLK',)},
    'REB': {'Off': ('OREB',), 'Def': ('DREB',)},
    'PRA': {'Off': ('PTS', 'AST', 'OREB'), 'Def': ('DREB',)},
}
FORMATS = {'Projected minutes': '.1f', 'Reference minutes': '.1f', 'Good-to minutes': 'g', 'Projected': '.2f', 'Recent role': '.2f',
           'Recent change %': '+.1f', 'Book implied total': '.2f', 'Edge %': '+.2f',
           'Over odds': '+.0f', 'Under odds': '+.0f', **{key: '.1%' for key in PROBABILITY_COLUMNS}}
HEADER_LABELS = {'Rank':'Player #', 'Projected minutes':'Min', 'Reference minutes':'Ref. min',
                 'Edge %': PROJECTION_GAP_LABEL,
                 'Good-to minutes':'Good-to min', 'Minutes cushion':'Cushion',
                 'Matchup rating':'Matchup', 'Review flags':'Flags', 'Projected':'Projection',
                 'Book line (Over)':'Line / Over odds', 'Book implied total':'Implied total',
                 'Exp. P(over)':'Over %', 'Exp. P(under)':'Under %', 'Exp. P(push)':'Push %'}
HEADER_HELP = {
    'Player':'Hover over a name or photo for the full projection. Minutes unverified means the minutes comparison is incomplete. Q marks an availability risk for the listed props. Q? means the injury check is incomplete. Forecast volatility marks a standard deviation of 5+ minutes in past forecast errors. Click a badge for details.',
    'Projected minutes':'Hover or click to compare your projected minutes with TabsNBA and the minutes used by the model.',
    'Rank':'Player rank in this list, based on their highest qualifying EV. All their displayed props stay together.',
    'Edge %': PROJECTION_GAP_HELP,
    'EV %':'Expected net profit per $100 risked at the quoted odds, using the current modeled win/loss probabilities. Pushes return the stake. Positive EV qualifies; highest EV first within each player group.',
    'Good-to minutes':'Last positive EV at these odds as minutes fall for an Over or rise for an Under. Only this player’s minutes change. Stops at the first break-even or negative result in half-minute steps.',
    'Minutes cushion':'Minutes from the current projection to the last positive EV at the displayed price. Zero means the next half-minute step does not qualify or the grid ends.',
    'Matchup rating':'1 = poor, 3 = average, 5 = excellent. Hover for 3 recent similar-player performances; click for up to 10.',
    'Review flags':'Blowout risk covers Overs at 30+ minutes with a 10+ point spread. Minutes risk means negative EV or zero minutes with your rotation or TabsNBA’s. Green ROLE + supports this side and purple ROLE works against it. Tabs agrees or disagrees beyond a 5% price-adjusted gap. History + supports the pick and History − opposes it. Click a badge for details.',
    'Book line (Over)':'Sportsbook line followed by the Over price. Under prices appear in the next column.',
    'Exp. P(over)':'Experimental probability of going Over, conditional on playing. Whole-number lines can push.',
    'Exp. P(under)':'Experimental probability of going Under, conditional on playing. Whole-number lines can push.',
}


def minutes_popup(row):
    """Show the same quoted bet under each rotation, or explain a missing comparison."""
    def finite(value):
        return isinstance(value, (int, float)) and isfinite(value)

    def ev_label(ev):
        if not finite(ev):
            return 'EV unavailable'
        if abs(ev) <= EV_EPSILON:
            return 'Break-even'
        if abs(ev) < .005:
            return 'EV between −0.01% and 0%' if ev < 0 else 'EV between 0% and +0.01%'
        return f'{ev:+.2f}% EV'

    # Non-positive EV leaves Play blank, but the review still tested a side.
    side = row.get('EV side') or row.get('Play', '')
    if row.get('Tabs minutes saved',False):
        return dict(detail='Your projection is still using your minutes averaged with the last saved Tabs minutes. Tabs is not currently showing a fresh, complete rotation for this team. Show all teams in Tabs or reconnect it to refresh the minutes check.',
                    technical=str(row.get('Minutes detail','')))

    if row.get('Minutes comparison mode') == 'Both sources':
        units = {'PTS':'points','REB':'rebounds','AST':'assists','3PM':'threes','PRA':'PRA',
                 'STL':'steals','BLK':'blocks'}.get(row.get('Stat'), row.get('Stat',''))
        parts = []
        for name, label in [('Your','Your minutes'),('Tabs','TabsNBA minutes')]:
            minutes, projection = row.get(name+' minutes'), row.get(name+' minutes projection')
            if finite(minutes) and minutes == 0:
                parts.append(f'{label}: 0 min · no active projection')
            elif finite(minutes):
                estimate = f'{projection:.2f} {units}' if finite(projection) else 'unavailable'
                parts.append(f'{label}: {minutes:.1f} min → {estimate} · {ev_label(row.get(name+" minutes EV %"))}')
        if len(parts) == 2 and row.get('Minutes flag') != 'Unchecked':
            line, odds = row.get('Book line'), row.get(side+' odds')
            if finite(line) and finite(odds):
                parts.insert(0, f'{side} {line:g} {row["Stat"]} at {odds:+g}')
            parts.append(f'Blended model: {row["Projected minutes"]:.1f} min → {row["Projected"]:.2f} {units}'
                         + (f' · {ev_label(row["EV %"])}' if finite(row.get('EV %')) else ''))
            summary = '\n'.join(parts)
        elif len(parts) == 2 and row.get('Minutes EV checked', False):
            summary = 'Couldn’t verify EV for both rotations.\n' + '\n'.join(parts)
        else:
            summary = 'We need complete, current minutes from both your rotation and TabsNBA to check this bet. Your minutes stay in use where the blend is unavailable.'
        return dict(detail=summary, technical=str(row.get('Minutes detail','')))

    reference = row.get('Reference minutes')
    original = row.get('Projected minutes')
    has_reference = finite(reference)
    if has_reference and finite(original):
        summary = (f'Your projection uses {original:g} minutes. '
                   f'{row.get("Reference source", "The comparison source")} has {reference:g} minutes.')
    else:
        summary = 'We haven’t verified your minutes against another source.'
    minutes = row.get('Minutes test minutes')
    value, edge = row.get('Minutes test projection'), row.get('Minutes test edge %')
    units = {'PTS':'points', 'REB':'rebounds', 'AST':'assists', '3PM':'threes',
             'STL':'steals', 'BLK':'blocks', 'PRA':'points + rebounds + assists'}.get(row.get('Stat'), row.get('Stat', ''))
    if finite(minutes) and finite(value) and 'Minutes test EV %' in row:
        outcome = ev_label(row['Minutes test EV %']) if minutes else 'no active projection'
        summary += f' At {minutes:g} min, the model projects {value:.2f} {units} · {outcome}.'
    elif all(finite(x) for x in (minutes, value, edge)) and side in ('Over', 'Under'):
        edge_label = f'{edge:.2f}' if round(edge, 1) == PLAY_THRESHOLD_PCT and edge != PLAY_THRESHOLD_PCT else f'{edge:.1f}'.rstrip('0').rstrip('.')
        if edge_label == '-0':
            edge_label = '0'
        summary += (f' If he plays {minutes:g} minutes, we still project {value:.2f} {units}, '
                    f'leaving a {edge_label}% {side} projection gap.')
        if not has_reference:
            summary += ' The minutes check is still pending.'
    else:
        summary += ' We couldn’t complete the minutes stress test. The minutes check is still pending.'
    technical = str(row.get('Minutes detail', 'Minutes review unavailable.'))
    technical += '\nThe tested minutes are a what-if scenario, not a new minutes forecast.'
    return dict(detail=summary, technical=technical)


def role_popup(row):
    """Explain the existing role check without changing any model values."""
    stat = row.get('Stat')
    role, units = {
        'PTS': ('scoring', 'points'), '3PM': ('three-point shooting', 'threes'),
        'AST': ('passing', 'assists'), 'PRA': ('scoring and passing', 'points + rebounds + assists'),
        'REB': ('rebounding', 'rebounds'), 'STL': ('defensive', 'steals'),
        'BLK': ('defensive', 'blocks'),
    }.get(stat, ('playing', str(stat)))
    technical = str(row.get('Role detail', 'Recent role history unavailable.'))
    if stat in ('PTS', '3PM'):
        technical = technical.replace(' Passing-opportunity trend unavailable; assists not inferred from raw assist counts.', '')
    player = row.get('Player', 'This player')
    value, edge = row.get('Recent test projection'), row.get('Recent test edge %')
    # Match the direction assessed by assess_edges even for non-qualifying lines.
    side = row.get('EV side') or row.get('Play')
    valid = all(isinstance(x, (int, float)) and isfinite(x) for x in (value, edge))
    if row.get('Role flag') == 'ROLE +' and valid and side in ('Over', 'Under'):
        baseline = row['Projected']
        summary = (f'{player}’s recent {role} trend supports this {side}.\n'
                   f'At the same minutes, the model projects {baseline:.2f} {units}. '
                   f'The recent trend suggests {value:.2f} ({value-baseline:+.2f}).\n'
                   f'The resulting {side} projection gap is {edge:+.1f}%.')
    elif row.get('Role flag') == 'ROLE' and valid and side in ('Over', 'Under'):
        # Preserve the strict cutoff even when a rounded number looks like 5.0%.
        edge_label = f'{edge:.2f}' if round(edge, 1) == PLAY_THRESHOLD_PCT and edge != PLAY_THRESHOLD_PCT else f'{edge:.1f}'
        outcome = ('still clears' if edge > PLAY_THRESHOLD_PCT else 'no longer clears')
        if stat == 'REB':
            trend = row.get('Rebound trend %')
            direction = f' ({"down" if trend < 0 else "up"} {abs(trend):.1f}% per minute)' if pd.notna(trend) else ''
            summary = (f'{player}’s recent rebounding trend works against this {side}{direction}. '
                       f'The recent-rate projection is {value:.1f} rebounds at your projected minutes. '
                       f'The remaining {edge_label}% {side} projection gap {outcome} your {PLAY_THRESHOLD_PCT:g}% cutoff.')
        elif stat in ('AST', 'PRA') and isinstance(row.get('Projected'), (int, float)) and isfinite(row['Projected']):
            summary = (f'{player}’s recent {role} role works against this {side}. '
                       f'At the same minutes, the recent-role estimate is {value:.2f} {units} '
                       f'compared with the model’s {row["Projected"]:.2f}. '
                       f'The {side} projection gap is {edge_label}%.')
        else:
            summary = (f'{player}’s recent {role} role weakens this {side}. '
                       f'The recent-role projection is {value:.1f} {units}. '
                       f'The {edge_label}% {side} projection gap {outcome} your {PLAY_THRESHOLD_PCT:g}% cutoff.')
    elif stat in ('STL', 'BLK'):
        summary = (f'Recent-role checks for {units} aren’t available yet. '
                   'This bet has not passed the role check.')
    elif row.get('Role flag') == 'Unchecked':
        summary = f'{player}’s {role}-role check is pending. ' + technical.split('\n')[0]
    else:
        summary = (f'{player}’s recent {role} role couldn’t be fully checked. '
                   'There isn’t enough reliable recent data to assess this bet’s role risk.')
    return dict(detail=summary, technical=technical)


def rating_detail(stat, player, opponent, effects):
    sections = []
    window = None
    for side, stats in ROLE_STATS[stat].items():
        name = player.get(side + 'Archetype')
        cluster = player.get(side + 'Cluster')
        recent = (effects.get((side, int(cluster), opponent), {}).get('recent', {})
                  if pd.notna(cluster) else {})
        if recent:
            window = recent['games']
        role = 'Offense' if side == 'Off' else 'Defense'
        lines = [f"{role} · {name if pd.notna(name) else 'Unassigned'}"]
        by_count = defaultdict(list)
        for key in stats:
            value = recent.get('stats', {}).get(key)
            if value is not None:
                average, n = value
                label = '3PA' if key == 'FG3A' else key
                by_count[n].append(f'{average:.1f} {label}')
        for n, values in by_count.items():
            lines.append(' · '.join(values) + f" ({n} player appearance{'s' if n != 1 else ''})")
        if not by_count:
            lines.append('No qualifying results in the available box scores.')
        else:
            missing = [key for key in stats if key not in recent['stats']]
            if missing:
                lines.append('No recent sample for ' + ', '.join(missing) + '.')
        sections.append('\n'.join(lines))
    period = f"last {window} available game{'s' if window != 1 else ''}" if window else f'up to {RECENT_OPPONENT_GAMES} recent games'
    basis = 'Rating uses 3PA per 36 versus the archetype’s usual rate.\n\n' if stat == '3PM' else ''
    return basis + f'vs {opponent} · {period} this season\nAverage per 36 minutes · 5+ minutes played\n\n' + '\n\n'.join(sections)


def group_player_edges(edges):
    """Group displayed props by identity, ranking players by their best remaining EV."""
    if edges.empty:
        return edges.copy()
    metric = 'EV %' if 'EV %' in edges else 'Edge %'
    ordered = edges.sort_values([metric, 'Player', 'Stat'],
                                ascending=[False, True, True], na_position='last', kind='stable')
    identity = (['Event ID'] if 'Event ID' in ordered else []) + ['Team', 'PLAYER_ID']
    return pd.concat([rows.assign(Rank=rank) for rank, (_, rows) in enumerate(
        ordered.groupby(identity, sort=False, dropna=False), start=1)], ignore_index=True)


def minutes_source_detail(row, *, include_gap=False):
    """Show source allocations, including valid zeroes, without new calculations."""
    def valid_minutes(field):
        try:
            value = float(row.get(field))
            return value if isfinite(value) and 0 <= value <= 48 else None
        except (TypeError, ValueError):
            return None

    def fmt(value):
        return f'{value:.1f} min' if value is not None else 'Unavailable'

    yours, tabs = valid_minutes('Your minutes'), valid_minutes('Tabs minutes')
    fallback = include_gap and str(row.get('Your minutes source')) == 'Season average'
    label = 'Season average' if fallback else 'Your projection'
    lines = [f'{label}: {fmt(yours)}', f'TabsNBA projection: {fmt(tabs)}']
    if include_gap and yours is not None and tabs is not None:
        gap = round(yours - tabs, 1)
        difference = f'{gap:+.1f}' if gap else '0.0'
        lines.append(f'{"Avg" if fallback else "You"} − TABS: {difference} min')
    lines.append(f'Used by model: {fmt(valid_minutes("Projected minutes"))}')
    injury = str(row.get('Approved injury status', ''))
    if injury in ('Out', 'Doubtful'):
        lines.append(f'Your approved rotation lists this player as {injury.lower()}; model minutes stay at 0 even if Tabs still projects minutes.')
    basis = str(row.get('Tabs minutes basis', ''))
    if basis.startswith('Assumed 0'):
        lines.append('TabsNBA’s 0 is inferred from its complete rotation; this player was not listed.')
    elif basis == 'Explicit OUT':
        lines.append('TabsNBA lists this player as OUT.')
    status = str(row.get('Minutes blend status', ''))
    saved = row.get('Tabs minutes saved', False)
    if pd.notna(saved) and saved:
        stamp=pd.to_datetime(row.get('Tabs source time'),utc=True,errors='coerce')
        time=stamp.tz_convert('America/Denver').strftime('%b %d at %I:%M %p %Z') if pd.notna(stamp) else 'the last successful connection'
        lines.append(f'Using saved Tabs minutes from {time}; live check pending.')
    if status.startswith(('Pending', 'Approved IN', 'Approved OUT')):
        lines.append(status)
    return '\n'.join(lines)


def player_projection_cards(projections):
    """Format the loaded final game frame, independently of qualifying prop filters."""
    if projections is None or projections.empty:
        return {}

    def number(value, decimals=2):
        try:
            value = float(value)
            return f'{value:.{decimals}f}' if isfinite(value) and value >= 0 else '—'
        except (ValueError, TypeError):
            return '—'

    cards = {}
    identity = (['Event ID'] if 'Event ID' in projections else []) + ['PLAYER_ID', 'Team', 'Opponent']
    for key, rows in projections.groupby(identity, sort=False):
        if len(rows) != 1:
            continue  # Never pick an arbitrary conflicting game projection.
        row = rows.iloc[0]
        cards[key] = dict(player=str(row.Player), team=str(row.Team), opponent=str(row.Opponent),
                          minutes=number(row.get('Projected minutes'), 1),
                          minutesDetail=minutes_source_detail(row),
                          stats=[dict(stat=label, value=number(row.get(field)))
                                 for label, field in PLAYER_PREVIEW_STATS.items()])
        # Combine final, unrounded components. Never substitute zero for a missing projection.
        details = []
        for label, left, right in [('P+R','PTS','REB'), ('P+A','PTS','AST'), ('R+A','REB','AST')]:
            a, b = row.get(left), row.get(right)
            value = '—' if '—' in (number(a), number(b)) else number(float(a) + float(b))
            details.append(dict(stat=label, value=value))
        details.extend(dict(stat=label, value=number(row.get(field))) for label, field in PLAY_DETAILS.items())
        cards[key]['details'] = details
        if pd.notna(row.get('Offensive archetype')):
            cards[key]['role'] = str(row['Offensive archetype'])
        if pd.notna(row.get('Approved role')):
            cards[key]['approvedRole'] = int(row['Approved role'])
    return cards


def player_review_badge(label, color, entries):
    """Combine identical explanations while retaining the props each warning affects."""
    badge = dict(label=label, color=color, detail='')
    for field in ('detail', 'technical'):
        reasons = defaultdict(list)
        for prop, popup in entries:
            text = popup.get(field)
            if isinstance(text, str) and text and prop not in reasons[text]:
                reasons[text].append(prop)
        if reasons:
            badge[field] = '\n\n'.join(f'{" · ".join(props)}\n{text}' for text, props in reasons.items())
    return badge


def review_badges(row):
    """Keep prop-specific reasons separate until the Edges table groups player cells."""
    badges=[]
    per_player = []
    value_warning = negative_ev_badge(row)
    if value_warning:
        badges.append(value_warning)
    for flag,title,color in [('Minutes','MIN','minutes'),('Role','ROLE','role'),('Injury','Q','injury')]:
        status=row.get(flag+' flag')
        if flag == 'Role' and status == 'ROLE +':
            badges.append(dict(label=status, color='role-support', **role_popup(row)))
        elif status in ('MIN','ROLE','Q','Unchecked'):
            by_player = flag == 'Injury'
            if flag == 'Minutes':
                saved = row.get('Tabs minutes saved', False)
                by_player = status == 'Unchecked' and not saved
                label = 'Saved Tabs minutes' if saved else 'Minutes unverified' if by_player else 'Minutes risk'
                popup = minutes_popup(row)
            else:
                label = title if status != 'Unchecked' else title + '?'
                popup = role_popup(row) if flag == 'Role' else dict(detail=row.get('Injury detail','Unchecked'))
            badge_color = color if status != 'Unchecked' else 'unchecked'
            target = per_player if by_player else badges
            target.append(dict(label=label, color=badge_color, **popup))
    tabs_badges = {'OPPOSES': ('Tabs disagrees', 'tabs'),
                   'Agrees': ('Tabs agrees', 'tabs-agrees'),
                   'Neutral': ('Tabs neutral', 'tabs-neutral')}
    if row.get('Tabs projection flag') in tabs_badges:
        label, color = tabs_badges[row['Tabs projection flag']]
        badges.append(dict(label=label, color=color,
                           detail=row.get('Tabs projection detail',''),
                           technical=row.get('Tabs projection technical','')))
    if row.get('History flag') in ('HISTORY', 'SUPPORTS'):
        supports = row['History flag'] == 'SUPPORTS'
        badges.append(dict(label='History +' if supports else 'History −',
                           color='history-support' if supports else 'history', popupStyle='history',
                           detail=row.get('History detail',''), technical=row.get('History technical','')))
    if not badges and not per_player and 'Review group' in row:
        badges.append(dict(label='✓' if row.get('Robust play') else 'Review',color='clear' if row.get('Robust play') else 'unchecked',detail=row.get('Review detail','')))
    return badges, per_player


def warning_snapshot(badges):
    """Only actionable concerns and incomplete checks belong on the private shortlist."""
    return [dict(label=b['label'], color=b['color'], detail=b['detail']) for b in badges
            if b and b['color'] in {'negative-ev', 'minutes', 'role', 'injury', 'tabs', 'history',
                                   'unchecked', 'volatility', 'blowout'} and b['label'] != 'Review']


def table_payload(edges, columns, roster, effects, team, game, book, day, projections=None, games=None,
                  forecast_review=None):
    players = roster.set_index('PLAYER_ID')
    cards = player_projection_cards(projections)
    context = minute_context(projections)
    forecasts = forecast_index(forecast_review, day)
    output = []
    player_reviews = defaultdict(list)
    grouped = group_player_edges(edges)
    counts = grouped['Rank'].value_counts()
    last_rank = None
    for _, row in grouped.iterrows():
        first_for_player = row.Rank != last_rank
        if first_for_player:
            player_index = len(output)
        event = games[row['Event ID']] if games is not None else game
        card_key = ((row['Event ID'],) if games is not None else ()) + (row.PLAYER_ID, row.Team, row.Opponent)
        card = cards.get(card_key)
        raw = row[columns]
        values = [None if pd.isna(v) else v for v in raw.tolist()]
        labels = []
        for col, v in zip(columns, values):
            if v is None:
                labels.append('—')
            elif col == 'Minutes cushion':
                labels.append(f'{v:.2f}'.rstrip('0').rstrip('.'))
            elif col == 'EV %':
                side = f" ({row['EV side']})" if not row.Play else ''
                labels.append(f'{v:+.2f}%{side}')
            elif col in FORMATS:
                labels.append(format(v, FORMATS[col]) + ('%' if col in ('Edge %', 'Recent change %') else ''))
            else:
                labels.append(str(v))
            if col == 'Book line (Over)' and row.get('Quote basis') in OVER_ONLY_QUOTE_BASES:
                labels[-1] += f' · {row["Book line"] + .5:g}+ {MILESTONE_UNITS[row.Stat]}'
        player = players.loc[row.PLAYER_ID] if row.PLAYER_ID in players.index else {}
        if card and 'approvedRole' in card:
            from role_changes import ROLES
            cluster = card['approvedRole']
            player = {**dict(player), 'OffCluster':cluster, 'OffArchetype':ROLES[cluster]}
        badges, per_player = review_badges(row)
        for badge in per_player:
            side = row.get('EV side') or row.Play
            line = row.get('Book line')
            prop = f'{side} {line:g} {row.Stat}' if pd.notna(line) else f'{side} {row.Stat}'
            player_reviews[player_index, badge['label'], badge['color']].append((prop, badge))
        blowout, volatility = minutes_badges(row, context, forecasts, book)
        if blowout:
            badges.append(blowout)
        pick = edge_pick(row, event, book, day)
        reverse = edge_pick(row, event, book, day, reverse=True)
        reverse_warnings = []
        if reverse:
            # Never apply a directional warning about the model's side to the other side.
            opposite = row.copy()
            opposite['Play'] = opposite['EV side'] = reverse['side']
            reverse_blowout, _ = minutes_badges(opposite, context, {}, book)
            reverse_warnings = warning_snapshot([negative_ev_badge(opposite), reverse_blowout, volatility,
                *(b for b in per_player if b['color'] == 'unchecked')])
        output.append(dict(pick=pick, reversePick=reverse,
                           pickWarnings=warning_snapshot([*per_player, volatility, *badges]),
                           reverseWarnings=reverse_warnings,
                           values=values, labels=labels, styles=comparison_style(raw),
                           quoteDetail=(f'FanDuel alternate / X+ {MILESTONE_UNITS.get(row.Stat, row.Stat)}, equivalent to this Over line. No Under price is used for this fallback. '
                                        'The implied total retains the quoted margin; no vig removal is assumed.'
                                        if row.get('Quote basis') in OVER_ONLY_QUOTE_BASES else ''),
                           playerId=int(row.PLAYER_ID),
                           projection=card if first_for_player else None,
                           playerBadges=[volatility] if first_for_player and volatility else [],
                           minutesDetail=card['minutesDetail'] if card else 'Minutes comparison unavailable for this game.',
                           playerRowSpan=int(counts[row.Rank]) if first_for_player else 0,
                           detail=rating_detail(row.Stat, player, row.Opponent, effects),
                           matchup=peer_panels(row.Stat, player, row.Opponent, effects,
                                              ROLE_STATS[row.Stat], event.get('GameTimeUTC')),
                           reviewBadges=badges))
        last_rank = row.Rank
    for (index, label, color), entries in player_reviews.items():
        badges = output[index]['playerBadges']
        badge = player_review_badge(label, color, entries)
        if label in ('Q', 'Q?'):
            badges.insert(0, badge)
        else:
            badges.append(badge)
    return dict(columns=columns, rows=output, team=team,
                headers=[HEADER_LABELS.get(c,c) for c in columns],
                headerHelp=[HEADER_HELP.get(c,c) for c in columns])


@lru_cache(maxsize=1)
def _component(runtime, ui_version):
    # A control release must replace the registered frontend, even in a warm session.
    return st.components.v2.component('sportsbook_edge_table_' + ui_version, html='<section></section>',
        css=Path(__file__).with_suffix('.css').read_text() + Path(__file__).with_name('review_badges.css').read_text(),
        js=Path(__file__).with_name('play_storage.mjs').read_text()+'\n'+Path(__file__).with_suffix('.mjs').read_text())


def render_edge_table(edges, columns, roster, effects, team, game, book, day, projections, games=None):
    # Browser components remount on game switches. Reuse their display payload,
    # including peer history, without caching UI calls or anyone's saved picks.
    memo = st.session_state.get('edge_table_payload_cache')
    if memo is None or memo[0] is not roster or memo[1] is not effects:
        memo = (roster, effects, GameCalculationCache())
        st.session_state['edge_table_payload_cache'] = memo
    display_edges = edges.drop(columns='Review captured UTC', errors='ignore')
    review = st.session_state.get('nba_minutes_link', {}).get('forecast_review')
    payload = memo[2].get((EDGE_TABLE_UI_VERSION, display_edges, columns, team, game, book, day, projections, games, review),
        pd.Timestamp(0), lambda: table_payload(display_edges, columns, roster, effects, team, game, book, day, projections, games, review))
    _component(st.runtime.get_instance(), EDGE_TABLE_UI_VERSION)(data=payload,
                                          key='sportsbook_edge_table_' + team)
