"""Session-only paired prop projections. Nothing here records a pick or a rotation."""
import pandas as pd
import streamlit as st

from approved_minutes import digest
from conditional_rotations import validate
from team_projection_view import TEAM_STATS, team_projection_tables


def follow_activation(state, games, approved):
    """Open the live matchup only for the exact private preview being watched."""
    watching = state.pop('conditional_watching', None)
    if not watching or not approved or state.get('team_projection_view') != 'Conditional IN / OUT':
        return
    case_id, game_key, team, subject, shared, selection, widget = watching
    if (state.get(widget) != case_id or state.get('conditional_file') is not None
            or not any(g['key'] == selection for g in games)):
        return
    for record in approved['approvals']:
        result = record.get('conditional_result')
        if (result and record['game_key'] == game_key and record['team_id'] == team
                and result['player_id'] == subject and pd.Timestamp(record['approved_at']) > shared):
            state['team_projection_view'] = 'One game'
            state['team_projection_game'] = selection
            return


def _tables(case, frames):
    totals, players, warnings = [], {}, []
    for side, (base, before, final) in frames.items():
        summary, _, issues = team_projection_tables(base, before, final, [case.game['Away'], case.game['Home']])
        warnings.extend(f'{side} · {issue}' for issue in issues)
        totals.append(summary[['Team', 'Minutes', *TEAM_STATS]].assign(Scenario=side))
        rows = final.set_index('PLAYER_ID')
        starters = {p['player_id'] for rotation in case.rotation(side).values() for p in rotation if p['starter']}
        view = rows[['Team', 'Player', 'Projected minutes', *TEAM_STATS.values()]].rename(
            columns={'Projected minutes':'Min', **{value:key for key, value in TEAM_STATS.items()}})
        view.insert(2, 'Starter', view.index.isin(starters))
        # A held-out player contributes zero. Never replace missing rates for active players.
        view.loc[view.Min.eq(0), list(TEAM_STATS)] = 0.
        players[side] = view
    teams = pd.concat(totals).sort_values('Team')[['Team', 'Scenario', 'Minutes', *TEAM_STATS]]
    return teams, players, warnings


def _comparison(players, stat):
    inside, outside = players['IN'], players['OUT']
    table = inside[['Team', 'Player']].copy()
    for field in ('Min', stat):
        table[field+' IN'] = inside[field]
        table[field+' OUT'] = outside[field]
        table[field+' Δ'] = table[field+' OUT'] - table[field+' IN']
    active = table['Min IN'].gt(0) | table['Min OUT'].gt(0)
    return table[active].sort_values(stat+' Δ', key=lambda column: column.abs(), ascending=False)


@st.fragment(run_every='30s')
def _display(ui, case, frames, basis):
    # Expire open previews at tip, without polling any sports feeds to refresh the tables.
    if pd.Timestamp.now(tz='UTC') >= case.tip:
        ui.warning('This preview has closed at tip-off.')
        return
    totals, players, issues = _tables(case, frames)
    ui.caption(basis)
    for issue in issues:
        ui.warning(issue)
    side = ui.radio('Scenario', ['Compare', 'IN', 'OUT'], horizontal=True, key='conditional_side_'+case.key)
    ui.markdown(f'**{case.name} · {side}**')
    if side == 'Compare':
        ui.dataframe(totals.round(2), hide_index=True, width='stretch')
        stat = ui.selectbox('Player projection', list(TEAM_STATS), key='conditional_stat')
        ui.caption('Δ is OUT minus IN. Players with the largest changes appear first.')
        table = _comparison(players, stat)
    else:
        ui.dataframe(totals[totals.Scenario.eq(side)].round(2), hide_index=True, width='stretch')
        table = players[side].sort_values(['Team','Starter','Min'], ascending=[True,False,False])
        table = table[table.Min.gt(0)]
    ui.dataframe(table.round(2), hide_index=True, width='stretch')


def render(ui, games, schedule, date, book_name, now, season, approved, project):
    ui.caption('Preview only. Both rotations use your exact minutes without the Tabs blend. '
               'Approved minutes, Sportsbook Edges, tracking and alerts stay unchanged.')
    with ui.expander('Open a conditional file from the NBA model'):
        upload = ui.file_uploader('Upload one IN / OUT file', type=['json'], key='conditional_file')
    linked = upload is None
    source = st.session_state.get('nba_minutes_link', {}).get('conditional_rotations') if linked else [upload.getvalue()]
    cases, duplicates, identities = {}, set(), {}
    for raw in source if isinstance(source, list) else []:
        if linked and isinstance(raw, dict) and raw.get('game_date') != date.isoformat():
            continue
        try:
            case = validate(raw, games, season, now, approved)
        except ValueError as exc:
            ui.warning(str(exc))
            continue
        key = case.game['key'], case.player_id
        if key in cases:
            duplicates.add(key)
        cases[key] = case
        if linked:
            identities[case.key] = raw['game_key'], raw['team_id']
    if duplicates:
        ui.warning('Conflicting versions were skipped. Share a single current pair from the NBA model.')
    options = {c.key:c for key,c in cases.items() if key not in duplicates}
    if not options:
        if linked:
            ui.info('No current IN / OUT pairs on this date. Share one from the NBA model or upload its file above.')
        return

    def label(k):
        c = options[k]
        return f"{c.game['Away']} @ {c.game['Home']} · {c.name} · {c.play_pct:g}% to play"

    # Include the case digest in the selection. Re-sharing changed minutes requires a new choice.
    widget = 'conditional_pair_' + digest([linked, *sorted(options)])
    choice = ui.selectbox('Conditional rotation', list(options), format_func=label, index=None,
                          placeholder='Choose a game and player', key=widget)
    if choice not in options:
        return
    case = options[choice]
    if linked:
        # Remember only identifiers for navigation, never a copy of the minutes.
        st.session_state['conditional_watching'] = (
            choice, *identities[choice], case.player_id, case.shared, case.game['key'], widget)
    stamp = case.shared.tz_convert('America/New_York')
    ui.caption(('Private link' if linked else 'Uploaded file') +
               f' · Shared {stamp:%b %d, %I:%M %p} ET · Clear the selection to close.')
    try:
        frames, basis = project(case, linked, schedule, book_name)
    except ValueError as exc:
        ui.warning(f'Could not project both scenarios. {exc}')
        return
    _display(ui, case, frames, basis)
