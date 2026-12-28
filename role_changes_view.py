"""Browser-private approval controls. The preview never writes a role or a play."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

from role_changes import (ABSENCE, LEGACY_FEARS, LINEUP, MIN_PROJECTED_MINUTES,
                          MIN_SUGGESTION_MINUTES, ROLES, decode_rules, resolve, fresh,
                          game_mode, with_game_mode)

STATE = 'role_change_storage'


@lru_cache(maxsize=1)
def _storage(runtime):
    # Same storage protocol as approved minutes, separate component/key/lifecycle.
    return st.components.v2.component('role_change_storage',
        js=Path(__file__).with_name('approved_minutes_storage.mjs').read_text())


def command(state, action):
    state.update(request=str(uuid4()), action=action, pending=True, error=False, received=None)


def accept(state, reply):
    if not isinstance(reply, dict) or reply.get('request') != state['request']:
        return
    external = reply.get('source') == 'storage'
    if external == state['pending']:
        return
    marker = (reply.get('revision'), reply.get('status'), reply.get('bundle'))
    if marker == state['received']:
        return
    state.update(received=marker, pending=False, error=reply.get('status') != 'ok')
    if state['error']:
        if external:
            state['rules'] = []
        return
    raw = reply.get('bundle')
    rules = decode_rules(raw, state['season'])
    if raw not in (None,'[]') and not rules:
        state['error'] = True
    state['rules'] = [rule for rule in rules if rule != LEGACY_FEARS]


def saved_rules(season):
    if st.session_state.get(STATE, {}).get('season') != season:
        state = dict(season=season, rules=[])
        command(state, 'restore')
        st.session_state[STATE] = state
    state = st.session_state[STATE]
    # A hot reload can retain the already-decoded approval from the old page.
    if LEGACY_FEARS in state['rules']:
        state['rules'] = [r for r in state['rules'] if r != LEGACY_FEARS]
    data = dict(request=state['request'], action=state['action'], pending=state['pending'],
                storage_key=f'nba-props.roles.v1.{season}', bundle=json.dumps(state['rules']))
    reply = _storage(st.runtime.get_instance())(data=data, key='role_storage_bridge',
              default={'reply':None}, height=1, on_reply_change=lambda:None).reply
    accept(state, reply)
    return state


def save_rules(state, rules):
    state['rules'] = rules
    command(state, 'save')
    st.session_state[STATE] = state
    st.rerun()


def _id(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:16]


def _game_switch(ui, state, rule, view, game, report):
    current = game_mode(rule, view)
    key = 'role_mode_' + _id([rule, view.game_key])
    change, reason = resolve(with_game_mode(rule, view, 'On'), view)
    if view.rotation_conflicts:
        ui.warning('Out with minutes · ' + ', '.join(view.rotation_conflicts) +
                   '. Auto pauses. On keeps your rotation as entered.')
    with ui.container(horizontal=True, vertical_alignment='center'):
        ui.markdown(f"**{game['Away']} @ {game['Home']} · {view.day:%b %d} only**")
        for mode in ('Auto', 'On', 'Off'):
            blocked = mode == 'On' and not change
            if ui.button(mode, key=key+'_'+mode, type='primary' if current == mode else 'secondary',
                         disabled=state['pending'] or blocked,
                         help=reason if blocked else None) and current != mode:
                now = pd.Timestamp.now(tz='UTC')
                if now >= game['GameTimeUTC'] or (mode == 'On' and not fresh(report, now)):
                    ui.warning('Refresh the injury report and check tipoff before changing this game.')
                    return
                updated = with_game_mode(rule, view, mode)
                save_rules(state, [updated if r == rule else r for r in state['rules']])
    ui.caption('Auto waits for NBA confirmation. On accepts a pending team report. Off pauses this approval for this game.')


def _review_controls(ui, state, view, game, preview, report, existing):
    approved = {k:v for k,v in existing.items() if k != 'game_modes'} if existing else None
    key = 'role_' + _id([view.team, view.day.isoformat(), view.star, view.guards,
                         [c.record() for c in view.changes],
                         [(c.pid,c.old,c.starter) for c in view.candidates], approved])
    if view.pending_status:
        ui.markdown(f'**{view.team} · If {view.name} sits** · {view.usage:.1%} usage')
        ui.caption(f'B2B back end · 0 approved minutes · {view.pending_status}. '
                   'Auto waits for the NBA to confirm Out and the lineup to match.')
    else:
        ui.markdown(f'**{view.team} · {view.name} OUT** · {view.usage:.1%} usage')
    if view.rotation_conflicts and not existing:
        ui.warning('Out but still in the rotation · ' + ', '.join(view.rotation_conflicts) +
                   '. This preview uses the current minutes. Auto waits for the rotation to match.')
    saved = {r['pid']:r['new'] for r in existing['changes']} if existing else {}
    manual = not view.changes
    if view.changes and view.candidates:
        suggested = {c.pid:c.new for c in view.changes}
        manual = ui.toggle('Choose roles manually', key=key+'_manual',
                           value=any(suggested.get(p) != r for p,r in saved.items()))
    options = view.changes
    if manual:
        ui.caption(f'Preview roles for up to two active guards or wings projected for {MIN_PROJECTED_MINUTES}+ minutes. '
                   'Your season roles stay unchanged.')
        options = []
        for c in sorted(view.candidates, key=lambda player: -player.minutes):
            choices = [c.old] + [v for v in ROLES if v != c.old]
            new = ui.selectbox(f'{c.name} · {c.minutes:g} min · {"Starter" if c.starter else "Bench"}',
                               choices, index=choices.index(saved.get(c.pid,c.old)),
                               format_func=lambda v, old=c.old: ROLES[v] + (' (usual)' if v == old else ''),
                               key=f'{key}_choice_{c.pid}', help=f'{c.exposure:g} previous minutes without {view.name}')
            if new != c.old:
                options.append(c.change(new))
        if len(options) > 2:
            ui.warning('Keep at most two role changes in this approval.')
            return
    selected = []
    for c in options:
        if manual or ui.checkbox(f'{c.name} · {c.usual} → {ROLES[c.new]}', key=f'{key}_{c.pid}',
                                 value=not existing or saved.get(c.pid)==c.new):
            selected.append(c.pid)
        if not manual:
            ui.caption(f'{"Starter" if c.starter else "Bench"} · {c.minutes:g} min · '
                       f'{c.exposure:g} previous minutes without {view.name}')
    if not selected:
        if existing:
            ui.caption('Existing approvals stay in effect until removed or replaced.')
        elif not manual:
            ui.caption('Select a role change to preview it.')
        return
    scope = ui.radio('Apply these roles for', [LINEUP, ABSENCE], index=int(bool(existing and existing['scope']==ABSENCE)), horizontal=True, key=key+'_scope')
    condition = ', '.join(f'{c.name} {"starts" if c.starter else "comes off the bench"}'
                          for c in options if c.pid in selected)
    if scope == LINEUP:
        ui.caption(f'Any game this season with {view.name} confirmed out and the same lineup conditions. {condition}.')
    else:
        ui.caption(f'Until {view.name} returns. Starter changes or a change in key playmakers pause the approval.')
    rule = view.approval(selected, scope, custom={c.pid:c.new for c in options} if manual else None)
    changes = {r['pid']:r['new'] for r in rule['changes']}
    try:
        original, revised, basis = preview(game, view.team, changes)
        original = original.rename(columns={'FG3M':'3PM'})
        revised = revised.rename(columns={'FG3M':'3PM'})
        records = []
        for c in options:
            if c.pid not in changes:
                continue
            before, after = original.loc[c.pid], revised.loc[c.pid]
            records.append(dict(Player=c.name, Role=f'{c.usual} → {ROLES[c.new]}', **{s:f'{before[s]:.2f} → {after[s]:.2f}'
                if pd.notna(before[s]) and pd.notna(after[s]) else '—'
                for s in ('PTS','REB','AST','3PM','PRA')}))
        ui.caption('Usual → Preview · ' + basis)
        ui.dataframe(pd.DataFrame(records), hide_index=True, width='stretch')
    except (ValueError, KeyError, TypeError, IndexError):
        ui.warning('Projection comparison unavailable. Refresh the game data before approving.')
        return
    if approved == rule or (approved and scope==LINEUP and rule == {**approved, 'day':rule['day']}):
        ui.caption('These roles are already approved.')
        return
    label = 'Replace approval' if existing else 'Approve selected'
    if view.pending_status:
        label = 'Replace conditional approval' if existing else 'Approve if confirmed out'
    if view.rotation_conflicts:
        label = 'Replace conditional approval' if existing else 'Approve once rotation matches'
    if ui.button(label, type='primary', key=key+'_approve_'+_id(rule), disabled=state['pending']):
        now = pd.Timestamp.now(tz='UTC')
        if not fresh(report, now) or now >= game['GameTimeUTC']:
            ui.warning('The injury report or game time changed. Review the updated slate.')
            return
        save_rules(state, [r for r in state['rules'] if r != existing] + [rule])


def render_roles(ui, state, roster, games, review, preview, report, refresh, *, lineup_summary=None):
    ui.subheader('Role Changes')
    ui.caption('Suggestions change offensive matchups only after approval. Your season archetypes and minutes stay intact.')
    if lineup_summary:
        lineup_summary()
    if state['pending']:
        ui.caption('Checking saved approvals…')
    if state['error']:
        ui.warning('Browser storage is unavailable or invalid. Check your approvals before continuing. New changes may last only for this session.')
    ui.button('Refresh injury report', key='role_report_retry', on_click=refresh)
    now = pd.Timestamp.now(tz='UTC')
    ready = fresh(report, now)
    if ready:
        stamp = pd.Timestamp(report[0]).tz_convert('America/Denver')
        ui.caption(f'NBA injury report · {stamp:%b %d at %I:%M %p %Z}')
    elif games:
        ui.info('Waiting for an NBA report from the last 30 minutes. Role changes are paused.')
    views = {}
    for game in games:
        if game['GameTimeUTC'] <= now:
            continue
        try:
            for team, view in review(game, report).items():
                views[team] = (view,game)
        except (ValueError, KeyError, TypeError, IndexError):
            ui.caption(f"{game['Away']} @ {game['Home']} · Waiting for verified data.")
    rules = state['rules']
    if rules:
        ui.markdown('**Your approvals**')
        names = roster.set_index('PLAYER_ID').PLAYER_NAME.to_dict()
        for rule in rules:
            team = rule['team']
            view, game = views.get(team,(None,None))
            _, status = resolve(rule, view)
            with ui.container(border=True):
                ui.markdown(f"**{team} · If {names.get(rule['star'],'Former player')} is out** · {rule['scope']} · {status}")
                ui.caption(' · '.join(f"{names.get(r['pid'],'Former player')} → {ROLES[r['new']]} "
                                     f"({'starter' if r['starter'] else 'bench'})" for r in rule['changes']))
                if view and view.game_key and view.day.isoformat() >= rule['day']:
                    _game_switch(ui, state, rule, view, game, report)
                if ui.button('Remove approval', key='role_remove_'+_id(rule), disabled=state['pending']):
                    save_rules(state, [r for r in rules if r != rule])
    if not games:
        ui.info('No upcoming games with approved minutes. Sync your approved rotations for the slate.')
    elif ready:
        choices = {team: (view,game) for team,(view,game) in views.items() if view.changes or view.candidates}
        if choices:
            team = ui.selectbox('Team to review', sorted(choices), key='role_review_team')
            view, game = choices[team]
            existing = next((r for r in rules if r['team']==team and r['star']==view.star), None)
            with ui.container(border=True):
                ui.caption(f"{game['Away']} @ {game['Home']} · {view.day:%b %d}")
                _review_controls(ui, state, view, game, preview, report, existing)
        else:
            ui.caption('No new role suggestions for the current slate.')
        with ui.expander('Team checks'):
            for team,(view,_) in sorted(views.items()):
                ui.caption(f"{team} · {view.reason or 'Ready to review'}")
    with ui.expander('How approvals work'):
        ui.write('Auto requires a confirmed Out with zero minutes in your approved lineup. '
                 'On the second night of a back-to-back, zero approved and projected minutes let you preview changes '
                 'while the team report is pending or the player is Questionable or Doubtful. '
                 'To qualify for review, the absent player needs at least 25% usage, '
                 'six team appearances, four in the last ten team games and 26 minutes per game over up to ten appearances.')
        ui.write(f'You can manually change any active guard or wing projected for {MIN_PROJECTED_MINUTES}+ minutes, '
                 'even if this is the first game the star has missed. '
                 f'Automatic suggestions require {MIN_SUGGESTION_MINUTES}+ minutes in games the star missed after his team debut. '
                 'Each new opponent gets a fresh matchup calculation.')
        ui.write('Choose On for an approved role when you know a player is out before the team files its report. '
                 'On still requires zero approved and projected minutes for the absent player, matching starters '
                 'and unchanged key absences. You can keep your minutes for other players despite a rotation warning. '
                 'Off pauses the approval even after confirmation. Other games default to Auto.')
        ui.write('The default matches the selected players’ starter or bench assignments and other key absences. '
                 'Stale or incomplete data pauses the rule. Approvals are saved privately in this browser for this season.')
