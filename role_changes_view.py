"""Browser-private approval controls. The preview never writes a role or a play."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

from role_changes import (ABSENCE, LINEUP, ROLES, STARTERS, FEARS_GROUP, decode_rules,
                          resolve, resolve_starters, fresh)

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
    state['rules'] = rules


def saved_rules(season):
    if st.session_state.get(STATE, {}).get('season') != season:
        state = dict(season=season, rules=[])
        command(state, 'restore')
        st.session_state[STATE] = state
    state = st.session_state[STATE]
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


def _review_controls(ui, state, view, game, preview, report, existing):
    key = 'role_' + _id([view.team, view.day.isoformat(), view.star, view.guards,
                         [c.record() for c in view.changes], existing])
    ui.markdown(f'**{view.team} · {view.name} OUT** · {view.usage:.1%} usage')
    selected = []
    checked = {r['pid'] for r in existing['changes']} if existing else None
    for c in view.changes:
        if ui.checkbox(f'{c.name} · {c.usual} → {ROLES[c.new]}', key=f'{key}_{c.pid}',
                       value=checked is None or c.pid in checked):
            selected.append(c.pid)
        ui.caption(f'{"Starter" if c.starter else "Bench"} · {c.minutes:g} min · '
                   f'{c.exposure:g} previous minutes without {view.name}')
    if not selected:
        ui.caption('Select a suggested role to preview it. Existing approvals stay in effect until removed or replaced.')
        return
    scope = ui.radio('Apply these roles for', [LINEUP, ABSENCE], index=int(bool(existing and existing['scope']==ABSENCE)), horizontal=True, key=key+'_scope')
    condition = ', '.join(f'{c.name} {"starts" if c.starter else "comes off the bench"}'
                          for c in view.changes if c.pid in selected)
    if scope == LINEUP:
        ui.caption(f'Any game this season with {view.name} confirmed out and the same roles in your approved rotation. {condition}.')
    else:
        ui.caption(f'Until {view.name} returns. Starter changes or a change in key playmakers pause the approval.')
    rule = view.approval(selected, scope)
    changes = {r['pid']:r['new'] for r in rule['changes']}
    try:
        original, revised, basis = preview(game, view.team, changes)
        original = original.rename(columns={'FG3M':'3PM'})
        revised = revised.rename(columns={'FG3M':'3PM'})
        records = []
        for c in view.changes:
            if c.pid not in changes:
                continue
            before, after = original.loc[c.pid], revised.loc[c.pid]
            records.append(dict(Player=c.name, **{s:f'{before[s]:.2f} → {after[s]:.2f}'
                if pd.notna(before[s]) and pd.notna(after[s]) else '—'
                for s in ('PTS','REB','AST','3PM','PRA')}))
        ui.caption('Usual → Preview · ' + basis)
        ui.dataframe(pd.DataFrame(records), hide_index=True, width='stretch')
    except (ValueError, KeyError, TypeError, IndexError):
        ui.warning('Projection comparison unavailable. Refresh the game data before approving.')
        return
    if existing == rule or (existing and scope==LINEUP and rule == {**existing, 'day':rule['day']}):
        ui.caption('These roles are already approved.')
        return
    label = 'Replace approval' if existing else 'Approve selected'
    if ui.button(label, type='primary', key=key+'_approve_'+_id(rule), disabled=state['pending']):
        now = pd.Timestamp.now(tz='UTC')
        if not fresh(report, now) or now >= game['GameTimeUTC']:
            ui.warning('The injury report or game time changed. Review the updated slate.')
            return
        save_rules(state, [r for r in state['rules'] if r != existing] + [rule])


def _starter_control(ui, state, roster, games, bundle, report):
    rule = FEARS_GROUP
    if state.get('season') != rule['season']:
        return
    saved = rule in state['rules']
    game = next((g for g in games if rule['team'] in (g['Home'], g['Away'])), None)
    with ui.container(border=True):
        ui.markdown('**NOP · Jeremiah Fears → Secondary Playmaker**')
        ui.caption('Only when Fears, Jalen Green, Michael Porter Jr. and Zion Williamson '
                   'start together in your approved rotation. Otherwise Fears keeps his usual role.')
        if saved:
            _, status = resolve_starters(rule, game, bundle, roster, report)
            ui.caption(f"Approved · {rule['season']} · {status}")
        label = 'Remove Fears approval' if saved else 'Approve Fears for these starters'
        if ui.button(label, key='starting_group_'+_id(rule)+str(saved),
                     disabled=state['pending'] or state['error']):
            remaining = [r for r in state['rules'] if r != rule]
            save_rules(state, remaining if saved else [*remaining, rule])


def render_roles(ui, state, roster, games, review, preview, report, refresh, *, bundle=None):
    ui.subheader('Role Changes')
    ui.caption('Suggestions change offensive matchups only after approval. Your season archetypes and minutes stay intact.')
    if state['pending']:
        ui.caption('Checking saved approvals…')
    if state['error']:
        ui.warning('Browser storage is unavailable or invalid. Check your approvals before continuing. New changes may last only for this session.')
    _starter_control(ui, state, roster, games, bundle, report)
    ui.button('Refresh injury report', key='role_report_retry', on_click=refresh)
    now = pd.Timestamp.now(tz='UTC')
    ready = fresh(report, now)
    if ready:
        stamp = pd.Timestamp(report[0]).tz_convert('America/Denver')
        ui.caption(f'NBA injury report · {stamp:%b %d at %I:%M %p %Z}')
    elif games:
        ui.info('Waiting for an NBA report from the last 30 minutes. Injury-based changes are paused.')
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
    injury_rules = [rule for rule in rules if rule['scope'] != STARTERS]
    if injury_rules:
        ui.markdown('**Your approvals**')
        names = roster.set_index('PLAYER_ID').PLAYER_NAME.to_dict()
        for rule in injury_rules:
            team = rule['team']
            view = views.get(team,(None,None))[0]
            _, status = resolve(rule, view)
            with ui.container(border=True):
                ui.markdown(f"**{team} · {names.get(rule['star'],'Former player')} out** · {rule['scope']} · {status}")
                ui.caption(' · '.join(f"{names.get(r['pid'],'Former player')} → {ROLES[r['new']]} "
                                     f"({'starter' if r['starter'] else 'bench'})" for r in rule['changes']))
                if ui.button('Remove approval', key='role_remove_'+_id(rule), disabled=state['pending']):
                    save_rules(state, [r for r in rules if r != rule])
    if not games:
        ui.info('No upcoming games with approved minutes. Sync your approved rotations for the slate.')
    elif ready:
        choices = {team: (view,game) for team,(view,game) in views.items() if view.changes}
        if choices:
            team = ui.selectbox('Team to review', sorted(choices), key='role_review_team')
            view, game = choices[team]
            existing = next((r for r in injury_rules if r['team']==team and r['star']==view.star), None)
            with ui.container(border=True):
                ui.caption(f"{game['Away']} @ {game['Home']} · {view.day:%b %d}")
                _review_controls(ui, state, view, game, preview, report, existing)
        else:
            ui.caption('No new role suggestions for the current slate.')
        with ui.expander('Team checks'):
            for team,(view,_) in sorted(views.items()):
                ui.caption(f"{team} · {view.reason or 'Ready to review'}")
    with ui.expander('How approvals work'):
        ui.write('An injury suggestion requires a confirmed Out with zero minutes in your approved lineup, at least 25% usage, '
                 'six team appearances, four in the last ten team games and 26 minutes per game over up to ten appearances.')
        ui.write('Guards and wings need 24+ projected minutes and 60+ earlier minutes in completed team games the absent player missed since his team debut. '
                 'The leading creator and shot taker are evaluated using their current rates. Each new opponent gets a fresh matchup calculation.')
        ui.write('Injury approvals default to matching starter or bench assignments and other key absences. '
                 'Unverified reports, lineup conflicts or changes to key playmakers pause injury approvals.')
        ui.write('Starting groups use your approved rotation. The named players must all start, and an Out or Doubtful '
                 'designation for any of them pauses the change. Approvals are saved privately in this browser for this season.')
