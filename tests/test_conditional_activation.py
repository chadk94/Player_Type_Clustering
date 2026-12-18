"""Private conditional activations use the ordinary game approval path."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import pandas as pd

from approved_minutes import activated_rotations, approved_absences_for_matchup, validate_bundle
from background_feed import BackgroundFeed
from conditional_preview import follow_activation
from minutes_blend import minutes_plan
from minutes_sync import validate_feed
from tabs_lineups import match_lineups, starting_fives
from test_approved_minutes import example, reseal
from test_background_feed import ImmediateExecutor


GAME = dict(Away='BOS',Home='DET',GameTimeUTC=pd.Timestamp('2026-10-22T01:00Z'),key='selected')
NOW = pd.Timestamp('2026-10-21T20:00Z')


def activated(side):
    bundle, roster = example()
    record = bundle['approvals'][0]
    record['conditional_result'] = dict(player_id=1, side=side, report_at='2026-10-21T07:45:00-04:00')
    if side == 'OUT':
        record['players'][0].update(minutes=0., starter=False, injury_status='Out')
        record['players'][6].update(minutes=40., starter=True)
    return reseal(bundle), roster


class ConditionalActivationTests(unittest.TestCase):
    def test_activation_requires_exact_identity_status_minutes_and_report_timing(self):
        for side in ('IN','OUT'):
            bundle, roster = activated(side)
            self.assertEqual(validate_bundle(bundle,roster,'2026-27'),bundle)
            approved = validate_feed(dict(bundles=[bundle]), roster, '2026-27')
            self.assertEqual(activated_rotations(approved,'BOS','DET',GAME['GameTimeUTC']),
                             {'BOS':f'Approved {side} · Player 1'})
            self.assertEqual(activated_rotations(approved,'DET','BOS',GAME['GameTimeUTC']),
                             {'BOS':f'Approved {side} · Player 1'})
            self.assertFalse(activated_rotations(approved,'DET','BOS',GAME['GameTimeUTC']+pd.Timedelta(days=1)))
            self.assertFalse(activated_rotations(approved,'BOS','CHI',GAME['GameTimeUTC']))
        bundle, roster = activated('IN')
        for changed in [dict(side='Q'),dict(side='OUT'),dict(player_id=7),dict(player_id=True),
                        dict(player_id=11),dict(report_at='2026-10-21T07:45'),
                        dict(report_at='2026-10-21T12:01Z'),dict(report_at=None)]:
            bad=deepcopy(bundle)
            bad['approvals'][0]['conditional_result'].update(changed)
            with self.assertRaises(ValueError):
                validate_feed(dict(bundles=[reseal(bad)]),roster,'2026-27')
        bundle['approvals'][0]['players'][0]['injury_status']='Questionable'
        with self.assertRaises(ValueError):
            validate_feed(dict(bundles=[reseal(bundle)]),roster,'2026-27')
        out, _ = activated('OUT')
        out['approvals'][0]['players'][0]['injury_status']='Doubtful'
        with self.assertRaises(ValueError):
            validate_bundle(reseal(out),roster,'2026-27')

    def test_exact_minutes_and_starters_while_opponent_keeps_blend_then_manual_restores_blend(self):
        for side in ('IN', 'OUT'):
            bundle, roster = activated(side)
            linked = validate_feed(dict(bundles=[bundle]),roster,'2026-27')
            unchanged = deepcopy(linked)
            base, refs = [], []
            for record in linked['approvals']:
                team=record['team']
                for i,p in enumerate(record['players']):
                    base.append({'PLAYER_ID':p['player_id'],'Team':team,'Projected minutes':p['minutes']})
                    tabs = [30.,42.,42.,42.,42.,42.,0.]
                    if side=='IN' and team=='BOS':
                        tabs=[0.,38.,38.,38.,40.,46.,40.]
                    refs.append(dict(PLAYER_ID=p['player_id'],Team=team,Opponent='DET' if team=='BOS' else 'BOS',
                        game_date='2026-10-21',minutes=tabs[i],source='TabsNBA',updated_at=NOW.isoformat(),
                        independent=True,source_status='Out' if i==0 and tabs[i]==0 else 'Projected'))
            refs, base = pd.DataFrame(refs), pd.DataFrame(base)
            absences = approved_absences_for_matchup(linked,'DET','BOS',GAME['GameTimeUTC'])
            active = activated_rotations(linked,'DET','BOS',GAME['GameTimeUTC'])
            plan, meta = minutes_plan(base,refs,GAME,NOW,approved_absences=absences,activated=active)
            self.assertEqual(set(plan['blended']),set(range(11,18)))
            self.assertEqual(plan['blended'][11],35.)
            self.assertEqual(plan['yours'][1],40. if side=='IN' else 0.)
            self.assertEqual(plan['tabs'][1],0. if side=='IN' else 30.)
            self.assertTrue(meta['Minutes comparison available'].all())
            self.assertTrue(meta.loc[meta.Team.eq('BOS'),'Minutes blend status'].str.startswith('Approved '+side).all())
            self.assertTrue(meta.loc[meta.Team.eq('DET'),'Minutes blend status'].str.startswith('50/50').all())
            no_refs, info = minutes_plan(base,None,GAME,NOW,activated=active)
            self.assertFalse(no_refs['blended'])
            self.assertFalse(info['Minutes comparison available'].any())
            self.assertTrue(info.loc[info.Team.eq('BOS'),'Minutes blend status'].str.startswith('Approved '+side).all())
            team = linked['approvals'][0]
            tab_ids = {2,3,4,5,6}
            card = dict(team='BOS', opponent='DET', day='2026-10-21', names=[f'Player {i}' for i in tab_ids],status='confirmed')
            self.assertEqual(match_lineups([card],linked,roster,'2026-10-21'),{})
            stale = {(team['game_key'],'BOS'):('confirmed',tab_ids)}
            expected = {p['player_id'] for p in team['players'] if p['starter']}
            self.assertEqual(starting_fives(GAME,linked,stale)['BOS'],('Approved '+side,expected))
            self.assertEqual(linked,unchanged)
            manual = bundle['approvals'][0]
            del manual['conditional_result']
            manual['approval_version'] += 1
            new = validate_feed(dict(bundles=[reseal(bundle)]),roster,'2026-27')
            self.assertNotEqual(new['bundle_id'],linked['bundle_id'])
            self.assertFalse(activated_rotations(new,'BOS','DET',GAME['GameTimeUTC']))
            self.assertEqual(match_lineups([card],new,roster,'2026-10-21'),stale)

    def test_sync_replaces_hypothetical_with_verified_approval_and_drops_stale_previews(self):
        from streamlit.testing.v1 import AppTest
        stub = '''
import streamlit as st
from types import SimpleNamespace
from unittest.mock import patch
from minutes_sync import render_sync
from test_approved_minutes import example
from test_conditional_activation import activated
new,roster = activated('OUT')
connection='https://script.google.com/macros/s/example/exec#'+'c'*64
if 'nba_minutes_link' not in st.session_state:
    st.session_state['nba_minutes_link']=dict(ready=True,connection=connection,conditional_rotations=[{'case_id':'preview'}])
    st.session_state['custom_minutes_1']=40
    st.session_state['team_projection_snapshots']={'stale':'preview'}
with patch('minutes_sync.connection_component',return_value=lambda **kw: SimpleNamespace(connection={'ready':True,'connection':connection})), patch('minutes_sync.read_feed',return_value={'bundles':[new]}):
    render_sync(roster,'2026-27')
'''
        with patch('minutes_sync.minutes_feed_worker',return_value=BackgroundFeed(ImmediateExecutor())):
            app = AppTest.from_string(stub).run(timeout=10)
        self.assertFalse(app.exception)
        linked = app.session_state['nba_minutes_link']
        self.assertIsNone(linked['conditional_rotations'])
        self.assertEqual(linked['bundle']['approvals'][0]['conditional_result']['side'],'OUT')
        self.assertEqual(linked['bundle']['approvals'][0]['players'][0]['minutes'],0)
        self.assertNotIn('custom_minutes_1',app.session_state)
        self.assertNotIn('team_projection_snapshots',app.session_state)

    def test_follow_only_matching_activated_preview(self):
        approved, _ = activated('OUT')
        rec = approved['approvals'][0]
        watching=('preview',rec['game_key'],rec['team_id'],1,pd.Timestamp('2026-10-21T11:00Z'),'selected','conditional_pair')
        def route(**overrides):
            state=dict(conditional_watching=watching,conditional_pair='preview',team_projection_view='Conditional IN / OUT')
            state.update(overrides)
            follow_activation(state,[GAME],approved)
            return state
        self.assertEqual(route()['team_projection_game'],'selected')
        self.assertEqual(route()['team_projection_view'],'One game')
        for options in [dict(conditional_file=True),dict(conditional_pair='other'),dict(team_projection_view='All games'),
                        dict(conditional_watching=(*watching[:3],2,*watching[4:])),
                        dict(conditional_watching=(*watching[:4],NOW,*watching[5:]))]:
            self.assertNotIn('team_projection_game',route(**options))
