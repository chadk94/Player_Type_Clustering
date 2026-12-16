"""Approval scope, withdrawal, roster isolation and pregame-only data."""
from datetime import date
import json
import unittest
from types import SimpleNamespace

import pandas as pd

from role_changes import (ABSENCE, LINEUP, Change, Review, apply_roles, decode_rules,
                          fixture, history_for_roles, resolve, review_game)
from role_changes_view import command, accept
from test_approved_minutes import example


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.bundle, self.roster = example()
        self.roster['OffCluster'] = 0
        self.roster['OffArchetype'] = 'Catch & Shoot Wing'
        self.roster['DefCluster'] = 1
        self.roster.loc[self.roster.PLAYER_ID.eq(2),['OffCluster','OffArchetype']] = [6,'Secondary Playmaker']
        self.game = fixture(self.bundle,'DET','BOS','2026-10-22T01:00Z')
        self.now = self.game['GameTimeUTC']-pd.Timedelta(hours=1)
        self.day = date(2026,10,21)
        self.bundle['approvals'][0]['players'][-1]['injury_status']='Out'
        self.report = {(self.day,'BOS@DET',t):dict(submitted=True,partial=False,players={}) for t in ('DET','BOS')}
        self.statuses=self.report[self.day,'BOS@DET','BOS']['players']
        self.statuses['Player 7']='Out'
        self.base=pd.DataFrame([{'PLAYER_ID':p['player_id'],'Player':p['player_name'],'Team':a['team'],
                       'Projected minutes':p['minutes'],'Team games completed':10,
                       'Offensive archetype':'Secondary Playmaker' if p['player_id']==2 else 'Catch & Shoot Wing',
                       'FGA':20 if p['player_id']==1 else 8,'AST':7 if p['player_id']==2 else 2}
                       for a in self.bundle['approvals'] for p in a['players']])
        self.logs=pd.DataFrame([dict(Team='BOS',GAME_DATE=f'2026-10-{n:02}T16:00Z',GAME_ID=str(n),
                   ESPN_PLAYER_ID=str(p),MIN=40 if n in (6,8) else 34,FGA=25 if p==7 else 14,
                   FTA=4,TOV=2,AST=6 if p==7 else 2)
                   for n in range(1,11) for p in range(1,8) if not (p==7 and n in (6,8))])
        self.names={i:SimpleNamespace(ESPN_PLAYER_ID=str(i)) for i in range(1,8)}

    def review(self, age=0):
        history=history_for_roles(self.logs,self.names,self.day)
        report=(self.now-pd.Timedelta(minutes=age),'',self.report)
        return review_game(self.game,self.bundle,self.roster,self.base,history,{},report,self.now)['BOS']

    def test_exact_game_and_identity(self):
        self.assertEqual(self.game['Away'],'BOS')
        self.assertIsNone(fixture(self.bundle,'DET','BOS','2026-10-23T01:00Z'))
        self.assertIsNone(fixture(self.bundle,'DET','PHX',self.game['GameTimeUTC']))
        v=self.review()
        self.assertEqual(v.star,7)
        self.assertEqual([(c.pid,c.new,c.exposure) for c in v.changes],[(2,2,80),(1,5,80)])
        self.names[42]=self.names[7]
        self.assertFalse(self.review().changes)

    def test_no_preview_mutation_and_partial_approval(self):
        v=self.review()
        self.assertIs(apply_roles(self.base,self.roster,{})[0],self.base)
        r=v.approval([1],LINEUP)
        changes,status=resolve(r,v)
        self.assertEqual(changes,{1:5})
        self.assertEqual(status,'Active')
        frame, roster=apply_roles(self.base,self.roster,changes)
        self.assertEqual(frame.iloc[0]['Offensive archetype'],'High Usage Wing')
        self.assertEqual(frame.iloc[1]['Offensive archetype'],'Secondary Playmaker')
        self.assertEqual(roster.OffCluster.iloc[0],5)
        self.assertEqual(self.roster.OffCluster.iloc[0],0)
        self.assertNotIn('Approved role',self.base)
        pd.testing.assert_series_equal(roster.DefCluster,self.roster.DefCluster)
        pd.testing.assert_frame_equal(frame[['Projected minutes','AST','FGA']],self.base[['Projected minutes','AST','FGA']])
        with self.assertRaises(ValueError): v.approval([3],LINEUP)

    def test_absence_expires_but_matching_lineup_can_recur(self):
        v=self.review()
        once=v.approval([1,2],ABSENCE)
        recurring=v.approval([1,2],LINEUP)
        v.day=date(2026,10,29)
        self.assertEqual(resolve(once,v)[0],{1:5,2:2})
        v.appearances[7]=date(2026,10,25)
        self.assertFalse(resolve(once,v)[0])
        self.assertEqual(resolve(recurring,v)[0],{1:5,2:2})
        v.starters.discard(2)
        self.assertFalse(resolve(recurring,v)[0])
        v.starters.add(2)
        v.starters.discard(4)
        self.assertTrue(resolve(recurring,v)[0])
        v.guards.append(5)
        self.assertFalse(resolve(recurring,v)[0])

    def test_weak_inputs_pause_existing_and_block_suggestions(self):
        rule=self.review().approval([1],LINEUP)
        for age in [-3,31]:
            v=self.review(age)
            self.assertFalse(v.changes or resolve(rule,v)[0])
        for status in ['Questionable','Doubtful','Available',None]:
            self.statuses['Player 7']=status
            v=self.review()
            self.assertFalse(v.changes or resolve(rule,v)[0])
        self.statuses['Player 7']='Out'
        self.statuses['Player 1']='Questionable'
        self.assertFalse(resolve(rule,self.review())[0])
        self.base.loc[self.base.PLAYER_ID.eq(7),'Projected minutes']=8.
        v=self.review()
        self.assertFalse(v.changes or resolve(rule,v)[0])

    def test_evidence_and_minutes_gates(self):
        rule=self.review().approval([1],LINEUP)
        self.base.loc[self.base.PLAYER_ID.eq(1),'Projected minutes']=23.9
        self.assertFalse(resolve(rule,self.review())[0])
        self.logs.loc[self.logs.GAME_ID.eq('8'),'ESPN_PLAYER_ID']=self.logs.loc[self.logs.GAME_ID.eq('8'),'ESPN_PLAYER_ID'].replace({'2':'10'})
        self.assertFalse(self.review().changes)
        self.logs=self.logs[self.logs.GAME_ID.ne('10')]
        self.assertFalse(resolve(rule,self.review())[0])

    def test_storage_is_scoped_validated_and_revocable(self):
        rule=self.review().approval([2],ABSENCE)
        raw=json.dumps([rule])
        self.assertEqual(decode_rules(raw,'2025-26'),[])
        self.assertEqual(decode_rules(raw,'2026-27'),[rule])
        for broken in ('not json', 'null', json.dumps([rule,rule]), raw.replace('"new": 2','"new": 9')):
            self.assertEqual(decode_rules(broken,'2026-27'),[])
        state=dict(season='2026-27',rules=[])
        command(state,'restore')
        response=dict(request=state['request'],status='ok',bundle=raw)
        accept(state,response)
        self.assertEqual(state['rules'],[rule])
        accept(state,dict(response,source='storage',bundle=None,revision=2))
        self.assertEqual(state['rules'],[])
        command(state,'save')
        accept(state,response)
        self.assertEqual(state['rules'],[])


class RoleControlTests(unittest.TestCase):
    def test_starter_approval_is_opt_in_and_removable_even_without_a_slate(self):
        from streamlit.testing.v1 import AppTest
        from role_changes import FEARS_GROUP
        app=AppTest.from_string("""
import streamlit as st
import pandas as pd
from role_changes_view import render_roles, STATE
s=st.session_state.setdefault(STATE,dict(season='2026-27',rules=[],error=False))
s['pending']=False
render_roles(st,s,pd.DataFrame(),[],None,None,None,lambda:None)
""",default_timeout=12).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.role_change_storage['rules'],[])
        next(b for b in app.button if b.label.startswith('Approve Fears')).click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.role_change_storage['rules'],[FEARS_GROUP])
        self.assertTrue(any('Waiting for an approved game' in c.value for c in app.caption))
        next(b for b in app.button if b.label=='Remove Fears approval').click().run()
        self.assertEqual(app.session_state.role_change_storage['rules'],[])

    def test_default_scope_single_approval_reopen_and_undo(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_string("""
from datetime import date
import streamlit as st
import pandas as pd
from role_changes import Review, Change
from role_changes_view import render_roles, STATE
now=pd.Timestamp.now(tz='UTC')
v=Review('ATL',now.date(),star=3,name='Absent player',usage=.26,
    changes=[Change(1,'Wing',0,'Catch & Shoot Wing',5,32.,88.,True),
             Change(2,'Guard',6,'Secondary Playmaker',2,33.,95.,True)],
    starters={1,2},active={1,2},out={3},old={1:0,2:6},appearances={p:date(2025,1,1) for p in (1,2,3)},
    minutes={1:32,2:33})
roster=pd.DataFrame({'PLAYER_ID':[1,2,3],'PLAYER_NAME':['Wing','Guard','Absent player']})
game=dict(Away='ATL',Home='PHX',GameTimeUTC=now+pd.Timedelta(hours=4))
s=st.session_state.setdefault(STATE,dict(rules=[],pending=False,error=False))
s['pending']=False
def preview(game,team,changes):
    f=pd.DataFrame([dict(PTS=15.,AST=5.,REB=5.,FG3M=2.,PRA=25.)]*2,index=[1,2])
    return f,f+1,'Test'
render_roles(st,s,roster,[game],lambda g,r:{'ATL':v},preview,(now,'',{}),lambda:None)
""",default_timeout=12).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio[0].value,LINEUP)
        self.assertEqual(len(app.dataframe[0].value),2)
        app.checkbox[1].uncheck().run()
        self.assertEqual(app.session_state.role_change_storage['rules'],[])
        self.assertEqual(len(app.dataframe[0].value),1)
        next(b for b in app.button if b.label=='Approve selected').click().run()
        self.assertFalse(app.exception)
        rule,=app.session_state.role_change_storage['rules']
        self.assertEqual(rule['scope'],LINEUP)
        self.assertEqual([c['pid'] for c in rule['changes']],[1])
        self.assertTrue(any('Matching lineups · Active' in m.value for m in app.markdown))
        self.assertFalse(app.checkbox[1].value)
        next(b for b in app.button if b.label=='Remove approval').click().run()
        self.assertEqual(app.session_state.role_change_storage['rules'],[])
        app.radio[0].set_value(ABSENCE).run()
        next(b for b in app.button if b.label=='Approve selected').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.role_change_storage['rules'][0]['scope'],ABSENCE)


class StarterGroupTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        from season_pipeline import ROOT, apply_roster_rules
        from roster_membership import roster_for_approved_games
        from minutes_sync import validate_feed
        from test_linked_minutes_resilience import slate, seal
        from role_changes import FEARS_GROUP
        source = apply_roster_rules(pd.read_csv(ROOT / 'preseason_archetypes.csv'))
        with patch('test_linked_minutes_resilience.DAY', '2026-12-16'):
            raw = slate(source, ('NOP','LAL'), None)
        names = source.set_index('PLAYER_ID').PLAYER_NAME
        ids = [1642847,1630224,1629008,1629627,1642274,1642852]
        for player, pid in zip(raw['approvals'][0]['players'], ids):
            player.update(player_id=pid, player_name=names[pid])
        self.bundle = validate_feed(dict(bundles=[seal(raw)]),source,'2026-27')
        self.roster = roster_for_approved_games(source,'2026-27',date(2026,12,16),self.bundle)
        self.game = fixture(self.bundle,'LAL','NOP','2026-12-17T03:00Z')
        self.rules = decode_rules(json.dumps([FEARS_GROUP]),'2026-27')
        self.rotation = self.bundle['approvals'][0]['players']

    def changes(self, report=None):
        from role_changes import game_roles
        return game_roles(self.rules,self.game,self.bundle,self.roster,report,
                          lambda *args: self.fail('No absence needed'))

    def test_only_fears_offense_changes_in_matched_rotation(self):
        from matchup_projections import apply_matchup
        self.assertEqual(self.changes(),{1642847:6})
        frame = self.roster[['PLAYER_ID','OffArchetype']].rename(columns={'OffArchetype':'Offensive archetype'})
        frame['Projected minutes'] = 27.
        frame['AST'] = 4.
        labeled, effective = apply_roles(frame, self.roster, self.changes())
        mask = frame.PLAYER_ID.eq(1642847)
        self.assertEqual(labeled.loc[mask,'Offensive archetype'].item(),'Secondary Playmaker')
        self.assertEqual(frame.loc[mask,'Offensive archetype'].item(),'Primary Ball Handler')
        pd.testing.assert_frame_equal(effective[~mask], self.roster[~mask])
        pd.testing.assert_series_equal(effective.DefCluster,self.roster.DefCluster)
        pd.testing.assert_series_equal(labeled['Projected minutes'],frame['Projected minutes'])
        effects = {('Off',6,'LAL'):{'AST':10},('Off',2,'LAL'):{'AST':-10}}
        result = apply_matchup(labeled[mask],effective,pd.DataFrame(),effects,{},'LAL')
        self.assertAlmostEqual(result.AST.item(),4.4)
        self.rotation[4]['starter'], self.rotation[5]['starter'] = False, True
        self.assertEqual(self.changes(),{1642847:6})

    def test_missing_starters_conflicts_and_wrong_games_fall_back(self):
        for p in self.rotation[:4]:
            p['starter'], self.rotation[5]['starter'] = False, True
            self.assertEqual(self.changes(),{})
            p['starter'], self.rotation[5]['starter'] = True, False
        report = (None,'',{(date(2026,12,16),'NOP@LAL','NOP'):{'players':{'Jalen Green':'Out'}}})
        self.assertEqual(self.changes(report),{})
        self.roster.loc[self.roster.PLAYER_ID.eq(1642847),'OffCluster'] = 5
        self.assertEqual(self.changes(),{})
        self.roster.loc[self.roster.PLAYER_ID.eq(1642847),'OffCluster'] = 2
        self.game['GameTimeUTC'] += pd.Timedelta(days=1)
        self.assertEqual(self.changes(),{})

    def test_preserves_injury_rules_and_rejects_other_starter_selections(self):
        from role_changes import FEARS_GROUP
        other = dict(scope=LINEUP,team='ATL',day='2026-12-16',star=1,guards=[],
                     changes=[dict(pid=2,old=6,new=2,starter=True)])
        raw = json.dumps([other, FEARS_GROUP])
        self.assertEqual(decode_rules(raw,'2026-27'),[other, FEARS_GROUP])
        self.assertFalse(decode_rules(raw,'2027-28'))
        for bad in [dict(FEARS_GROUP,pid=1630224), dict(FEARS_GROUP,teammates=[]),
                    dict(FEARS_GROUP,new=5)]:
            self.assertFalse(decode_rules(json.dumps([bad]),'2026-27'))
        self.rules = [other]
        self.assertEqual(self.changes(),{})
