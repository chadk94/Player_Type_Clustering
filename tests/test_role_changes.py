"""Approval scope, withdrawal, roster isolation and pregame-only data."""
from datetime import date
import json
import unittest
from types import SimpleNamespace

import pandas as pd

from role_changes import (ABSENCE, LINEUP, Change, Review, apply_roles, decode_rules,
                          fixture, history_for_roles, resolve, review_game, game_mode, with_game_mode)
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

    def test_conditional_rule_only_activates_in_out_branch_without_mutating_report(self):
        from conditional_rotations import Case, scenario_roles
        rule = self.review().approval([2],LINEUP)
        self.statuses['Player 7']='Questionable'
        report = (self.now,'',self.report)
        teams = {a['team']:[[p['player_id'],p['player_name'],p['minutes'],p['starter'],p['minutes'],p['starter']]
                           for p in a['players']] for a in self.bundle['approvals']}
        teams['BOS'][6][2:4]=[40,False]
        teams['BOS'][5][2:4]=[0,False]
        case = Case('preview',self.game,7,'Player 7',50.,self.now,self.game['GameTimeUTC'],teams)
        history = history_for_roles(self.logs,self.names,self.day)
        for side, expected in (('IN',{}),('OUT',{2:2})):
            base = self.base.copy()
            minutes = {p['player_id']:p['minutes'] for rows in case.rotation(side).values() for p in rows}
            base['Projected minutes'] = base.PLAYER_ID.map(minutes)
            changes = scenario_roles(case,side,[rule],self.roster,base,history,{},report,self.now)
            self.assertEqual(changes,expected)
            paused = with_game_mode(rule, self.review(), 'Off')
            self.assertFalse(scenario_roles(case,side,[paused],self.roster,base,history,{},report,self.now))
            self.assertEqual(self.statuses['Player 7'],'Questionable')

    def test_tabs_starters_drive_matching_rules_without_editing_the_approval(self):
        original = self.review()
        saved = original.approval([2],LINEUP)
        view = review_game(self.game,self.bundle,self.roster,self.base,
                           history_for_roles(self.logs,self.names,self.day),{},
                           (self.now,'',self.report),self.now,
                           starters={'BOS':('TabsNBA projected',{1,3,4,5,6})})['BOS']
        self.assertEqual(view.minutes,original.minutes)
        self.assertFalse(next(c for c in view.changes if c.pid==2).starter)
        self.assertFalse(resolve(saved,view)[0])
        self.assertEqual(self.review().starters,original.starters)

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

    def pending_back_to_back(self):
        # A late game that started on the previous Eastern slate.
        self.logs.loc[self.logs.GAME_ID.eq('10'),'GAME_DATE']='2026-10-21T01:30Z'
        self.bundle['approvals'][0]['players'][-1]['injury_status']='Unconfirmed'
        self.statuses.clear()
        entry=self.report[self.day,'BOS@DET','BOS']
        entry['submitted']=False
        return entry

    def test_switch_is_private_to_one_game_and_approval(self):
        from dataclasses import replace
        entry = self.pending_back_to_back()
        v = self.review()
        rule = v.approval([2], LINEUP, custom={2:2})
        self.assertEqual(v.game_key, '2026-10-21/BOS@DET')
        on = with_game_mode(rule, v, 'On')
        off = with_game_mode(on, v, 'Off')
        self.assertEqual(game_mode(rule, v), 'Auto')
        self.assertFalse(resolve(rule, v)[0])
        self.assertEqual(resolve(on, v)[0], {2:2})
        self.assertFalse(v.out or entry['submitted'])
        self.assertFalse(resolve(off, v)[0])
        self.assertEqual(with_game_mode(off, v, 'Auto'), rule)
        for other in (replace(v, day=date(2026,10,22)), replace(v, matchup='DET@BOS')):
            self.assertEqual(game_mode(on, other), 'Auto')
            self.assertFalse(resolve(on, other)[0])
        entry['submitted'] = True
        self.statuses['Player 7'] = 'Out'
        confirmed = self.review()
        self.assertEqual(resolve(on, confirmed), ({2:2},'Active'))
        self.assertFalse(resolve(off, confirmed)[0])
        self.assertEqual(resolve(off, replace(confirmed, day=date(2026,10,22)))[0], {2:2})
        for saved in (rule, on, off):
            self.assertEqual(decode_rules(json.dumps([saved]), '2026-27'), [saved])
        for bad in (None, [], {'2026-10-21/DET@ATL':'On'}, {v.game_key:'yes'}, {'2026-10-20/BOS@DET':'Off'}):
            self.assertFalse(decode_rules(json.dumps([dict(rule, game_modes=bad)]), '2026-27'))

    def test_on_respects_report_minutes_starters_and_availability(self):
        entry = self.pending_back_to_back()
        v = self.review()
        on = with_game_mode(v.approval([2], ABSENCE, custom={2:2}), v, 'On')
        self.assertEqual(resolve(on, v)[0], {2:2})
        self.assertFalse(resolve(on, self.review(31))[0])
        v.starters.remove(2)
        self.assertFalse(resolve(on, v)[0])
        v.starters.add(2)
        v.guards.append(5)
        self.assertFalse(resolve(on, v)[0])
        entry['partial'] = True
        self.assertFalse(resolve(on, self.review())[0])
        entry['partial'] = False
        self.base.loc[self.base.PLAYER_ID.eq(7),'Projected minutes']=10.
        self.assertFalse(resolve(on, self.review())[0])
        self.base.loc[self.base.PLAYER_ID.eq(7),'Projected minutes']=0.
        entry['submitted'] = True
        for status in ('Questionable','Doubtful','Available','Probable',None):
            self.statuses['Player 7'] = status
            self.assertFalse(resolve(on, self.review())[0])
        self.statuses.update({'Player 7':'Out','Player 1':'Out'})
        conflict = self.review()
        self.assertEqual(resolve(on, conflict), ({2:2}, 'Active · using your saved minutes'))
        self.assertEqual(conflict.minutes[1], 40)
        self.assertFalse(resolve(with_game_mode(on, conflict, 'Auto'), conflict)[0])
        self.statuses['Player 2']='Out'
        self.assertFalse(resolve(on, self.review())[0])
        self.statuses.pop('Player 1')
        self.statuses['Player 2']='Questionable'
        self.assertFalse(resolve(on, self.review())[0])

    def test_pending_review_needs_confirmation_and_matching_rotation(self):
        entry=self.pending_back_to_back()
        v=self.review()
        self.assertEqual((v.star,v.pending_status),(7,'Report pending'))
        self.assertFalse(v.out or v.available)
        rule=v.approval([1],LINEUP,custom={1:6})
        self.assertEqual(resolve(rule,v),({},'Waiting for confirmed Out'))
        entry['submitted']=True
        for status in ('Questionable','Doubtful','Available','Probable',None):
            self.statuses['Player 7']=status
            v=self.review()
            self.assertEqual(bool(v.candidates),status in ('Questionable','Doubtful'))
            self.assertFalse(resolve(rule,v)[0])
        self.statuses['Player 7']='Out'
        self.assertEqual(resolve(rule,self.review()),({1:6},'Active'))
        self.assertFalse(resolve(rule,self.review(31))[0])
        self.statuses['Player 1']='Questionable'
        self.assertFalse(resolve(rule,self.review())[0])
        self.statuses.pop('Player 1')
        self.base.loc[self.base.PLAYER_ID.eq(7),'Projected minutes']=12.
        self.assertFalse(resolve(rule,self.review())[0])

    def test_pending_review_is_limited_to_verified_back_to_back_zeroes(self):
        entry=self.pending_back_to_back()
        self.assertFalse(self.review(31).candidates)
        entry['partial']=True
        self.assertFalse(self.review().candidates)
        entry['partial']=False
        self.logs.loc[self.logs.GAME_ID.eq('10'),'GAME_DATE']='2026-10-20T01:30Z'
        self.assertFalse(self.review().candidates)
        self.pending_back_to_back()
        self.bundle['approvals'][0]['players'][-1]['minutes']=22
        self.assertFalse(self.review().candidates)
        self.pending_back_to_back()
        self.bundle['approvals'][0]['players'][-1]['minutes']=0
        self.base.loc[self.base.PLAYER_ID.eq(7),'Projected minutes']=12.
        self.assertFalse(self.review().candidates)
        self.base.loc[self.base.PLAYER_ID.eq(7),'Projected minutes']=0.
        del self.report[self.day,'BOS@DET','BOS']
        self.assertFalse(self.review().candidates)

    def test_manual_roles_available_when_leaders_already_match(self):
        self.roster.loc[self.roster.PLAYER_ID.eq(2),'OffCluster']=2
        self.roster.loc[self.roster.PLAYER_ID.eq(1),'OffCluster']=5
        self.base.loc[self.base.PLAYER_ID.eq(5),'Projected minutes']=23.
        self.logs.loc[(self.logs.GAME_ID.eq('6')) & (self.logs.ESPN_PLAYER_ID.eq('6')),'ESPN_PLAYER_ID']='10'
        v=self.review()
        self.assertFalse(v.changes)
        self.assertEqual([c.pid for c in v.candidates],[1,2,3,4,6])
        self.assertEqual(v.candidates[-1].exposure,40)
        rule=v.approval([1,3],ABSENCE,custom={1:0,3:6})
        self.assertEqual(decode_rules(json.dumps([rule]),'2026-27'),[rule])
        self.assertEqual(resolve(rule,v)[0],{1:0,3:6})
        for bad in ({1:5},{2:8},{1:0,2:6,3:2},{5:2},{7:2},{}):
            with self.assertRaises(ValueError):
                v.approval(list(bad),LINEUP,custom=bad)

    def test_manual_guard_at_24_minutes_and_automatic_cutoff_at_60(self):
        self.base.loc[self.base.PLAYER_ID.eq(2),'Projected minutes']=24.
        # The lead guard played 31 and 26 minutes in the two games without the star.
        # Keep team totals valid with another player covering the remaining minutes.
        for game in ('6','8'):
            row = self.logs.GAME_ID.eq(game) & self.logs.ESPN_PLAYER_ID.eq('2')
            self.logs = pd.concat([self.logs, self.logs[row].assign(ESPN_PLAYER_ID='10',MIN=0)],
                                  ignore_index=True)
        for minutes in (26,28,29):
            for game,played in [('6',31),('8',minutes)]:
                mask = self.logs.GAME_ID.eq(game)
                self.logs.loc[mask & self.logs.ESPN_PLAYER_ID.eq('2'),'MIN']=played
                self.logs.loc[mask & self.logs.ESPN_PLAYER_ID.eq('10'),'MIN']=40-played
            v=self.review()
            guard=next(c for c in v.candidates if c.pid==2)
            self.assertEqual((guard.minutes,guard.exposure),(24,31+minutes))
            self.assertEqual([c.pid for c in v.changes], [2,1] if minutes==29 else [1])
            if minutes<29:
                with self.assertRaises(ValueError):
                    v.approval([2],LINEUP)
            rule=v.approval([2],LINEUP,custom={2:2})
            self.assertEqual(resolve(rule,v),({2:2},'Active'))
        self.base.loc[self.base.PLAYER_ID.eq(2),'Projected minutes']=23.9
        self.assertNotIn(2,[c.pid for c in self.review().candidates])
        self.assertFalse(resolve(rule,self.review())[0])

    def test_manual_new_teammate_and_no_automatic_candidates(self):
        # Only the absent star has a matched game log for this team.
        self.names={7:self.names[7]}
        self.roster.loc[self.roster.PLAYER_ID.eq(1),'OffCluster']=8
        self.statuses['Player 3']='Questionable'
        self.base.loc[self.base.PLAYER_ID.eq(6),'AST']=float('nan')
        v=self.review()
        self.assertFalse(v.changes)
        self.assertEqual([(c.pid,c.exposure) for c in v.candidates],[(2,0),(4,0),(5,0),(6,0)])
        rule=v.approval([2,6],ABSENCE,custom={2:2,6:5})
        self.assertEqual(resolve(rule,self.review()),({2:2,6:5},'Active'))
        self.statuses['Player 6']='Doubtful'
        self.assertFalse(resolve(rule,self.review())[0])
        self.assertNotIn(6,[c.pid for c in self.review().candidates])

    def test_another_out_with_minutes_allows_preview_but_pauses_the_team(self):
        old=self.review().approval([2],LINEUP)
        self.statuses['Player 1']='Out'
        v=self.review()
        self.assertEqual(v.star,7)
        self.assertEqual(v.rotation_conflicts,['Player 1 (40 min)'])
        self.assertNotIn(1,[c.pid for c in v.candidates])
        rule=v.approval([2],LINEUP,custom={2:5})
        for saved in (old,rule):
            self.assertFalse(resolve(saved,v)[0])
            self.assertIn('Player 1',resolve(saved,v)[1])
        rotation=self.bundle['approvals'][0]['players']
        rotation[0].update(minutes=0,starter=False)
        for p in rotation[1:6]:
            p.update(minutes=48,starter=True)
        self.assertFalse(resolve(rule,self.review())[0])
        self.base.loc[self.base.PLAYER_ID.eq(1),'Projected minutes']=0.
        self.base.loc[self.base.PLAYER_ID.between(2,6),'Projected minutes']=48.
        self.assertEqual(resolve(rule,self.review()),({2:5},'Active'))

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
    def test_pending_team_without_suggestions_is_reviewable_but_opt_in(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_string("""
import streamlit as st
import pandas as pd
from role_changes import Review, Candidate
from role_changes_view import render_roles, STATE
now=pd.Timestamp.now(tz='UTC')
v=Review('DAL',now.date(),star=3,name='Absent player',usage=.26,pending_status='Report pending',
    matchup='DAL@PHI',active={1},starters={1},old={1:6},appearances={3:now.date()},minutes={1:32,3:0},
    candidates=[Candidate(1,'Wing',6,'Secondary Playmaker',32.,88.,True)])
roster=pd.DataFrame({'PLAYER_ID':[1,3],'PLAYER_NAME':['Wing','Absent player']})
game=dict(Away='DAL',Home='PHI',GameTimeUTC=now+pd.Timedelta(hours=4))
s=st.session_state.setdefault(STATE,dict(rules=[],pending=False,error=False))
s['pending']=False
def preview(game,team,changes):
    f=pd.DataFrame([dict(PTS=15.,AST=5.,REB=5.,FG3M=2.,PRA=25.)],index=[1])
    return f,f+1,'Test'
render_roles(st,s,roster,[game],lambda g,r:{'DAL':v},preview,(now,'',{}),lambda:None)
""",default_timeout=12).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value,'DAL')
        self.assertEqual(app.selectbox[1].value,6)
        self.assertFalse(app.dataframe)
        app.selectbox[1].set_value(2).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio[0].value,LINEUP)
        self.assertEqual(app.dataframe[0].value.iloc[0]['Role'],'Secondary Playmaker → Primary Ball Handler')
        self.assertEqual(app.session_state.role_change_storage['rules'],[])
        next(b for b in app.button if b.label=='Approve if confirmed out').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('Waiting for confirmed Out' in m.value for m in app.markdown))
        self.assertEqual(app.session_state.role_change_storage['rules'][0]['changes'][0]['new'],2)
        for mode, status in [('On','Active · manual'), ('Off','Off for this game'), ('Auto','Waiting for confirmed Out')]:
            next(b for b in app.button if b.label==mode).click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any(status in m.value for m in app.markdown))
            self.assertTrue(any('already approved' in c.value for c in app.caption))
            self.assertEqual(len(app.session_state.role_change_storage['rules']), 1)
        next(b for b in app.button if b.label=='Remove approval').click().run()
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


class SeasonRoleTests(unittest.TestCase):
    def test_approved_fears_offense_without_any_lineup_gate(self):
        from season_pipeline import ROOT, apply_roster_rules
        old = pd.read_csv(ROOT/'data/audit/league_roster_before_2026-10-27.csv')
        self.assertEqual(old.set_index('PLAYER_ID').at[1642847,'OffCluster'], 2)
        for roster in (apply_roster_rules(old), pd.read_csv(ROOT/'preseason_archetypes.csv')):
            fears = roster.set_index('PLAYER_ID').loc[1642847]
            self.assertEqual((fears.OffCluster, fears.OffArchetype, fears.OffAssignmentSource),
                             (6, 'Secondary Playmaker', 'manual_override'))
            self.assertEqual((fears.DefCluster, fears.DefArchetype), (11, 'POA Defender'))

    def test_migrate_only_the_old_starter_rule(self):
        from role_changes import LEGACY_FEARS
        other = dict(team='ATL', star=3, day='2026-12-10', scope=LINEUP, guards=[],
                     changes=[dict(pid=2,old=6,new=2,starter=True)])
        for records in ([other, LEGACY_FEARS], [LEGACY_FEARS], [other]):
            state = dict(season='2026-27', rules=[])
            command(state, 'restore')
            accept(state,dict(request=state['request'], status='ok', bundle=json.dumps(records)))
            self.assertFalse(state['error'])
            self.assertEqual(state['rules'], [other] if other in records else [])
        for bad in [dict(LEGACY_FEARS,pid=1630224),dict(LEGACY_FEARS,teammates=[])]:
            self.assertEqual(decode_rules(json.dumps([other,bad]), '2026-27'), [])
