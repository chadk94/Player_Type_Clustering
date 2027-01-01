import unittest

import numpy as np
import pandas as pd

from test_approved_minutes import example, reseal
from minutes_sync import validate_feed
from edge_minutes import _minutes_projections
from edge_review import scenario_projection
from team_rebounds import apply_team_rebounds
import rebound_assignments as ra

START = '2026-10-21T23:00:00Z'
MURRAY, JOKIC = 1627750, 203999


class AssignmentTest(unittest.TestCase):
    def setUp(self):
        bundle, roster = example()
        for i, pid in enumerate([MURRAY,JOKIC]):
            bundle['approvals'][1]['players'][i]['player_id'] = pid
            roster.loc[roster.PLAYER_ID.eq(11+i),'PLAYER_ID'] = pid
        self.selected = {str(MURRAY):1, str(JOKIC):2}
        bundle['approvals'][0]['primary_defenders'] = self.selected
        self.bundle = validate_feed({'bundles':[reseal(bundle)]}, roster, '2026-27')
        self.f = pd.DataFrame([{'Team':a['team'], 'Opponent':'BOS' if a['team']=='DET' else 'DET',
            'Player':p['player_name'], 'PLAYER_ID':p['player_id'], 'Projected minutes':p['minutes'],
            'Baseline DREB':4.,'Baseline OREB':1.,'DREB':4.,'OREB':1.,'REB':5.,'PTS':10.,
            'AST':2.,'PRA':17.,'FG3M':1.,'STL':1.,'BLK':1.}
            for a in self.bundle['approvals'] for p in a['players'] if p['minutes']])
        self.loss = ra.WEIGHT*ra.DREB_LOSS[MURRAY]*40/36

    def attach(self):
        return ra.attach(self.f,self.bundle,'BOS','DET',START)

    def market(self, frame):
        rates = pd.DataFrame({'Points per FGM':2.5,'FG misses per FGM':1.,'FT misses per FGM':.1,
            'Player credited fraction':.8,'Offensive rebound share':.25},index=['BOS','DET'])
        result, summary, issues = apply_team_rebounds(frame, {'BOS':110.,'DET':100.}, rates, rates,
                                                     {'BOS':'DET','DET':'BOS'})
        self.assertEqual(issues,[])
        self.assertTrue(summary['Lineup weight'].eq(.50).all())
        return result

    def test_multi_assignment_conserves_totals_before_and_after_team_scaling(self):
        self.assertEqual(len(ra.DREB_LOSS),10)
        adjusted = self.attach()
        self.assertEqual(len(ra.descriptions(adjusted)),2)
        for before, after in [(self.f,adjusted),(self.market(self.f),self.market(adjusted))]:
            self.assertAlmostEqual(before.DREB[0]-after.DREB[0],self.loss)
            self.assertLess(after.DREB[1],before.DREB[1])
            self.assertGreater(after.DREB[2],before.DREB[2])
            self.assertTrue(after.loc[after.Team.eq('DET'),ra.CHANGE].eq(0).all())
            np.testing.assert_allclose(after.groupby('Team').DREB.sum(),before.groupby('Team').DREB.sum())
            np.testing.assert_allclose(after.OREB,before.OREB)
            np.testing.assert_allclose(after.PRA,after.PTS+after.AST+after.REB)
            np.testing.assert_allclose(after.REB,after.OREB+after.DREB)
            np.testing.assert_allclose(after['Projected minutes'],before['Projected minutes'])
            if 'DREB share' in after:
                np.testing.assert_allclose(after['DREB share']*after['Team DREB target'],after.DREB)
                np.testing.assert_allclose(self.market(after).DREB,after.DREB)

    def test_matchup_credit_and_opponent_cap(self):
        self.f.loc[0,['DREB','REB','PRA']] -= .1
        self.f.loc[3,['DREB','REB','PRA']] += .1
        self.assertAlmostEqual(self.attach().DREB[0],4.-self.loss)
        self.f.loc[self.f.PLAYER_ID.eq(MURRAY),'Projected minutes']=8.
        self.assertAlmostEqual(self.attach().DREB[0],3.9)
        self.f.loc[0,['DREB','REB','PRA']] += .1
        self.f.loc[3,['DREB','REB','PRA']] -= .1
        self.assertAlmostEqual(self.attach().DREB[0],4.-self.loss*8/40)

    def test_inactive_wrong_day_duplicate_and_unknown_never_change_projections(self):
        self.assertIs(ra.attach(self.f,self.bundle,'BOS','DET','2026-10-22T23:00Z'),self.f)
        self.assertIs(ra.attach(self.f,self.bundle,'BOS','ATL',START),self.f)
        self.assertIs(ra.attach(self.f,None,'BOS','DET',START),self.f)
        record = self.bundle['approvals'][0]
        for pairs in [{str(MURRAY):1,str(JOKIC):1},{'13':1},{str(MURRAY):7},{str(MURRAY):'1'},{}]:
            record['primary_defenders'] = pairs
            self.assertIs(self.attach(),self.f)
        record['primary_defenders'] = {str(MURRAY):1}
        self.f.loc[0,'Projected minutes'] = 0.
        self.assertIs(self.attach(),self.f)
        self.f.loc[0,'Projected minutes'] = 40.
        self.f.loc[self.f.PLAYER_ID.eq(MURRAY),'Projected minutes'] = 0.
        self.assertIs(self.attach(),self.f)

    def test_edge_scenarios_and_manual_preview_match(self):
        assigned = self.attach()
        side = assigned.query("Team == 'BOS'")
        updated = ra.replace_player(side,self.f.iloc[:1].copy(),1)
        np.testing.assert_allclose(updated.DREB,side.DREB)
        for f in (side,self.market(assigned).query("Team == 'BOS'")):
            preview = _minutes_projections(f,0,np.array([20.,40.]))
            self.assertAlmostEqual(preview['REB'][1],f.REB[0])
            self.assertAlmostEqual(preview['PRA'][1],f.PRA[0])
            np.testing.assert_allclose(scenario_projection(f).REB,f.REB)
            self.assertLess(preview['REB'][0],preview['REB'][1])
