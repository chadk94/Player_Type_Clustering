from datetime import date
import unittest

import numpy as np
import pandas as pd

import threes_volume as volume
from edge_minutes import _grid_ev, _minutes_projections
from edge_review import scenario_projection
from prop_distributions import prop_quote
from test_edge_review import raw_team, finalized


class VolumeTest(unittest.TestCase):
    def setUp(self):
        raw = raw_team()
        raw.loc[0, 'PLAYER_ID'] = 1631124
        raw['Expected 3P%'] = .4
        self.before = finalized(raw)
        self.inputs = volume.attach(self.before, {1631124: ('BOS', .28, 8, 6., 4., 29.)})
        self.adjusted = volume.apply(self.inputs, 7.5)

    def test_threes_only(self):
        old, new = self.before, self.adjusted
        unchanged = old.columns.difference(['FG3A', 'FG3M'])
        pd.testing.assert_frame_equal(old[unchanged], new[unchanged], check_exact=True)
        pd.testing.assert_frame_equal(old.iloc[1:], new[old.columns].iloc[1:], check_exact=True)
        self.assertLess(new.iloc[0][volume.EXPOSURE], 30)
        self.assertAlmostEqual(new.FG3A[0], .5*(old.FG3A[0]/30+.28)*new.iloc[0][volume.EXPOSURE])
        self.assertAlmostEqual(new.FG3M[0]/new.FG3A[0], .4)
        pd.testing.assert_frame_equal(new, volume.apply(new, 7.5))
        for stat in ['PTS', 'AST', 'REB', 'PRA', 'STL', 'BLK']:
            quote = {'Stat':stat, 'Book line':np.floor(old[stat][0])+.5,
                     'Projected':old[stat][0], 'Market status':'Current'}
            a,b = [prop_quote(frame.iloc[0],quote) for frame in [old,new]]
            self.assertTrue(np.isfinite(a['Exp. P(over)']))
            self.assertEqual(a,b)

    def test_grid_and_reviews(self):
        mins = np.array([12., 29., 30., 35.])
        old, new = [_minutes_projections(t, 0, mins) for t in [self.before,self.adjusted]]
        for stat in old:
            if stat != '3PM':
                np.testing.assert_array_equal(old[stat],new[stat])
        self.assertAlmostEqual(new['3PM'][2],self.adjusted.FG3M[0])
        quote = pd.Series({'Stat':'PTS','Play':'Over','Over odds':110.,'Book line':15.5})
        np.testing.assert_array_equal(*[_grid_ev(quote, t.iloc[0], None, f)
                                        for t,f in [(self.before,old),(self.adjusted,new)]])
        scenario = scenario_projection(self.adjusted)
        self.assertAlmostEqual(scenario.FG3M[0],self.adjusted.FG3M[0])
        alt = scenario_projection(self.adjusted,dict(zip(self.before.PLAYER_ID,[35.,25.]+[30.]*6+[0.])))
        self.assertEqual(alt['Projected minutes'].sum(),240)
        self.assertAlmostEqual(alt.FG3M[0]/alt.FG3A[0],.4)
        self.assertEqual(alt.FG3M.iloc[-1],0)

    def test_exposure_and_missing_data(self):
        center = np.array([[5.,1.,0.,0.,0.,0.,100.,10.,130.]])
        np.testing.assert_allclose(volume.exposure(np.array([30.,2.]),np.nan,0,5.5,5.5,30.,center),[28.7,1.801])
        self.assertIs(volume.apply(self.before),self.before)
        self.assertTrue(np.isfinite(volume.apply(self.inputs).FG3M[0]))
        f = self.inputs.copy()
        f.loc[0,'FG3A'] = 0.
        f.loc[0,'FG3M'] = 0.
        self.assertIs(volume.apply(f,6),f)

    def test_no_future_or_ambiguous_inputs(self):
        day = date(2027,1,2)
        logs = pd.DataFrame(dict(GAME_DATE=['2027-01-01T20:00Z','2027-01-02T23:00Z'],
            Team='BOS',ESPN_PLAYER_ID='42',MIN=[25.,40.],FGA=[10,23],FG3A=[3,20],FG3M=[1,20]))
        refs = volume.references(logs,{9:'42'},day,{})
        self.assertEqual(refs,volume.references(logs[:1],{9:'42'},day,{}))
        self.assertTrue(0 < refs[9][1] < 1)
        self.assertEqual(volume.references(logs,{9:'42',10:'42'},day,{}),{})
        self.assertEqual(volume.references(logs,{9:'42'},volume.THROUGH,{}),{})
