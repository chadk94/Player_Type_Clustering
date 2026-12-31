import unittest

import numpy as np
import pandas as pd

from edge_minutes import _minutes_projections, _grid_ev, add_minutes_cushion, rotation_ev
from market_points import apply_market_points
from prop_distributions import count_tails, prop_quote
from saved_sportsbook_lines import SAVED
from sportsbook_edges import add_play_ev, EDGE_STATS
from team_assists import apply_team_assists
from team_rebounds import apply_team_rebounds
from team_threes import apply_team_threes


def fair_price(stat, pid, mean, line, side):
    over, under, _, _ = count_tails(pid, stat, mean, line)
    win, loss = (over, under) if side == 'Over' else (under, over)
    return -100*win/loss if win > loss else 100*loss/win


class EdgeMinutesTests(unittest.TestCase):
    def test_strict_positive_ev_in_both_directions_and_nonplays(self):
        # Price the same line at exact break-even at 21 and 19 minutes respectively.
        team = pd.DataFrame({'PLAYER_ID': [1, 2], 'Team': 'DET',
                             'Projected minutes': [25., 15.], 'STL': [2.5, 1.5]})
        rows = pd.DataFrame({'PLAYER_ID': [1, 2, 1], 'Team': 'DET', 'Stat': 'STL',
                             'Play': ['Over', 'Under', ''], 'Projected': [2.5, 1.5, 2.5],
                             'Book line': 1.5, 'Book implied total': [3., 1., 2.5],
                             'Over odds': fair_price('STL',1,2.1,1.5,'Over'),
                             'Under odds': fair_price('STL',2,1.9,1.5,'Under')})
        out = add_minutes_cushion(rows, team)
        pd.testing.assert_frame_equal(out[rows.columns], rows)
        np.testing.assert_equal(out['Good-to minutes'].to_numpy(), [21.5, 18.5, np.nan])
        np.testing.assert_equal(out['Minutes cushion'].to_numpy(), [3.5, 3.5, np.nan])

    def test_fractional_approved_minutes_zero_production_and_regulation_cap(self):
        team = pd.DataFrame({'PLAYER_ID': [1, 2], 'Team': 'DET',
                             'Projected minutes': [30.25, 20.], 'BLK': [1.06, 0.]})
        rows = pd.DataFrame({'PLAYER_ID': [1, 2], 'Team': 'DET', 'Stat': 'BLK',
                             'Play': ['Over', 'Under'], 'Projected': [1.06, 0.],
                             'Book line': .5, 'Under odds': -110.,
                             'Over odds': fair_price('BLK',1,1.06*30/30.25,.5,'Over')})
        out = add_minutes_cushion(rows, team)
        self.assertEqual(out['Good-to minutes'].tolist(), [30.25, 48.])
        self.assertEqual(out['Minutes cushion'].tolist(), [0., 28.])

    def test_thin_points_over_has_no_cushion_at_current_price(self):
        team = pd.DataFrame({'PLAYER_ID':[1631124,2], 'Team':'DEN', 'Projected minutes':[27.,30.],
            'Market team total':116.5, 'Pre-market PTS':[15.228,101.272], 'PTS':[15.228,101.272],
            'FG3M':[2.1,10.82], 'Actual sample minutes':290., 'Stat baseline':'Blend'})
        obs = dict(GP=15, MIN=290/15, FTM=26/15, FGM=61/15, FG3M=24/15, FGA=130/15, FG3A=71/15)
        quote = {'Stat':'PTS', 'Team':'DEN', 'PLAYER_ID':1631124, 'Projected':15.228,
                 'Book line':12.5, 'Over odds':-122., 'Under odds':-104., 'Market status':SAVED}
        quote.update(prop_quote(team.iloc[0], quote, obs))
        ranked = add_play_ev(pd.DataFrame([quote, {**quote, 'Over odds':-105.}]))
        out = add_minutes_cushion(ranked, team, {1631124:obs})
        pd.testing.assert_frame_equal(out[ranked.columns], ranked, check_exact=True)
        self.assertTrue(0 < out.at[0,'EV %'] < .3)
        self.assertEqual(out.at[0,'Good-to minutes'],27.)
        self.assertEqual(out.at[0,'Minutes cushion'],0.)
        self.assertLess(out.at[1,'Good-to minutes'],27.)
        # Bad or inconsistent quotes do not silently fall back to the old gap calculation.
        for field,value in [('Over odds',np.nan), ('Market status','Expired'), ('EV %',12.)]:
            bad = ranked.assign(**{field:value})
            self.assertTrue(add_minutes_cushion(bad, team, {1631124:obs})['Good-to minutes'].isna().all())

    def test_all_props_match_single_price_evaluation_for_whole_and_half_lines(self):
        from test_edge_review import raw_team, finalized
        team = finalized(raw_team()).iloc[:8].copy()
        team.loc[0,'PLAYER_ID'] = 1631124
        minutes = np.array([.5, 14., 24.5, 30., 32., 45., 48.])
        projections = _minutes_projections(team, 0, minutes)
        self.assertEqual(set(EDGE_STATS),set(projections))
        player = team.iloc[0]
        for stat, means in projections.items():
            for side, price in [('Under',-112.), ('Over',124.)]:
                for offset in [0., .5]:
                    with self.subTest(stat=stat, side=side, offset=offset):
                        line = np.floor(means[3]) + offset
                        row = pd.Series({'Stat':stat, 'Play':side, 'Book line':line,
                                         side+' odds':price, 'Market status':'Current'})
                        ev = _grid_ev(row, player, None, projections)
                        expected = []
                        for i, m in enumerate(minutes):
                            sample = player.copy()
                            sample['Projected minutes'] = m
                            for key, values in projections.items():
                                sample['FG3M' if key=='3PM' else key] = values[i]
                            result = prop_quote(sample, {**row, 'Projected':means[i]})
                            over, under = result['Exp. P(over)'], result['Exp. P(under)']
                            win, loss = (over, under) if side=='Over' else (under, over)
                            expected.append(100*(win*(1.24 if price>0 else 100/112)-loss))
                            self.assertAlmostEqual(rotation_ev(row,side,sample,None),expected[-1])
                        self.assertTrue(np.isfinite(ev).all())
                        np.testing.assert_allclose(ev,expected,atol=1e-9,rtol=0)

    def test_scenarios_match_full_roster_reruns_including_threes_guard(self):
        rates = pd.DataFrame({
            'Assist rate': .60, 'Allowed assist rate': .60, 'Points per FGM': 2.5,
            'Allowed points per FGM': 2.5, 'Three attempt rate': .40, 'Allowed three attempt rate': .40,
            'Points per FGA': 1., 'Allowed points per FGA': 1., 'FG misses per FGM': 1.,
            'FT misses per FGM': .1, 'Player credited fraction': .8, 'Offensive rebound share': .25,
        }, index=['BOS', 'DET'])
        targets, opp = {'BOS': 100., 'DET': 110.}, {'BOS': 'DET', 'DET': 'BOS'}
        frame = pd.DataFrame({'PLAYER_ID': [1, 2], 'Team': 'BOS', 'Opponent': 'DET',
            'Projected minutes': [30., 30.], 'PTS': [25., 75.], 'OREB': [2., 3.],
            'DREB': [6., 4.], 'AST': [2., 8.], 'FG3A': [10., 10.], 'FG3M': [4., 3.],
            'STL': [1., 2.], 'BLK': [.5, 1.]})
        frame['REB'] = frame.OREB + frame.DREB
        frame['PRA'] = frame.PTS + frame.REB + frame.AST
        stats = ['PTS', 'AST', 'REB', 'OREB', 'DREB', 'FG3M', 'FG3A', 'STL', 'BLK', 'PRA']

        def recalibrate(minutes):
            raw = frame.copy()
            raw.loc[0, stats] *= minutes / 30.
            raw.loc[0, 'Projected minutes'] = minutes
            points, _, _ = apply_market_points(raw, targets)
            assists, _, _ = apply_team_assists(points, targets, rates, opp)
            threes, _, _ = apply_team_threes(assists, targets, rates, opp)
            final, _, _ = apply_team_rebounds(threes, targets, rates, rates, opp)
            return final

        minutes = np.array([.5, 12., 30., 48.])
        snapshots = [recalibrate(m) for m in minutes]
        self.assertTrue(pd.isna(snapshots[0].iloc[0]['Team 3PA target']))
        self.assertEqual(snapshots[-1].iloc[0]['Team 3PA target'], 40.)
        for start in [0, 2]:
            forecast = _minutes_projections(snapshots[start], 0, minutes)
            for stat, estimates in forecast.items():
                field = 'FG3M' if stat == '3PM' else stat
                np.testing.assert_allclose(estimates, [s.iloc[0][field] for s in snapshots])
