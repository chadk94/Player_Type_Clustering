import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from edge_minutes_flags import forecast_index
from edge_rating_table import table_payload
from import_minutes import TEAM_IDS

DAY = date(2026, 12, 16)
TEAM = TEAM_IDS['MEM']


def review(sd=5.):
    return {'through':'2026-12-15', 'rows':[[TEAM,1,5,sd,28.2]]}


class MinuteReviewTests(unittest.TestCase):
    def setUp(self):
        self.roster = pd.DataFrame([dict(PLAYER_ID=1),dict(PLAYER_ID=2)])
        self.game = dict(id='first', Home='MEM', Away='CLE')
        self.projections = pd.DataFrame([
            dict(PLAYER_ID=i, Player=str(i), Team=team, Opponent=opp,
                 **{'Your minutes':30.,'Projected minutes':29.,'Market team total':total,
                    'Saved game lines':True})
            for i,team,opp,total in [(1,'MEM','CLE',105.),(2,'CLE','MEM',115.)]])
        self.rows = pd.DataFrame([
            dict(PLAYER_ID=i, Player=str(i), Team=team, Opponent=opp, Stat=stat, Play=side,
                 Projected=7., **{'EV side':side, 'EV %':ev, 'Review flags':'',
                  'Book line':6.5,'Over odds':-110,'Under odds':-110,
                  'Signed edge %':10.,'Edge %':10.,'Robust play':True,
                  'Tabs projection flag':'Agrees','Projected minutes':29.})
            for i,team,opp,stat,side,ev in [(1,'MEM','CLE','AST','Over',12.),
              (1,'MEM','CLE','REB','Under',4.),(2,'CLE','MEM','PTS','Over',15.)]])
        self.columns = ['Rank','Player','Stat','Play','Projected','EV %','Review flags']

    def payload(self, evidence=None, games=None):
        return table_payload(self.rows,self.columns,self.roster,{},'MEM',self.game,'FanDuel',
                             DAY,self.projections,games,evidence)['rows']

    def test_thresholds_for_both_sides_no_change_to_values_ranking_or_saved_picks(self):
        original = self.rows.copy(deep=True)
        before = self.projections.copy(deep=True)
        with patch('edge_rating_table.minutes_badges',return_value=(None, None)):
            baseline = self.payload()
        result = self.payload(review())
        self.assertEqual([r['playerId'] for r in result],[2,1,1])
        self.assertEqual([[b['color'] for b in r['reviewBadges']] for r in result],
            [['tabs-agrees','blowout'],['tabs-agrees','blowout'],['tabs-agrees']])
        self.assertIn('CLE -10',result[0]['reviewBadges'][1]['detail'])
        self.assertIn('MEM +10',result[1]['reviewBadges'][1]['detail'])
        self.assertIn('saved spread',result[1]['reviewBadges'][1]['detail'])
        self.assertEqual([r['playerRowSpan'] for r in result], [1,2,0])
        self.assertEqual([bool(r['volatilityBadge']) for r in result], [False,True,False])
        self.assertEqual(result[1]['volatilityBadge']['label'], 'Forecast volatility')
        self.assertIn('5.0 min',result[1]['volatilityBadge']['detail'])
        for r in result:
            r['reviewBadges'] = r['reviewBadges'][:1]
            r['volatilityBadge'] = None
        self.assertEqual(result,baseline)
        pd.testing.assert_frame_equal(self.rows,original)
        pd.testing.assert_frame_equal(self.projections,before)

    def test_spread_or_minutes_below_cutoff_and_unrounded_volatility(self):
        self.projections.loc[0,'Market team total'] = 105.5
        self.assertTrue(all(len(r['reviewBadges'])==1 and r['volatilityBadge'] is None
                            for r in self.payload(review(4.9999))))
        self.projections.loc[0,'Market team total'] = 105.
        self.projections['Your minutes'] = 29.9
        self.projections['Projected minutes'] = 35.
        self.assertTrue(all(len(r['reviewBadges'])==1 for r in self.payload()))
        self.projections['Your minutes'] = 33.
        self.projections.loc[1,'Market team total'] = float('nan')
        self.assertTrue(all(len(r['reviewBadges'])==1 for r in self.payload()))

    def test_forecasts_need_team_and_valid_history(self):
        for record in ([TEAM,1,4,6,24],[TEAM,1,11,6,25],[TEAM,1,10,float('nan'),25],
                       [TEAM,1,6,-6,22],[TEAM_IDS['CLE'],1,6,6,28],None):
            data = dict(review(),rows=[record])
            self.assertFalse(any(r['volatilityBadge'] for r in self.payload(data)))
        for through in ('2026-12-16','2026-12-13','x',None):
            self.assertEqual(forecast_index(dict(review(),through=through), DAY),{})
        duplicate = dict(review(),rows=review()['rows']*2)
        self.assertFalse(any(forecast_index(duplicate,DAY).values()))

    def test_volatility_follows_name_when_filtered_to_a_single_under(self):
        self.rows = self.rows[self.rows.Play.eq('Under')]
        row, = self.payload(review())
        self.assertEqual(row['playerRowSpan'], 1)
        self.assertEqual(row['volatilityBadge']['color'], 'volatility')
        self.assertEqual([b['color'] for b in row['reviewBadges']], ['tabs-agrees'])

    def test_slate_uses_each_events_spread(self):
        self.rows['Event ID']='first'
        self.projections['Event ID']='first'
        self.rows.loc[2,'Event ID']='second'
        other=self.projections.copy()
        other['Event ID']='second'
        other['Market team total']=108.
        self.projections=pd.concat([self.projections,other],ignore_index=True)
        rows=self.payload(review(),{'first':self.game,'second':dict(self.game,id='second')})
        self.assertEqual([[b['color'] for b in r['reviewBadges']] for r in rows],
             [['tabs-agrees'],['tabs-agrees','blowout'],['tabs-agrees']])
        self.assertEqual([bool(r['volatilityBadge']) for r in rows], [False,True,False])
