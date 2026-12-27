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
        self.assertEqual([bool(r['playerBadges']) for r in result], [False,True,False])
        self.assertEqual(result[1]['playerBadges'][0]['label'], 'Forecast volatility')
        self.assertIn('5.0 min',result[1]['playerBadges'][0]['detail'])
        # Both props retain volatility at selection, while only Overs carry blowout risk.
        self.assertEqual([[w['color'] for w in r['pickWarnings']] for r in result],
                         [['blowout'], ['volatility','blowout'], ['volatility']])
        self.assertEqual([[w['color'] for w in r['reverseWarnings']] for r in result],
                         [[], ['volatility'], ['blowout','volatility']])
        for r in result:
            r['reviewBadges'] = r['reviewBadges'][:1]
            r['playerBadges'] = []
            r['pickWarnings'] = r['reverseWarnings'] = []
        self.assertEqual(result,baseline)
        pd.testing.assert_frame_equal(self.rows,original)
        pd.testing.assert_frame_equal(self.projections,before)

    def test_spread_or_minutes_below_cutoff_and_unrounded_volatility(self):
        self.projections.loc[0,'Market team total'] = 105.5
        self.assertTrue(all(len(r['reviewBadges'])==1 and not r['playerBadges']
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
            self.assertFalse(any(r['playerBadges'] for r in self.payload(data)))
        for through in ('2026-12-16','2026-12-13','x',None):
            self.assertEqual(forecast_index(dict(review(),through=through), DAY),{})
        duplicate = dict(review(),rows=review()['rows']*2)
        self.assertFalse(any(forecast_index(duplicate,DAY).values()))

    def test_volatility_follows_name_when_filtered_to_a_single_under(self):
        self.rows = self.rows[self.rows.Play.eq('Under')]
        row, = self.payload(review())
        self.assertEqual(row['playerRowSpan'], 1)
        self.assertEqual(row['playerBadges'][0]['color'], 'volatility')
        self.assertEqual([b['color'] for b in row['reviewBadges']], ['tabs-agrees'])

    def test_unverified_and_injury_warnings_share_player_cell_without_losing_prop_scope(self):
        self.rows['Minutes flag'] = ['Unchecked', 'Unchecked', 'MIN']
        self.rows['Minutes comparison mode'] = 'Both sources'
        self.rows['Minutes detail'] = 'Incomplete rotation'
        self.rows['Injury flag'] = ['Clear', 'Q', 'Clear']
        self.rows['Injury detail'] = ['Clear', 'A teammate could sit.', 'Clear']
        self.rows['Tabs projection flag'] = 'Unavailable'
        self.rows['Review group'] = 'Unchecked'
        original = self.rows.copy(deep=True)
        other, first, second = self.payload(review())
        self.assertEqual(other['playerBadges'], [])
        self.assertEqual([b['label'] for b in other['reviewBadges']], ['Minutes risk','Blowout risk'])
        self.assertEqual([b['label'] for b in first['reviewBadges']], ['Blowout risk'])
        self.assertEqual(second['reviewBadges'], [])
        self.assertEqual(second['playerBadges'], [])
        self.assertEqual([b['label'] for b in first['playerBadges']], ['Q','Forecast volatility','Minutes unverified'])
        self.assertNotIn('Q', [b['label'] for b in first['pickWarnings']])
        self.assertEqual([b['label'] for b in second['pickWarnings']],
                         ['Minutes unverified','Q','Forecast volatility'])
        self.assertEqual(second['pickWarnings'][1]['detail'], 'A teammate could sit.')
        self.assertNotIn('Q', [b['label'] for b in second['reverseWarnings']])
        injury, _, minutes = first['playerBadges']
        self.assertIn('Under 6.5 REB', injury['detail'])
        self.assertNotIn('Over 6.5 AST', injury['detail'])
        self.assertIn('A teammate could sit.', injury['detail'])
        self.assertEqual(minutes['technical'].count('Incomplete rotation'), 1)
        self.assertIn('Over 6.5 AST · Under 6.5 REB', minutes['detail'])
        pd.testing.assert_frame_equal(self.rows, original)
        self.rows = self.rows[self.rows.Play.eq('Over')]
        self.assertEqual([b['label'] for b in self.payload()[1]['playerBadges']], ['Minutes unverified'])

    def test_injury_popup_preserves_different_reasons_and_distinguishes_unchecked(self):
        self.rows['Injury flag'] = ['Q','Q','Unchecked']
        self.rows['Injury detail'] = ['A return hurts this Over.', 'An absence hurts this Under.', 'Report unavailable.']
        other, first, second = self.payload()
        self.assertEqual([(b['label'],b['color']) for b in other['playerBadges']], [('Q?','unchecked')])
        warning, = first['playerBadges']
        self.assertEqual(warning['label'], 'Q')
        self.assertIn('Over 6.5 AST\nA return hurts this Over.', warning['detail'])
        self.assertIn('Under 6.5 REB\nAn absence hurts this Under.', warning['detail'])
        self.assertFalse(second['playerBadges'])
        self.rows['Injury detail'] = 'One shared warning.'
        self.assertEqual(self.payload()[1]['playerBadges'][0]['detail'].count('One shared warning.'), 1)

    def test_private_flags_skip_positive_and_neutral_and_check_price_on_chosen_side(self):
        self.rows['Tabs projection flag'] = ['Neutral','OPPOSES','Agrees']
        self.rows['History flag'] = ['SUPPORTS','HISTORY','SUPPORTS']
        self.rows['Role flag'] = ['ROLE +','ROLE','Unchecked']
        self.rows['Recent test projection'] = [8.25, 8., float('nan')]
        self.rows['Recent test edge %'] = [25., -20., float('nan')]
        self.rows['Minutes flag'] = ['Clear','MIN','Clear']
        self.rows['Exp. P(over)'] = [.7,.3,.6]
        self.rows['Exp. P(under)'] = [.3,.7,.4]
        self.rows['Exp. P(push)'] = 0.
        other, first, second = self.payload()
        support = first['reviewBadges'][0]
        self.assertEqual((support['label'], support['color']), ('ROLE +', 'role-support'))
        self.assertIn('supports this Over', support['detail'])
        self.assertIn('7.00 assists', support['detail'])
        self.assertIn('8.25 (+1.25)', support['detail'])
        self.assertNotIn('role-support', [b['color'] for b in first['playerBadges'] + second['reviewBadges']])
        self.assertEqual([b['label'] for b in other['pickWarnings']], ['ROLE?', 'Blowout risk'])
        self.assertEqual([b['label'] for b in first['pickWarnings']], ['Blowout risk'])
        self.assertEqual([b['label'] for b in second['pickWarnings']],
                         ['Minutes risk','ROLE','Tabs disagrees','History −'])
        self.assertEqual([b['label'] for b in second['reverseWarnings']], ['Negative EV','Blowout risk'])
        self.assertIn('Over 6.5 REB', second['reverseWarnings'][0]['detail'])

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
        self.assertEqual([bool(r['playerBadges']) for r in rows], [False,True,False])
