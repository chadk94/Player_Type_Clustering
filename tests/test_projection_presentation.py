import unittest
from projection_presentation import over_line_label, matchup_rating, negative_ev_badge


class NegativeEVTests(unittest.TestCase):
    def row(self, **changes):
        return dict(Player='Anthony Davis', Stat='BLK', Play='Over', **{
            'Book line':1.5, 'Over odds':138., 'Under odds':-170.,
            'Exp. P(over)':.404, 'Exp. P(under)':.596, 'Exp. P(push)':0., **changes})

    def test_davis_positive_gap_but_negative_return(self):
        row = self.row(**{'Edge %':6.93, 'Projected':1.53})
        original = row.copy()
        badge = negative_ev_badge(row)
        self.assertEqual(badge['label'], 'Negative EV')
        self.assertEqual(badge['color'], 'negative-ev')
        for text in ['Over 1.5 BLK at +138', '40.4%', '42.0%', '-3.85%', '+148']:
            self.assertIn(text, badge['detail'])
        self.assertEqual(row, original)

    def test_under_uses_under_probability_and_price(self):
        row = self.row()
        row.update(Play='Under', **{'Under odds':-200, 'Over odds':1000})
        detail = negative_ev_badge(row)['detail']
        for text in ['Under 1.5 BLK at -200', '59.6%', '66.7%', '-10.60%', '-148']:
            self.assertIn(text, detail)

    def test_pushes_return_stake_and_break_even_is_conditional(self):
        row = self.row(**{'Book line':2, 'Over odds':100,
                          'Exp. P(over)':.3, 'Exp. P(under)':.5, 'Exp. P(push)':.2})
        detail = negative_ev_badge(row)['detail']
        for text in ['Push: 20.0%', 'excluding pushes: 37.5%',
                     'Break-even excluding pushes: 50.0%', '-20.00%', '+167']:
            self.assertIn(text, detail)
        # Many pushes alone must never create a negative EV warning.
        row.update({'Exp. P(over)':.4, 'Exp. P(under)':.4})
        self.assertIsNone(negative_ev_badge(row))

    def test_break_even_positive_and_missing_data_have_no_flag(self):
        self.assertIsNone(negative_ev_badge(self.row(**{'Over odds':150})))
        for p in (.5, .5000000000000001):
            self.assertIsNone(negative_ev_badge(self.row(**{
                'Over odds':100, 'Exp. P(over)':p, 'Exp. P(under)':1-p})))
        for field, value in [('Exp. P(over)',None), ('Exp. P(under)',float('nan')),
                             ('Exp. P(push)',-.1), ('Exp. P(over)',.5),
                             ('Over odds',0), ('Over odds',float('inf')),
                             ('Book line',None)]:
            with self.subTest(field=field,value=value):
                self.assertIsNone(negative_ev_badge(self.row(**{field:value})))
        self.assertIsNone(negative_ev_badge({}))

    def test_zero_win_chance_and_nonqualifying_rows(self):
        row = self.row(**{'Exp. P(over)':0, 'Exp. P(under)':1})
        self.assertIn('No finite break-even price', negative_ev_badge(row)['detail'])
        row.update(Play='', **{'EV side':'Over'})
        self.assertEqual(negative_ev_badge(row)['label'], 'Negative EV')


class ProjectionPresentationTests(unittest.TestCase):
    def test_line_price_signed_and_numeric_inputs_unchanged(self):
        self.assertEqual(over_line_label(1.5,-150),'1.5 -150')
        self.assertEqual(over_line_label(3.,120),'3 +120')
        self.assertEqual(over_line_label(float('nan'),-110),'—')
        self.assertEqual(over_line_label(2.5,float('nan')),'—')

    def test_rating_boundaries_average_and_missing_data(self):
        for projected,rating in [(9,1),(9.5,2),(9.7,3),(10,3),(10.3,3),(10.5,4),(11,5)]:
            self.assertTrue(matchup_rating(10,projected,'PTS').startswith(str(rating)))
        self.assertEqual(matchup_rating(10,11,'PTS',False),'—')
        self.assertEqual(matchup_rating(0,0,'PTS'),'—')
        self.assertEqual(matchup_rating(10,float('nan'),'PTS'),'—')

    def test_turnovers_invert_and_minutes_scaling_does_not_change_rating(self):
        for stat in ['TOV','PF']:
            self.assertEqual(matchup_rating(2,1.8,stat),'5 ⬆️⬆️')
            self.assertEqual(matchup_rating(2,2.2,stat),'1 ⬇️⬇️')
        self.assertEqual(matchup_rating(10,10.5,'PTS'),matchup_rating(20,21,'PTS'))
