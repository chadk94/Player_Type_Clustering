import json
import unittest

import pandas as pd

from team_player_minutes import player_table_payload


class TeamMinutesTests(unittest.TestCase):
    def test_quarter_minutes_match_hover_and_unknown_saved_state_is_not_saved(self):
        frame = pd.DataFrame([{'Projected minutes': 30.25, 'Your minutes': 30.5,
                               'Tabs minutes': 30., 'Tabs minutes saved': float('nan')}])
        row = player_table_payload(frame, ['Projected minutes'])['rows'][0]
        self.assertEqual(row['values'], [30.25])
        self.assertEqual(row['minutesLabel'], '30.2')
        self.assertIn('Used by model: 30.2 min', row['minutesDetail'])
        self.assertNotIn('saved', row['minutesDetail'])

    def test_same_player_in_separate_games_keeps_the_right_minutes_and_notes(self):
        player = dict(PLAYER_ID=1, Team='ATL', Player='Guard', FG3M=1.75)
        frame = pd.DataFrame([
            {**player, 'Opponent': 'HOU', 'Game key': 'one', 'Your minutes': 33.,
             'Tabs minutes': 24., 'Projected minutes': 33., 'Tabs minutes saved': True,
             'Tabs source time': '2026-12-20T22:00:00Z',
             'Minutes blend status': 'Approved IN · Guard · Exact minutes, no Tabs blend'},
            {**player, 'Opponent': 'BOS', 'Game key': 'two', 'Your minutes': 30.,
             'Tabs minutes': 0., 'Projected minutes': 0., 'Tabs minutes saved': False,
             'Tabs minutes basis': 'Explicit OUT'},
        ], index=[8, 8])
        original = frame.copy(deep=True)
        table = player_table_payload(frame.iloc[::-1], ['Opponent', '3PM', 'Projected minutes'])
        out, saved = table['rows']
        self.assertEqual(out['values'], ['BOS', 1.75, 0.])
        self.assertIn('You − TABS: +30.0 min', out['minutesDetail'])
        self.assertIn('as OUT', out['minutesDetail'])
        self.assertNotIn('saved', out['minutesDetail'])
        self.assertIn('Used by model: 33.0 min', saved['minutesDetail'])
        self.assertIn('Approved IN', saved['minutesDetail'])
        self.assertIn('saved Tabs minutes from Dec 20', saved['minutesDetail'])
        pd.testing.assert_frame_equal(original, frame)

    def test_distinguishes_fallback_missing_and_inferred_zero(self):
        frame = pd.DataFrame([
            {'Your minutes': 19., 'Your minutes source': 'Season average',
             'Tabs minutes': 0., 'Tabs minutes basis': 'Assumed 0 — not listed',
             'Projected minutes': 9.5},
            {'Your minutes': 0., 'Tabs minutes': None, 'Projected minutes': None},
        ])
        table = player_table_payload(frame, ['Projected minutes'])
        json.dumps(table, allow_nan=False)
        fallback, unknown = table['rows']
        self.assertIn('Season average: 19.0 min', fallback['minutesDetail'])
        self.assertIn('Avg − TABS: +19.0 min', fallback['minutesDetail'])
        self.assertIn('inferred', fallback['minutesDetail'])
        self.assertNotIn('OUT', fallback['minutesDetail'])
        self.assertIsNone(unknown['values'][0])
        self.assertIn('Your projection: 0.0 min', unknown['minutesDetail'])
        self.assertIn('TabsNBA projection: Unavailable', unknown['minutesDetail'])
        self.assertNotIn('− TABS', unknown['minutesDetail'])
