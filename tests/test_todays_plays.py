from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from todays_plays import comment, edge_pick, plays_workbook, public_token, publish, read_board


class TodaysPlaysTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, {'TODAYS_PLAYS_DB_PATH':str(Path(temp.name)/'reviews.sqlite')})
        env.start()
        self.addCleanup(env.stop)
        self.day = '2026-11-10'
        self.owner = 'a'*64
        self.row = pd.Series({'PLAYER_ID':33, 'Player':'Example Guard', 'Stat':'AST', 'Book line':4.5,
                              'Over odds':-120,'Under odds':107,'Signed edge %':-8.,'Edge %':8.,'Projected':4.1})
        self.game = {'id':'abc','Home':'NYK','Away':'MIL'}

    def pick(self,row=None,book='FanDuel'):
        return edge_pick(self.row if row is None else row,self.game,book,date.fromisoformat(self.day))

    def test_workbook_contains_editable_feedback_and_numeric_saved_quotes(self):
        first = dict(self.pick(), player='=Literal name')
        second = dict(self.pick(book='DraftKings'), status='Confirmed', odds=-115, confidence_cents=10)
        sheet = load_workbook(BytesIO(plays_workbook(self.day, [second, first]))).active
        self.assertIn(self.day, sheet['A1'].value)
        self.assertEqual((sheet.auto_filter.ref, sheet.freeze_panes), ('A2:L4', 'B3'))
        self.assertEqual(sheet['L2'].value, 'Partner feedback')
        self.assertEqual([c.value for c in sheet[3]],
                         ['=Literal name', 'MIL @ NYK', 'AST', 'Under', 4.5, 107,
                          'FanDuel', 4.1, 0.08, 'In review', 'Low · 5¢', None])
        self.assertEqual((sheet['A3'].data_type, sheet['F3'].data_type, sheet['I3'].number_format), ('s', 'n', '0.00%'))
        self.assertEqual((sheet['F4'].value, sheet['J4'].value, sheet['K4'].value), (-115, 'Confirmed', 'Medium · 10¢'))
        self.assertEqual(sheet['K4'].fill.fgColor.rgb[-6:], 'FFE4A3')
        self.assertFalse(sheet.protection.sheet)
        sheet['L4'] = 'Check minutes'
        output = BytesIO()
        sheet.parent.save(output)
        self.assertEqual(load_workbook(output).active['L4'].value, 'Check minutes')
        with self.assertRaises(ValueError):
            plays_workbook('2026-11-11', [first])
        with self.assertRaises(ValueError):
            plays_workbook(self.day, [])

    def test_identity_keeps_direction_book_and_line_while_quote_is_frozen(self):
        p=self.pick()
        self.assertEqual(p['alt_choice'],'none')
        self.assertEqual((p['side'],p['odds']),('Under',107))
        changed=self.row.copy()
        changed['Under odds']=111
        self.assertEqual(self.pick(changed)['id'],p['id'])
        changed['Signed edge %']=8.
        self.assertNotEqual(self.pick(changed)['id'],p['id'])
        self.assertEqual(self.pick(changed)['odds'],-120)
        self.assertNotEqual(self.pick(book='DraftKings')['id'],p['id'])
        changed=self.row.copy()
        changed['Book line']=5.5
        self.assertNotEqual(self.pick(changed)['id'],p['id'])
        changed['Stat']='STL'; changed['Under odds']=-200
        self.assertIsNone(self.pick(changed))

    def test_reviewed_send_price_preserves_original_quote_and_validates_input(self):
        from todays_plays import clean_picks
        p=dict(self.pick(),send_quote={'odds':-154,'quoted':'2026-11-27T23:00:00+00:00'})
        result,=clean_picks(self.day,[p])
        self.assertEqual(result['odds'],107)
        self.assertEqual(result['send_quote'],p['send_quote'])
        for quote in [True,{}, {'odds':0,'quoted':'x'}, {'odds':-150,'quoted':[]}, {'odds':-150,'quoted':''}]:
            with self.assertRaises(ValueError): clean_picks(self.day,[dict(p,send_quote=quote)])

    def test_old_warnings_skip_invalid_duplicate_and_unrequested_picks(self):
        from todays_plays import older_review_picks
        pick = self.pick()
        request = dict(day=self.day, recheck=[pick['id']],
                       picks=[dict(pick, line=15.5), pick, pick, self.pick(book='DraftKings')])
        self.assertEqual([p['id'] for p in older_review_picks(request)], [pick['id']])

    def test_reverse_uses_opposite_odds_identity_and_negative_model_edge(self):
        from todays_plays import clean_picks
        original = self.row.copy(deep=True)
        p = edge_pick(self.row, self.game, 'FanDuel', date.fromisoformat(self.day), reverse=True)
        self.assertEqual((p['side'],p['odds'],p['edge'],p['model_side']),('Over',-120,-8.,'Under'))
        self.assertTrue(p['model_override'])
        self.assertNotEqual(p['id'],self.pick()['id'])
        saved, = clean_picks(self.day,[p])
        self.assertTrue(saved['model_override'])
        self.assertEqual(saved['projected'],self.row.Projected)
        pd.testing.assert_series_equal(self.row,original)
        self.assertEqual(read_board(publish(self.day,self.owner,[p]))['picks'][0]['edge'],-8.)
        for bad in [dict(p,model_override=False),dict(p,model_side='Over'),dict(p,edge=8.)]:
            with self.assertRaises(ValueError):clean_picks(self.day,[bad])
        for stat,price in [('AST',float('nan')),('STL',-200),('BLK',-161)]:
            row=self.row.copy();row['Signed edge %']=8.;row['Stat']=stat;row['Under odds']=price
            self.assertIsNone(edge_pick(row,self.game,'FanDuel',date.fromisoformat(self.day),reverse=True))
        row=self.row.copy();row['Signed edge %']=8.;row['Stat']='STL';row['Under odds']=-160
        self.assertEqual(edge_pick(row,self.game,'FanDuel',date.fromisoformat(self.day),reverse=True)['odds'],-160)

    def test_private_scopes_updates_feedback_and_expiry(self):
        p=self.pick()
        token=publish(self.day,self.owner,[p])
        self.assertNotEqual(token,public_token('b'*64,self.day))
        self.assertNotEqual(token,public_token(token,self.day))
        self.assertNotEqual(token,public_token(self.owner,'2026-11-11'))
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda n:comment(token,p['id'],'Partner','Check minutes',n),['a','b','a']))
        self.assertEqual(len(read_board(token)['notes']),2)
        self.assertEqual(publish(self.day,self.owner,[dict(p,status='Confirmed')]),token)
        self.assertEqual(read_board(token)['picks'][0]['status'],'Confirmed')
        self.assertEqual(len(read_board(token)['notes']),2)
        with self.assertRaises(ValueError):
            publish(self.day,self.owner,[dict(p,line=9)])
        self.assertEqual(len(read_board(token)['picks']),1)
        publish(self.day,self.owner,[])
        with self.assertRaises(ValueError):
            comment(token,p['id'],'Partner','Removed','c')
        self.assertEqual(read_board(token)['picks'],[])
        with patch('todays_plays.time.time',return_value=5e9):
            self.assertIsNone(read_board(token))

    def test_partner_form_posts_to_owner_without_any_edit_controls(self):
        p=self.pick()
        token=publish(self.day,self.owner,[p])
        app=AppTest.from_string(f"import streamlit as st\nfrom todays_plays import render_partner_review\nrender_partner_review(st, '{token}')").run()
        self.assertEqual([b.label for b in app.button],['Refresh shared list','Post feedback'])
        # Form edits are buffered in the browser until the submit button.
        app.text_input[0].set_value('Partner')
        app.text_area[0].set_value('Minutes look right')
        app.button[1].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(read_board(token)['notes'][0]['note'],'Minutes look right')
        self.assertEqual(app.text_area[0].value,'')
        self.assertIn('Feedback posted.',[x.value for x in app.success])
