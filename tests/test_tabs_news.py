from copy import deepcopy
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from sportsbook_injuries import ET, game_injuries
from tabs_news import recent_news, reconcile_news
from test_approved_minutes import example


class FeedAlerts(TestCase):
    def setUp(self):
        self.bundle, self.roster = example()
        self.bundle['approvals'][0]['players'][0].update(player_name='Ren Cole', injury_status='Available')
        self.roster.loc[0, 'PLAYER_NAME'] = 'Rén Cole'
        self.now = datetime(2026, 10, 21, 19, tzinfo=timezone.utc)
        self.game = dict(id='schedule', Away='BOS', Home='DET', GameTimeUTC=pd.Timestamp('2026-10-22T00:00Z'))
        self.event = dict(day='2026-10-21', team='BOS', opponent='DET', player='Ren Cole',
                          at=(self.now-timedelta(minutes=1)).isoformat(), status='Questionable')
        self.history = {}

    def run_news(self, events=None, stamp=None, official=None, changes=()):
        reports = {(self.now.date(), 'BOS@DET', 'BOS'): dict(
            submitted=True, partial=False, players={'Ren Cole': official})} if official else {}
        obs = game_injuries(self.game, reports, self.roster, {}, self.bundle)
        before = deepcopy((self.bundle, obs))
        result = reconcile_news(self.game, recent_news([self.event] if events is None else events, self.now),
                                self.roster, {}, self.bundle, self.now, stamp, obs, changes, self.history)
        self.assertEqual((self.bundle, obs), before)
        return result

    def test_alert_before_official_then_same_status_once(self):
        changes, fresh, pending = self.run_news()
        self.assertEqual(len(fresh), 1)
        self.assertEqual(fresh, pending)
        self.assertEqual(fresh[0][:2], ('BOS', 'Rén Cole'))
        self.assertEqual(fresh[0][3:], ('Questionable', 40))
        self.assertFalse(changes)
        self.game['id'] = 'other book'
        self.assertEqual(self.run_news(), ([], [], pending))
        self.assertEqual(self.run_news([]), ([], [], pending))
        self.assertEqual(self.run_news(stamp=self.now, official='Questionable',
            changes=[('BOS', 'Rén Cole', None, 'Questionable')]), ([], [], []))
        self.assertEqual(self.run_news(stamp=self.now, official='Questionable'), ([], [], []))

    def test_later_official_correction_and_later_tabs_change(self):
        self.assertTrue(self.run_news(stamp=self.now-timedelta(minutes=10), official='Available')[1])
        self.event.update(status='Out', at=self.now.isoformat())
        self.assertEqual(self.run_news()[1][0][3], 'Out')
        changes, fresh, pending = self.run_news(stamp=self.now, official='Available')
        self.assertEqual(changes, [('BOS', 'Rén Cole', 'Out', 'Available')])
        self.assertFalse(fresh or pending)
        self.assertEqual(self.run_news(stamp=self.now, official='Available'), ([], [], []))

    def test_reversal_before_next_official_edition(self):
        old = self.now - timedelta(minutes=10)
        self.assertTrue(self.run_news(stamp=old, official='Available')[1])
        self.event.update(status='Available', at=self.now.isoformat())
        changes, fresh, pending = self.run_news(stamp=old, official='Available')
        self.assertFalse(changes)
        self.assertEqual(fresh, pending)
        self.assertEqual(fresh[0][3], 'Available')
        self.assertEqual(self.run_news(stamp=self.now, official='Available'), ([], [], []))

    def test_filters_dates_names_minutes_and_invalid_payloads(self):
        for edit in (dict(team='LAL'), dict(opponent='IND'), dict(day='2026-10-20'), dict(player='Cole'),
                     dict(player='Ren Cole Jr.'), dict(status='Maybe'), dict(status=[]), dict(at='invalid'),
                     dict(at=None), dict(at='2026-10-21T18:59:10'),
                     dict(at=(self.now-timedelta(minutes=30)).isoformat()),
                     dict(at=(self.now+timedelta(seconds=2)).isoformat())):
            with self.subTest(edit=edit):
                self.assertEqual(self.run_news([self.event | edit]), ([], [], []))
        self.assertFalse(recent_news([self.event]*61, self.now))
        self.assertFalse(recent_news([None, {}, False, dict(player=[])], self.now))
        self.assertFalse(self.run_news([self.event, self.event | dict(status='Out')])[1])
        self.roster.loc[1, 'PLAYER_NAME'] = 'Ren Cole'
        self.assertFalse(self.run_news()[1])
        self.roster.loc[1, 'PLAYER_NAME'] = 'Player 2'
        self.bundle = None
        self.roster.loc[0, 'PROJECTED_MIN'] = 14
        self.assertFalse(self.run_news()[1])
        self.roster.loc[0, 'PROJECTED_MIN'] = 15
        self.assertTrue(self.run_news()[1])
        self.now += timedelta(minutes=30)
        self.assertFalse(self.run_news()[2])

    def test_no_pre_approval_or_redundant_alert(self):
        record = self.bundle['approvals'][0]
        record['approved_at'] = self.now.isoformat()
        self.assertFalse(self.run_news()[1])
        record['approved_at'] = (self.now-timedelta(hours=2)).isoformat()
        record['players'][0]['injury_status'] = 'Questionable'
        self.assertFalse(self.run_news()[1])
        self.event.update(status='Game-time decision')
        self.assertTrue(self.run_news()[1])

    def test_popup_and_voice_before_nba_report_with_off_switch(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_string("""
import streamlit as st
from projection_dashboard import render_edge_injuries
game, roster = st.session_state['inputs']
render_edge_injuries(st,game,[game],roster,roster.rename(columns={'PROJECTED_MIN':'Projected minutes'}),None)
""", default_timeout=20)
        now = datetime.now(timezone.utc)
        day = now.astimezone(ET).date()
        tip = datetime.combine(day, datetime.max.time(), ET)
        self.game['GameTimeUTC'] = pd.Timestamp(tip)
        app.session_state['inputs'] = self.game, self.roster
        event = self.event | dict(at=now.isoformat(), day=str(day))
        with (patch('projection_dashboard.render_tabs_news', return_value=[event]) as feed,
              patch('projection_dashboard.edge_injury_report', return_value=None) as nba,
              patch('projection_dashboard.render_injury_voice') as voice):
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.toast), 1)
            self.assertIn('TabsNBA', app.toast[0].value)
            self.assertIn('Rén Cole', app.toast[0].value)
            self.assertIn('Questionable', app.toast[0].value)
            self.assertIn('Tabs early alert', voice.call_args.args[-1][0])
            self.assertIn('Awaiting NBA confirmation', app.warning[0].value)
            app.run()
            self.assertFalse(app.toast)
            nba.return_value = now, 'url', {(day, 'BOS@DET', 'BOS'):dict(
                submitted=True, partial=False, players={'Ren Cole':'Questionable'})}
            app.run()
            self.assertFalse(app.toast)
            self.assertNotIn('Awaiting NBA confirmation', str(app.warning))
            feed.reset_mock()
            app.radio(key='injury_alert_scope').set_value('Off').run()
            feed.assert_not_called()
            self.assertFalse(app.toast)
