from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from background_feed import BackgroundFeed
from sportsbook_injuries import (ET, changes_since_approval, game_injuries, injury_check_delay)
from test_approved_minutes import example
from test_background_feed import ImmediateExecutor


class ApprovalAlerts(TestCase):
    def setUp(self):
        self.bundle, self.roster = example()
        self.player = self.bundle['approvals'][0]['players'][0]
        self.player.update(player_name='Alperen Sengun', injury_status='Unconfirmed')
        self.roster.loc[0,'PLAYER_NAME'] = 'Alperen Şengün'
        self.game = dict(id='schedule', Away='BOS', Home='DET', GameTimeUTC=pd.Timestamp('2026-10-22T00:00Z'))
        self.stamp = datetime(2026,10,21,19,tzinfo=timezone.utc)
        self.now = self.stamp + timedelta(seconds=35)
        self.reports = {(self.stamp.date(),'BOS@DET','BOS'):dict(submitted=True,partial=False,
                         players={'Alperen Sengun':'Questionable'})}
        self.obs = game_injuries(self.game, self.reports, self.roster, {}, self.bundle)

    def compare(self):
        return changes_since_approval(self.game,self.bundle,self.roster,self.obs,self.stamp,self.now)

    def test_first_read_catches_new_status_only(self):
        self.assertEqual(self.compare(), [('BOS','Alperen Şengün',None,'Questionable')])
        self.assertEqual(self.player['injury_status'],'Unconfirmed')
        self.player['injury_status']='Questionable'
        self.assertFalse(self.compare())
        self.player['injury_status']='Available'
        for value in ['invalid', '2026-10-21', self.stamp.isoformat(), self.now.isoformat()]:
            self.bundle['approvals'][0]['approved_at']=value
            self.assertFalse(self.compare())

    def test_no_stale_wrong_game_unverified_or_inferred_updates(self):
        self.now += timedelta(minutes=30)
        self.assertFalse(self.compare())
        self.now = self.stamp
        self.game['GameTimeUTC'] += timedelta(days=1)
        self.assertFalse(self.compare())
        self.game['GameTimeUTC'] -= timedelta(days=1)
        info = self.obs['BOS']
        info.submitted=False
        self.assertFalse(self.compare())
        info.submitted=True
        info.key_minutes.clear()
        self.assertFalse(self.compare())
        info.key_minutes['Alperen Şengün']=(35,35)
        info.statuses.clear()
        self.player['injury_status']='Questionable'
        self.assertFalse(self.compare())

    def test_release_window_and_late_retry(self):
        self.assertEqual(injury_check_delay((self.stamp,),self.stamp+timedelta(minutes=14,seconds=55)),5)
        self.assertEqual(injury_check_delay((self.stamp,),self.stamp+timedelta(minutes=15)),30)
        self.assertEqual(injury_check_delay(None,self.now),30)
        feed=BackgroundFeed(ImmediateExecutor())
        # A wall clock near :00/:15/:30/:45 correctly retries sooner than 30s.
        with patch('background_feed.monotonic',return_value=20.), patch('background_feed.datetime') as clock:
            clock.now.return_value = self.now
            feed.read(lambda:None,refresh_after=injury_check_delay)
            self.assertEqual(feed.next_check,50.)
            clock.now.return_value = self.stamp + timedelta(minutes=14, seconds=55)
            feed.read(lambda:None,refresh_after=injury_check_delay, force=True)
            self.assertEqual(feed.next_check,25.)

    def test_on_open_one_alert_across_book_switch_then_new_status(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_string("""
import streamlit as st
from projection_dashboard import render_edge_injuries
game, roster, bundle = st.session_state['inputs']
render_edge_injuries(st,game,[game],roster,roster.rename(columns={'PROJECTED_MIN':'Projected minutes'}),bundle)
""",default_timeout=20)
        now=datetime.now(timezone.utc)
        tip=now+timedelta(hours=2)
        self.game['GameTimeUTC']=tip
        day=tip.astimezone(ET).date()
        for r in self.bundle['games']+self.bundle['approvals']:
            r['game_date']=str(day)
            r['game_key']=str(day)+r['game_key'][10:]
            r['approved_at']=(now-timedelta(hours=1)).isoformat()
        app.session_state['inputs']=self.game,self.roster,self.bundle
        row=next(iter(self.reports.values()))
        reports={(day,'BOS@DET','BOS'):row}
        with (patch('projection_dashboard.edge_injury_report',return_value=(now-timedelta(minutes=15),'url',reports)) as feed,
              patch('projection_dashboard.render_injury_voice') as voice):
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.toast),1)
            self.assertIn('Alperen Şengün',app.toast[0].value)
            self.assertIn('Questionable',app.toast[0].value)
            self.assertEqual(len(voice.call_args.args[-1]),1)
            event, = voice.call_args.kwargs['events']
            self.assertEqual(event['key'],f'{day}:BOS@DET:BOS:Alperen Şengün')
            self.assertEqual(event['status'],'Questionable')
            app.session_state['inputs']={**self.game,'id':'odds'},self.roster,self.bundle
            app.run()
            self.assertFalse(app.toast)
            app.radio(key='injury_alert_scope').set_value('Off').run()
            app.radio(key='injury_alert_scope').set_value('All games on this slate').run()
            self.assertFalse(app.toast)
            row['players']['Alperen Sengun']='Out'
            feed.return_value=(now,'url',reports)
            app.run()
            self.assertIn('Questionable → Out',app.toast[0].value)
            change, = voice.call_args.kwargs['events']
            self.assertEqual(change['key'],event['key'])
            self.assertEqual(change['status'],'Out')
            self.assertGreater(change['at'],event['at'])
