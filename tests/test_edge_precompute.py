from datetime import datetime, timedelta, timezone
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from edge_precompute import IdleEdges, saved_game_inputs
from projection_dashboard import edge_inputs
from saved_sportsbook_lines import SOURCE


class IdleEdgeTests(TestCase):
    def test_missing_props_do_not_trigger_network_or_total_lookup(self):
        with patch('edge_precompute.cached_feed', return_value=None) as disk:
            self.assertIsNone(saved_game_inputs(dict(id='g'), 'fanduel', 'demo', 3600))
            disk.assert_called_once()
            self.assertEqual(disk.call_args.kwargs['max_age_seconds'], 3600)

    def test_game_then_matching_slate_price_only(self):
        props = dict(bookmakers=[{}])
        with patch('edge_precompute.cached_feed',side_effect=[props,None,[dict(id='bad'),dict(id='g')]]) as disk:
            self.assertEqual(saved_game_inputs(dict(id='g'), 'fanduel', 'demo', 3600), (props,dict(id='g')))
            for call in disk.call_args_list:
                self.assertEqual(call.kwargs['bookmakers'], 'fanduel')
                self.assertEqual(call.kwargs['max_age_seconds'], 3600)

    def test_only_one_job_no_waiting_on_click_and_no_cross_session_reuse(self):
        first, second = IdleEdges(), IdleEdges()
        release = Event()
        try:
            self.assertTrue(first.submit('game', release.wait, 5))
            pending = first.jobs['game']
            self.assertFalse(second.submit('game', lambda: 'other'))
            self.assertIsNone(second.take('game'))
            self.assertIsNone(first.take('game'))
            self.assertFalse(pending.done())
        finally:
            release.set()
            pending.result(timeout=5)
        self.assertIsNone(first.take('game'))

    def test_complete_and_failed_jobs(self):
        ready = IdleEdges()
        self.assertTrue(ready.submit('a', lambda: 42))
        ready.jobs['a'].result(timeout=5)
        self.assertIsNone(ready.take('b'))
        self.assertEqual(ready.take('a'),42)
        self.assertTrue(ready.submit('b', int, 'invalid'))
        ready.jobs['b'].exception(timeout=5)
        self.assertIsNone(ready.take('b'))

    def test_key_rechecks_status_book_projection_and_price(self):
        now = datetime.now(timezone.utc)
        start = now + timedelta(hours=2)
        game = dict(Away='ATL',Home='BOS',away_team='Atlanta Hawks',home_team='Boston Celtics',
                    id='a',GameTimeUTC=pd.Timestamp(start))
        frame = pd.DataFrame([dict(Player='A Wing',PTS=16,**{'Game lines source':'2 min ago'})])
        outcomes = [dict(name=side,price=-110,description='A Wing',point=15.5) for side in ('Over','Under')]
        props = dict(game,commence_time=start.isoformat(),bookmakers=[dict(key='fanduel',markets=[
            dict(key='player_points',last_update=now.isoformat(),outcomes=outcomes)])])
        def key(book='fanduel', stamp=now):
            return edge_inputs(frame, props, game, book, stamp)[0]
        original = key()
        self.assertNotEqual(key(stamp=now+timedelta(minutes=20)),original)
        self.assertNotEqual(key('betonlineag'),original)
        props[SOURCE]=dict(saved_at=now.isoformat(),reused=True,fallback=False)
        saved = key()
        self.assertNotEqual(saved,original)
        frame['Game lines source']='3 min ago'
        self.assertEqual(key(),saved)
        outcomes[0]['price']=-120
        self.assertNotEqual(key(),saved)
        outcomes[0]['price']=-110
        frame['PTS']=17
        self.assertNotEqual(key(),saved)
