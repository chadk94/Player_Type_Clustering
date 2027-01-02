from datetime import datetime, timedelta, timezone
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from edge_precompute import IdleEdges, saved_game_inputs
import projection_dashboard as dashboard
from projection_dashboard import edge_inputs, calculate_reviewed_edges, prepare_saved_game
from edge_calculation_cache import GameCalculationCache, game_references
from sportsbook_edges import EDGE_STATS, filter_game_edges
from test_edge_review import edge, finalized, raw_team, healthy, reference, GAME, NOW
from saved_sportsbook_lines import SOURCE


class IdleEdgeTests(TestCase):
    def test_prefetched_reviews_match_on_demand_and_recheck_live_inputs(self):
        frame = finalized(raw_team())
        refs = reference()
        refs['source'] = 'TabsNBA'
        refs['requires_source_timestamp'] = True
        refs['source_updated_at'] = (NOW - pd.Timedelta(minutes=1)).isoformat()
        refs['source_max_age_hours'] = 2
        refs['scenario'] = 'Default'
        refs['Tabs projection PTS'] = 18.
        inputs = dict(combined=frame, game=GAME, logs=pd.DataFrame(), matches={}, refs=refs,
                      info=healthy(), stamp=NOW, passing=None, cases={'yours':frame, 'tabs':frame},
                      tabs=refs, now=NOW + pd.Timedelta(seconds=1), history=dict, history_version='one')
        def review(cache, rows):
            return calculate_reviewed_edges(cache, rows, **inputs)
        ranked, observations, prepared = prepare_saved_game(lambda: (edge(), []), review)
        self.assertEqual(observations, [])
        eligible, _ = filter_game_edges(ranked, True, 'Both', EDGE_STATS, '')
        cache = GameCalculationCache()
        cache.adopt(prepared)
        fresh = review(GameCalculationCache(), eligible)
        with patch.object(dashboard, 'assess_edges', wraps=dashboard.assess_edges) as check:
            pd.testing.assert_frame_equal(review(cache, eligible), fresh, check_exact=True)
            check.assert_not_called()
            inputs['now'] += pd.Timedelta(seconds=20)
            self.assertEqual(review(cache, eligible)['Review captured UTC'].iat[0], inputs['now'].isoformat())
            check.assert_not_called()
            for n, update in enumerate((
                lambda: refs.__setitem__('Tabs projection PTS', 5.),
                lambda: inputs['info']['BOS'].statuses.update({'Player 1':'Questionable'}),
                lambda: inputs.update(passing=pd.DataFrame({'POTENTIAL_AST':[3.]})),
                lambda: eligible.__setitem__('Over odds', -130),
                lambda: inputs.update(history_version='two'),
                lambda: refs.__setitem__('minutes', 25.),
                lambda: inputs.update(now=NOW+pd.Timedelta(minutes=31)),
                lambda: inputs.update(now=NOW+pd.Timedelta(hours=2)),
            ), 1):
                update()
                changed = review(cache, eligible)
                self.assertEqual(check.call_count, n)
            self.assertEqual(changed['Tabs projection flag'].iat[0], 'Unavailable')
            self.assertEqual(changed['Injury flag'].iat[0], 'Q')
            self.assertIn('Report is stale', changed['Injury detail'].iat[0])
            self.assertFalse(changed['Robust play'].iat[0])

    def test_other_games_do_not_invalidate_or_resolve_duplicates(self):
        other = reference().assign(Team='ATL', Opponent='MIA')
        refs = pd.concat([other, reference(), reference()], ignore_index=True)
        refs.attrs['incomplete_teams'] = ['ATL', 'BOS']
        refs.attrs['unmatched_players'] = [{'Team':'DET'}, {'Team':'MIA'}]
        selected = game_references(refs, GAME)
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected.attrs['incomplete_teams'], ['BOS'])
        self.assertEqual(selected.attrs['unmatched_players'], [{'Team':'DET'}])
        refs.loc[0, 'minutes'] = 10
        pd.testing.assert_frame_equal(game_references(refs, GAME), selected)
        self.assertEqual(refs.attrs['incomplete_teams'], ['ATL','BOS'])

    def test_review_refresh_retries_cold_or_lagging_sources_sooner(self):
        early = datetime(2027,1,2,3,tzinfo=timezone.utc)
        late = early+timedelta(hours=12)
        archive = pd.DataFrame({'GAME_DATE':['2026-12-31']})
        self.assertEqual(dashboard.review_backup_interval(None, late),60)
        self.assertEqual(dashboard.review_backup_interval(archive, early),600)
        self.assertEqual(dashboard.review_backup_interval(archive, late),120)

    def test_idle_sources_never_start_network_checks(self):
        boxes = pd.DataFrame([dict(ESPN_PLAYER_ID='99', GAME_ID='g', GAME_DATE='2026-11-15', MIN=30, AST=2)])
        injury, passing, backup = Mock(), Mock(), Mock()
        backup.peek.return_value = None
        injury.peek.return_value = None
        passing.peek.return_value = {}
        with patch.object(dashboard, 'injury_report_feed', return_value=injury), \
             patch.object(dashboard, 'passing_feed', return_value=passing), \
             patch.object(dashboard, 'review_backup_feed', return_value=backup), \
             patch.object(dashboard, 'st', session_state={}):
            dashboard.edge_review_inputs(GAME, None, raw_team(), None, boxes,
                                         {1: pd.Series({'ESPN_PLAYER_ID':'99'})}, cached_only=True)
        injury.peek.assert_called_once()
        passing.peek.assert_called_once()
        backup.peek.assert_called_once()
        backup.read.assert_not_called()
        injury.read.assert_not_called()
        passing.read.assert_not_called()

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
