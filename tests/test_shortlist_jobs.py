from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from todays_plays import start_jae_action, collect_jae_action, process_jae_action
from jae_card import QuoteReviewRequired


class ShortlistJobsTests(TestCase):
    def test_slow_send_is_nonblocking_single_submission_and_session_private(self):
        started, release = Event(), Event()
        state, other = {}, {}
        action = dict(type='connect', day='2026-12-10', nonce='a', connection='private-test')
        def slow(*args):
            started.set()
            self.assertTrue(release.wait(5))
        with ThreadPoolExecutor(max_workers=1) as pool, patch('todays_plays.sheet_request', side_effect=slow) as send:
            try:
                self.assertTrue(start_jae_action(state, action, pool))
                self.assertTrue(started.wait(1))
                # We are still able to use the UI thread while the network is blocked.
                self.assertFalse(collect_jae_action(state))
                self.assertFalse(collect_jae_action(other))
                self.assertFalse(start_jae_action(state, action, pool))
                action['nonce'] = 'mutated'
            finally:
                release.set()
            state['jae_action_job'][1].result(timeout=2)
            self.assertTrue(collect_jae_action(state))
            reply = state['todays_plays_list_jae_reply']
            self.assertEqual(reply['nonce'], 'a')
            self.assertTrue(reply['connected'])
            self.assertFalse(collect_jae_action(state))
            self.assertFalse(start_jae_action(state, dict(action, nonce='a'), pool))
            self.assertEqual(other, {})
            send.assert_called_once()

    def test_price_review_and_failures_keep_existing_response_contract(self):
        action = dict(type='send', day='2026-12-10', nonce='a', picks=[], connection='private-test')
        changes = [{'id': 'test', 'odds': -120}]
        with patch('todays_plays.clean_picks', return_value=[]), \
             patch('todays_plays.send_card', side_effect=QuoteReviewRequired(changes, ['missing'])):
            reply = process_jae_action(action)
            self.assertEqual(reply['quote_changes'], changes)
            self.assertEqual(reply['skipped'], ['missing'])
        with patch('todays_plays.clean_picks', return_value=[]), \
             patch('todays_plays.send_card', side_effect=RuntimeError('private details')):
            reply = process_jae_action(action)
            self.assertIn('Delivery could not be confirmed', reply['error'])
            self.assertNotIn('private', reply['error'])

    def test_alternate_prices_use_same_options_without_sending(self):
        with patch('todays_plays.clean_picks', return_value=[]), \
             patch('todays_plays.preview_alternates', return_value=({'one': ['line:3.5']}, [])), \
             patch('todays_plays.send_card') as send:
            reply = process_jae_action(dict(type='alternates', day='2026-12-10', nonce='a', picks=[]))
            self.assertEqual(reply['alt_options'], {'one': ['line:3.5']})
            send.assert_not_called()

    def test_existing_row_check_is_read_only_and_honors_other_book_ids(self):
        from todays_plays import prop_id
        play = dict(day='2026-12-14',event='event',book='FanDuel',player_id=1,side='Under',stat='PTS',line=14.5)
        play['id']=prop_id(play)
        other=dict(play, line=15.5)
        other['id']=prop_id(other)
        existing=prop_id(dict(play,book='Propbuilder (BetOnline)'))
        with patch('todays_plays.clean_picks',return_value=[play, other]), \
             patch('todays_plays.sheet_request',return_value={'existing':[existing,'unrelated']}) as check, \
             patch('todays_plays.preview_alternates',return_value=({},[])), \
             patch('todays_plays.send_card') as send:
            action=dict(type='alternates', day=play['day'], nonce='a',picks=[],connection='private-test')
            result=process_jae_action(action)
            self.assertEqual(result['delivered'],[play['id']])
            self.assertIn(existing,check.call_args.kwargs['ids'])
            self.assertEqual(check.call_args.args[1],'check')
            self.assertEqual(set(check.call_args.kwargs),{'ids'})
            send.assert_not_called()
            check.side_effect=RuntimeError('connection unavailable')
            result=process_jae_action(action)
            self.assertTrue(result['check_failed'])
            self.assertEqual(result['alt_options'],{})
            self.assertNotIn('delivered',result)
            self.assertNotIn('private-test',str(result))
