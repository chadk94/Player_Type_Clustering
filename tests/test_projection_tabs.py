"""Real fragment navigation: hidden work, retained state, exact model results."""
import json
import unittest
from unittest.mock import patch
import pandas as pd

from projection_tabs import LABELS, PAGE_KEY, preserve_page_inputs
from season_pipeline import SEASON
import test_dashboard_fragments as fixtures


class ProjectionTabsTests(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.DashboardFragmentTests()
        self.case.eager_pages = False
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()

    def switch(self, label):
        case = self.case
        state = case.app._session_state._state
        key = state._key_id_mapper.get_id_from_key(PAGE_KEY)
        case.fragment_id = state._get_widget_metadata(key).fragment_id
        case.app.session_state[PAGE_KEY] = label
        case.app.run()
        case.assert_no_errors()

    def test_only_visible_projection_page_runs_and_sources_are_not_reloaded(self):
        case = self.case
        self.assertEqual(len(case.app.tabs), 8)
        footer = next(e for e in case.app.expander if e.label == 'Data & connections')
        self.assertFalse(footer.proto.expanded)
        self.assertEqual([t.value for t in case.app.title], [f'🏀 Player Stat Projections ({SEASON})'])
        self.assertLess(list(case.app.main).index(case.app.title[0]), list(case.app.main).index(case.app.tabs[0]))
        self.assertTrue(any(b.label == 'Refresh live data' for b in footer.button))
        self.assertFalse(footer.tabs)
        self.assertLess(list(case.app.main).index(case.app.tabs[0]), list(case.app.main).index(footer))
        self.assertEqual(case.app.session_state[PAGE_KEY], LABELS[0])
        self.assertNotIn('archetype_team', [w.key for w in case.app.selectbox])
        self.assertNotIn('matchup_date', [w.key for w in case.app.date_input])
        original = next(d.value for d in case.app.dataframe if 'Stat' in d.value and 'Projected' in d.value)
        counts = [m.call_count for m in (case.live, case.logs, case.build, case.imported)]
        for page in (LABELS[7], LABELS[6], LABELS[5], LABELS[3], LABELS[4], LABELS[1], LABELS[0]):
            self.switch(page)
            opinions = [c for c in case.app.get('bidi_component') if 'player_opinions' in c.proto.component_name]
            self.assertEqual(len(opinions), int(page == 'Opinions'))
            if page == 'Opinions':
                self.assertFalse(case.edge_frames())
            # Shortlist remains mounted even while a different tab is active.
            self.assertIn("Today's Plays", [s.value for s in case.app.subheader])
        self.assertEqual([m.call_count for m in (case.live, case.logs, case.build, case.imported)], counts)
        final = next(d.value for d in case.app.dataframe if 'Stat' in d.value and 'Projected' in d.value)
        pd.testing.assert_frame_equal(original, final, check_exact=True)

    def test_saved_and_watched_plays_receive_the_same_full_game_card(self):
        case = self.case
        start = pd.Timestamp.now(tz='UTC') + pd.Timedelta(hours=3)
        case.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=fixtures.TEAM_IDS[team], Opponent=opp, Venue=venue,
                 GameTimeUTC=start, GameStatus='Scheduled')
            for team, opp, venue in [('NOP','NYK','home'),('NYK','NOP','away')]])
        query = dict(event='sample', book='FanDuel', game='NYK @ NOP',
                     day=str(start.tz_convert('America/Denver').date()))
        for key in ('todays_plays_list', 'private_watch_monitor'):
            case.app.session_state[key+'_matchups'] = [query]
        case.app.run()
        case.assert_no_errors()
        previews = [json.loads(c.proto.json)['previews'] for c in case.app.get('bidi_component')
                    if c.proto.component_name.startswith(('todays_plays_', 'play_news_watch_'))]
        self.assertEqual(len(previews), 2)
        self.assertEqual(previews[0], previews[1])
        card = previews[0][0]['cards']['1642847']
        self.assertEqual(card['role'], 'Secondary Playmaker')
        self.assertEqual(len(card['stats']) + len(card['details']), 19)

    def test_older_play_review_uses_the_dashboard_without_fetching_prices(self):
        case = self.case
        start = pd.Timestamp.now(tz='UTC') + pd.Timedelta(hours=3)
        case.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=fixtures.TEAM_IDS[team], Opponent=opp, Venue=venue,
                 GameTimeUTC=start, GameStatus='Scheduled')
            for team, opp, venue in [('NOP','NYK','home'),('NYK','NOP','away')]])
        pick = dict(event='sample', book='FanDuel', game='NYK @ NOP',
                    day=str(start.tz_convert('America/Denver').date()), id='older',
                    player='Jeremiah Fears', player_id=1642847, side='Over', stat='AST',
                    line=5.5, odds=-110)
        checked = {}
        def capture(ui, previews, recheck):
            checked.update(recheck([pick]))
        with patch.object(fixtures.dashboard, 'render_shortlist', side_effect=capture):
            case.app.run()
            case.assert_no_errors()
        self.assertEqual(checked['older']['odds'], -110)
        labels = [badge['label'] for badge in checked['older']['warnings']]
        self.assertIn('Price checks pending', labels)
        self.assertIn('Minutes unverified', labels)
        fixtures.dashboard.read_feed.assert_not_called()

    def test_player_minutes_and_archetype_filter_survive_navigation(self):
        case = self.case
        select = case.app.selectbox(key='projection_player')
        player = select.options[1]
        case.fragment_id = case.fragment_for(select)
        select.select(player).run()
        slider = case.app.slider[0]
        case.fragment_id = case.fragment_for(slider)
        slider.set_value(31.5).run()
        expected = next(d.value for d in case.app.dataframe if 'Stat' in d.value and 'Projected' in d.value)
        self.switch(LABELS[5])
        field = case.app.selectbox(key='archetype_team')
        case.fragment_id = case.fragment_for(field)
        field.select('BOS').run()
        self.switch(LABELS[0])
        self.assertEqual(case.app.selectbox(key='projection_player').value, player)
        self.assertEqual(case.app.slider[0].value, 31.5)
        result = next(d.value for d in case.app.dataframe if 'Stat' in d.value and 'Projected' in d.value)
        pd.testing.assert_frame_equal(expected, result, check_exact=True)
        self.switch(LABELS[5])
        self.assertEqual(case.app.selectbox(key='archetype_team').value, 'BOS')

    def test_player_navigation_from_hidden_destination_opens_correct_game(self):
        case = self.case
        player = case.roster.iloc[0]
        request = dict(player_id=int(player.PLAYER_ID), player_name=player.PLAYER_NAME,
                       team=player.TEAM_ABBREVIATION, opponent='BOS', start='2026-12-10T01:00:00Z',
                       book='FanDuel', request_id='navigation-test')
        self.switch(LABELS[5])
        case.app.session_state['pending_player_navigation'] = request
        self.switch(LABELS[5])
        self.assertEqual(case.app.session_state[PAGE_KEY], LABELS[0])
        self.assertEqual(case.app.selectbox(key='projection_player').value, player.PLAYER_NAME)
        self.assertEqual(case.app.selectbox(key='projection_opponent').value, 'BOS')

    def test_preservation_excludes_send_messages_buttons_and_selection_events(self):
        class State(dict):
            writes = []
            def __setitem__(self, key, value):
                self.writes.append(key)
                super().__setitem__(key, value)
        state = State(edges_player_search='Joe', player_minutes_2026_1=30,
                      todays_plays_list={'jae': {'type': 'send'}}, edges_download=False,
                      contribution_players_123={'selection': {'rows': [0]}})
        preserve_page_inputs(state)
        self.assertEqual(set(state.writes), {'edges_player_search', 'player_minutes_2026_1'})

    def test_pending_card_survives_tab_change_and_poll_updates_only_shortlist(self):
        from concurrent.futures import Future
        import inspect
        import streamlit as st
        import todays_plays
        case = self.case
        original = todays_plays.collect_jae_action
        def collect(state):
            if any(frame.function == 'poll_jae_action' for frame in inspect.stack()):
                st.button('Test poll tick', key='test_poll_tick')
            return original(state)
        def ready(*, data, on_ready_change, **kwargs):
            if data['nonce']:
                st.button('Test ready acknowledgement', key='test_ready_ack', on_click=on_ready_change)
        future = Future()
        case.app.session_state['jae_action_job'] = ('test-job', future)
        with patch.object(todays_plays, 'collect_jae_action', side_effect=collect), \
             patch.object(todays_plays, 'jae_ready_component', return_value=ready):
            self.switch(LABELS[5])
            self.assertIn('jae_action_job', case.app.session_state)
            counts = [m.call_count for m in (case.live, case.logs, case.build, case.imported)]
            future.set_result(dict(nonce='test-job', message='Test response only'))
            tick = case.app.button(key='test_poll_tick')
            case.fragment_id = case.fragment_for(tick)
            tick.click().run()
            case.assert_no_errors()
            ack = case.app.button(key='test_ready_ack')
            case.fragment_id = case.fragment_for(ack)
            ack.click().run()
            case.assert_no_errors()
        self.assertNotIn('jae_action_job', case.app.session_state)
        self.assertEqual(case.app.session_state['todays_plays_list_jae_reply']['nonce'], 'test-job')
        self.assertEqual([m.call_count for m in (case.live, case.logs, case.build, case.imported)], counts)

    def test_injury_alert_fragment_stays_active_on_other_pages(self):
        case = self.case
        with patch('projection_dashboard.render_edge_injuries') as alerts:
            self.switch(LABELS[5])
            alerts.assert_called_once()
            self.assertNotIn('edges_date', [w.key for w in case.app.date_input])
