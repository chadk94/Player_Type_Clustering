"""Exercise real Streamlit fragment reruns, with all external feeds stubbed."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
import unittest
import json

import numpy as np
import pandas as pd
from streamlit.components.v2.component_manager import BidiComponentManager
from streamlit.runtime import Runtime
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.local_script_runner import LocalScriptRunner
from streamlit.testing.v1.element_tree import ButtonGroup

import projection_dashboard as dashboard
from live_projections import STAT_NAMES
from season_pipeline import ROOT
from approved_minutes import digest, validate_bundle
from import_minutes import TEAM_IDS
from schedule_feed import ScheduleUnavailable, ScheduleMemory


class DashboardFragmentTests(unittest.TestCase):
    def edge_frames(self):
        tables = []
        for element in self.app.get('bidi_component'):
            if 'sportsbook_edge_table' in element.proto.component_name:
                data = json.loads(element.proto.json)
                self.assertEqual(data['headers'][data['columns'].index('EV %')], 'EV %')
                if 'Edge %' in data['columns']:
                    self.assertEqual(data['headers'][data['columns'].index('Edge %')], 'Projection gap')
                tables.append(pd.DataFrame([r['values'] for r in data['rows']], columns=data['columns']))
                self.assertTrue(all('Average per 36 minutes' in r['detail'] for r in data['rows']))
                card = None
                for row in data['rows']:
                    if row['playerRowSpan']:
                        card = row['projection']
                        self.assertIsNotNone(card)
                        self.assertEqual(len(card['stats']), 9)
                    values = dict(zip(data['columns'], row['values']))
                    self.assertEqual({s['stat']: s['value'] for s in card['stats']}[values['Stat']],
                                     f"{values['Projected']:.2f}")
        return tables

    def team_minutes_details(self, frame):
        """Check the hover rows follow the visible projections in display order."""
        tables = [json.loads(element.proto.json) for element in self.app.get('bidi_component')
                  if 'team_player_minutes' in element.proto.component_name]
        self.assertEqual(len(tables), 1)
        table = tables[0]
        rows = table['rows']
        self.assertEqual(len(rows), len(frame))
        details = {}
        for row, (_, expected) in zip(rows, frame.iterrows()):
            cells = dict(zip(table['columns'], row['values']))
            key = (cells['Team'], cells['Player'])
            self.assertEqual(key, (expected['Team'], expected['Player']))
            self.assertNotIn(key, details)
            minutes = expected['Projected minutes']
            if pd.notna(minutes):
                self.assertAlmostEqual(float(cells['Projected minutes']), minutes, delta=.055)
            details[key] = row['minutesDetail']
        return details

    def setUp(self):
        dashboard.current_matchup_effects.clear()
        # AppTest 1.53 treats a single-select pills value as a character list.
        # Serialize it like the browser while keeping actual widget behavior.
        old_indices = ButtonGroup.indices.fget
        def indices(widget):
            if widget.proto.click_mode == 0:
                value = widget.value
                values = [] if value is None else value if isinstance(value, list) else [value]
                return [widget.options.index(widget.format_func(v)) for v in values]
            return old_indices(widget)
        pills_patch = patch.object(ButtonGroup, 'indices', property(indices))
        pills_patch.start()
        self.addCleanup(pills_patch.stop)
        self.roster = pd.read_csv(ROOT / 'preseason_archetypes.csv')
        teams = self.roster[['TEAM_ID', 'TEAM_ABBREVIATION']].drop_duplicates()
        teams['ESPN_TEAM_ID'] = teams.TEAM_ABBREVIATION
        teams['GAMES_PLAYED'] = 4  # Exercise the newly active current-season path.
        players = self.roster[['PLAYER_NAME']].copy()
        players['ESPN_PLAYER_ID'] = self.roster.PLAYER_ID.astype(str)
        players['GP'] = 4
        players['MIN'] = 24.
        for stat in STAT_NAMES:
            players[stat] = 3.
        state = dict(teams=teams, players=players, errors=[], as_of='test snapshot')
        logs = pd.read_csv(ROOT / 'data/game_logs_2026.csv.gz',
                           dtype={'ESPN_PLAYER_ID': str, 'GAME_ID': str})
        self.steal_feed = self.mock('steal_feed')
        self.steal_feed.return_value.read.return_value = {}
        self.mock('review_backup', return_value=None)
        self.live = self.mock('live_state', return_value=state)
        self.logs = self.mock('current_matchup_logs', return_value=(logs, {'errors': []}))
        self.imported = self.mock('render_import', return_value=None)
        # AppTest's mock runtime does not implement the v2 component registry.
        # Browser navigation is exercised separately; keep real widget state.
        self.mock('render_player_navigation')
        self.mock('send_player_navigation')
        # Exercise every page's existing fragment contract below. The production
        # lazy router has separate tests for tab changes/state/navigation.
        if getattr(self, 'eager_pages', True):
            from projection_tabs import LABELS
            def render_all(ui, roster, pages, background_edges=None):
                dashboard.apply_pending_navigation(dashboard.st.session_state, roster)
                for tab, render in zip(ui.tabs(LABELS), pages):
                    with tab:
                        render()
            self.mock('render_projection_pages', side_effect=render_all)
        else:
            navigation = patch('projection_tabs.render_player_navigation')
            navigation.start()
            self.addCleanup(navigation.stop)
        self.probability_tracking = self.mock('render_probability_tracking')
        self.schedule = self.mock('today_schedule', return_value=pd.DataFrame())
        self.schedule_memory = ScheduleMemory()
        self.mock('verified_schedules', return_value=self.schedule_memory)
        self.mock('next_team_game', side_effect=lambda season, espn, team: {
            'Opponent': 'HOU' if team != 'HOU' else 'ATL',
            'GameTimeUTC': '2026-10-27T23:00:00Z',
        })
        self.mock('get_odds_api_key', return_value=None)
        self.injuries = self.mock('edge_injury_report', return_value=None)
        self.review_inputs = self.mock('edge_review_inputs', return_value=(None,None,None,None))
        self.build = self.mock('build_projections', wraps=dashboard.build_projections)
        self.effects = self.mock('matchup_effects', wraps=dashboard.matchup_effects)
        # Catch accidental network access, rather than letting a test make live calls.
        self.mock('fetch_json', side_effect=AssertionError('Unexpected network request'))
        self.mock('sportsbook_slate_lines', return_value=[])
        self.mock('read_feed', side_effect=AssertionError('Unexpected sportsbook request'))

        # AppTest 1.53 always asks for a full rerun. Retain the same fragment
        # storage and send the widget's fragment ID, just as the browser does.
        # All rendering, widget callbacks and calculations remain real.
        owner = self
        self.storage = None
        self.fragment_id = None

        component_manager = BidiComponentManager()

        class FragmentRunner(LocalScriptRunner):
            def __init__(runner, *args, **kwargs):
                Runtime.instance().bidi_component_registry = component_manager
                super().__init__(*args, **kwargs)
                if owner.storage is None:
                    owner.storage = runner._fragment_storage
                else:
                    runner._fragment_storage = owner.storage
                runner._requests.on_scriptrunner_ready()

            def request_rerun(runner, data):
                return super().request_rerun(replace(data, fragment_id=owner.fragment_id))

        runner_patch = patch('streamlit.testing.v1.app_test.LocalScriptRunner', FragmentRunner)
        runner_patch.start()
        self.addCleanup(runner_patch.stop)
        self.app = AppTest.from_string('''
import pandas as pd
import streamlit as st
from season_pipeline import ROOT
from projection_dashboard import render_live_dashboard
render_live_dashboard(st, pd.read_csv(ROOT / 'preseason_archetypes.csv'))
''', default_timeout=20).run()
        self.assert_no_errors()

    def mock(self, name, **kwargs):
        patcher = patch.object(dashboard, name, **kwargs)
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def fragment_for(self, widget):
        return self.app._session_state._state._get_widget_metadata(widget.id).fragment_id

    def assert_no_errors(self):
        self.assertFalse(self.app.exception, [e.message for e in self.app.exception])

    def test_player_and_minutes_updates_skip_league_refresh_and_other_tabs(self):
        select = self.app.selectbox(key='projection_player')
        self.fragment_id = self.fragment_for(select)
        self.assertTrue(self.fragment_id)
        parent_id = self.fragment_for(next(b for b in self.app.button if b.label == 'Refresh live data'))
        self.assertNotEqual(self.fragment_id, parent_id)
        counts = [m.call_count for m in (self.live, self.logs, self.effects, self.imported, self.schedule, self.build)]
        next_player = next(name for name in select.options if name != select.value)
        select.select(next_player).run()
        self.assert_no_errors()
        self.assertEqual([m.call_count for m in (self.live, self.logs, self.effects, self.imported, self.schedule, self.build)], counts)
        self.assertIn(f'{next_player} vs HOU', [h.value for h in self.app.subheader])
        self.assertFalse(self.app.tabs)  # Only the changed tab emitted deltas.

        before = next(d.value for d in self.app.dataframe if 'Stat' in d.value and 'Projected' in d.value).set_index('Stat')
        slider_fragment = self.fragment_for(self.app.slider[0])
        self.assertNotEqual(slider_fragment, self.fragment_id)
        self.fragment_id = slider_fragment
        self.app.slider[0].set_value(12.).run()
        self.assert_no_errors()
        after = next(d.value for d in self.app.dataframe if 'Stat' in d.value and 'Projected' in d.value).set_index('Stat')
        self.assertAlmostEqual(after.loc['PTS', 'Projected'], before.loc['PTS', 'Projected'] / 2)
        self.assertAlmostEqual(after.loc['PRA', 'Projected'],
                               after.loc[['PTS', 'REB', 'AST'], 'Projected'].sum())
        self.assertEqual(self.build.call_count, counts[-1] + 1)
        self.app.slider[0].set_value(0.).run()
        self.assert_no_errors()
        zero = next(d.value for d in self.app.dataframe if 'Stat' in d.value and 'Projected' in d.value)
        self.assertTrue(zero.Projected.dropna().eq(0.).all())
        self.app.slider[0].set_value(36.5).run()
        self.assert_no_errors()
        changed = next(d.value for d in self.app.dataframe if 'Stat' in d.value and 'Projected' in d.value).set_index('Stat')
        np.testing.assert_allclose(changed.Projected, before.Projected * 36.5 / 24., equal_nan=True)
        self.assertEqual(self.build.call_count, counts[-1] + 1)
        self.assertEqual([m.call_count for m in (self.live, self.logs, self.effects, self.imported, self.schedule)], counts[:-1])
        next(b for b in self.app.button if b.label == 'Use automatic minutes').click().run()
        self.assert_no_errors()
        self.assertEqual(self.app.slider[0].value, 24.)

    def test_linked_roster_move_is_selectable_with_approved_minutes(self):
        from test_linked_minutes_resilience import slate, TIP
        from minutes_sync import validate_feed
        clock = self.mock('datetime', wraps=datetime)
        clock.now.return_value = datetime(2026,11,18,12,tzinfo=timezone.utc)
        raw = slate(self.roster)
        self.imported.return_value = validate_feed(dict(bundles=[raw]), self.roster, '2026-27')
        self.mock('next_team_game', return_value={'Opponent':'LAL','GameTimeUTC':TIP})
        refresh = next(b for b in self.app.button if b.label == 'Refresh live data')
        self.fragment_id = self.fragment_for(refresh)
        refresh.click().run()
        self.assert_no_errors()
        select = self.app.selectbox(key='projection_team')
        self.fragment_id = self.fragment_for(select)
        select.select('UTA').run()
        self.assert_no_errors()
        self.assertIn('Kobe Bufkin',self.app.selectbox(key='projection_player').options)
        self.app.selectbox(key='projection_player').select('Kobe Bufkin').run()
        self.assert_no_errors()
        self.assertEqual(self.app.slider[0].value,40.)
        self.assertTrue(any('Approved game minutes' in c.value for c in self.app.caption))

    def test_missing_profile_keeps_game_and_player_pages_available(self):
        from test_linked_minutes_resilience import slate, seal, TIP
        from minutes_sync import validate_feed
        clock = self.mock('datetime', wraps=datetime)
        clock.now.return_value = datetime(2026,11,18,12,tzinfo=timezone.utc)
        raw = slate(self.roster, ('MEM','LAL'), None)
        raw['approvals'][0]['players'][-1].update(player_id=1643133, player_name='Lawson Lovering')
        self.imported.return_value = validate_feed(dict(bundles=[seal(raw)]), self.roster, '2026-27')
        self.mock('next_team_game', return_value={'Opponent':'LAL','GameTimeUTC':TIP})
        refresh = next(b for b in self.app.button if b.label == 'Refresh live data')
        self.fragment_id = self.fragment_for(refresh)
        refresh.click().run()
        self.assert_no_errors()
        select = self.app.selectbox(key='projection_team')
        self.fragment_id = self.fragment_for(select)
        select.select('MEM').run()
        self.assert_no_errors()
        self.app.selectbox(key='projection_player').select('Lawson Lovering').run()
        self.assert_no_errors()
        self.assertEqual(self.app.slider[0].value, 40.)
        self.assertFalse(any('projections paused' in w.value for w in self.app.warning))
        # Missing individual stats remain explicit; another player's page still works.
        self.assertTrue(any('Unavailable' in c.value for c in self.app.caption))
        known = raw['approvals'][0]['players'][0]['player_name']
        self.app.selectbox(key='projection_player').select(known).run()
        self.assert_no_errors()
        shown = next(d.value for d in self.app.dataframe if 'Stat' in d.value and 'Projected' in d.value)
        self.assertTrue(shown.loc[shown.Stat.eq('PTS'), 'Projected'].notna().all())

    def test_next_game_excludes_today_only_player_and_resets_stale_selection(self):
        from test_linked_minutes_resilience import slate, seal, TIP
        from minutes_sync import validate_feed
        clock = self.mock('datetime', wraps=datetime)
        clock.now.return_value = datetime(2026,11,18,12,tzinfo=timezone.utc)
        raw = slate(self.roster, ('ATL','HOU'), None)
        extra = 'One Day Reserve'
        raw['approvals'][0]['players'][-1].update(player_id=9999997, player_name=extra)
        self.imported.return_value = validate_feed(dict(bundles=[seal(raw)]), self.roster, '2026-27')
        schedule = self.mock('next_team_game', return_value={'Opponent':'HOU','GameTimeUTC':TIP})
        self.app.run()
        self.assert_no_errors()
        self.app.selectbox(key='projection_player').select(extra).run()
        self.assert_no_errors()
        self.assertEqual(self.app.slider[0].value, 40.)
        # The automatic next-game preview can roll over before midnight Eastern.
        plan = self.mock('minutes_plan', wraps=dashboard.minutes_plan)
        schedule.return_value = {'Opponent':'HOU','GameTimeUTC':'2026-11-20T00:30:00Z'}
        self.app.run()
        self.assert_no_errors()
        self.assertTrue(plan.called)
        self.assertFalse(any(extra in call.args[0].Player.values for call in plan.call_args_list))
        selector = self.app.selectbox(key='projection_player')
        self.assertNotIn(extra, selector.options)
        self.assertIn(selector.value, selector.options)
        self.assertIn(f'{selector.value} vs HOU', [h.value for h in self.app.subheader])
        schedule.return_value = {'Opponent':'HOU','GameTimeUTC':TIP}
        self.app.run()
        self.assert_no_errors()
        self.assertIn(extra, self.app.selectbox(key='projection_player').options)

    def test_next_game_only_addition_can_be_selected_and_previewed(self):
        from test_linked_minutes_resilience import slate, seal, TIP
        from minutes_sync import validate_feed
        clock = self.mock('datetime', wraps=datetime)
        clock.now.return_value = datetime(2026,11,17,18,tzinfo=timezone.utc)
        raw = slate(self.roster, ('ATL','HOU'), None)
        extra = 'Next Game Reserve'
        raw['approvals'][0]['players'][-1].update(player_id=9999999, player_name=extra)
        previous = slate(self.roster, ('ATL','HOU'), None)
        for record in previous['games'] + previous['approvals']:
            record['game_date'] = '2026-11-17'
            record['game_key'] = record['game_key'].replace('2026-11-18', '2026-11-17')
        for record in previous['approvals']:
            record['approved_at'] = '2026-11-17T12:00:00Z'
        previous['approvals'][0]['players'][-1].update(player_id=9999998, player_name='Earlier Reserve')
        self.imported.return_value = validate_feed(dict(bundles=[seal(previous), seal(raw)]), self.roster, '2026-27')
        self.mock('next_team_game', return_value={'Opponent':'HOU','GameTimeUTC':TIP})
        plan = self.mock('minutes_plan', wraps=dashboard.minutes_plan)
        self.app.run()
        self.assert_no_errors()
        self.assertTrue(plan.called)
        self.assertFalse(any('Earlier Reserve' in call.args[0].Player.values for call in plan.call_args_list))
        self.app.selectbox(key='projection_player').select(extra).run()
        self.assert_no_errors()
        self.assertEqual(self.app.slider[0].value, 40.)
        self.fragment_id = self.fragment_for(self.app.slider[0])
        self.app.slider[0].set_value(18.).run()
        self.assert_no_errors()
        self.assertIn(f'{extra} vs HOU', [h.value for h in self.app.subheader])
        self.assertEqual(self.app.slider[0].value, 18.)

    def test_recent_role_toggle_preserves_player_model_and_reuses_snapshot(self):
        main = next(d.value for d in self.app.dataframe if 'Book implied total' in d.value and 'Projected' in d.value)
        counts = [m.call_count for m in (self.live,self.logs,self.effects,self.imported)]
        toggle = self.app.toggle(key='player_recent_role')
        self.fragment_id = self.fragment_for(toggle)
        toggle.set_value(True).run()
        self.assert_no_errors()
        shown = next(d.value for d in self.app.dataframe if 'Recent role' in d.value)
        pd.testing.assert_frame_equal(shown[main.columns],main)
        self.assertTrue(shown.loc[shown.Stat.isin(['PTS','AST','3PM','PRA']),'Recent role status'].str.startswith('Not active yet').all())
        self.assertEqual([m.call_count for m in (self.live,self.logs,self.effects,self.imported)],counts)
        self.app.toggle(key='player_recent_role').set_value(False).run()
        self.assert_no_errors()
        hidden = next(d.value for d in self.app.dataframe if 'Book implied total' in d.value and 'Projected' in d.value)
        pd.testing.assert_frame_equal(hidden,main)

    def test_other_tabs_have_distinct_reruns_and_refresh_rebuilds_snapshot(self):
        keys = ['projection_team', 'team_projection_book', 'archetype_team']
        ids = [self.fragment_for(self.app.selectbox(key=key)) for key in keys]
        ids.append(self.fragment_for(self.app.date_input(key='matchup_date')))
        refresh = next(b for b in self.app.button if b.label == 'Refresh live data')
        ids.append(self.fragment_for(refresh))
        self.assertEqual(len(set(ids)), len(ids))
        self.fragment_id = ids[-1]
        counts = (self.live.call_count, self.logs.call_count, self.imported.call_count)
        refresh.click().run()
        self.assert_no_errors()
        self.assertEqual((self.live.call_count, self.logs.call_count, self.imported.call_count), tuple(n+1 for n in counts))
        self.live.clear.assert_called_once()
        self.logs.clear.assert_called_once()
        self.assertIn("Today's Plays", [tab.label for tab in self.app.tabs])
        self.assertEqual(len(self.app.tabs), 8)

    def test_hourly_saved_prices_survive_stats_refresh_and_explicit_button_is_scoped(self):
        import os
        import tempfile
        now = datetime.now(timezone.utc)
        start = (now + timedelta(hours=4)).isoformat()
        event = dict(id='hourly-game', home_team='Houston Rockets',
                     away_team='Atlanta Hawks', commence_time=start)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        environment = patch.dict(os.environ, {'SPORTSBOOK_LINES_CACHE_DIR': temp.name})
        environment.start()
        self.addCleanup(environment.stop)
        self.mock('get_odds_api_key', return_value='hourly-test-key')
        self.mock('next_team_game', return_value={'Opponent':'HOU', 'GameTimeUTC':start})
        self.mock('sportsbook_events', return_value=[event])
        self.mock('team_projection_preview', side_effect=lambda ui, rows, *args: rows)
        names = self.roster.loc[self.roster.TEAM_ABBREVIATION.isin(['ATL','HOU']), 'PLAYER_NAME']
        market = dict(key='player_points', last_update=now.isoformat(), outcomes=[
            dict(description=name, name=side, point=20.5, price=-110)
            for name in names for side in ('Over', 'Under')])
        def feed(path, key, **params):
            self.assertEqual(path, '/events/hourly-game/odds')
            self.assertEqual(params['bookmakers'], 'fanduel')
            self.assertNotIn('force', params)
            self.assertNotIn('refresh_after', params)
            return dict(event, bookmakers=[dict(key='fanduel', markets=[market])]
                        if 'player_points' in params['markets'] else [])
        paid = self.mock('read_feed', side_effect=feed)
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side], Opponent=opp, Venue=venue,
                 GameTimeUTC=start, GameStatus='Scheduled')
            for side,opp,venue in [('HOU','ATL','home'),('ATL','HOU','away')]])
        self.app.run()
        self.assert_no_errors()
        self.assertEqual(paid.call_count, 2)
        refresh = next(b for b in self.app.button if b.label == 'Refresh live data')
        self.fragment_id = self.fragment_for(refresh)
        refresh.click().run()
        self.assert_no_errors()
        self.assertEqual(paid.call_count, 2, 'Stats refresh must not bypass the hourly disk cache')
        self.assertTrue(any('Hourly sportsbook updates' in c.value for c in self.app.caption))
        choose = self.app.selectbox(key='projection_player')
        self.fragment_id = self.fragment_for(choose)
        choose.select(next(n for n in choose.options if n != choose.value)).run()
        self.assert_no_errors()
        self.assertEqual(paid.call_count, 2)
        refresh = self.app.button(key='player_sportsbook_refresh')
        self.fragment_id = self.fragment_for(refresh)
        refresh.click().run()
        self.assert_no_errors()
        self.assertEqual(paid.call_count, 4, 'Explicit refresh retrieves only selected props and game lines once')
        self.assertTrue(any('completed for this game and book' in c.value for c in self.app.caption))

    def test_saved_lines_banner_and_edges_survive_outage_without_live_tracking(self):
        from saved_sportsbook_lines import SOURCE, SAVED
        now = datetime.now(timezone.utc)
        self.mock('verified_league', return_value=dashboard.LeagueSnapshot())
        self.live.return_value['as_of'] = now.isoformat()
        saved_at = (now - timedelta(hours=2)).isoformat()
        start = (now + timedelta(hours=4)).isoformat()
        event = dict(id='saved-lines-game', home_team='Houston Rockets',
                     away_team='Atlanta Hawks', commence_time=start)
        self.mock('get_odds_api_key', return_value='test-key')
        self.mock('next_team_game', return_value={'Opponent':'HOU', 'GameTimeUTC':start})
        self.mock('sportsbook_events', return_value=[event])
        self.mock('sportsbook_game_lines', return_value={})
        self.mock('team_projection_preview', side_effect=lambda ui, rows, *args: rows)
        payload = {**event, SOURCE:dict(saved_at=saved_at, fallback=True),
            'bookmakers':[{'key':'fanduel', 'markets':[{
                'key':'player_points', 'last_update':saved_at, 'outcomes':[
                    dict(description=name, name=side, point=20.5, price=-110)
                    for name in self.roster.loc[self.roster.TEAM_ABBREVIATION.isin(['ATL','HOU']), 'PLAYER_NAME']
                    for side in ['Over','Under']]}]}]}
        self.mock('sportsbook_props', return_value=payload)
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side], Opponent=opp, Venue=venue,
                 GameTimeUTC=start, GameStatus='Scheduled')
            for side,opp,venue in [('HOU','ATL','home'),('ATL','HOU','away')]])
        self.probability_tracking.reset_mock()
        self.app.run()
        self.assert_no_errors()
        warnings = [w.value for w in self.app.warning]
        self.assertTrue(any('Saved lines — not live' in w and '2 hr' in w and 'Last saved' in w for w in warnings))
        self.assertTrue(any('Saved lines — not live' in c.value and 'FanDuel props' in c.value
                            and 'Oldest price' not in c.value for c in self.app.caption))
        tables = self.edge_frames()
        self.assertTrue(tables)
        self.assertTrue(all(table['Market status'].eq(SAVED).all() for table in tables))
        self.assertTrue(all(table['Exp. P(over)'].notna().any() for table in tables))
        observations = [call.args[1] for call in self.probability_tracking.call_args_list]
        self.assertTrue(observations)
        self.assertTrue(all(not rows for rows in observations))

        # An explicit refresh must not clear the current-season evidence when
        # standings fail. Compare the actual payload sent to the popup.
        def matchups():
            return [row['matchup'] for component in self.app.get('bidi_component')
                    if 'sportsbook_edge_table' in component.proto.component_name
                    for row in json.loads(component.proto.json)['rows']]

        before = matchups()
        self.assertTrue(any(len(p['rows']) == 10 for m in before for p in m['panels']))
        self.live.side_effect = dashboard.requests.HTTPError('403')
        refresh = next(b for b in self.app.button if b.label == 'Refresh live data')
        self.fragment_id = self.fragment_for(refresh)
        refresh.click().run()
        self.assert_no_errors()
        self.assertTrue(any('ESPN refresh failed' in w.value for w in self.app.warning))
        self.assertEqual(matchups(), before)

        # Without a recent snapshot keep the saved card accessible, but do not
        # rank a slate using only older projections.
        dashboard.verified_league.return_value = dashboard.LeagueSnapshot()
        next(b for b in self.app.button if b.label == 'Refresh live data').click().run()
        self.assert_no_errors()
        self.assertFalse(matchups())
        self.assertTrue(any('no recent backup' in w.value for w in self.app.warning))
        self.assertIn("Today's Plays", [tab.label for tab in self.app.tabs])

    def test_prop_probabilities_match_across_player_and_edges_with_stat_specific_tracking(self):
        now = datetime.now(timezone.utc)
        start = (now + timedelta(hours=4)).isoformat()
        event = dict(id='test-points', home_team='Houston Rockets', away_team='Atlanta Hawks', commence_time=start)
        target = self.app.selectbox(key='projection_player').value
        game_day = pd.Timestamp(start).tz_convert('America/New_York').date()
        other_event = dict(event, id='second-game', away_team='Cleveland Cavaliers', home_team='Charlotte Hornets')
        self.injuries.return_value = (now, 'https://example.com/test-report.pdf', {
            (game_day, 'CLE@CHA', 'CLE'): {'submitted': True, 'partial': False,
                                          'players': {'Evan Mobley': 'Questionable'}},
            (game_day, 'ATL@HOU', 'ATL'): {'submitted': True, 'partial': False,
                                          'players': {target: 'Questionable'}}})
        self.mock('get_odds_api_key', return_value='test-key')
        next_game = self.mock('next_team_game', return_value={'Opponent':'HOU','GameTimeUTC':start})
        events = self.mock('sportsbook_events', return_value=[event,other_event])
        game_lines = self.mock('sportsbook_game_lines', return_value={})
        self.mock('team_projection_preview', side_effect=lambda ui, rows, *args: rows)
        payload = {**event, 'bookmakers':[{'key':'fanduel','markets':[{
            'key':'player_points','last_update':now.isoformat(),'outcomes':[
                dict(description=name,name=side,point=20.5,price=-110)
                for name in self.roster.loc[self.roster.TEAM_ABBREVIATION.isin(['ATL','HOU']),'PLAYER_NAME']
                for side in ['Over','Under']]}]}]}
        payload['bookmakers'][0]['markets'].append({'key':'player_assists','last_update':now.isoformat(),
            'outcomes':[dict(description=target,name=side,point=2.,price=-110) for side in ['Over','Under']]})
        player_props = self.mock('sportsbook_props', return_value=payload)
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=start,GameStatus='Scheduled')
            for side,opp,venue in [('HOU','ATL','home'),('ATL','HOU','away'),
                                   ('CHA','CLE','home'),('CLE','CHA','away')]])
        self.app.session_state['edges_ranking'] = 'Edge % by team'  # Legacy sort preferences must not override EV ordering.
        self.app.run()
        self.assert_no_errors()
        self.assertTrue(any('**ATL @ HOU**' in w.value and f'{target} (ATL)' in w.value for w in self.app.warning))
        self.assertTrue(any(f'{target} (ATL) — Questionable' in w.value for w in self.app.warning))
        self.assertFalse(any('Evan Mobley (CLE)' in w.value for w in self.app.warning))
        self.assertFalse(any('Awaiting a verified team report · CHA' in c.value for c in self.app.caption))
        self.assertTrue(any('Awaiting a verified team report · HOU' in c.value for c in self.app.caption))
        frame = next(d.value for d in self.app.dataframe if 'Stat' in d.value and 'Projected' in d.value and 'Baseline' in d.value)
        player_table = next(d for d in self.app.dataframe if 'Book line (Over)' in d.value and 'Baseline' in d.value)
        self.assertEqual(json.loads(player_table.proto.columns)['Edge %']['label'], 'Projection gap')
        point = frame.loc[frame.Stat.eq('PTS')].iloc[0]
        self.assertTrue(pd.notna(point['Exp. P(over)']))
        self.assertAlmostEqual(point['Exp. P(over)']+point['Exp. P(under)']+point['Exp. P(push)'],1.)
        assist = frame.loc[frame.Stat.eq('AST')].iloc[0]
        self.assertGreater(assist['Exp. P(push)'], 0.)
        self.assertAlmostEqual(sum(assist[col] for col in dashboard.PROBABILITY_COLUMNS), 1.)
        self.assertTrue(frame.loc[~frame.Stat.isin(['PTS','AST']),'Exp. P(over)'].isna().all())
        self.assertAlmostEqual(point['Edge %'],abs(round((point.Projected/point['Book implied total']-1)*100,2)))
        rows = next(call.args[1] for call in reversed(self.probability_tracking.call_args_list)
                    if call.args[3]=='player')
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['mean'],point.Projected)
        self.assertEqual(rows[0]['mode'],'Standard')
        edge_observations = next(call.args[1] for call in reversed(self.probability_tracking.call_args_list)
                                 if call.args[3]=='edges')
        self.assertGreater(len(edge_observations),0)
        self.assertTrue(all(r['captured_at'] < r['start'] for r in edge_observations))
        edge_tables = self.edge_frames()
        self.assertEqual(len(edge_tables), 2)
        self.assertTrue(all('Review flags' in table for table in edge_tables))
        self.assertTrue(all('EV %' in table and 'Edge %' not in table and 'Reference minutes' not in table for table in edge_tables))
        self.assertFalse(any(r.key == 'edges_ranking' for r in self.app.radio))
        details = next(e for e in self.app.expander if e.label == 'Game projection details')
        self.assertFalse(details.proto.expanded)
        self.assertTrue(any('Minutes for this game' in c.value for c in details.caption))
        # The optional filter changes visibility only and does not recompute prices.
        review_widget=next(w for w in self.app.get('button_group') if w.key=='edges_review_view')
        self.fragment_id=self.fragment_for(review_widget)
        with patch.object(dashboard,'game_quote_probabilities',side_effect=AssertionError('Review filter recalculated probabilities')):
            review_widget.set_value('More robust plays').run()
            self.assert_no_errors()
            self.assertTrue(any('No plays currently pass every robustness check' in item.value for item in self.app.info))
            next(w for w in self.app.get('button_group') if w.key=='edges_review_view').set_value('All plays').run()
            self.assert_no_errors()
            for before,after in zip(edge_tables,self.edge_frames()):pd.testing.assert_frame_equal(before,after)
        player_teams = self.roster.set_index('PLAYER_NAME').TEAM_ABBREVIATION
        for team, table in zip(['ATL', 'HOU'], edge_tables):
            self.assertEqual(set(table.Player.map(player_teams)), {team})
            self.assertEqual(table.Rank.drop_duplicates().tolist(), list(range(1, table.Player.nunique() + 1)))
            self.assertTrue(table.Rank.is_monotonic_increasing)
            self.assertTrue(table.groupby('Rank')['EV %'].max().is_monotonic_decreasing)
            for _, player_rows in table.groupby('Rank'):
                self.assertEqual(player_rows.Player.nunique(), 1)
                self.assertTrue(player_rows['EV %'].is_monotonic_decreasing)
            self.assertTrue(table['EV %'].gt(0).all())
            self.assertTrue(table['Good-to minutes'].dropna().between(.5, 48).all())
            self.assertIn(f'{team} — {len(table)} edges', [h.value for h in self.app.subheader])
        self.assertTrue({r['id'] for r in rows}.issubset({r['id'] for r in edge_observations}))
        self.assertEqual(rows[1]['stat'],'AST')
        self.assertAlmostEqual(rows[1]['mean'],assist.Projected)
        feeds = [m.call_count for m in (self.live,self.logs,self.effects,self.imported)]
        toggle = self.app.toggle(key='edges_recent_role')
        self.fragment_id = self.fragment_for(toggle)
        toggle.set_value(True).run()
        self.assert_no_errors()
        shown_edges = self.edge_frames()
        self.assertEqual(len(shown_edges),2)
        for original, shown in zip(edge_tables,shown_edges):
            pd.testing.assert_frame_equal(shown[original.columns],original)
        with patch.object(dashboard, 'game_quote_probabilities', side_effect=AssertionError('Search recalculated game probabilities')):
            search = self.app.text_input(key='edges_player_search')
            self.fragment_id = self.fragment_for(search)
            search.set_value(target).run()
            self.assert_no_errors()
            self.assertEqual(set(pd.concat(self.edge_frames()).Player), {target})
            self.app.text_input(key='edges_player_search').set_value('').run()
            self.assert_no_errors()
        self.assertEqual([m.call_count for m in (self.live,self.logs,self.effects,self.imported)],feeds)
        extra = self.app.toggle(key='edges_extra_columns')
        self.fragment_id = self.fragment_for(extra)
        with (patch.object(dashboard, 'sportsbook_props', side_effect=AssertionError('Display toggle refetched odds')),
              patch.object(dashboard, 'game_quote_probabilities', side_effect=AssertionError('Display toggle recalculated probabilities'))):
            extra.set_value(True).run()
        self.assert_no_errors()
        for before, table in zip(shown_edges, self.edge_frames()):
            pd.testing.assert_frame_equal(table[before.columns],before)
            self.assertIn('EV %', table)
            self.assertIn('Edge %', table)
            self.assertTrue(table.groupby('Rank')['EV %'].max().is_monotonic_decreasing)
            self.assertIn('Exp. P(push)', table)
            self.assertTrue(table['Minutes cushion'].dropna().ge(0).all())
            np.testing.assert_allclose(table['Minutes cushion'],
                                       (table['Projected minutes'] - table['Good-to minutes']).abs())
        # AppTest exposes only the most recently rerun fragment's elements.
        # Restore the full test tree before the separate player-slider check.
        self.fragment_id = None
        self.app.run()
        self.assert_no_errors()
        feeds = (self.live, self.logs, self.effects, self.imported, self.schedule, next_game, events, game_lines, player_props)
        counts = [m.call_count for m in feeds]
        self.fragment_id = self.fragment_for(self.app.slider[0])
        self.app.slider[0].set_value(12.).run()
        self.assert_no_errors()
        row = self.probability_tracking.call_args.args[1][0]
        self.assertEqual(row['mode'],'Manual minutes')
        self.assertEqual(row['minutes'],12.)
        self.assertEqual([m.call_count for m in feeds], counts)

        # Simulate the loaded prices expiring while the user continues adjusting minutes.
        for market in payload['bookmakers'][0]['markets']:
            market['last_update'] = (now - timedelta(minutes=16)).isoformat()
        self.app.slider[0].set_value(13.).run()
        self.assert_no_errors()
        comparison = next(d.value for d in self.app.dataframe if 'Market status' in d.value)
        self.assertTrue(comparison.loc[comparison.Stat.isin(['PTS','AST']), 'Market status'].str.startswith('Stale').all())
        self.assertEqual(self.probability_tracking.call_args.args[1], [])
        self.assertEqual([m.call_count for m in feeds], counts)

    def test_robust_plays_collect_all_games_keep_save_ids_and_report_missing_coverage(self):
        now = datetime.now(timezone.utc)
        start = (now + timedelta(hours=4)).isoformat()
        events = [dict(id='one', home_team='Houston Rockets', away_team='Atlanta Hawks', commence_time=start),
                  dict(id='two', home_team='Charlotte Hornets', away_team='Cleveland Cavaliers', commence_time=start)]
        self.mock('get_odds_api_key', return_value='test-key')
        self.mock('sportsbook_events', return_value=events)
        self.mock('sportsbook_game_lines', return_value={})
        self.mock('team_projection_preview', side_effect=lambda ui, rows, *args: rows)
        def props(event_id, *args):
            event = next(e for e in events if e['id'] == event_id)
            return {**event, 'bookmakers':[{'key':'fanduel','markets':[{
                'key':'player_points','last_update':now.isoformat(),'outcomes':[
                    dict(description=name,name=side,point=20.5,price=-110)
                    for name in self.roster.PLAYER_NAME for side in ['Over','Under']]}]}]}
        self.mock('sportsbook_props', side_effect=props)
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=start,GameStatus='Scheduled')
            for side,opp,venue in [('HOU','ATL','home'),('ATL','HOU','away'),
                                   ('CHA','CLE','home'),('CLE','CHA','away')]])
        def reviewed(edges, *args, **kwargs):
            result = dashboard.unavailable_review(edges)
            result.loc[result.index[:2], ['Robust play','Review group']] = [True,'More robust']
            result.loc[result.index[:2], ['Minutes flag','Role flag','Injury flag']] = 'Clear'
            return result
        self.mock('assess_edges', side_effect=reviewed)
        # This fixture isolates slate aggregation. The live robust filter also
        # requires Tabs agreement; absent Tabs data must not clear that check.
        self.mock('add_tabs_projection_review', side_effect=lambda rows, *args:
                  rows.assign(**{'Tabs projection flag': 'Agrees'}))
        self.app.session_state['edges_review_view'] = 'More robust plays'
        self.app.run()
        self.assert_no_errors()
        self.assertTrue(any('4 more robust plays across 2 upcoming games' in m.value for m in self.app.success))
        frames = self.edge_frames()
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(frames[0]), 4)
        self.assertEqual(set(frames[0].Game), {'ATL @ HOU','CLE @ CHA'})
        self.assertTrue(frames[0].groupby('Rank')['EV %'].max().is_monotonic_decreasing)
        component = next(e for e in self.app.get('bidi_component') if 'sportsbook_edge_table' in e.proto.component_name)
        data = json.loads(component.proto.json)
        self.assertEqual({row['pick']['event'] for row in data['rows']}, {'one','two'})
        # Recreating the dashboard must still read both feeds, but redo only
        # calculations whose inputs changed. Save IDs and rank order must survive.
        with patch.object(dashboard, 'calculate_game_edges', wraps=dashboard.calculate_game_edges) as calc:
            dashboard.assess_edges.reset_mock()
            dashboard.sportsbook_props.reset_mock()
            self.app.run()
            self.assert_no_errors()
            self.assertEqual({c.args[0] for c in dashboard.sportsbook_props.call_args_list}, {'one', 'two'})
            calc.assert_not_called()
            dashboard.assess_edges.assert_not_called()
            pd.testing.assert_frame_equal(self.edge_frames()[0], frames[0], check_exact=True)
            def moved(event_id, *args):
                payload = props(event_id)
                if event_id == 'two':
                    for outcome in payload['bookmakers'][0]['markets'][0]['outcomes']:
                        outcome['price'] = -102
                return payload
            with patch.object(dashboard, 'sportsbook_props', side_effect=moved):
                self.app.run()
                self.assert_no_errors()
                self.assertEqual([c.args[2]['id'] for c in calc.call_args_list], ['two'])
                self.assertEqual([c.args[2]['id'] for c in dashboard.assess_edges.call_args_list], ['two'])
        by_player = frames[0].set_index('Player')
        target = frames[0].iloc[0].Player
        search = self.app.text_input(key='edges_player_search')
        self.fragment_id = self.fragment_for(search)
        with patch.object(dashboard, 'game_quote_probabilities', side_effect=AssertionError('Search recalculated probabilities')):
            search.set_value(target).run()
        self.assert_no_errors()
        self.assertEqual(set(self.edge_frames()[0].Player), {target})
        self.assertTrue(any('4 more robust plays across 2 upcoming games' in m.value for m in self.app.success))
        self.assertAlmostEqual(self.edge_frames()[0].iloc[0].Projected, by_player.loc[target,'Projected'])
        self.app.text_input(key='edges_player_search').set_value('').run()
        with patch.object(dashboard,'sportsbook_props',side_effect=lambda event_id,*args:
                          props(event_id) if event_id == 'one' else (_ for _ in ()).throw(dashboard.OddsFeedError('unavailable'))):
            self.app.button(key='edges_review_refresh').click().run()
        self.assert_no_errors()
        self.assertEqual(set(self.edge_frames()[0].Game), {'ATL @ HOU'})
        self.assertTrue(any('No verified qualifying results from: CLE @ CHA' in w.value for w in self.app.warning))

    def test_tabs_blend_is_shared_across_pages_and_stale_source_restores_own_minutes(self):
        now = pd.Timestamp.now(tz='UTC')
        start = now + pd.Timedelta(hours=4)
        day = start.tz_convert('America/New_York').date().isoformat()
        event = dict(id='blend',home_team='Houston Rockets',away_team='Atlanta Hawks',commence_time=start.isoformat())
        self.mock('get_odds_api_key',return_value='test-key')
        self.mock('sportsbook_events',return_value=[event])
        self.mock('sportsbook_game_lines',return_value={})
        self.mock('team_projection_preview',side_effect=lambda ui,rows,*args:rows)
        self.mock('next_team_game',return_value={'Opponent':'HOU','GameTimeUTC':start.isoformat()})
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[team],Opponent=opp,Venue=venue,GameTimeUTC=start.isoformat(),GameStatus='Scheduled')
            for team,opp,venue in [('ATL','HOU','away'),('HOU','ATL','home')]])
        own,refs={},[]
        for team,opponent in [('ATL','HOU'),('HOU','ATL')]:
            ids=self.roster.loc[self.roster.TEAM_ABBREVIATION.eq(team),'PLAYER_ID'].tolist()
            for i,pid in enumerate(ids):
                own[pid]=30. if i<8 else 0.
                minutes=24. if i==0 else 36. if i==1 else own[pid]
                refs.append(dict(PLAYER_ID=pid,Team=team,Opponent=opponent,game_date=day,minutes=minutes,
                    source='TabsNBA',updated_at=now.isoformat(),independent=True,
                    source_updated_at=now.isoformat(),requires_source_timestamp=True,source_max_age_hours=2))
        target=self.roster.loc[self.roster.TEAM_ABBREVIATION.eq('ATL')].iloc[0]
        self.mock('for_matchup',return_value=own)
        references=pd.DataFrame(refs)
        connector=self.mock('render_tabs_comparison',return_value=references)
        self.mock('sportsbook_props',return_value={**event,'bookmakers':[{'key':'fanduel','markets':[{
            'key':'player_points','last_update':now.isoformat(),'outcomes':[
                dict(description=name,name=side,point=20.5,price=-110)
                for name in self.roster.PLAYER_NAME for side in ['Over','Under']]}]}]})
        self.app.session_state['projection_team']='ATL'
        self.app.session_state['projection_player']=target.PLAYER_NAME
        self.app.run()
        self.assert_no_errors()
        self.assertEqual(self.app.slider[0].value,27.)
        self.assertTrue(any('Your minutes: 30.0 · TabsNBA: 24.0' in c.value for c in self.app.caption))
        edge_frame=pd.concat(self.edge_frames())
        self.assertEqual(edge_frame.loc[edge_frame.Player.eq(target.PLAYER_NAME),'Projected minutes'].iloc[0],27.)
        contributions=next(d.value for d in self.app.dataframe if 'Stat baseline' in d.value and 'PRA' in d.value and 'Minutes source' in d.value)
        self.assertEqual(contributions.loc[contributions.Player.eq(target.PLAYER_NAME),'Projected minutes'].iloc[0],27.)
        detail = self.team_minutes_details(contributions)['ATL', target.PLAYER_NAME]
        self.assertIn('Your projection: 30.0 min', detail)
        self.assertIn('TabsNBA projection: 24.0 min', detail)
        self.assertIn('You − TABS: +6.0 min', detail)
        self.assertIn('Used by model: 27.0 min', detail)
        np.testing.assert_allclose(contributions.groupby('Team')['Projected minutes'].sum(),[240.,240.])
        np.testing.assert_allclose(contributions.PRA,contributions.PTS+contributions.REB+contributions.AST,atol=.011)
        counts=[m.call_count for m in (self.live,self.logs,self.effects,self.imported,connector)]
        self.fragment_id=self.fragment_for(self.app.slider[0])
        self.app.slider[0].set_value(20.).run()
        self.assert_no_errors()
        self.assertEqual([m.call_count for m in (self.live,self.logs,self.effects,self.imported,connector)],counts)
        incoming=self.roster.loc[self.roster.TEAM_ABBREVIATION.eq('ATL')].iloc[8]
        donor=self.roster.loc[self.roster.TEAM_ABBREVIATION.eq('ATL')].iloc[2]
        changed=references.copy()
        changed.loc[changed.PLAYER_ID.eq(incoming.PLAYER_ID),'minutes']=12.
        changed.loc[changed.PLAYER_ID.eq(donor.PLAYER_ID),'minutes']=18.
        connector.return_value=changed
        self.fragment_id=None
        self.app.run()
        self.assert_no_errors()
        contributions=next(d.value for d in self.app.dataframe if 'Stat baseline' in d.value and 'PRA' in d.value and 'Minutes source' in d.value)
        newcomer=contributions.loc[contributions.Player.eq(incoming.PLAYER_NAME)].iloc[0]
        self.assertGreater(newcomer['Projected minutes'],0.)
        self.assertGreater(newcomer.PTS,0.)  # Rebuilt from a real baseline, not zero scaled upward.
        self.assertEqual(own[int(incoming.PLAYER_ID)],0.)
        detail = self.team_minutes_details(contributions)['ATL', incoming.PLAYER_NAME]
        self.assertIn('Your projection: 0.0 min', detail)
        self.assertIn('TabsNBA projection: 12.0 min', detail)
        self.assertIn('You − TABS: -12.0 min', detail)
        totals=next(d.value for d in self.app.dataframe if 'Minutes' in d.value and 'Stat coverage' in d.value)
        np.testing.assert_allclose(totals.Minutes,[240.,240.])  # Raw totals, before display rounding.
        view = self.app.radio(key='team_projection_view')
        self.fragment_id = self.fragment_for(view)
        view.set_value('All games — player projections').run()
        self.assert_no_errors()
        all_players = next(d.value for d in self.app.dataframe if 'Rank' in d.value and 'Game' in d.value)
        self.assertEqual(self.team_minutes_details(all_players)['ATL', incoming.PLAYER_NAME], detail)
        # Source expiry removes the blend on the next normal page render, without
        # mutating the approved rotation or reusing a blended cache entry.
        connector.return_value=references.assign(source_updated_at=(now-pd.Timedelta(hours=3)).isoformat())
        self.fragment_id=None
        for key in list(self.app.session_state):
            if key.startswith('custom_minutes_'):del self.app.session_state[key]
        self.app.run()
        self.assert_no_errors()
        self.assertEqual(self.app.slider[0].value,30.)
        self.assertEqual(own[int(target.PLAYER_ID)],30.)
        all_players = next(d.value for d in self.app.dataframe if 'Rank' in d.value and 'Game' in d.value)
        detail = self.team_minutes_details(all_players)['ATL', target.PLAYER_NAME]
        self.assertIn('Your projection: 30.0 min', detail)
        self.assertIn('TabsNBA projection: Unavailable', detail)
        self.assertNotIn('You − TABS', detail)
        self.assertIn('Used by model: 30.0 min', detail)

    def test_team_player_navigation_selects_player_and_exact_matchup(self):
        self.fragment_id = self.fragment_for(self.app.selectbox(key='projection_player'))
        counts = [m.call_count for m in (self.live, self.logs, self.effects, self.imported, self.schedule)]
        target = self.roster[self.roster.TEAM_ABBREVIATION.eq('HOU')].iloc[0]
        self.app.session_state['pending_player_navigation'] = dict(
            player_id=int(target.PLAYER_ID), team='HOU', opponent='MIL',
            start='2026-10-29T00:00:00+00:00', book='FanDuel')
        self.app.run()
        self.assert_no_errors()
        self.assertEqual(self.app.selectbox(key='projection_team').value, 'HOU')
        self.assertEqual(self.app.selectbox(key='projection_player').value, target.PLAYER_NAME)
        self.assertEqual(self.app.selectbox(key='projection_opponent').value, 'MIL')
        self.assertIn(f'{target.PLAYER_NAME} vs MIL', [h.value for h in self.app.subheader])
        self.assertTrue(any('Selected game: HOU vs MIL' in c.value for c in self.app.caption))
        self.assertEqual([m.call_count for m in (self.live, self.logs, self.effects, self.imported, self.schedule)], counts)
        self.app.button(key='reset_projection_opponent').click().run()
        self.assert_no_errors()
        self.assertEqual(self.app.selectbox(key='projection_opponent').value, 'ATL')

    def test_schedule_failure_has_retry_not_a_false_empty_slate(self):
        self.fragment_id = self.fragment_for(self.app.date_input(key='matchup_date'))
        self.schedule.side_effect = ScheduleUnavailable('temporary feed failure')
        counts = [m.call_count for m in (self.live, self.logs, self.imported, self.build)]
        self.app.run()
        self.assert_no_errors()
        self.assertTrue(any('temporarily unavailable' in w.value for w in self.app.warning))
        self.assertFalse(any('No upcoming' in i.value for i in self.app.info))
        retry = self.app.button(key='matchup_schedule_reload')
        self.assertEqual(retry.label, 'Retry schedule')
        self.schedule.side_effect = None
        self.schedule.return_value = pd.DataFrame()
        retry.click().run()
        self.assert_no_errors()
        self.assertTrue(any('No upcoming' in i.value for i in self.app.info))
        self.assertFalse(self.app.warning)
        self.assertEqual(self.app.button(key='matchup_schedule_reload').label, 'Reload schedule')
        self.schedule.clear.assert_called_once_with(dashboard.SEASON, self.app.date_input(key='matchup_date').value)
        self.assertEqual([m.call_count for m in (self.live, self.logs, self.imported, self.build)], counts)

    def test_conditional_team_view_without_approvals_never_updates_normal_snapshots(self):
        from approved_minutes import digest
        now = pd.Timestamp.now(tz='UTC')
        tip = now + pd.Timedelta(hours=2)
        day = tip.tz_convert('America/New_York').date()
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=tip.isoformat(),GameStatus='Scheduled')
            for side,opp,venue in [('HOU','ATL','home'),('ATL','HOU','away')]])
        teams = []
        for team in ('ATL','HOU'):
            rows = []
            for i,p in enumerate(self.roster[self.roster.TEAM_ABBREVIATION.eq(team)].head(7).itertuples()):
                j = 6-i if team=='ATL' and i in (0,6) else i
                rows.append([int(p.PLAYER_ID),p.PLAYER_NAME,40 if i<6 else 0,i<5,40 if j<6 else 0,j<5])
            teams.append(dict(team_id=TEAM_IDS[team], team=team, players=rows))
        pid, name = teams[0]['players'][0][:2]
        raw = dict(schema='nba_conditional_v1', game_date=str(day), game_key=f"{day}_{TEAM_IDS['ATL']}_{TEAM_IDS['HOU']}",
                   away_team_id=TEAM_IDS['ATL'], home_team_id=TEAM_IDS['HOU'], team_id=TEAM_IDS['ATL'],
                   player_id=pid, play_pct=50., teams=teams, shared_at=now.isoformat(), tipoff_at=tip.isoformat())
        raw['case_id'] = digest(raw)
        self.app.session_state['nba_minutes_link'] = {'conditional_rotations':[raw]}
        self.app.date_input(key='team_projection_date').set_value(day).run()
        self.assert_no_errors()
        view = self.app.radio(key='team_projection_view')
        snapshots = dict(self.app.session_state['team_projection_snapshots'])
        self.fragment_id = self.fragment_for(view)
        view.set_value('Conditional IN / OUT').run()
        self.assert_no_errors()
        next(s for s in self.app.selectbox if s.label=='Conditional rotation').select(raw['case_id']).run()
        self.assert_no_errors()
        comparison = next(d.value for d in self.app.dataframe if 'Min IN' in d.value).set_index('Player')
        self.assertEqual(comparison.loc[name,'Min IN'],40)
        self.assertEqual(comparison.loc[name,'Min OUT'],0)
        self.assertGreater(comparison.loc[name,'PTS IN'],0)
        self.assertEqual(comparison.loc[name,'PTS OUT'],0)
        scenario = self.app.radio(key='conditional_side_'+raw['case_id'])
        self.fragment_id = self.fragment_for(scenario)
        scenario.set_value('OUT').run()
        self.assert_no_errors()
        players = next(d.value for d in self.app.dataframe if 'Starter' in d.value)
        self.assertNotIn(name,players.Player.tolist())
        self.assertEqual(players.groupby('Team').Min.sum().to_dict(),{'ATL':240,'HOU':240})
        self.assertEqual(players.groupby('Team').Starter.sum().to_dict(),{'ATL':5,'HOU':5})
        self.assertEqual(self.app.session_state['team_projection_snapshots'],snapshots)

    def test_conditional_preview_becomes_exact_live_lineup_and_manual_reapproval_releases_it(self):
        from minutes_sync import validate_feed
        now = pd.Timestamp.now(tz='UTC')
        tip = now + pd.Timedelta(hours=2)
        day = tip.tz_convert('America/New_York').date()
        selected = self.app.selectbox(key='projection_player').value
        self.mock('next_team_game', return_value=dict(Opponent='HOU', GameTimeUTC=tip.isoformat()))
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=tip.isoformat(),GameStatus='Scheduled')
            for side,opp,venue in [('HOU','ATL','home'),('ATL','HOU','away')]])
        game = dict(game_date=str(day),game_key=f"{day}_{TEAM_IDS['ATL']}_{TEAM_IDS['HOU']}",
                    away_team_id=TEAM_IDS['ATL'],home_team_id=TEAM_IDS['HOU'])
        teams, references = [], []
        for team, opponent in [('ATL','HOU'),('HOU','ATL')]:
            pool = self.roster[self.roster.TEAM_ABBREVIATION.eq(team)].copy()
            pool['selected'] = pool.PLAYER_NAME.eq(selected)
            pool = pool.sort_values(['selected','PROJECTED_MIN'],ascending=False).head(7)
            rows = []
            for i,p in enumerate(pool.itertuples()):
                j = 6-i if team=='ATL' and i in (0,6) else i
                rows.append([int(p.PLAYER_ID),p.PLAYER_NAME,40 if i<6 else 0,i<5,40 if j<6 else 0,j<5])
                references.append(dict(PLAYER_ID=int(p.PLAYER_ID),Team=team,Opponent=opponent,
                    game_date=str(day),minutes=[30.,42.,42.,42.,42.,42.,0.][i],
                    source='TabsNBA',updated_at=now.isoformat(),independent=True,source_status='Projected'))
            teams.append(dict(team_id=TEAM_IDS[team], team=team, players=rows))
        self.mock('render_tabs_comparison',return_value=pd.DataFrame(references))
        pid, name = teams[0]['players'][0][:2]
        self.assertEqual(selected,name)
        shared = dict(**game, schema='nba_conditional_v1', team_id=TEAM_IDS['ATL'], player_id=pid,
                      play_pct=50., teams=teams, shared_at=(now-pd.Timedelta(hours=1)).isoformat(),
                      tipoff_at=tip.isoformat())
        shared['case_id'] = digest(shared)
        self.app.session_state['nba_minutes_link'] = {'conditional_rotations':[shared]}
        self.app.date_input(key='team_projection_date').set_value(day).run()
        view = self.app.radio(key='team_projection_view')
        self.fragment_id = self.fragment_for(view)
        view.set_value('Conditional IN / OUT').run()
        self.assert_no_errors()
        next(s for s in self.app.selectbox if s.label=='Conditional rotation').select(shared['case_id']).run()
        self.assert_no_errors()
        self.assertIn('conditional_watching',self.app.session_state)
        self.app.session_state['nba_minutes_link'] = {'conditional_rotations':None}
        self.fragment_id = None

        for version,side in enumerate(('OUT','IN',None),1):
            records = []
            for team in teams:
                index = 4 if side=='OUT' else 2
                players=[dict(player_id=p[0],player_name=p[1],minutes=p[index],starter=p[index+1],
                              injury_status='Out' if side=='OUT' and p[0]==pid else 'Available')
                         for p in team['players']]
                record = dict(schema='nba_approved_minutes_v1',game_key=game['game_key'],game_date=str(day),
                    team_id=team['team_id'],team=team['team'],players=players,approval_version=version,
                    opponent_id=TEAM_IDS['HOU' if team['team']=='ATL' else 'ATL'],approved_by='test',warnings=[],
                    approved_at=now.isoformat())
                if side and team['team']=='ATL':
                    record['conditional_result']=dict(player_id=pid,side=side,report_at=now.isoformat())
                records.append(record)
            pack = dict(schema='nba_approved_slate_v1',games=[game],approvals=records)
            pack['bundle_id'] = digest(pack)
            self.imported.return_value = validate_feed(dict(bundles=[pack]),self.roster,'2026-27')
            self.app.run()
            self.assert_no_errors()
            self.assertEqual(self.app.radio(key='team_projection_view').value,'One game')
            players = next(d.value for d in self.app.dataframe
                           if 'Player' in d.value and 'Stat baseline' in d.value and 'PRA' in d.value)
            expected = {'OUT':0., 'IN':40., None:35.}[side]
            if side=='OUT':
                self.assertNotIn(name,players.Player.values)
                self.assertEqual(players.loc[players.Player.eq(teams[0]['players'][6][1]),'Projected minutes'].item(),40.)
            else:
                self.assertEqual(players.loc[players.Player.eq(name),'Projected minutes'].item(),expected)
            self.assertEqual(players.loc[players.Player.eq(teams[1]['players'][0][1]),'Projected minutes'].item(),35.)
            self.assertTrue(any(f'Automatic setting: {expected:.1f} minutes' in c.value for c in self.app.caption))
            self.assertEqual(players.groupby('Team')['Projected minutes'].sum().to_dict(),{'ATL':240.,'HOU':240.})

    def test_all_game_player_rankings_match_single_game_and_sort_without_rebuilding(self):
        start = (pd.Timestamp.now(tz='UTC')+pd.Timedelta(hours=4)).isoformat()
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=start,GameStatus='Scheduled')
            for side,opp,venue in [('HOU','ATL','home'),('ATL','HOU','away'),
                                   ('DET','BOS','home'),('BOS','DET','away')]])
        self.app.run()
        self.assert_no_errors()
        single = next(d.value for d in self.app.dataframe
                      if 'Minutes source' in d.value and 'Stat baseline' in d.value and 'PRA' in d.value).set_index('Player')
        view = self.app.radio(key='team_projection_view')
        self.fragment_id = self.fragment_for(view)
        view.set_value('All games — player projections').run()
        self.assert_no_errors()
        all_players = next(d.value for d in self.app.dataframe if 'Rank' in d.value and 'Game' in d.value)
        self.assertEqual(set(all_players.Team), {'ATL','HOU','BOS','DET'})
        self.assertTrue(all_players.PTS.dropna().is_monotonic_decreasing)
        details = self.team_minutes_details(all_players)
        for detail in details.values():
            self.assertIn('TabsNBA projection: Unavailable', detail)
        # This shares the exact final game projections, not a new approximation.
        for stat in ['PTS','REB','AST','3PM','PRA']:
            pd.testing.assert_series_equal(all_players.set_index('Player').loc[single.index,stat],single[stat],check_names=False)
        counts = [m.call_count for m in (self.live,self.logs,self.effects,self.imported,self.schedule,self.build)]
        sort = self.app.selectbox(key='team_players_sort')
        self.assertNotEqual(self.fragment_for(sort),self.fragment_id)
        self.fragment_id = self.fragment_for(sort)
        sort.select('Rebounds (REB)').run()
        self.assert_no_errors()
        ranked = next(d.value for d in self.app.dataframe if 'Rank' in d.value and 'Game' in d.value)
        self.assertTrue(ranked.REB.dropna().is_monotonic_decreasing)
        self.assertEqual(self.team_minutes_details(ranked), details)
        self.assertEqual([m.call_count for m in (self.live,self.logs,self.effects,self.imported,self.schedule,self.build)],counts)

    def test_team_schedule_outage_preserves_verified_games_and_projections(self):
        day = self.app.date_input(key='team_projection_date').value
        now = pd.Timestamp.now(tz='UTC')
        start = (now + pd.Timedelta(hours=4)).isoformat()
        frame = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS['BOS'], Opponent='BKN', Venue='home', GameTimeUTC=start, GameStatus='Scheduled'),
            dict(TEAM_ID=TEAM_IDS['BKN'], Opponent='BOS', Venue='away', GameTimeUTC=start, GameStatus='Scheduled'),
        ])
        frame.attrs.update(schedule_checked_at=(now-pd.Timedelta(minutes=6)).isoformat(),
                           schedule_season=dashboard.SEASON, schedule_date=day.isoformat())
        self.schedule_memory.remember(dashboard.SEASON, day, frame)
        self.schedule.side_effect = ScheduleUnavailable('temporary feed failure')
        self.fragment_id = self.fragment_for(self.app.selectbox(key='team_projection_book'))
        counts = [m.call_count for m in (self.live, self.logs, self.imported)]
        self.app.run()
        self.assert_no_errors()
        self.assertTrue(any('Showing the schedule verified at' in w.value for w in self.app.warning))
        self.assertEqual(self.app.button(key='team_schedule_reload').label, 'Retry schedule')
        self.assertIn('BKN @ BOS — FanDuel', [h.value for h in self.app.subheader])
        self.assertTrue(self.app.dataframe)
        self.assertEqual([m.call_count for m in (self.live, self.logs, self.imported)], counts)

    def test_new_approved_import_replaces_game_cache_for_all_tabs(self):
        selected = self.app.selectbox(key='projection_player').value
        game_key = f'2026-10-27_{TEAM_IDS["ATL"]}_{TEAM_IDS["HOU"]}'
        approvals = []
        for team, opponent in [('ATL', 'HOU'), ('HOU', 'ATL')]:
            rows = self.roster[self.roster.TEAM_ABBREVIATION.eq(team)].copy()
            # Include the selected player first; no private minutes are used.
            rows['selected'] = rows.PLAYER_NAME.eq(selected)
            rows = rows.sort_values(['selected', 'PROJECTED_MIN'], ascending=False).head(6)
            approvals.append(dict(schema='nba_approved_minutes_v1', game_date='2026-10-27',
                game_key=game_key, team_id=TEAM_IDS[team], team=team,
                opponent_id=TEAM_IDS[opponent], approved_at='2026-10-26T12:00:00Z',
                approved_by='test', approval_version=1, warnings=[],
                players=[dict(player_id=int(row.PLAYER_ID), player_name=row.PLAYER_NAME,
                              minutes=[39.9, 40.1, 40., 40., 40., 40.][i],
                              starter=i<5, injury_status='Available')
                         for i, row in enumerate(rows.itertuples())]))
        bundle = dict(schema='nba_approved_slate_v1', approvals=approvals,
                      games=[dict(game_key=game_key, game_date='2026-10-27',
                                  away_team_id=TEAM_IDS['ATL'], home_team_id=TEAM_IDS['HOU'])])
        bundle['bundle_id'] = digest(bundle)
        self.imported.return_value = validate_bundle(bundle, self.roster, '2026-27')
        refresh = next(b for b in self.app.button if b.label == 'Refresh live data')
        self.fragment_id = self.fragment_for(refresh)
        self.app.run()  # An upload belongs to the parent dashboard fragment.
        self.assert_no_errors()
        before = next(d.value for d in self.app.dataframe if 'Stat' in d.value and 'Projected' in d.value).set_index('Stat')
        self.assertTrue(any('39.9 minutes (Approved game minutes)' in c.value for c in self.app.caption))

        bundle['approvals'][0]['players'][0]['minutes'] = 34.9
        bundle['approvals'][0]['players'][1]['minutes'] = 45.1
        bundle.pop('bundle_id')
        bundle['bundle_id'] = digest(bundle)
        self.imported.return_value = validate_bundle(bundle, self.roster, '2026-27')
        self.app.run()
        self.assert_no_errors()
        after = next(d.value for d in self.app.dataframe if 'Stat' in d.value and 'Projected' in d.value).set_index('Stat')
        self.assertTrue(any('34.9 minutes (Approved game minutes)' in c.value for c in self.app.caption))
        self.assertAlmostEqual(after.loc['PTS', 'Baseline'], before.loc['PTS', 'Baseline'] * 34.9 / 39.9)

    def test_player_and_top_edges_share_stronger_steals_blocks_projections(self):
        self.assert_shared_player_prior(4,1000.)

    def test_player_edges_and_team_views_share_tapered_player_prior(self):
        self.assert_shared_player_prior(15,1000.*5/12)

    def test_player_edges_and_team_views_use_current_rates_after_twenty_appearances(self):
        self.assert_shared_player_prior(20,0.)

    def test_learned_steals_shared_across_player_edges_and_team_views(self):
        player_id = self.roster.set_index('PLAYER_NAME').loc['Jalen Johnson','PLAYER_ID']
        self.steal_feed.return_value.read.return_value = {player_id: {
            'current': {'games':20., 'minutes':480., 'deflections':40.}, 'as_of':'2026-12-07'}}
        self.assert_shared_player_prior(20,0.,deflection_rate=40/480)
        labels = [c.value for c in self.app.caption if 'League calibration ×' in c.value]
        self.assertEqual(len(labels), 1)
        self.assertIn('Steals use the tested learned combination', labels[0])

    def assert_shared_player_prior(self, appearances, effective_prior, deflection_rate=None):
        self.live.return_value['players']['GP'] = appearances
        self.live.return_value['teams']['GAMES_PLAYED'] = appearances
        selected = 'Jalen Johnson'  # Veteran eligible for the new 1,000-minute baseline prior.
        self.app.session_state['projection_player'] = selected
        now = datetime.now(timezone.utc)
        start = (now+timedelta(days=1)).isoformat()
        event = dict(id='test_game', home_team='Houston Rockets', away_team='Atlanta Hawks', commence_time=start)
        self.mock('get_odds_api_key', return_value='test-only')
        self.mock('sportsbook_events', return_value=[event])
        self.mock('next_team_game', return_value={'Opponent':'HOU','GameTimeUTC':start})
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=start,GameStatus='Scheduled')
            for side,opp,venue in [('ATL','HOU','away'),('HOU','ATL','home')]])
        payload = {**event,'bookmakers':[{'key':'fanduel','markets':[
            {'key':market,'last_update':now.isoformat(),'outcomes':[
                dict(description=selected,name=side,point=.5,price=-110) for side in ['Over','Under']]}
            for market in ['player_steals','player_blocks']]}]}
        self.mock('sportsbook_props', return_value=payload)
        self.mock('sportsbook_game_lines', return_value={**event,'bookmakers':[]})
        self.app.session_state['edges_plays_only'] = False
        self.app.run()
        self.assert_no_errors()
        frames = [d.value for d in self.app.dataframe]
        preview = next(f for f in frames if 'Stat' in f and 'Baseline' in f and 'Book line (Over)' in f).set_index('Stat')
        edges = self.edge_frames()[0].set_index('Stat')
        contributions = next(f for f in frames if 'Player' in f and 'Stat baseline' in f and 'PRA' in f).set_index('Player')
        self.assertEqual(set(edges.index), {'STL','BLK'})
        from matchup_projections import assign_game_archetypes, prior_season_profiles
        from player_rate_priors import load_prior_season_minutes
        player_id = self.roster.set_index('PLAYER_NAME').loc[selected,'PLAYER_ID']
        self.assertGreaterEqual(load_prior_season_minutes('2026-27')[player_id],500.)
        history = prior_season_profiles(self.logs.return_value[0],self.roster).set_index('PLAYER_ID').loc[player_id]
        # Include the supplemental roster profiles and approved overrides used
        # by the dashboard when independently calculating the matchup group.
        effective_roster = dashboard.apply_roster_rules(dashboard.add_roster_profiles(self.roster, dashboard.SEASON))
        logs = assign_game_archetypes(self.logs.return_value[0],effective_roster)
        cluster = effective_roster.set_index('PLAYER_NAME').loc[selected,'DefCluster']
        group = logs[logs.MIN.ge(5) & logs.DefCluster.eq(cluster)].sort_values(['GAME_DATE','GAME_ID','ESPN_PLAYER_ID'])
        for stat in ['STL','BLK']:
            exposure = appearances*24
            baseline = (effective_prior/(exposure+effective_prior)*history[stat]/history.MIN +
                        exposure/(exposure+effective_prior)*3/24)*24
            if stat == 'BLK':
                past = assign_game_archetypes(pd.read_csv(ROOT / 'data/block_history_2025_26.csv'),effective_roster)
                own = past.set_index('PLAYER_ID').loc[player_id]
                others = past[past.PLAYER_ID.ne(player_id)]
                peers = others[others.DefCluster.eq(cluster)]
                role_rate = (peers.BLK.sum()+5000*others.BLK.sum()/others.MIN.sum())/(peers.MIN.sum()+5000)
                target = (own.BLK+500*role_rate)/(own.MIN+500)
                block_prior = max(500,effective_prior)
                baseline = (exposure*3/24+block_prior*target)/(exposure+block_prior)*24
            if stat == 'STL' and deflection_rate is not None:
                from steal_deflections import learned_rate
                baseline = learned_rate(baseline/24,deflection_rate)*24
            if stat == 'STL':
                day = datetime.now(dashboard.ZoneInfo('America/New_York')).date()
                stats = dashboard.steal_calibration.calculate(dashboard.SEASON, day, {}, pd.DataFrame())
                self.assertTrue(any(f'Steals calibration · ×{stats.factor:.5f}' in c.value for c in self.app.caption))
                baseline *= stats.factor
            self.assertAlmostEqual(preview.loc[stat,'Baseline'],baseline)
            rates = group[stat]/group.MIN*36
            deviations = (rates[group.Opponent.eq('HOU')]/rates.mean()-1).dropna()
            weights = 2 ** (-np.arange(len(deviations)-1,-1,-1)/10.)
            lift = np.dot(deviations,weights)/(20+weights.sum())
            expected = preview.loc[stat,'Baseline']*(1+lift)
            self.assertAlmostEqual(preview.loc[stat,'Projected'],expected)
            self.assertAlmostEqual(edges.loc[stat,'Projected'],expected)
            self.assertEqual(contributions.loc[selected,stat],round(expected,2))
            self.assertEqual(edges.loc[stat,'Matchup rating'],preview.loc[stat,'Matchup rating'])

    def test_disabling_matchups_keeps_steals_blocks_at_baseline(self):
        # Keep this separate: AppTest 1.53 mis-serializes single-select pills
        # on a second run when the mocked sportsbook game chooser is present.
        self.fragment_id = self.fragment_for(self.app.selectbox(key='projection_player'))
        self.app.toggle(key='opponent_adjustments').set_value(False).run()
        self.assert_no_errors()
        without = next(d.value for d in self.app.dataframe if 'Stat' in d.value and 'Projected' in d.value).set_index('Stat')
        for stat in ['STL','BLK']:
            self.assertEqual(without.loc[stat,'Projected'],without.loc[stat,'Baseline'])

    def test_rookie_actual_rates_reach_player_edges_and_team_views(self):
        selected = 'Kingston Flemings'
        self.app.session_state['projection_player'] = selected
        now = datetime.now(timezone.utc)
        start = (now+timedelta(days=1)).isoformat()
        event = dict(id='rookie_game',home_team='Houston Rockets',away_team='Atlanta Hawks',commence_time=start)
        self.mock('get_odds_api_key',return_value='test-only')
        self.mock('sportsbook_events',return_value=[event])
        self.mock('next_team_game',return_value={'Opponent':'HOU','GameTimeUTC':start})
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=start,GameStatus='Scheduled')
            for side,opp,venue in [('ATL','HOU','away'),('HOU','ATL','home')]])
        payload = {**event,'bookmakers':[{'key':'fanduel','markets':[
            {'key':market,'last_update':now.isoformat(),'outcomes':[
                dict(description=selected,name=side,point=2.5,price=-110) for side in ['Over','Under']]}
            for market in ['player_points','player_assists','player_rebounds','player_threes']]}]}
        self.mock('sportsbook_props',return_value=payload)
        self.mock('sportsbook_game_lines',return_value={**event,'bookmakers':[]})
        self.app.session_state['edges_plays_only'] = False
        self.app.run()
        self.assert_no_errors()
        frames = [d.value for d in self.app.dataframe]
        preview = next(f for f in frames if 'Stat' in f and 'Book line (Over)' in f).set_index('Stat')
        edges = self.edge_frames()[0].set_index('Stat')
        contributions = next(f for f in frames if 'Player' in f and 'Stat baseline' in f and 'PRA' in f).set_index('Player')
        for stat in ['PTS','AST','REB','3PM']:
            self.assertEqual(preview.loc[stat,'Baseline'],3.)  # 3/24 actual rate × 24 projected minutes.
            self.assertAlmostEqual(edges.loc[stat,'Projected'],preview.loc[stat,'Projected'])
            self.assertEqual(contributions.loc[selected,stat],round(preview.loc[stat,'Projected'],2))
        self.assertEqual(contributions.loc[selected,'Stat baseline'],'Current season')
        self.assertTrue(any('Actual stat sample: 4 regular-season appearances' in c.value for c in self.app.caption))

    def test_progressive_team_pipeline_agrees_on_all_four_projection_pages(self):
        selected = 'Kingston Flemings'
        rotations = self.roster[self.roster.TEAM_ABBREVIATION.isin(['ATL','HOU'])]
        self.mock('for_matchup', return_value=rotations.set_index('PLAYER_ID').PROJECTED_MIN.to_dict())
        self.app.session_state['projection_player'] = selected
        self.app.session_state['edges_plays_only'] = False
        prior = dashboard.prior_matchup_effects(self.roster, 'season-blend-integration')
        self.mock('prior_matchup_effects', return_value=prior)
        calculate = self.effects._mock_wraps
        self.effects.side_effect = lambda logs, **kw: {key:{**value,'PTS':value.get('PTS',0.)+10.}
            if key[0]=='Off' else value for key,value in calculate(logs, **kw).items()}
        # Full historical fixture serves as a synthetic complete current season.
        # Change rates so an accidental all-prior path cannot pass unnoticed.
        current = self.logs.return_value[0].copy()
        current.AST *= .8
        current.FG3A += 1.
        current.FGA += 1.
        self.logs.return_value = (current, {'errors':[]})
        self.live.return_value['teams']['GAMES_PLAYED'] = 82
        # Use plausible shooting conversion; the generic fixture's 3 makes on
        # 3 attempts deliberately cannot support a realistic team attempt target.
        for stat,value in {'PTS':15.,'FGM':6.,'FGA':12.,'FG3M':1.,'FG3A':3.,'FTM':2.,'FTA':3.}.items():
            self.live.return_value['players'][stat] = value
        reserve = self.roster[self.roster.TEAM_ABBREVIATION.eq('ATL') & self.roster.PROJECTED_MIN.eq(0)].iloc[0]
        self.live.return_value['players'] = self.live.return_value['players'][
            ~self.live.return_value['players'].PLAYER_NAME.eq(reserve.PLAYER_NAME)]
        now = datetime.now(timezone.utc)
        start = (now+timedelta(days=1)).isoformat()
        event = dict(id='blend_game',home_team='Houston Rockets',away_team='Atlanta Hawks',commence_time=start)
        self.mock('get_odds_api_key',return_value='test-only')
        self.mock('sportsbook_events',return_value=[event])
        self.mock('next_team_game',return_value={'Opponent':'HOU','GameTimeUTC':start})
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=start,GameStatus='Scheduled')
            for side,opp,venue in [('ATL','HOU','away'),('HOU','ATL','home')]])
        props = {**event,'bookmakers':[{'key':'fanduel','markets':[
            {'key':market,'last_update':now.isoformat(),'outcomes':[
                dict(description=selected,name=side,point=2.5,price=-110) for side in ['Over','Under']]}
            for market in ['player_points','player_assists','player_rebounds','player_threes','player_points_rebounds_assists']]}]}
        self.mock('sportsbook_props',return_value=props)
        self.mock('sportsbook_game_lines',return_value={**event,'bookmakers':[{'key':'fanduel','markets':[
            {'key':'totals','last_update':now.isoformat(),'outcomes':[
                dict(name=side,point=220.,price=-110) for side in ['Over','Under']]},
            {'key':'spreads','last_update':now.isoformat(),'outcomes':[
                dict(name=side,point=0.,price=-110) for side in ['Atlanta Hawks','Houston Rockets']]}]}]})
        self.app.run()
        self.assert_no_errors()
        frames = [d.value for d in self.app.dataframe]
        details = next(f for f in frames if 'Blended effect %' in f).set_index('Stat')
        self.assertEqual(details.loc['PTS','Prior games'],5)
        self.assertEqual(details.loc['3PA / 3PM','Prior games'],5)
        for stat in ['AST', 'OREB', 'DREB']:
            self.assertEqual(details.loc[stat,'Prior games'],5)
        for stat in ['STL', 'BLK']:
            self.assertEqual(details.loc[stat,'Prior games'],20)
        self.assertEqual(details.loc['TOV','Prior games'],10)
        blend = details.loc['PTS']
        weight = blend['Current-season weight']
        self.assertGreater(weight,0.)
        self.assertLess(weight,1.)
        self.assertNotAlmostEqual(blend['Current-season effect %'],blend['Last-season effect %'])
        self.assertAlmostEqual(blend['Blended effect %'],
            (1-weight)*blend['Last-season effect %']+weight*blend['Current-season effect %'])
        player = next(f for f in frames if 'Stat' in f and 'Book line (Over)' in f).set_index('Stat')
        edges = self.edge_frames()[0].set_index('Stat')
        best = next(f for f in frames if 'Player' in f and 'Team rate status' in f and '3PM' in f).set_index('Player')
        contributions = next(f for f in frames if 'Player' in f and 'Minutes source' in f and '3PM' in f).set_index('Player')
        for stat in ['PTS','AST','REB','3PM','PRA']:
            self.assertAlmostEqual(player.loc[stat,'Projected'],edges.loc[stat,'Projected'])
            self.assertEqual(best.loc[selected,stat],round(player.loc[stat,'Projected'],2))
            self.assertEqual(contributions.loc[selected,stat],round(player.loc[stat,'Projected'],2))
        self.assertAlmostEqual(player.loc['PRA','Projected'],player.loc[['PTS','REB','AST'],'Projected'].sum())
        weights = next(f for f in frames if 'Other rates: this season' in f).set_index('Team')
        self.assertAlmostEqual(weights.loc['ATL','Other rates: this season'],82/92)
        self.assertEqual(weights.loc['ATL','Allowed rates: this season'],1.)
        self.assertEqual(weights.loc['ATL','Allowed prior games'],0.)
        self.assertEqual(weights.loc['ATL','Allowed rate status'],'Current season only')
        self.assertEqual(weights.loc['ATL','Status'],'Blended')
        totals = next(f for f in frames if 'Minutes' in f and 'Stat coverage' in f)
        self.assertTrue(totals['Stat coverage'].eq('Complete').all())
        self.assertTrue(np.isfinite(totals[['PTS','AST','REB','3PM','PRA']]).all().all())
        self.assertNotIn(reserve.PLAYER_NAME,contributions.index)
        self.assertTrue(any('target attempts' in c.value for c in self.app.caption),
                        [c.value for c in self.app.caption if 'three' in c.value.lower()])
        self.assertTrue(any('50% lineup rebounding' in c.value for c in self.app.caption))
        view = self.app.radio(key='team_projection_view')
        self.fragment_id = self.fragment_for(view)
        view.set_value('All games — player projections').run()
        self.assert_no_errors()
        combined = next(d.value for d in self.app.dataframe if 'Rank' in d.value and 'Game' in d.value).set_index('Player')
        for stat in ['PTS','AST','REB','3PM','PRA']:
            pd.testing.assert_series_equal(combined.loc[contributions.index,stat],contributions[stat],check_names=False)

    def test_missing_matchup_history_keeps_player_and_team_stats_visible(self):
        original = dashboard.matchup_effects._mock_wraps
        prior = dashboard.prior_matchup_effects(self.roster, 'both-seasons-missing')
        self.mock('prior_matchup_effects',return_value={key:value for key,value in prior.items() if key[0]!='Def'})
        self.effects.side_effect = lambda logs, **kw: {
            key:value for key,value in original(logs, **kw).items() if key[0] != 'Def'}
        dashboard.current_matchup_effects.clear()  # The mocked calculation changed.
        start = (datetime.now(timezone.utc)+timedelta(days=1)).isoformat()
        self.schedule.return_value = pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=start,GameStatus='Scheduled')
            for side,opp,venue in [('ATL','HOU','away'),('HOU','ATL','home')]])
        self.app.run()
        self.assert_no_errors()
        frames = [d.value for d in self.app.dataframe]
        player = next(f for f in frames if 'Stat' in f and 'Projected' in f).set_index('Stat')
        self.assertTrue(np.isfinite(player.Projected).all())
        self.assertEqual(player.loc['STL','Projected'],player.loc['STL','Baseline'])
        self.assertEqual(player.loc['BLK','Projected'],player.loc['BLK','Baseline'])
        self.assertTrue(player['Matchup rating'].eq('—').all())
        totals = next(f for f in frames if 'Minutes' in f and 'Stat coverage' in f)
        self.assertTrue(totals['Stat coverage'].eq('Complete').all())
        self.assertTrue(np.isfinite(totals[['PTS','AST','REB','3PM','STL','BLK','PRA']]).all().all())
        self.assertTrue(any('No usable archetype matchup history' in item.value for item in self.app.info))
        self.assertTrue(any('Missing archetype matchup history:' in item.value for item in self.app.info))

    def test_selected_team_game_warns_when_saved_rotation_is_for_another_day(self):
        # Read-only coverage warning must not apply yesterday's injury decisions.
        from test_approved_minutes import example
        bundle,_=example()
        self.imported.return_value=bundle
        start=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat()
        self.schedule.return_value=pd.DataFrame([
            dict(TEAM_ID=TEAM_IDS[side],Opponent=opp,Venue=venue,GameTimeUTC=start,GameStatus='Scheduled')
            for side,opp,venue in [('CHA','DET','away'),('DET','CHA','home')]])
        # The unrelated synthetic bundle has player IDs absent from the real roster.
        self.mock('projection_gaps',return_value=pd.DataFrame())
        self.app.run()
        self.assert_no_errors()
        warnings=[w.value for w in self.app.warning]
        self.assertTrue(any('does not cover CHA vs DET' in message and '2026-10-21' in message for message in warnings))
        frames=[d.value for d in self.app.dataframe]
        contributions=next(f for f in frames if 'Player' in f and 'Minutes source' in f and '3PM' in f)
        self.assertTrue(contributions['Minutes source'].eq('Season average').all())


if __name__ == '__main__':
    unittest.main()
