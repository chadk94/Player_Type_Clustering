from concurrent.futures import Future
from datetime import date
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from background_feed import BackgroundFeed
from b2b_schedule import b2b_label, load_b2b_context, teams_playing


def game(start, a='NO', b='POR', completed=False, status='Scheduled'):
    return dict(id=start, date=start, season={'year': 2027, 'type': 2},
                status={'type': {'completed': completed, 'description': status}},
                competitions=[{'competitors': [
                    {'team': {'abbreviation': a}, 'homeAway': 'home'},
                    {'team': {'abbreviation': b}, 'homeAway': 'away'}]}])


class B2BScheduleTests(TestCase):
    def test_adjacent_eastern_dates_include_finals_and_both_teams(self):
        payloads = {
            '20261129': {'events': [game('2026-11-30T03:00Z', completed=True, status='Final')]},
            '20261201': {'events': [game('2026-12-02T00:00Z', 'CLE', 'IND')]},
        }
        context = load_b2b_context('2026-27', date(2026, 11, 30),
                                   lambda url: payloads[url.split('dates=')[1]])
        self.assertEqual(b2b_label('NOP', context), 'B2B back end')
        self.assertEqual(b2b_label('POR', context), 'B2B back end')
        self.assertEqual(b2b_label('IND', context), 'B2B front end')
        self.assertEqual(b2b_label('BOS', context), '')
        context['following'].add('NOP')
        self.assertEqual(b2b_label('NOP', context), 'B2B back & front end')

    def test_postponements_and_invalid_days_do_not_produce_labels(self):
        for status in ('Postponed', 'Canceled', 'Cancelled', 'Suspended'):
            with self.subTest(status=status):
                self.assertFalse(teams_playing({'events': [game('2026-11-30T03:00Z', status=status)]},
                                              '2026-27', date(2026, 11, 29)))
        with self.assertRaises(ValueError):
            teams_playing({'events': [game('2026-11-30T03:00Z')]}, '2026-27', date(2026, 11, 30))
        self.assertEqual(b2b_label('NOP', None), '')

    def test_year_boundary_and_empty_slates(self):
        requested = []
        def fetch(url):
            requested.append(url.split('dates=')[1])
            return {'events': []}
        context = load_b2b_context('2026-27', date(2027, 1, 1), fetch)
        self.assertCountEqual(requested, ['20261231', '20270102'])
        self.assertEqual(context, {'previous': set(), 'following': set()})

    def test_two_headings_share_one_read_and_do_not_wait_for_network(self):
        class Deferred:
            def __init__(self):
                self.future, self.calls = Future(), 0
            def submit(self, function):
                self.calls += 1
                return self.future
        executor = Deferred()
        worker = BackgroundFeed(executor)
        with patch('b2b_schedule.schedule_worker', return_value=worker):
            app = AppTest.from_string('''
import streamlit as st
from datetime import date
from b2b_schedule import render_team_edge_heading
for team in ('NOP', 'IND'):
    render_team_edge_heading(st, team, 16, '2026-27', date(2026, 11, 30))
st.write('Edges still visible')
''').run()
            self.assertFalse(app.exception)
            self.assertEqual(executor.calls, 1)
            self.assertEqual(len(app.subheader), 2)
            self.assertIn('Edges still visible', [item.value for item in app.markdown])
            executor.future.set_result({'previous': {'NOP'}, 'following': {'IND'}})
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual([h.value for h in app.subheader], [
                'NOP · B2B back end — 16 edges', 'IND · B2B front end — 16 edges'])
            self.assertEqual(executor.calls, 1)
