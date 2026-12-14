import unittest
from unittest.mock import Mock

import pandas as pd
import requests

from league_snapshot import LeagueSnapshot
from matchup_evidence import peer_panels, recent_peer_games


class LeagueSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.memory = LeagueSnapshot()
        self.now = pd.Timestamp('2026-12-14T21:05Z')
        self.teams = pd.DataFrame({'ESPN_TEAM_ID': range(1, 31), 'GAMES_PLAYED': 24})
        self.state = Mock(return_value=dict(
            teams=self.teams, players=pd.DataFrame({'PLAYER_NAME': ['Selected']}),
            errors=[], as_of=self.now.isoformat()))
        self.logs = pd.DataFrame([
            dict(GAME_ID=str(day), GAME_DATE=f'2026-12-{day:02d}', ESPN_PLAYER_ID='123',
                 PLAYER_NAME='Peer', OffCluster=2, Opponent='LAL', MIN=30., PTS=day)
            for day in range(1, 12)])
        self.boxes = Mock(return_value=(self.logs, dict(errors=[])))
        response = requests.Response()
        response.status_code = 403
        self.failure = requests.HTTPError(response=response)

    def load(self, minutes=0, season='2026-27'):
        return self.memory.load(season, self.state, self.boxes,
                                now=self.now + pd.Timedelta(minutes=minutes))

    def test_standings_outage_retains_real_examples_and_isolated_copies(self):
        state, logs, _, backup = self.load()
        self.assertFalse(backup)
        logs.loc[0, 'PTS'] = 0
        state['players'].loc[0, 'PLAYER_NAME'] = 'Changed'
        self.state.side_effect = self.failure
        for age in (5, 20):
            state, logs, partial, backup = self.load(age)
            self.assertTrue(backup)
            self.assertFalse(partial)
            self.assertEqual(state['players'].loc[0, 'PLAYER_NAME'], 'Selected')
            self.assertEqual(logs.loc[0, 'PTS'], 1.)
            effects = {k: dict(performances=v) for k, v in recent_peer_games(logs).items()}
            panel = peer_panels('PTS', dict(PLAYER_NAME='Selected', OffCluster=2),
                                'LAL', effects, {'Off': ('PTS',)}, '2026-12-15T03:10Z')
            rows = panel['panels'][0]['rows']
            self.assertEqual(len(rows), 10)
            self.assertEqual([r['date'] for r in rows[:3]], ['Dec 11', 'Dec 10', 'Dec 09'])
            logs.loc[0, 'PTS'] = 0
            state['players'].loc[0, 'PLAYER_NAME'] = 'Changed'
        self.boxes.assert_called_once()
        self.state.side_effect = None
        self.assertFalse(self.load(25)[3])

    def test_cold_outage_retries_once_without_fabricating_records(self):
        good = self.state.return_value
        self.state.side_effect = [self.failure, good]
        self.assertFalse(self.load()[3])
        self.assertEqual(self.state.call_count, 2)
        self.memory = LeagueSnapshot()
        self.state.reset_mock()
        self.state.side_effect = self.failure
        with self.assertRaises(requests.HTTPError):
            self.load()
        self.assertEqual(self.state.call_count, 2)

    def test_recovery_never_extends_age_or_crosses_seasons_or_slate_days(self):
        self.load()
        self.state.side_effect = ValueError('unavailable')
        self.assertTrue(self.load(350)[3])
        with self.assertRaises(ValueError):
            self.load(361)
        with self.assertRaises(ValueError):
            self.load(-5)
        with self.assertRaises(ValueError):
            self.load(5, '2027-28')
        self.memory = LeagueSnapshot()
        self.now = pd.Timestamp('2026-12-15T04:55Z')
        self.state.side_effect = None
        self.state.return_value['as_of'] = self.now.isoformat()
        self.load()
        self.state.side_effect = self.failure
        with self.assertRaises(requests.HTTPError):
            self.load(10)

    def test_history_failures_cannot_mix_team_counts_or_displace_full_history(self):
        self.load()
        self.boxes.return_value = self.logs.iloc[:2], dict(errors=['missing games'])
        self.assertTrue(self.load(1)[3])
        self.boxes.return_value = pd.DataFrame(), dict(errors=['outage'])
        self.assertTrue(self.load(2)[3])
        self.boxes.side_effect = requests.Timeout()
        self.assertTrue(self.load(3)[3])
        self.teams.loc[0, 'GAMES_PLAYED'] += 1
        with self.assertRaises(requests.Timeout):
            self.load(4)

    def test_empty_preseason_and_missing_in_season_logs_are_different(self):
        self.teams['GAMES_PLAYED'] = 0
        self.assertTrue(self.load()[1].empty)
        self.boxes.assert_not_called()
        self.teams['GAMES_PLAYED'] = 1
        self.boxes.return_value = pd.DataFrame(), dict(errors=['missing games'])
        with self.assertRaises(ValueError):
            self.load()
