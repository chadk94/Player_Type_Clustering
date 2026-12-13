import sys
from pathlib import Path

import pandas as pd
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations'))
from public_opportunities import CompletedSchedules, for_day, reconcile_passing
from public_rebound_chances import reconcile


def sample():
    boxes = pd.DataFrame([
        dict(PLAYER_ID=pid, GAME_ID='game', ESPN_PLAYER_ID=espn, day='2026-12-02',
             AST=2, REB=6, MIN=30, FGM=4, FGA=10, FG3M=1, FG3A=3, FTM=2, FTA=2)
        for pid, espn in [(1, 'known'), (None, 'unmatched-a'), (None, 'unmatched-b')]
    ])
    rows = pd.DataFrame([
        dict(PLAYER_ID=pid, GAME_ID='game', GAME_DATE='2026-12-02', GP=1, MIN=30,
             AST=2, POTENTIAL_AST=5, PASSES_MADE=20, REB=6, REB_CHANCES=10)
        for pid in [1, None, None]
    ])
    return rows, boxes


class SeasonCoverageTests(unittest.TestCase):
    def setUp(self):
        self.schedules = CompletedSchedules()
        for team in ('1', '2'):
            self.schedules.get(('schedule', 2027, team), 1, lambda: {'100', '101'}, None)
        self.meta = dict(loaded_games=1, scheduled_completed_games=2, errors=[])
        self.boxes = pd.DataFrame({'GAME_ID': ['100', '100']})

    def header(self, note='NBA Cup Championship', event='101', complete=True):
        return dict(header=dict(id=event, season=dict(year=2027, type=2), gameNote=note,
                                competitions=[dict(status=dict(type=dict(
                                    name='STATUS_FINAL', completed=complete)))]))

    @patch('public_opportunities.fetch_json')
    def test_excludes_only_verified_cup_final(self, fetch):
        fetch.return_value = self.header()
        self.schedules.require_complete(2027, self.boxes, self.meta)
        self.assertTrue(fetch.call_args[0][0].endswith('event=101'))
        for wrong in (self.header('NBA Cup Semifinal'), self.header('Regular season'),
                      self.header(event='999'), self.header(complete=False)):
            fetch.return_value = wrong
            with self.assertRaises(ValueError):
                self.schedules.require_complete(2027, self.boxes, self.meta)

    @patch('public_opportunities.fetch_json')
    def test_no_download_if_complete_and_no_bypass_on_real_gaps(self, fetch):
        both = pd.DataFrame({'GAME_ID': ['100', '101']})
        self.schedules.require_complete(2027, both, dict(self.meta, loaded_games=2))
        with self.assertRaises(ValueError):
            self.schedules.require_complete(2027, self.boxes, dict(self.meta, errors=['failed']))
        with self.assertRaises(ValueError):
            self.schedules.require_complete(2027, self.boxes.iloc[:0], dict(self.meta, loaded_games=0))
        with self.assertRaises(ValueError):
            self.schedules.require_complete(2027, self.boxes, dict(self.meta, scheduled_completed_games=1))
        fetch.assert_not_called()


class OpportunityIdentityTests(unittest.TestCase):
    def test_unmatched_players_do_not_block_tracking_or_cross_match_null_ids(self):
        rows, boxes = sample()
        original = boxes.copy(deep=True)
        passing = reconcile_passing(rows, boxes)
        rebounds = reconcile(rows, boxes)
        assert passing.PLAYER_ID.tolist() == [1]
        assert passing.POTENTIAL_AST.tolist() == [5]
        assert rebounds.PLAYER_ID.tolist() == [1]
        assert rebounds.REB_CHANCES.tolist() == [10]
        pd.testing.assert_frame_equal(boxes, original)
        # Unknown tracking IDs still retain their own shooting opportunities.
        profiles = for_day('2026-12-02', (boxes, passing))
        for espn in ['unmatched-a', 'unmatched-b']:
            profile = profiles['game', espn]
            assert profile['fg2_attempts'] == 7
            assert profile['fg3_attempts'] == 3
            assert profile['potential_assists'] is None
            assert profile['rebound_chances'] is None


    def test_real_duplicate_known_player_ids_still_fail_validation(self):
        rows, boxes = sample()
        for reconciler in [reconcile_passing, reconcile]:
            with self.assertRaises(pd.errors.MergeError):
                reconciler(rows.iloc[:1], pd.concat([boxes, boxes.iloc[:1]], ignore_index=True))
            with self.assertRaises(pd.errors.MergeError):
                reconciler(pd.concat([rows.iloc[:1]] * 2, ignore_index=True), boxes)


    def test_passing_still_requires_matching_date_assists_minutes_and_one_game(self):
        rows, boxes = sample()
        for column, value in [('GAME_DATE', '2026-12-01'), ('AST', 3), ('MIN', 20), ('GP', 2)]:
            changed = rows.iloc[:1].copy()
            changed[column] = value
            assert reconcile_passing(changed, boxes).empty


    def test_existing_rebound_validation_and_cached_retry(self):
        from tests.test_public_rebound_chances import (test_reconcile_requires_date_minutes_rebounds_and_valid_chances,
            test_missing_retries_preserve_verified_counts_and_never_add_future_data)
        test_reconcile_requires_date_minutes_rebounds_and_valid_chances()
        with TemporaryDirectory() as folder:
            test_missing_retries_preserve_verified_counts_and_never_add_future_data(Path(folder))
