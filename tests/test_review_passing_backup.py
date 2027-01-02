from datetime import date
import gzip
import hashlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations'))
from publish_review_passing import refresh, retry_days, check_live_source
from edge_review_sources import (PASSING_ARCHIVE_COLUMNS, decode_passing_archive, review_backup_status,
                                 fetch_review_backup, matched_review_boxes, review_passing)


SEASON = '2026-27'
DAY = date(2026, 12, 22)


def record(pid, game='123', **changes):
    row = dict(PLAYER_ID=pid, GAME_ID=game, GAME_DATE='2026-12-22', GP=1,
               MIN=32., AST=4, POTENTIAL_AST=8, PASSES_MADE=55)
    return dict(row, **changes)


class ReviewBackupTests(unittest.TestCase):
    def setUp(self):
        self.logs = pd.DataFrame([dict(ESPN_PLAYER_ID=str(i), GAME_ID='123',
            GAME_DATE='2026-12-23T02:30Z', MIN=32, AST=4) for i in [11, 22, 33]])
        self.matches = {i:pd.Series(dict(ESPN_PLAYER_ID=str(i*11))) for i in [1,2,3]}
        self.boxes = matched_review_boxes(self.logs, self.matches)
        self.boxes['day'] = self.boxes.day.astype(str)
        self.seed = pd.DataFrame([record(1)])
        self.cached = pd.DataFrame([record(1), record(2)])
        self.table = pd.DataFrame([record(3)]).set_index('PLAYER_ID').drop(columns=['GAME_ID','GAME_DATE'])

    def test_partial_day_retries_missing_player_and_retains_previous_successes(self):
        fetch = Mock(return_value=self.table)
        updated, weak = refresh(SEASON, DAY, self.boxes, self.seed, self.cached, fetch)
        fetch.assert_called_once_with(SEASON, DAY)
        self.assertEqual(updated.PLAYER_ID.tolist(), [1, 2, 3])
        self.assertEqual(updated.columns.tolist(), PASSING_ARCHIVE_COLUMNS)
        self.assertEqual(weak, [])
        fetch.reset_mock()
        unchanged, _ = refresh(SEASON, DAY, self.boxes, updated, self.seed, fetch)
        fetch.assert_not_called()
        pd.testing.assert_frame_equal(unchanged, updated)

    def test_bad_box_matches_and_fetch_failure_never_invent_counts_or_delete_history(self):
        for table in [self.table.assign(AST=2), self.table.assign(MIN=31),
                      self.table.assign(GP=2), None]:
            fetch = Mock(return_value=table, side_effect=TimeoutError if table is None else None)
            updated, weak = refresh(SEASON, DAY, self.boxes, self.cached, self.seed, fetch)
            pd.testing.assert_frame_equal(updated, self.cached)
            self.assertEqual(weak, ['2026-12-22'])

    def test_live_check_cannot_pass_using_an_old_snapshot(self):
        self.assertFalse(check_live_source(SEASON,self.boxes,Mock(side_effect=TimeoutError)))
        self.assertFalse(check_live_source(SEASON,self.boxes,Mock(return_value=self.table.assign(AST=23))))
        self.assertTrue(check_live_source(SEASON,self.boxes,Mock(return_value=self.table)))

    def test_serial_retry_after_timeout_retains_other_records(self):
        slow = Mock(return_value=self.table)
        result, weak = refresh(SEASON, DAY, self.boxes, self.cached, self.seed,
                               Mock(side_effect=TimeoutError), slow_fetch=slow)
        slow.assert_called_once_with(SEASON, DAY)
        self.assertEqual(weak, [])
        self.assertEqual(result.PLAYER_ID.tolist(), [1,2,3])
        slow.reset_mock()
        refresh(SEASON, DAY, self.boxes, result, self.seed, Mock(), slow_fetch=slow)
        slow.assert_not_called()

    def test_partial_retry_never_replaces_first_verified_rows(self):
        first = self.table.rename(index={3:2})
        late = pd.concat([first.assign(PASSES_MADE=777), self.table])
        for table, expected in [(late,[1,2,3]), (late.assign(AST=33),[1,2])]:
            updated, _ = refresh(SEASON, DAY, self.boxes, self.seed, self.seed,
                                 Mock(return_value=first), slow_fetch=Mock(return_value=table))
            self.assertEqual(updated.PLAYER_ID.tolist(),expected)
            self.assertTrue(updated.PASSES_MADE.eq(55).all())

    def test_two_weeks_of_outage_recover_in_one_run_even_with_old_gaps(self):
        dates = pd.date_range(end=DAY, periods=19)
        boxes = pd.concat([self.boxes.iloc[[2]].assign(day=d.date().isoformat(), GAME_ID=str(i))
                           for i,d in enumerate(dates)])
        updated, weak = refresh(SEASON, DAY, boxes, self.seed, self.seed, Mock(return_value=self.table))
        self.assertTrue(set(dates[-14:].strftime('%Y-%m-%d')) <= set(updated.GAME_DATE))
        self.assertEqual(weak, [])

    def test_older_partial_days_do_not_starve(self):
        days = [f'2026-12-{i:02}' for i in range(1, 21)]
        attempted = set()
        for i in range(1, 21):
            batch = retry_days(days, date(2026, 12, i))
            self.assertLessEqual(len(batch), 6)
            self.assertTrue(set(days[-3:]).issubset(batch))
            attempted.update(batch)
        self.assertEqual(attempted, set(days))

    def test_health_uses_missing_game_dates_and_a_validated_backup(self):
        with patch('edge_review_sources.archived_review_passing', return_value=self.seed):
            remote = pd.DataFrame([record(1, GAME_DATE='2026-12-24')])
            missing = [date(2026,12,25), date(2026,12,27)]
            self.assertNotIn('Waiting', review_backup_status(SEASON, remote, missing[:1]))
            status = review_backup_status(SEASON, remote, [DAY] + missing)
            self.assertIn('2026-12-24', status)
            self.assertIn('2 newer game dates', status)

    def test_remote_backup_rechecked_before_falling_back_to_local_or_daily_table(self):
        remote = pd.DataFrame([record(1, AST=2, PASSES_MADE=333),record(2),record(3, MIN=30)])
        read = Mock(return_value={DAY:self.table})
        with patch('edge_review_sources.archived_review_passing', return_value=self.seed):
            result = review_passing(SEASON, self.logs, self.matches, read, backup=remote)
        read.assert_called_once_with(SEASON, {DAY})
        self.assertEqual(sorted(result.PLAYER_ID), [1, 2, 3])
        self.assertEqual(result.PASSES_MADE.tolist(), [55,55,55])

    def test_cold_start_no_direct_nba_access_and_no_unverified_rows(self):
        remote = pd.DataFrame([record(1),record(2),record(3)])
        read = Mock(return_value={})
        with patch('edge_review_sources.archived_review_passing', return_value=self.seed):
            result = review_passing(SEASON, self.logs, self.matches, read, backup=remote)
            read.assert_not_called()
            self.assertEqual(len(result), 3)
            wrong = remote.assign(GAME_ID='456')
            result = review_passing(SEASON, self.logs, self.matches, read, backup=wrong)
            self.assertEqual(result.PLAYER_ID.tolist(), [1])

    def test_reject_bad_metadata_corrupt_duplicate_or_missing_records(self):
        for frame in [pd.concat([self.seed, self.seed]), self.seed.assign(PASSES_MADE=-1),
                      self.seed.assign(extra_column=1), self.seed.assign(POTENTIAL_AST=float('nan'))]:
            blob = gzip.compress(frame.to_csv(index=False).encode())
            meta = dict(season=SEASON, rows=len(frame), sha256=hashlib.sha256(blob).hexdigest())
            with self.assertRaises(ValueError):
                decode_passing_archive(blob, meta, SEASON)
        blob = gzip.compress(self.seed.to_csv(index=False).encode())
        meta = dict(season=SEASON, rows=1, sha256=hashlib.sha256(blob).hexdigest())
        for change in [dict(season='2025-26'),dict(rows=2),dict(sha256='stale'),dict(through='2026-12-21')]:
            with self.assertRaises(ValueError):
                decode_passing_archive(blob, dict(meta, **change), SEASON)
        info, data = Mock(), Mock(content=blob)
        info.json.return_value = meta
        with patch('edge_review_sources.requests.get', side_effect=[info,data]):
            pd.testing.assert_frame_equal(fetch_review_backup(SEASON), self.seed)

    def test_reject_ambiguous_identity_and_duplicate_player_day(self):
        more_matches = dict(self.matches, **{'4':self.matches[1]})
        logs = pd.concat([self.logs, self.logs.iloc[[1]].assign(GAME_ID='456')])
        self.assertEqual(matched_review_boxes(logs, more_matches).PLAYER_ID.tolist(), [3])


class IndependentInputTests(unittest.TestCase):
    def test_cold_start_without_opportunity_cache_and_wrong_date(self):
        from review_boxes import recent_boxes
        game = dict(id='123', competitions=[dict(status=dict(type=dict(completed=True, name='STATUS_FINAL')))])
        fetch = Mock(return_value={'events':[game]})
        row = dict(GAME_ID='123', ESPN_PLAYER_ID='99', GAME_DATE='2026-12-23T01:00Z',MIN=27)
        with patch('review_boxes.verified_box',return_value=[row]):
            result=recent_boxes(DAY,pd.DataFrame(),fetch,days=1)
            self.assertEqual(result.MIN.tolist(),[27])
            with self.assertRaises(ValueError):
                recent_boxes(date(2026,12,21),pd.DataFrame(),fetch,days=1)

    def test_missing_final_visible_even_when_every_loaded_box_is_covered(self):
        from review_boxes import recent_boxes
        games=[dict(id=k, competitions=[dict(status=dict(type=dict(completed=True, name='STATUS_FINAL')))])
               for k in ['123','456']]
        def box(data,year,gid):
            if gid=='456': raise ValueError('Test incomplete box')
            return [dict(GAME_ID=gid,ESPN_PLAYER_ID='99', GAME_DATE='2026-12-23T01:00Z',MIN=30)]
        with patch('review_boxes.verified_box',side_effect=box):
            result=recent_boxes(DAY,pd.DataFrame(),Mock(return_value={'events':games}),days=1)
        self.assertEqual(result.attrs['incomplete_days'],['2026-12-22'])
        self.assertEqual(result.GAME_ID.tolist(),['123'])

    def test_refresh_replaces_stale_game_and_preserves_unavailable_game(self):
        from review_boxes import recent_boxes
        games=[dict(id=k, competitions=[dict(status=dict(type=dict(completed=True, name='STATUS_FINAL')))])
               for k in ['123','456']]
        old=pd.DataFrame([dict(GAME_ID=k,ESPN_PLAYER_ID='99',GAME_DATE='2026-12-23T01:00Z',MIN=31)
                          for k in ['123','456']])
        def box(data,year,gid):
            if gid=='456': raise ValueError('Test incomplete box')
            return [dict(old.iloc[0], MIN=27)]
        with patch('review_boxes.verified_box',side_effect=box):
            result=recent_boxes(DAY,old,Mock(return_value={'events':games}),days=1)
        self.assertEqual(result.set_index('GAME_ID').MIN.to_dict(),{'123':27,'456':31})
