import ast
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import date
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import pandas as pd

from live_projections import STAT_NAMES, build_projections
from steal_deflections import (StealDeflectionFeed, adjusted_rate, learned_rate,
                               parse_hustle, validate_snapshot)


def totals(games=10., minutes=300., deflections=24.):
    return dict(games=games, minutes=minutes, deflections=deflections)


class StealTests(unittest.TestCase):
    def test_frozen_formula(self):
        self.assertAlmostEqual(learned_rate(.04, .08),
            math.exp(-.2397878502640979 + .2685411834242081 * math.log(1.44)
                     + .48322435115685625 * math.log(2.88)) / 36)

    def test_sample_gates_and_zero(self):
        args = dict(current_ok=True, appearances=10, current_minutes=300, prior_minutes=500)
        sample = dict(current=totals(), prior=totals(60, 1800, 100))
        rate, applied = adjusted_rate(.04, sample, **args)
        self.assertTrue(applied)
        self.assertAlmostEqual(rate, learned_rate(.04, (24+500*100/1800)/800))
        self.assertEqual(adjusted_rate(.04, None, **args), (.04, False))
        self.assertEqual(adjusted_rate(.04, dict(current=totals(2,40,4)), **args), (.04, False))
        self.assertEqual(adjusted_rate(.04, dict(current=totals(11,330,25)), **args), (.04, False))
        self.assertEqual(adjusted_rate(.04, dict(current=totals(deflections=math.nan)), **args), (.04, False))
        self.assertTrue(adjusted_rate(0., dict(current=totals(deflections=0)), **args)[1])
        args.update(appearances=20,current_minutes=600,prior_minutes=0)
        self.assertEqual(adjusted_rate(.04, sample, **args), (.04, False))
        sample['current'] = totals(18,540,50)
        self.assertTrue(adjusted_rate(.04, sample, **args)[1])
        self.assertTrue(math.isnan(adjusted_rate(math.nan, sample, **args)[0]))

    def test_prior_only_and_actual_first(self):
        sample = dict(prior=totals(60,1800,100))
        args = dict(current_ok=False,appearances=0,current_minutes=0,prior_minutes=1000)
        rate, applied = adjusted_rate(.04,sample,**args)
        self.assertTrue(applied)
        self.assertAlmostEqual(rate,learned_rate(.04,100/1800))
        args['prior_minutes']=0
        self.assertEqual(adjusted_rate(.04,sample,**args),(.04,False))

    def test_only_steals_change_and_minutes_scale(self):
        roster = pd.DataFrame([dict(PLAYER_ID=1,PLAYER_NAME='Test',TEAM_ID=2,
            TEAM_ABBREVIATION='ATL',PROJECTED_MIN=32.,OffArchetype='Wing',DefArchetype='Guard')])
        history = pd.DataFrame([dict(PLAYER_ID=1,MIN=20.,**{s:1. for s in STAT_NAMES})])
        current = pd.DataFrame([dict(PLAYER_NAME='Test',ESPN_PLAYER_ID='100',MIN=30.,GP=10.,
                                   **{s:1. for s in STAT_NAMES})])
        teams = pd.DataFrame([dict(TEAM_ID=2,GAMES_PLAYED=12)])
        sample = {1:dict(prior=totals(60,1800,100),current=totals(),as_of='2026-12-07')}
        args = dict(roster=roster,history=history,current=current,teams=teams,
                    career_profiles={},prior_season_minutes={1:1800.})
        before = build_projections(**args)
        after = build_projections(**args,steal_samples=sample)
        cols = before.columns.difference(['STL','Steals learned baseline','Deflections through'])
        pd.testing.assert_frame_equal(before[cols],after[cols])
        self.assertNotEqual(before.STL.iat[0],after.STL.iat[0])
        self.assertTrue(after['Steals learned baseline'].iat[0])
        for minutes in [0,1,25.5,48]:
            manual = build_projections(**args,steal_samples=sample,minutes_overrides={1:minutes})
            self.assertEqual(manual['Projected minutes'].iat[0],minutes)
            self.assertAlmostEqual(manual.STL.iat[0],after.STL.iat[0]*minutes/30)

    def test_all_dashboard_build_paths_share_samples(self):
        tree=ast.parse(Path('projection_dashboard.py').read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)
               and isinstance(n.func,ast.Name) and n.func.id=='build_projections']
        # Approved, blended and conditional minutes now share one exact builder.
        self.assertEqual(len(calls),3)
        delegates = {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                     and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                             and n.func.id == 'project_exact_minutes' for n in ast.walk(f))}
        self.assertTrue({'own_projections_for_game', 'project_for_game', 'conditional_frames'} <= delegates)
        for call in calls:
            self.assertIn('steal_samples',{k.arg for k in call.keywords})


class FeedTests(unittest.TestCase):
    def test_validation(self):
        snapshot=dict(season='2026-27',as_of='2026-12-07',players={'1':totals()})
        validate_snapshot(snapshot,'2026-27',today=date(2026,12,8))
        for key,value in [('as_of','2026-12-08'),('season','2025-26'),('players',{})]:
            bad={**snapshot,key:value}
            with self.assertRaises(ValueError):
                validate_snapshot(bad,'2026-27',today=date(2026,12,8))
        payload=dict(parameters=dict(SeasonYear='2026-27',PerMode='Totals',SeasonType='Regular Season',
                                     DateFrom='',DateTo='12/07/2026'),
                     resultSets=[dict(headers=['PLAYER_ID','G','MIN','DEFLECTIONS'],rowSet=[[1,10,300,24]])])
        self.assertEqual(parse_hustle(payload,'2026-27','2026-12-07')['players'],snapshot['players'])
        payload['parameters']['PerMode']='PerGame'
        with self.assertRaises(ValueError):parse_hustle(payload,'2026-27','2026-12-07')

    def test_nonblocking_bootstrap_retention_and_disk(self):
        seed=dict(season='2026-27',as_of='2026-12-06',players={'1':totals()})
        fresh={**seed,'as_of':'2026-12-07','players':{'1':totals(11,330,26)}}
        ready, release = Event(),Event()
        def fetch():
            ready.set();release.wait(3);return fresh
        with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=1) as pool:
            with patch('steal_deflections.bundled_snapshot',return_value=seed):
                feed=StealDeflectionFeed('2026-27',folder,fetch=fetch,executor=pool)
                result=feed.read()
                self.assertEqual(result[1]['as_of'],'2026-12-06')
                self.assertTrue(ready.wait(1))
                future=feed.feed.future
                self.assertIsNotNone(future)  # Network hasn't finished; UI already returned.
                release.set();future.result(timeout=2)
                self.assertEqual(feed.read()[1]['current']['games'],11)
                self.assertEqual(json.loads(feed.path.read_text()),fresh)
                feed.fetch=lambda:seed  # Regressing/partial results cannot overwrite good data.
                with self.assertRaises(ValueError):feed._refresh()
                self.assertEqual(feed.read()[1]['current']['games'],11)
                restarted=StealDeflectionFeed('2026-27',folder,fetch=lambda:fresh,executor=pool)
                self.assertEqual(restarted.saved,fresh)


if __name__ == '__main__':
    unittest.main()
