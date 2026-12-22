import ast
import math
from pathlib import Path
import unittest

import pandas as pd

from block_history import adjusted_rate, prior_samples
from live_projections import STAT_NAMES, build_projections
from player_rate_priors import load_prior_season_minutes


class BlockHistoryTests(unittest.TestCase):
    def rate(self, sample, **kwargs):
        args = dict(appearances=20, current_minutes=600., current_blocks=30., current_ok=True)
        args.update(kwargs)
        return adjusted_rate(.1, sample, **args)

    def test_frozen_formula_and_persistent_floor(self):
        sample = dict(minutes=1800., blocks=90., role_rate=.03)
        target = 105 / 2300
        for apps, weight in [(0,1000), (8,1000), (10,1000*10/12), (14,500), (20,500), (82,500)]:
            with self.subTest(appearances=apps):
                result = self.rate(sample, appearances=apps)
                self.assertAlmostEqual(result[0], (30+weight*target)/(600+weight))
                self.assertTrue(result[1])
                self.assertAlmostEqual(result[2], weight)
                self.assertAlmostEqual(result[3], 600/(600+weight))
        self.assertEqual(self.rate(sample,current_ok=False)[0], target)
        self.assertEqual(self.rate(dict(minutes=499.99,blocks=10,role_rate=.03),appearances=4)[2],500)
        self.assertEqual(self.rate(dict(minutes=500,blocks=10,role_rate=.03),appearances=4)[2],1000)

    def test_rookies_missing_roles_zero_and_invalid_inputs(self):
        self.assertAlmostEqual(self.rate(dict(minutes=0,blocks=0,role_rate=.02))[0],40/1100)
        self.assertAlmostEqual(self.rate(dict(minutes=1000,blocks=50,role_rate=None))[0],55/1100)
        self.assertEqual(self.rate(dict(minutes=0,blocks=0,role_rate=None)),(.1,False,0.,0.))
        sample = dict(minutes=1000,blocks=50,role_rate=.02)
        self.assertTrue(self.rate(sample,current_blocks=0)[1])
        for bad in [None,{},dict(minutes=-1,blocks=50,role_rate=.02),dict(minutes=0,blocks=5,role_rate=.02)]:
            self.assertEqual(self.rate(bad),(.1,False,0.,0.))
        for field in ['appearances','current_minutes','current_blocks']:
            self.assertEqual(self.rate(sample,**{field:math.nan}),(.1,False,0.,0.))

    def test_leave_player_out_roles_and_source_validation(self):
        history = pd.DataFrame([dict(PLAYER_ID=1,MIN=1000.,BLK=100.,DefCluster=1,SEASON_ID=22025),
            dict(PLAYER_ID=2,MIN=2000.,BLK=40.,DefCluster=1,SEASON_ID=22025),
            dict(PLAYER_ID=3,MIN=3000.,BLK=30.,DefCluster=2,SEASON_ID=22025)])
        roster = pd.DataFrame([dict(PLAYER_ID=1,DefCluster=1),dict(PLAYER_ID=4,DefCluster=1),
                              dict(PLAYER_ID=5,DefCluster=None)])
        result = prior_samples(history,roster,'2026-27')
        self.assertAlmostEqual(result[1]['role_rate'],(40+5000*70/5000)/7000)
        self.assertAlmostEqual(result[4]['role_rate'],(140+5000*170/6000)/8000)
        self.assertIsNone(result[5]['role_rate'])
        for bad in [history.assign(SEASON_ID=22026),pd.concat([history,history]),history.assign(BLK=math.nan)]:
            with self.assertRaises(ValueError): prior_samples(bad,roster,'2026-27')

    def test_bundled_exposure_is_exact_and_no_rounded_cutoff(self):
        history = pd.read_csv('data/block_history_2025_26.csv').set_index('PLAYER_ID')
        existing = load_prior_season_minutes('2026-27')
        self.assertEqual(set(history.index),set(existing))
        for pid, minutes in existing.items():
            self.assertAlmostEqual(history.loc[pid,'MIN'],minutes,places=8)
        self.assertLess(history.loc[1642854,'MIN'],500)

    def test_only_blocks_change_and_all_minutes_modes_use_same_rate(self):
        roster = pd.DataFrame([dict(PLAYER_ID=1,PLAYER_NAME='Test',TEAM_ID=2,TEAM_ABBREVIATION='ATL',
            PROJECTED_MIN=32.,OffArchetype='Wing',DefArchetype='Guard')])
        history = pd.DataFrame([dict(PLAYER_ID=1,MIN=20.,**{s:1. for s in STAT_NAMES})])
        current = pd.DataFrame([dict(PLAYER_NAME='Test',ESPN_PLAYER_ID='100',MIN=30.,GP=20.,
                                   **{s:1. for s in STAT_NAMES})])
        teams = pd.DataFrame([dict(TEAM_ID=2,GAMES_PLAYED=20)])
        args = dict(roster=roster,history=history,current=current,teams=teams,
                    career_profiles={},prior_season_minutes={1:1800.})
        sample = {1:dict(minutes=1800.,blocks=90.,role_rate=.03)}
        before=build_projections(**args)
        after=build_projections(**args,block_samples=sample)
        changed=['BLK','Blocks history/role baseline','Blocks effective prior minutes','Blocks current weight']
        pd.testing.assert_frame_equal(before.drop(columns=changed),after.drop(columns=changed))
        self.assertNotEqual(before.BLK.iat[0],after.BLK.iat[0])
        for mode in ['approved_minutes','minutes_overrides']:
            for minutes in [0,1,25.5,48]:
                result=build_projections(**args,block_samples=sample,**{mode:{1:minutes}})
                self.assertEqual(result['Projected minutes'].iat[0],minutes)
                self.assertAlmostEqual(result.BLK.iat[0],after.BLK.iat[0]*minutes/30)
        # Estimates cannot bypass the veteran sample gate for the new block policy.
        args.update(history=history.iloc[:0],fallback=history,teams=teams.assign(GAMES_PLAYED=2))
        result=build_projections(**args,block_samples=sample)
        self.assertAlmostEqual(result.BLK.iat[0],105/2300*32)
        args['teams']=teams.assign(GAMES_PLAYED=1)
        result=build_projections(**args,block_samples={1:dict(minutes=0,blocks=0,role_rate=.02)})
        self.assertAlmostEqual(result.BLK.iat[0],(20+500*.02)/1100*32)

    def test_all_dashboard_paths_include_blocks_and_snapshot_version(self):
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
            self.assertIn('block_samples',{k.arg for k in call.keywords})
        key=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=='snapshot_key' for t in n.targets))
        self.assertIn('BLOCK_POLICY_VERSION',{n.id for n in ast.walk(key) if isinstance(n,ast.Name)})


if __name__ == '__main__':
    unittest.main()
