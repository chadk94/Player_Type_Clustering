from datetime import date, timedelta
import unittest

import pandas as pd

from import_minutes import TEAM_IDS
from live_projections import build_projections, STAT_NAMES
from steal_calibration import calculate, capture, CUTOFF, Calibration
from steal_deflections import learned_rate


SEASON = '2026-27'
DAY = date(2026, 12, 27)
TIP = pd.Timestamp('2026-12-28T01:00Z')
KEY = f'{DAY}_{TEAM_IDS["ATL"]}_{TEAM_IDS["HOU"]}'


class LeagueStealsTests(unittest.TestCase):
    def test_anchor_and_season_boundary(self):
        seed = calculate(SEASON, DAY, {}, pd.DataFrame())
        self.assertEqual((seed.appearances, seed.actual, seed.through), (5647, 5323, '2026-12-26'))
        self.assertAlmostEqual(seed.factor, .9058277083583347, places=13)
        for season, day in [(SEASON, '2026-10-22'), ('2027-28', '2027-10-25')]:
            self.assertEqual(calculate(season, day, {}, pd.DataFrame()), Calibration())
        first = calculate(SEASON, '2026-10-23', {}, pd.DataFrame())
        self.assertAlmostEqual(first.factor, 533 / (500 + 27.551871901463226))

    def fixture(self):
        approvals = [dict(team=team, approved_at='2026-12-27T20:00Z', game_key=KEY,
                          players=[dict(player_id=pid, minutes=m) for pid, m in rotation])
                     for team, rotation in [('ATL', [(1, 20), (2, 19.9)]), ('HOU', [(3, 30), (4, 35)])]]
        return dict(day=DAY, now=TIP-CUTOFF, games=[dict(Home='HOU', Away='ATL', GameTimeUTC=TIP)],
                    bundle={'approvals':approvals}, rates={i: .05 for i in range(1,5)},
                    matches={i:dict(ESPN_PLAYER_ID=str(i+100)) for i in range(1,5)},
                    roster=pd.DataFrame(dict(PLAYER_ID=[1,2,3,4], DefCluster=[5,5,4,None])),
                    teams=pd.DataFrame(dict(TEAM_ABBREVIATION=['ATL','HOU'], GAMES_PLAYED=[21,20])),
                    prior={('Def',5,'HOU'):{'STL':-10}},
                    current={('Def',5,'HOU'):{'STL':30, 'games':20}})

    def test_cutoff_complete_pairing_and_reference_minutes(self):
        args = self.fixture()
        snapshot = capture(**args)['2026-12-27/ATL/HOU']
        # 20-minute player gets the original blended +10% matchup effect.
        self.assertEqual(snapshot['rows'], [['ATL','101',1.1], ['HOU','103',1.5], ['HOU','104',1.75]])
        self.assertEqual(capture(**{**args, 'now':TIP-CUTOFF+timedelta(seconds=1)}), {})
        args['bundle']['approvals'][0]['approved_at'] = TIP.isoformat()
        self.assertEqual(capture(**args), {})
        args['bundle']['approvals'].pop(0)
        self.assertEqual(capture(**args), {})

    def test_prior_games_only_no_duplicate_no_dnp_no_feedback(self):
        forecasts = capture(**self.fixture())
        logs = pd.DataFrame([dict(GAME_DATE=TIP.isoformat(), GAME_ID='A', ESPN_PLAYER_ID=str(pid),
                                  Team=team, Opponent='HOU' if team=='ATL' else 'ATL', MIN=minutes, STL=stl)
                             for pid, team, minutes, stl in [(101,'ATL',1,0), (102,'ATL',39,6),
                                 (103,'HOU',35,3), (104,'HOU',0,0)]])
        seed = calculate(SEASON, DAY, {}, logs)
        self.assertEqual(calculate(SEASON, DAY, forecasts, logs), seed)
        tomorrow = DAY + timedelta(days=1)
        self.assertEqual(calculate(SEASON, tomorrow, forecasts, logs.iloc[:2]), seed)
        self.assertEqual(calculate(SEASON, tomorrow, forecasts, pd.concat([logs,logs])), seed)
        self.assertEqual(calculate(SEASON, tomorrow, forecasts,
                                  pd.concat([logs, logs.assign(GAME_ID='B')])), seed)
        got = calculate(SEASON, tomorrow, forecasts, logs)
        self.assertEqual((got.appearances, got.actual, got.through), (5649,5326,str(DAY)))
        self.assertAlmostEqual(got.factor, (500+5326)/(500+seed.uncalibrated+2.6), places=13)
        self.assertEqual(calculate(SEASON, tomorrow, forecasts, logs), got)
        forecasts['2026-12-27/ATL/HOU']['captured'] = TIP.isoformat()
        self.assertEqual(calculate(SEASON, tomorrow, forecasts, logs), seed)

    def test_manual_approved_learned_and_fallback_preserve_other_columns(self):
        roster = pd.DataFrame([dict(PLAYER_ID=1, PLAYER_NAME='Guard', TEAM_ID=TEAM_IDS['ATL'],
            TEAM_ABBREVIATION='ATL', PROJECTED_MIN=30., OffArchetype='Wing', DefArchetype='Guard')])
        history = pd.DataFrame([dict(PLAYER_ID=1, MIN=20., **{s:1. for s in STAT_NAMES})])
        observed = pd.DataFrame([dict(PLAYER_NAME='Guard',ESPN_PLAYER_ID='101', MIN=30., GP=20.,
                                        **{s:1. for s in STAT_NAMES})])
        teams = pd.DataFrame([dict(TEAM_ID=TEAM_IDS['ATL'], GAMES_PLAYED=20)])
        seed = calculate(SEASON, DAY, {}, pd.DataFrame())
        for samples in [{}, {1:dict(current=dict(games=20., minutes=600., deflections=40.))}]:
            expected = learned_rate(1/30,40/600) if samples else 1/30
            for extra, minutes in [({},30.), ({'approved_minutes':{1:31.5}},31.5),
                                    ({'minutes_overrides':{1:1}},1), ({'minutes_overrides':{1:0}},0)]:
                base = build_projections(roster, history, teams, observed, career_profiles={},
                    prior_season_minutes={}, steal_samples=samples, include_steal_rate=True, **extra)
                self.assertAlmostEqual(base.pop('Raw STL per minute').iat[0],expected)
                after = seed.apply(base)
                pd.testing.assert_frame_equal(base.drop(columns='STL'), after.drop(columns='STL'))
                self.assertAlmostEqual(base.STL.iat[0], expected*minutes)
                self.assertAlmostEqual(after.STL.iat[0], expected*minutes*seed.factor)
