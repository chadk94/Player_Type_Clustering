from datetime import date
import unittest

import pandas as pd

from automatic_steals import checked_games, grade, reference
from steal_calibration import calculate, VERSION
from import_minutes import TEAM_IDS


D = '2026-12-27'
S = '2026-27'
NEXT = date(2026,12,28)


class AutomaticSteals(unittest.TestCase):
    def setUp(self):
        a,b=TEAM_IDS['ATL'],TEAM_IDS['HOU']
        self.plans = {(D,a,b):{1:20, 2:19.5}, (D,b,a):{3:25,4:33}}
        self.ref = dict(day=D, through='2026-12-26', deflections='2026-12-26',
                        players={str(i):[.05,'5'] for i in range(1,5)},
                        multipliers={'5':{str(a):1.2,str(b):.9}})
        self.games = pd.DataFrame([
            dict(day=D,TEAM_ID=a,Opponent='HOU',PLAYER_ID=1,MIN=1,STL=0),
            dict(day=D,TEAM_ID=a,Opponent='HOU',PLAYER_ID=2,MIN=37,STL=4),
            dict(day=D,TEAM_ID=b,Opponent='ATL',PLAYER_ID=3,MIN=32,STL=1),
            dict(day=D,TEAM_ID=b,Opponent='ATL',PLAYER_ID=4,MIN=0,STL=0)])
        self.daily = dict(version=VERSION,season=S,anchor='2026-12-26',
                          days=[[D,2,1,2.4]],prepared='2026-12-28')

    def test_approved_minute_cutoff_roles_early_exit_dnp_and_missing_final(self):
        self.assertEqual(grade(D,self.ref,self.plans,self.games), [D,2,1,2.4])
        self.assertIsNone(grade(D,self.ref,self.plans,self.games.iloc[:2]))
        self.assertIsNone(grade(D,self.ref,{},self.games))
        with self.assertRaises(ValueError):
            grade(D,{**self.ref,'through':D},self.plans,self.games)
        with self.assertRaises(ValueError):
            grade(D,self.ref,self.plans,pd.concat([self.games,self.games]))
        with self.assertRaises(ValueError):
            reference(D,self.games.assign(day='2026-12-26'),{'season':S,'as_of':D})

    def test_private_totals_work_on_fresh_browser_and_replace_local_capture(self):
        seed=calculate(S,NEXT,{},None)
        updated=calculate(S,NEXT,{},None,self.daily)
        self.assertEqual((updated.appearances,updated.actual),(5649,5324))
        self.assertAlmostEqual(updated.factor,(500+seed.actual+1)/(500+seed.uncalibrated+2.4))
        box=pd.DataFrame([dict(GAME_ID='g', GAME_DATE='2026-12-28T01:00Z', Team=t,
                               Opponent=o, ESPN_PLAYER_ID=str(i), MIN=32, STL=2)
                          for i,t,o in [(1,'ATL','HOU'),(3,'HOU','ATL')]])
        saved={'2026-12-27/ATL/HOU':dict(start='2026-12-28T01:00Z',captured='2026-12-27T22:00Z',
                approved=['2026-12-27T21:00Z']*2,rows=[['ATL','1',1.3],['HOU','3',1.1]])}
        self.assertEqual(calculate(S,NEXT,saved,box,self.daily),updated)
        self.assertEqual(calculate(S,NEXT,saved,box).actual,seed.actual+4)
        self.assertEqual(calculate(S,D,{},None,self.daily),seed)
        for update in [dict(season='2025-26'),dict(anchor='2026-12-25'),dict(version='old'),
                       dict(days=self.daily['days']*2),dict(days=[[D,10,0,float('nan')]])]:
            self.assertEqual(calculate(S,NEXT,{},None,{**self.daily,**update}),seed)

    def test_partial_box_rejected(self):
        frame = pd.DataFrame([dict(SEASON_YEAR=S,GAME_DATE=D,PLAYER_ID=i,GAME_ID='0022600001',
            TEAM_ID=TEAM_IDS[t],TEAM_ABBREVIATION=t,MATCHUP=t+' vs. '+o,MIN=48,STL=1,WL=w)
            for t,o,w,offset in [('ATL','HOU','W',0),('HOU','ATL','L',5)] for i in range(offset,offset+5)])
        self.assertEqual(len(checked_games(frame,D)),10)
        with self.assertRaises(ValueError):
            checked_games(frame.iloc[:-1],D)
