from copy import deepcopy
import json
import unittest

import pandas as pd

from approved_minutes import digest
from conditional_rotations import validate, scenario_roster
from test_approved_minutes import example


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        self.bundle, self.roster = example()
        self.games = [dict(Away='BOS', Home='DET', GameTimeUTC=pd.Timestamp('2026-10-22T01:00Z'))]
        self.now = pd.Timestamp('2026-10-21T22:00Z')
        teams = []
        for team in self.bundle['approvals']:
            rows = []
            for p in team['players']:
                rows.append([p['player_id'], p['player_name'], p['minutes'], p['starter'], p['minutes'], p['starter']])
            teams.append(dict(team_id=team['team_id'], team=team['team'], players=rows))
        teams[0]['players'][0][4:] = [0,False]
        teams[0]['players'][6][4:] = [40,True]
        self.raw = dict(**self.bundle['games'][0], teams=teams, schema='nba_conditional_v1', player_id=1,
                        team_id=teams[0]['team_id'], play_pct=50., shared_at='2026-10-21T21:00Z',
                        tipoff_at='2026-10-21T21:10:00-04:00')
        self.raw['case_id'] = digest(self.raw)

    def case(self, raw=None, now=None, **kwargs):
        if raw is None:
            raw = self.raw
        return validate(raw,self.games,'2026-27',now or self.now,**kwargs)

    def test_hypotheses_match_utc_tip_and_unchanged_approval(self):
        before = deepcopy(self.bundle)
        case = self.case(json.dumps(self.raw).encode(), approved=self.bundle)
        self.assertEqual(case.name, 'Player 1')
        self.assertEqual(case.rotation('IN')['BOS'][0]['minutes'],40)
        self.assertEqual(case.rotation('OUT')['BOS'][0]['minutes'],0)
        self.assertEqual(case.rotation('IN')['DET'],case.rotation('OUT')['DET'])
        self.assertEqual(self.bundle,before)
        self.assertEqual(case,self.case())

    def test_reject_revised_approval_expiry_future_inconsistent_or_ambiguous_time(self):
        self.bundle['approvals'][1]['approved_at']='2026-10-21T21:01:01Z'
        with self.assertRaises(ValueError): self.case(approved=self.bundle)
        for t in ('2026-10-22T01:10Z','2026-10-21T20:00Z'):
            with self.assertRaises(ValueError): self.case(now=pd.Timestamp(t))
        self.games *= 2
        with self.assertRaises(ValueError): self.case()
        self.games = [dict(self.games[0],GameTimeUTC=pd.Timestamp('2026-10-21T23:30Z'))]
        with self.assertRaises(ValueError): self.case()

    def test_reject_invalid_or_corrupt_hypotheses(self):
        with self.assertRaises(ValueError): self.case(dict(self.raw,play_pct=30.))
        with self.assertRaises(ValueError): self.case(b'[]')
        for change in (
                lambda obj: obj.update(game_key='incorrect'),
                lambda obj: obj.update(play_pct=-1),
                lambda obj: obj.update(player_id=5),
                lambda obj: obj.update(shared_at='2026-10-21T21:00'),
                lambda obj: obj['teams'][0]['players'][1].__setitem__(2,39.5),
                lambda obj: obj['teams'][0]['players'][1].__setitem__(3,False),
                lambda obj: obj['teams'][0]['players'][1].__setitem__(0,1),
                lambda obj: obj['teams'][0]['players'][1].__setitem__(0,11),
                lambda obj: obj['teams'][1]['players'][1].__setitem__(4,41)):
            raw = deepcopy(self.raw)
            change(raw)
            raw.pop('case_id')
            raw['case_id'] = digest(raw)
            with self.assertRaises(ValueError): self.case(raw)

    def test_only_verified_link_can_move_identified_profile_in_preview(self):
        case = self.case()
        with self.assertRaises(ValueError): scenario_roster(case,self.roster.iloc[1:],linked=True)
        with self.assertRaises(ValueError): scenario_roster(case,self.roster.assign(PLAYER_NAME='Unknown'),linked=True)
        moved = self.roster.copy()
        moved.loc[0,'TEAM_ID']=self.raw['home_team_id']
        with self.assertRaises(ValueError): scenario_roster(case,moved,linked=False)
        current = scenario_roster(case,moved,linked=True)
        self.assertEqual(current.loc[0,'TEAM_ID'],self.raw['away_team_id'])
        self.assertEqual(moved.loc[0,'TEAM_ID'],self.raw['home_team_id'])
