import copy
import unittest
from unittest.mock import patch
from datetime import date
import pandas as pd
from matchup_data import (parse_boxscore, validate_team_boxscores, verified_box,
                          TeamTotalsMismatch, PLAYER_STATS, bundled_box_rows)


def box():
    values={'MIN':'240','PTS':'110','AST':'25','REB':'40','OREB':'10','DREB':'30',
            'STL':'4','BLK':'4','TO':'10','PF':'15','FG':'40-90','3PT':'14-35','FT':'16-20'}
    payload={'header':{'id':'g','season':{'year':2027,'type':2},'competitions':[{
        'date':'2026-10-27T00:00Z','status':{'type':{'completed':True}},
        'competitors':[{'team':{'id':id,'abbreviation':team},'score':'110'} for id,team in [('1','ATL'),('2','BOS')]]}]},
        'boxscore':{'players':[], 'teams':[]}}
    for id,team in [('1','ATL'),('2','BOS')]:
        payload['boxscore']['players'].append({'team':{'id':id},'statistics':[{'labels':list(values),
            'athletes':[{'athlete':{'id':id,'displayName':team},'stats':list(values.values())}]}]})
        stats={'fieldGoalsMade-fieldGoalsAttempted':'40-90','threePointFieldGoalsMade-threePointFieldGoalsAttempted':'14-35',
               'freeThrowsMade-freeThrowsAttempted':'16-20','assists':'25','offensiveRebounds':'10','defensiveRebounds':'30','totalRebounds':'40'}
        payload['boxscore']['teams'].append({'team':{'abbreviation':team},'statistics':[
            {'name':k,'displayValue':v} for k,v in stats.items()]})
    return payload


class TeamBoxCoverageTests(unittest.TestCase):
    def test_rounded_zero_minutes_preserve_real_shots(self):
        payload=box()
        category=payload['boxscore']['players'][0]['statistics'][0]
        shot={k:'0' for k in category['labels']}
        shot.update(FG='0-1',FT='0-0',**{'3PT':'0-1'})
        category['athletes'].append({'athlete':{'id':'zero','displayName':'Brief appearance'},'stats':list(shot.values())})
        stats=payload['boxscore']['teams'][0]['statistics']
        stats[0]['displayValue']='40-91';stats[1]['displayValue']='14-36'
        rows=parse_boxscore(payload,2027)
        self.assertEqual(rows[1]['MIN'],0.)
        self.assertEqual(rows[1]['FG3A'],1.)
        validate_team_boxscores(payload,rows)
        with self.assertRaises(ValueError):validate_team_boxscores(payload,[rows[0],rows[2]])

    def test_missing_category_or_duplicate_appearance_rejected(self):
        payload=box();rows=parse_boxscore(payload,2027)
        validate_team_boxscores(payload,rows)
        changed=copy.deepcopy(rows);changed[0]['AST']=24.
        with self.assertRaises(ValueError):validate_team_boxscores(payload,changed)
        with self.assertRaises(ValueError):validate_team_boxscores(payload,rows+[rows[0]])


class DisputedFinalTests(unittest.TestCase):
    def setUp(self):
        self.data = box()
        game = self.data['header']['competitions'][0]
        game['status']['type']['name'] = 'STATUS_FINAL'
        for side, club in zip(['home', 'away'], game['competitors']):
            club['homeAway'] = side
        for group in self.data['boxscore']['players']:
            cat = group['statistics'][0]
            first = cat['athletes'][0]
            first['stats'][0] = '48'
            for i in range(4):
                pid = first['athlete']['id'] + str(i)
                values = ['0-0' if '-' in s else '0' for s in first['stats']]
                values[0] = '48'
                cat['athletes'].append(dict(athlete=dict(id=pid, displayName='Backup '+pid), stats=values))
        rows = parse_boxscore(self.data, 2027)
        validate_team_boxscores(self.data, rows)
        self.log = pd.DataFrame([dict(
            PLAYER_NAME=r['PLAYER_NAME'], PLAYER_ID=int(r['ESPN_PLAYER_ID']),
            TEAM_ABBREVIATION=r['Team'], GAME_ID='0022600100', GAME_DATE='2026-10-26',
            SEASON_ID='22026', MATCHUP='ATL vs. BOS' if r['Team']=='ATL' else 'BOS @ ATL',
            **{k:r[k] for k in PLAYER_STATS}) for r in rows])
        # Only the away team summary adds a shot and a rebound.
        stats = self.data['boxscore']['teams'][1]['statistics']
        stats[0]['displayValue'] = '40-91'
        stats[-1]['displayValue'] = '41'

    def test_confirm_both_teams_on_eastern_day_only_when_disputed(self):
        with patch('matchup_data._nba_player_day', return_value=self.log) as fetch:
            verified_box(box(), 2027, 'g')
            fetch.assert_not_called()
            rows = verified_box(self.data, 2027, 'g')
            fetch.assert_called_once_with(2027, date(2026, 10, 26))
            self.assertEqual(rows, parse_boxscore(self.data, 2027))
            self.assertEqual(len(rows), 10)

    def test_complete_saved_nba_game_works_without_network(self):
        with patch('matchup_data.bundled_box_rows', return_value=self.log) as saved, \
             patch('matchup_data._nba_player_day') as fetch:
            self.assertEqual(verified_box(self.data, 2027, 'g'), parse_boxscore(self.data, 2027))
            saved.assert_called_once_with(2027, nba=True)
            fetch.assert_not_called()

    def test_partial_or_wrong_nba_game_data_never_clear_the_dispute(self):
        bad = [self.log.iloc[:-1], self.log.assign(GAME_DATE='2026-10-27'),
               self.log.assign(SEASON_ID='22025'), self.log.assign(MATCHUP='BOS @ NYK'),
               self.log.assign(PLAYER_ID=1), self.log.assign(PLAYER_NAME='Ambiguous')]
        for col, value in [('GAME_ID','other'), ('AST',8), ('FGA',1), ('MIN',47), ('REB',1)]:
            changed = self.log.copy()
            changed.loc[9, col] = value
            bad.append(changed)
        for i, frame in enumerate(bad):
            with self.subTest(case=i), patch('matchup_data._nba_player_day', return_value=frame):
                with self.assertRaises(TeamTotalsMismatch):
                    verified_box(self.data, 2027, 'g')
        with patch('matchup_data._nba_player_day', side_effect=TimeoutError):
            with self.assertRaises(TeamTotalsMismatch):
                verified_box(self.data, 2027, 'g')

    def test_invalid_final_score_or_duplicate_id_never_fall_back(self):
        score = copy.deepcopy(self.data)
        score['header']['competitions'][0]['competitors'][1]['score'] = '111'
        duplicate = copy.deepcopy(self.data)
        duplicate['boxscore']['players'][1]['statistics'][0]['athletes'][0]['athlete']['id'] = '1'
        with patch('matchup_data._nba_player_day', return_value=self.log) as fetch:
            for payload in [score, duplicate]:
                with self.assertRaises(ValueError):
                    verified_box(payload, 2027, 'g')
            fetch.assert_not_called()

    def test_utah_new_york_checkpoint_offline(self):
        nba = bundled_box_rows(2027, nba=True)
        game = nba[nba.GAME_ID.eq('0022600429')]
        self.assertEqual(len(game), 20)
        utah = game[game.TEAM_ABBREVIATION.eq('UTA')]
        self.assertEqual((utah.FGA.sum(), utah.REB.sum()), (80, 37))
        brunson = game[game.PLAYER_ID.eq(1628973)].iloc[0]
        self.assertEqual((brunson.MIN, brunson.AST), (38, 7))


if __name__=='__main__':unittest.main()
