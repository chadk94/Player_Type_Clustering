from copy import deepcopy
from unittest import TestCase

from role_changes import fixture
from tabs_lineups import match_lineups, starting_fives
from test_approved_minutes import example


class StartingFivesTests(TestCase):
    def setUp(self):
        self.bundle, self.roster = example()
        self.rec = self.bundle['approvals'][0]
        self.game = fixture(self.bundle, 'BOS', 'DET', '2026-10-22T01:00Z')
        self.names = ['Player 1','Player 2','Player 3','Player 4','Player 6']
        self.card = dict(team='BOS', opponent='DET', day='2026-10-21', names=self.names, status='projected')

    def groups(self, *cards):
        matched = match_lineups(list(cards),self.bundle,self.roster,'2026-10-21')
        return starting_fives(self.game,self.bundle,matched)

    def test_only_replace_the_starting_labels_and_only_for_the_matching_team(self):
        before = deepcopy(self.bundle)
        groups = self.groups(self.card)
        self.assertEqual(groups['BOS'],('TabsNBA projected',{1,2,3,4,6}))
        self.assertEqual(groups['DET'],('Approved rotation',{11,12,13,14,15}))
        self.assertEqual(before,self.bundle)

    def test_invalid_ambiguous_or_incomplete_cards_never_mix_with_defaults(self):
        fallback = self.groups()
        for change in [dict(names=self.names[:4]),dict(names=self.names[:4]+['Player 7']),
                       dict(names=self.names[:4]+['PLAYER 1']),dict(names=self.names[:4]+['Player 11']),
                       dict(opponent='ATL'),dict(day='2026-10-22'),dict(status='rumor'),
                       dict(team='NOP'),dict(names=None),dict(opponent=[])]:
            self.assertEqual(self.groups(dict(self.card,**change)),fallback)
        self.assertEqual(self.groups(self.card,self.card),fallback)
        self.roster.loc[self.roster.PLAYER_ID.eq(5),'WorkbookPlayerName']='Player 6'
        self.assertEqual(self.groups(self.card),fallback)

    def test_confirmations_win_and_out_players_cannot_be_promoted(self):
        confirmed=dict(self.card,status='confirmed',names=self.names[1:]+['Player 5'])
        self.assertEqual(self.groups(self.card,confirmed)['BOS'],('TabsNBA confirmed',{2,3,4,5,6}))
        self.rec['starters_confirmed']=True
        self.assertEqual(self.groups(self.card)['BOS'],('Confirmed',{1,2,3,4,5}))
        self.rec.pop('starters_confirmed')
        self.rec['players'][5]['injury_status']='Out'
        self.assertEqual(self.groups(self.card),self.groups())
