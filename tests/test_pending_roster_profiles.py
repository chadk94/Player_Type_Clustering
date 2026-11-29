"""Missing stat profiles retain approved allocations without blocking a game."""
from copy import deepcopy
from datetime import date
from unittest import TestCase

import pandas as pd

from approved_minutes import for_matchup, projection_gaps
from approved_minutes_storage import new_state, update_upload
from import_minutes import TEAM_IDS
from live_projections import build_projections, STAT_NAMES
from matchup_projections import apply_matchup
from minutes_sync import validate_feed
from roster_membership import roster_for_approved_games
from season_pipeline import ROOT, apply_roster_rules
from sportsbook_injuries import game_injuries, pending_key_players
from tabs_minutes import parse_tabs_browser_snapshot
from minutes_blend import minutes_plan
from test_linked_minutes_resilience import slate, seal, DAY, TIP
import json


class PendingRosterProfilesTests(TestCase):
    def setUp(self):
        self.roster = apply_roster_rules(pd.read_csv(ROOT/'preseason_archetypes.csv'))
        self.pid = 1643133

    def source(self, team='MEM', opponent='LAL'):
        raw = slate(self.roster, (team, opponent), None)
        raw['approvals'][0]['players'][-1].update(player_id=self.pid, player_name='Lawson Lovering')
        return seal(raw)

    def test_all_teams_retain_full_approved_minutes_and_original_profiles(self):
        original = self.roster.copy(deep=True)
        for team in TEAM_IDS:
            opponent = 'LAL' if team != 'LAL' else 'BOS'
            with self.subTest(team=team):
                raw = self.source(team, opponent)
                before = deepcopy(raw)
                bundle = validate_feed(dict(bundles=[raw]), self.roster, '2026-27')
                self.assertFalse(bundle['blocked_games'])
                self.assertEqual(len(bundle['games']), 1)
                self.assertEqual(bundle['profile_gaps'][0]['player'], 'Lawson Lovering')
                derived = roster_for_approved_games(self.roster, '2026-27', date.fromisoformat(DAY), bundle)
                # Date-effective roster moves may change membership, never profiles.
                membership = ['TEAM_ID', 'TEAM_ABBREVIATION']
                pd.testing.assert_frame_equal(derived.iloc[:len(original)].drop(columns=membership),
                                               original.drop(columns=membership))
                row = derived.set_index('PLAYER_ID').loc[self.pid]
                self.assertTrue(pd.isna(row.OffArchetype) and pd.isna(row.DefArchetype))
                minutes = for_matchup(bundle, self.roster, team, opponent, TIP)
                self.assertEqual(minutes[self.pid], 40.)
                for approval in raw['approvals']:
                    for p in approval['players']:
                        self.assertEqual(minutes[p['player_id']], p['minutes'])
                self.assertEqual(sum(minutes.values()), 480.)
                self.assertEqual(raw, before)
                tomorrow = roster_for_approved_games(self.roster, '2026-27', date(2026,11,19), bundle)
                self.assertNotIn(self.pid, set(tomorrow.PLAYER_ID))
        pd.testing.assert_frame_equal(self.roster, original)

    def test_available_stats_are_used_without_guessing_an_archetype_or_redistributing_minutes(self):
        raw = self.source()
        bundle = validate_feed(dict(bundles=[raw]), self.roster, '2026-27')
        roster = roster_for_approved_games(self.roster, '2026-27', date.fromisoformat(DAY), bundle)
        minutes = for_matchup(bundle, roster, 'MEM', 'LAL', TIP)
        selected = roster[roster.PLAYER_ID.isin(minutes)]
        history = pd.DataFrame([dict(PLAYER_ID=int(pid), MIN=20., **{s:3. for s in STAT_NAMES})
                                for pid in self.roster.PLAYER_ID])
        teams = roster[['TEAM_ID','TEAM_ABBREVIATION']].drop_duplicates().assign(GAMES_PLAYED=10)
        current = pd.DataFrame([dict(PLAYER_NAME='Lawson Lovering', ESPN_PLAYER_ID='source-id',
                                    GP=4, MIN=10., **{s:2. for s in STAT_NAMES})])
        kwargs = dict(approved_minutes=minutes, career_profiles={}, prior_season_minutes={})
        before = build_projections(selected, history, teams, pd.DataFrame(), **kwargs)
        after = build_projections(selected, history, teams, current, **kwargs)
        self.assertEqual(before.groupby('Team')['Projected minutes'].sum().to_dict(), {'MEM':240., 'LAL':240.})
        self.assertTrue(pd.isna(before.set_index('PLAYER_ID').loc[self.pid, 'PTS']))
        self.assertEqual(after.set_index('PLAYER_ID').loc[self.pid, 'PTS'], 8.)
        pd.testing.assert_frame_equal(before[before.PLAYER_ID.ne(self.pid)], after[after.PLAYER_ID.ne(self.pid)])
        adjusted = apply_matchup(after, roster, teams, {}, {}, opponent='BOS')
        self.assertEqual(adjusted.set_index('PLAYER_ID').loc[self.pid, 'PTS'], 8.)
        self.assertIn('missing archetype', adjusted.set_index('PLAYER_ID').loc[self.pid, 'Matchup status'])
        self.assertFalse(projection_gaps(bundle, before).empty)
        self.assertFalse(projection_gaps(bundle, before[before.PLAYER_ID.ne(self.pid)]).empty)

    def test_tabs_matches_approved_identity_and_keeps_all_minutes(self):
        raw = self.source()
        bundle = validate_feed(dict(bundles=[raw]), self.roster, '2026-27')
        roster = roster_for_approved_games(self.roster, '2026-27', date.fromisoformat(DAY), bundle)
        now = pd.Timestamp(DAY+'T20:00Z')
        game = dict(Away='MEM', Home='LAL', GameTimeUTC=TIP)
        snapshot = dict(schema=1, source='TabsNBA', source_url='https://app.tabsnba.com/projections',
            slate_date=DAY, scenario='Default', source_updated_at=now.isoformat(),
            observed_at=now.isoformat(), manual_edits=False, scope='All games',
            rows=[dict(Player=p['player_name'], Team=a['team'], Opp='LAL' if a['team']=='MEM' else 'MEM',
                       minutes=p['minutes'], status='Projected') for a in raw['approvals'] for p in a['players']])
        refs, details = parse_tabs_browser_snapshot(snapshot, roster, [game], now)
        self.assertFalse(details['unmatched'])
        own = for_matchup(bundle, roster, 'MEM', 'LAL', TIP)
        base = roster[roster.PLAYER_ID.isin(own)][['PLAYER_ID','PLAYER_NAME','TEAM_ABBREVIATION']].rename(
            columns={'PLAYER_NAME':'Player','TEAM_ABBREVIATION':'Team'})
        base['Projected minutes'] = base.PLAYER_ID.map(own)
        plans, _ = minutes_plan(base, refs, game, now)
        self.assertEqual(plans['blended'], own)

    def test_upload_also_accepts_missing_profiles_without_changing_payload(self):
        raw = self.source()
        state = new_state('2026-27')
        update_upload(state, json.dumps(raw).encode(), self.roster, '2026-27')
        self.assertIsNone(state['error'])
        self.assertEqual(state['bundle'], raw)

    def test_injury_status_matches_approval_even_when_stat_profile_is_missing(self):
        raw = self.source()
        bundle = validate_feed(dict(bundles=[raw]), self.roster, '2026-27')
        game = dict(Away='MEM', Home='LAL', GameTimeUTC=TIP)
        key = date.fromisoformat(DAY), 'MEM@LAL', 'MEM'
        reports = {key: dict(submitted=True, partial=False, players={'Lawson Lovering':'Questionable'}),
            (key[0],key[1],'LAL'): dict(submitted=True, partial=False, players={})}
        info = game_injuries(game, reports, self.roster, {}, bundle)
        self.assertTrue(info['MEM'].complete)
        self.assertEqual(pending_key_players(info)[0]['Player'], 'Lawson Lovering')
        self.assertEqual(pending_key_players(info)[0]['Minutes'], 40.)
        # A low-minute reserve does not make the entire report incomplete.
        raw['approvals'][0]['players'][-1]['minutes'] = 2.5
        for p in raw['approvals'][0]['players'][:5]: p['minutes'] = 47.5
        bundle = validate_feed(dict(bundles=[seal(raw)]), self.roster, '2026-27')
        info = game_injuries(game, reports, self.roster, {}, bundle)
        self.assertTrue(info['MEM'].complete)
        self.assertFalse(pending_key_players(info))
        self.assertTrue(info['MEM'].coverage_notes)
