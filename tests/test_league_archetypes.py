"""Every saved roster slot has roles even when its projected minutes are zero."""
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from archetype_model import load_reviews, named_roles
from preseason_bootstrap import bootstrap
from season_pipeline import ROOT, apply_overrides, apply_roster_rules, load_rules
from tests.override_history import november_rules, october_rules


class LeagueArchetypeTests(unittest.TestCase):
    def test_complete_roster_preserves_every_previously_assigned_side(self):
        before = pd.read_csv(ROOT/'data/audit/league_roster_before_2026-10-27.csv')
        after = pd.read_csv(ROOT/'preseason_archetypes.csv')
        review = pd.read_csv(ROOT/'archetype_league_reviews.csv')
        self.assertEqual(len(after), 541)
        self.assertEqual(len(review), 176)
        missing = before.OffCluster.isna() | before.DefCluster.isna()
        self.assertEqual(set(before.loc[missing, 'PLAYER_ID']), set(review.PLAYER_ID))
        self.assertTrue(before.loc[missing, 'PROJECTED_MIN'].eq(0).all())
        december = pd.concat([pd.read_csv(ROOT/'data/audit'/f'roles_approved_2026-12-{day}.csv')
                              for day in (13, 16, 18)])
        for kind in ['Off','Def']:
            self.assertTrue(after[kind+'Cluster'].isin(named_roles(load_rules(), kind.lower())).all())
            # Only the explicitly approved side may differ from an existing October assignment.
            changed = december.loc[december.Side.eq(kind), 'PLAYER_ID']
            assigned = before[kind+'Cluster'].notna() & ~before.PLAYER_ID.isin(changed)
            for suffix in ['Cluster','Archetype','AssignmentSource']:
                pd.testing.assert_series_equal(before.loc[assigned,kind+suffix],after.loc[assigned,kind+suffix])
        roles = [kind+suffix for kind in ['Off','Def'] for suffix in ['Cluster','Archetype','AssignmentSource']]
        pd.testing.assert_frame_equal(before.drop(columns=roles),after.drop(columns=roles))
        # Stale exports must be repaired at the live boundary without changing minutes.
        pd.testing.assert_frame_equal(apply_roster_rules(before), after)

    def test_manual_rules_and_reference_observations_unchanged(self):
        manifest = json.loads((ROOT/'data/audit/league_coverage_manifest.json').read_text())
        october_bytes = (json.dumps(october_rules(), indent=2, ensure_ascii=False) + '\n').encode()
        self.assertEqual(hashlib.sha256(october_bytes).hexdigest(),
                         manifest['manual_override_file_sha256'])
        for filename,digest in manifest['reference_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/'references'/filename).read_bytes()).hexdigest(),digest)
        for side,filename in [('Off','player_clusters_detailed.csv'),('Def','def_player_clusters_detailed.csv')]:
            detailed = pd.read_csv(ROOT/filename)
            self.assertTrue(detailed.Cluster.notna().all())
            no_features = detailed[~detailed.HasHistoricalProfile]
            self.assertTrue(no_features.SourceSeasonID.isna().all())
            self.assertTrue(no_features.MIN.isna().all())
        rules = load_rules()
        rules['OFF_CLUSTER_OVERRIDES']['Braden Smith'] = 6
        frame = pd.DataFrame({'PLAYER_ID':[int(pd.read_csv(ROOT/'archetype_league_reviews.csv').set_index('PLAYER_NAME').loc['Braden Smith','PLAYER_ID'])],
                              'PLAYER_NAME':['Braden Smith'],'Cluster':[4],'PROJECTED_MIN':[0]})
        result = apply_overrides(frame,'off',rules)
        self.assertEqual(result.iloc[0].Cluster,6)  # Overrides the new review's 2.
        self.assertEqual(result.iloc[0].AssignmentSource,'manual_override')

    def test_november_approvals_change_only_the_six_approved_sides(self):
        approvals = pd.read_csv(ROOT/'data/audit/provisional_roles_approved_2026-11-17.csv')
        self.assertEqual(set(zip(approvals.PLAYER_NAME, approvals.Side, approvals.Applied)), {
            ('Bogdan Bogdanović', 'Off', 'Catch & Shoot Wing'),
            ('Javon Small', 'Off', 'Primary Ball Handler'),
            ('Max Strus', 'Def', 'Non-POA Wing'),
            ('Josh Dix', 'Def', 'Non-POA Wing'),
            ('Ryan Conwell', 'Off', 'Catch & Shoot Wing'),
            ('Noa Essengue', 'Def', 'Big Wing Defender'),
        })
        roster = pd.read_csv(ROOT/'preseason_archetypes.csv').set_index('PLAYER_ID')
        reviewed = pd.read_csv(ROOT/'archetype_league_reviews.csv').set_index('PLAYER_ID')
        exports = {side: pd.read_csv(ROOT/name).set_index('PLAYER_ID') for side, name in
                   [('Off', 'player_clusters_detailed.csv'), ('Def', 'def_player_clusters_detailed.csv')]}
        for row in approvals.itertuples():
            player = roster.loc[row.PLAYER_ID]
            original = reviewed.loc[row.PLAYER_ID]
            side = row.Side
            self.assertEqual(player.PLAYER_NAME, row.PLAYER_NAME)
            self.assertEqual(original[side+'Archetype'], row.Previous)
            self.assertEqual(player[side+'Archetype'], row.Applied)
            self.assertEqual(player[side+'AssignmentSource'], 'manual_override')
            other = 'Def' if side == 'Off' else 'Off'
            self.assertEqual(player[other+'Archetype'], original[other+'Archetype'])
            detail = exports[side].loc[row.PLAYER_ID]
            self.assertEqual((detail.Archetype, detail.AssignmentSource), (row.Applied, 'manual_override'))

    def test_december_approvals_match_the_numbered_list_and_preserve_all_existing_rules(self):
        previous = november_rules()
        payload = (json.dumps(previous, indent=2, ensure_ascii=False) + '\n').encode()
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         '0be22566154b6d54b79613aa8f41ee8ee9906cb485bf6c62f675a65c65c0e93a')
        approved = pd.read_csv(ROOT/'data/audit/roles_approved_2026-12-13.csv')
        # Preserve the checklist numbers across all three batches, including the gaps.
        self.assertEqual(approved.Number.tolist(), list(range(1, 17)) + list(range(18, 24)) + [26, 27, 28, 29, 30])
        self.assertEqual(approved.PLAYER_ID.tolist(), [
            201935, 1631128, 1642266, 1630182, 1628983, 1628973, 201942,
            1642285, 1630558, 1642347, 1629014, 203484,
            1642843, 203952, 1631255, 1630703, 1642883, 1631212, 1630692, 1642845, 1642263,
            1641783, 1642920, 1630245, 1642450, 1641731, 1631200])
        self.assertEqual(approved.Side.tolist(), ['Def'] * 7 + ['Off'] * 9 + ['Def'] * 5 + ['Off'] * 2 + ['Def'] * 4)
        before = pd.read_csv(ROOT/'data/audit/league_roster_before_2026-10-27.csv').set_index('PLAYER_ID')
        roster = pd.read_csv(ROOT/'preseason_archetypes.csv').set_index('PLAYER_ID')
        exports = {side: pd.read_csv(ROOT/name).set_index('PLAYER_ID') for side, name in
                   [('Off', 'player_clusters_detailed.csv'), ('Def', 'def_player_clusters_detailed.csv')]}
        # Some players (including Josh Green) received their first label in the October review.
        reviewed = pd.read_csv(ROOT/'archetype_league_reviews.csv').set_index('PLAYER_ID')
        nickeil = roster.loc[1629638]
        self.assertEqual(nickeil.PLAYER_NAME, 'Nickeil Alexander-Walker')
        self.assertEqual(nickeil.OffArchetype, 'Catch & Shoot Wing')
        self.assertEqual(nickeil.DefArchetype, 'Long Wing/Secondary POA')
        # Batch three changes only da Silva's offense. Preserve the earlier defensive override.
        self.assertEqual(roster.at[1641783, 'DefArchetype'], 'Long Wing/Secondary POA')
        self.assertEqual(roster.at[1641783, 'DefAssignmentSource'], 'manual_override')
        for player_id, side, original in [
            (1628370, 'Off', 'Secondary Playmaker'), (203932, 'Off', 'Athletic Roll Man'),
            (1642346, 'Def', 'POA Defender'), (1630598, 'Def', 'Long Wing/Secondary POA'),
        ]:
            self.assertEqual(roster.at[player_id, side+'Archetype'], original)
        roles = [0, 11, 11, 11, 0, 0, 12, 2, 2, 2, 0, 0,
                 2, 4, 9, 6, 11, 11, 11, 11, 4,
                 0, 0, 11, 11, 11, 11]
        self.assertEqual(len(approved), len(roles))
        for row, role in zip(approved.itertuples(), roles):
            side = row.Side
            old = before.at[row.PLAYER_ID, side+'Archetype']
            if pd.isna(old):
                old = reviewed.at[row.PLAYER_ID, side+'Archetype']
            self.assertEqual(old, row.Previous)
            self.assertEqual(previous[side.upper()+'_CLUSTER_NAMES'][str(role)], row.Applied)
            for frame, prefix in [(roster, side), (exports[side], '')]:
                player = frame.loc[row.PLAYER_ID]
                self.assertEqual(player.PLAYER_NAME, row.PLAYER_NAME)
                self.assertEqual(player[prefix+'Cluster'], role)
                self.assertEqual(player[prefix+'Archetype'], row.Applied)
                self.assertEqual(player[prefix+'AssignmentSource'], 'manual_override')

    def test_amen_thompson_approval_changes_only_offense(self):
        approved = pd.read_csv(ROOT/'data/audit/roles_approved_2026-12-18.csv')
        self.assertEqual(approved.values.tolist(), [
            [1, 1641708, 'Amen Thompson', 'Off', 'Primary Ball Handler', 'Secondary Playmaker']])
        roster = pd.read_csv(ROOT/'preseason_archetypes.csv').set_index('PLAYER_ID')
        for side, file, cluster, label in (
                ('Off', 'player_clusters_detailed.csv', 6, 'Secondary Playmaker'),
                ('Def', 'def_player_clusters_detailed.csv', 11, 'POA Defender')):
            export = pd.read_csv(ROOT/file).set_index('PLAYER_ID')
            for frame, prefix in ((roster, side), (export, '')):
                row = frame.loc[1641708]
                self.assertEqual((row[prefix+'Cluster'], row[prefix+'Archetype'],
                                  row[prefix+'AssignmentSource']), (cluster, label, 'manual_override'))

    def test_regeneration_keeps_zero_minute_roles_without_fabricating_features(self):
        expected = pd.read_csv(ROOT/'preseason_archetypes.csv').set_index('PLAYER_ID')
        with tempfile.TemporaryDirectory() as folder:
            refreshed,_ = bootstrap(ROOT/'data/preseason/projected_minutes.csv',folder)
        refreshed = refreshed.set_index('PLAYER_ID').loc[expected.index]
        for column in ['OffCluster','DefCluster','PROJECTED_MIN','HasHistoricalProfile']:
            pd.testing.assert_series_equal(refreshed[column],expected[column])

    def test_historical_fallback_itself_has_no_zero_minute_cutoff(self):
        # Remove one new review to exercise the actual historical fallback path.
        reviews = load_reviews()
        reviews = reviews[reviews.PLAYER_NAME.ne('Asa Newell')]
        with patch('archetype_model.load_reviews',return_value=reviews), tempfile.TemporaryDirectory() as folder:
            refreshed,_ = bootstrap(ROOT/'data/preseason/projected_minutes.csv',folder)
        player = refreshed.set_index('PLAYER_NAME').loc['Asa Newell']
        self.assertEqual(player.PROJECTED_MIN,0)
        self.assertTrue(pd.notna(player.OffCluster) and pd.notna(player.DefCluster))
        self.assertEqual(player.OffAssignmentSource,'historical_named_role_low_minutes')


if __name__ == '__main__':
    unittest.main()
