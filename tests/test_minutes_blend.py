import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from minutes_blend import minutes_plan, rotation_240
from edge_review import assess_edges
from edge_rating_table import minutes_popup, minutes_source_detail
from test_edge_review import raw_team, finalized, reference, edge, healthy, NOW, GAME


def references(values):
    return pd.DataFrame([dict(PLAYER_ID=pid,Team='BOS',Opponent='DET',game_date='2026-11-17',
        minutes=float(value),source='TabsNBA',updated_at=NOW.isoformat(),independent=True,
        requires_source_timestamp=True,source_updated_at=NOW.isoformat(),source_max_age_hours=2)
        for pid,value in values.items()])


class MinutesBlendTests(unittest.TestCase):
    def test_approved_injury_zero_cannot_be_revived_by_tabs(self):
        base=raw_team()
        values=base.set_index('PLAYER_ID')['Projected minutes'].to_dict()
        values.update({1:0.,9:30.})
        refs=references(values).assign(source_status='Projected',source_mode='Browser comparison')
        originals=(base.copy(deep=True),refs.copy(deep=True))
        for status in ('Out','Doubtful'):
            for saved in (False,True):
                plans,meta=minutes_plan(base,refs.assign(source_saved=saved),GAME,NOW,
                                        approved_absences={9:status})
                self.assertEqual(plans['blended'][9],0.)
                self.assertEqual(plans['yours'][9],0.)
                self.assertEqual(plans['tabs'][9],30.)  # Preserve the source for comparison.
                self.assertAlmostEqual(sum(plans['blended'].values()),240.)
                self.assertTrue(all(0<=v<=48 for v in plans['blended'].values()))
                detail=minutes_source_detail(meta.loc[meta.PLAYER_ID.eq(9)].iloc[0].to_dict() |
                                             {'Projected minutes':0.})
                self.assertIn(f'lists this player as {status.lower()}',detail)
        # A later healthy approval removes the restriction. A healthy zero keeps averaging.
        plans,_=minutes_plan(base,refs,GAME,NOW,approved_absences={})
        self.assertEqual(plans['blended'][9],15.)
        self.assertEqual(plans['blended'][1],15.)
        pd.testing.assert_frame_equal(base,originals[0]);pd.testing.assert_frame_equal(refs,originals[1])

    def test_approved_and_tabs_absences_on_both_teams_preserve_totals(self):
        bos=raw_team();det=raw_team().assign(Team='DET',Opponent='BOS')
        det.PLAYER_ID+=10
        base=pd.concat([bos,det],ignore_index=True)
        values=bos.set_index('PLAYER_ID')['Projected minutes'].to_dict();values.update({1:0.,9:30.})
        refs=references(values).assign(source_status='Projected')
        refs.loc[refs.PLAYER_ID.eq(1),'source_status']='Out'
        other=refs.assign(Team='DET',Opponent='BOS');other.PLAYER_ID+=10
        plans,_=minutes_plan(base,pd.concat([refs,other],ignore_index=True),GAME,NOW,
                             approved_absences={9:'Out',19:'Out'})
        for offset in (0,10):
            self.assertEqual(plans['blended'][offset+1],0.)
            self.assertEqual(plans['blended'][offset+9],0.)
            self.assertAlmostEqual(sum(plans['blended'][offset+i] for i in range(1,10)),240.)

    def test_average_preserves_sources_and_total(self):
        base=raw_team();original=base.copy(deep=True)
        tabs=base.set_index('PLAYER_ID')['Projected minutes'].to_dict();tabs.update({1:24.,2:36.})
        refs=references(tabs);saved=refs.copy(deep=True)
        plans,meta=minutes_plan(base,refs,GAME,NOW)
        self.assertEqual(plans['blended'][1],27.)
        self.assertEqual(plans['blended'][2],33.)
        self.assertEqual(plans['yours'][1],30.)
        self.assertEqual(plans['tabs'][1],24.)
        self.assertAlmostEqual(sum(plans['blended'].values()),240.)
        self.assertTrue(meta['Minutes blend status'].str.startswith('50/50').all())
        pd.testing.assert_frame_equal(base,original);pd.testing.assert_frame_equal(refs,saved)

    def test_explicit_out_stays_zero_and_preserves_240_with_caps(self):
        base=raw_team()
        tabs=base.set_index('PLAYER_ID')['Projected minutes'].to_dict();tabs.update({1:0.,9:30.})
        refs=references(tabs).assign(source_status='Projected')
        refs.loc[refs.PLAYER_ID.eq(1),'source_status']='Out'
        plans,_=minutes_plan(base,refs,GAME,NOW)
        self.assertEqual(plans['blended'][1],0.)
        self.assertEqual(plans['blended'][9],16.)  # Healthy 0/30 averages to 15, then balances to 240.
        self.assertEqual(plans['yours'][1],30.)
        self.assertEqual(plans['yours'][9],0.)
        self.assertAlmostEqual(sum(plans['blended'].values()),240.)
        capped=rotation_240(pd.Series([48.,20.,20.,20.,20.,20.]))
        self.assertEqual(capped.iloc[0],48.)
        self.assertAlmostEqual(capped.sum(),240.)
        self.assertTrue(capped.le(48).all())

    def test_healthy_zeroes_average_in_both_directions(self):
        base=raw_team()
        tabs=base.set_index('PLAYER_ID')['Projected minutes'].to_dict();tabs.update({1:0.,9:30.})
        plans,_=minutes_plan(base,references(tabs).assign(source_status='Projected'),GAME,NOW)
        self.assertEqual(plans['blended'][1],15.)
        self.assertEqual(plans['blended'][9],15.)
        self.assertEqual(sum(plans['blended'].values()),240.)

    def test_eight_and_zero_gives_four_even_when_omitted_from_complete_browser_rotation(self):
        base=raw_team();base.loc[:2,'Projected minutes']=[8.,48.,34.]
        values=base.set_index('PLAYER_ID')['Projected minutes'].to_dict();values.update({1:0.,3:42.})
        complete=references(values).assign(source_mode='Browser comparison',source_status='Projected')
        for refs in (complete,complete[complete.PLAYER_ID.ne(1)]):
            saved=refs.copy(deep=True)
            plans,meta=minutes_plan(base,refs,GAME,NOW)
            self.assertEqual(plans['blended'][1],4.)
            self.assertEqual(plans['yours'][1],8.)
            self.assertEqual(plans['tabs'][1],0.)
            self.assertAlmostEqual(sum(plans['blended'].values()),240.)
            self.assertTrue(meta['Minutes blend status'].str.startswith('50/50').all())
            self.assertEqual(meta.loc[meta.PLAYER_ID.eq(1),'Tabs minutes'].iloc[0],0.)
            pd.testing.assert_frame_equal(refs,saved)
        self.assertTrue(meta.loc[meta.PLAYER_ID.eq(1),'Tabs minutes basis'].iloc[0].startswith('Assumed 0'))
        # A short rotation, CSV omission, stale/rejected row, or unmapped source
        # player cannot masquerade as a complete zero-allocation inference.
        omitted=complete[complete.PLAYER_ID.ne(1)]
        stale_zero=complete.copy();stale_zero.loc[stale_zero.PLAYER_ID.eq(1),'source_updated_at']=(NOW-pd.Timedelta(hours=3)).isoformat()
        invalids=[omitted.assign(minutes=omitted.minutes*.99),omitted.assign(source_mode='CSV snapshot'),
                  omitted.assign(source_updated_at=(NOW-pd.Timedelta(hours=3)).isoformat()),stale_zero,
                  pd.concat([omitted,complete.iloc[:1].assign(PLAYER_ID=100,minutes=5.)])]
        unmatched=omitted.copy();unmatched.attrs['incomplete_teams']=['BOS'];invalids.append(unmatched)
        for invalid in invalids:
            self.assertFalse(minutes_plan(base,invalid,GAME,NOW)[0]['blended'])

    def test_inferred_zero_is_minutes_risk_not_missing_data_or_safe_under(self):
        main=finalized(raw_team());yours=main.copy();tabs=main.copy()
        tabs.loc[0,['Projected minutes','PTS']]=0.;tabs.loc[8,'Projected minutes']=30.
        tabs['Tabs minutes basis']='Published minutes'
        tabs.loc[0,'Tabs minutes basis']='Assumed 0 — not listed in complete 240-minute Tabs rotation'
        with patch('edge_review.role_evidence',return_value=dict(ratios={'PTS':1.},trends={'PTS':0.},detail='Stable')):
            row=assess_edges(edge(15,20,'Under'),main,GAME,pd.DataFrame(),{},None,healthy(),NOW,NOW,
                             minutes_cases={'yours':yours,'tabs':tabs}).iloc[0]
        self.assertEqual(row['Minutes flag'],'MIN');self.assertFalse(row['Robust play'])
        self.assertIn('allocation assumption',row['Minutes detail'])

    def test_missing_stale_wrong_game_or_incomplete_rotation_never_blends(self):
        base=raw_team();values=base.set_index('PLAYER_ID')['Projected minutes'].to_dict()
        valid=references(values)
        for invalid in [None,valid[valid.PLAYER_ID.ne(1)],valid.assign(Opponent='NYK'),
                        valid.assign(source_updated_at=(NOW-pd.Timedelta(hours=3)).isoformat()),
                        valid.assign(minutes=10.)]:
            plans,meta=minutes_plan(base,invalid,GAME,NOW)
            self.assertFalse(plans['blended'])
            self.assertTrue(meta['Minutes blend status'].str.startswith('Pending').all())
        valid.attrs['incomplete_teams']=['BOS']
        self.assertFalse(minutes_plan(base,valid,GAME,NOW)[0]['blended'])

    def test_saved_rotation_preserves_blend_but_never_passes_live_robustness(self):
        base=raw_team();values=base.set_index('PLAYER_ID')['Projected minutes'].to_dict()
        values.update({1:36.,2:24.})
        live=references(values).assign(source_mode='Browser comparison',source_status='Projected',source_saved=False)
        original,_=minutes_plan(base,live,GAME,NOW)
        saved=live.assign(source_saved=True)
        retained,meta=minutes_plan(base,saved,GAME,NOW+pd.Timedelta(hours=5))
        self.assertEqual(original,retained);self.assertTrue(meta['Tabs minutes saved'].all())
        self.assertTrue(meta['Minutes blend status'].str.contains('saved Tabs').all())
        self.assertFalse(minutes_plan(base,saved.assign(game_date='2026-11-16'),GAME,NOW)[0]['blended'])
        self.assertFalse(minutes_plan(base,saved.assign(Opponent='NYK'),GAME,NOW)[0]['blended'])
        main=finalized(base);main['Tabs minutes saved']=True
        with patch('edge_review.role_evidence',return_value=dict(ratios={'PTS':1.},trends={'PTS':0.},detail='Stable')):
            row=assess_edges(edge(15,10),main,GAME,pd.DataFrame(),{},saved,healthy(),NOW,NOW,
                             minutes_cases={'yours':main,'tabs':main}).iloc[0]
        self.assertEqual(row['Minutes flag'],'Unchecked');self.assertFalse(row['Robust play'])
        self.assertIn('last saved Tabs minutes',minutes_popup(row)['detail'])

    def test_endpoint_flags_in_both_directions_and_no_extra_three_minute_stress(self):
        main=finalized(raw_team())
        main['Actual sample minutes']=300.
        yours=main.copy();tabs=main.copy()
        matches={1:pd.Series(dict(ESPN_PLAYER_ID='11',GP=10,MIN=30.,FGM=5.,FTM=3.,FG3M=2.,FGA=10.,FG3A=5.))}
        signal=dict(ratios={'PTS':1.},trends={'PTS':0.},detail='Stable')

        def review(implied=14.,side='Over',line=13.5,price=-110.,cases=None):
            play=edge(15,implied,side)
            play['Book line']=line
            play[side+' odds']=price
            return assess_edges(play,main,GAME,pd.DataFrame(),matches,reference(),healthy(),NOW,NOW,
                minutes_cases={'yours':yours,'tabs':tabs} if cases is None else cases).iloc[0]

        with patch('edge_review.role_evidence',return_value=signal):
            same=review()
            self.assertTrue(same['Robust play'])
            self.assertEqual(same['Minutes test minutes'],30.)
            tabs.loc[0,'PTS']=14.
            over=review(13.)
            self.assertEqual(over['Minutes flag'],'MIN');self.assertFalse(over['Robust play'])
            self.assertGreater(over['Tabs minutes edge %'],5.)
            self.assertGreater(over['Your minutes EV %'],0.)
            self.assertLess(over['Tabs minutes EV %'],0.)
            self.assertEqual(over['Minutes test EV %'],over['Tabs minutes EV %'])
            detail=minutes_popup(over)['detail']
            self.assertIn('Over 13.5 PTS at -110',detail)
            self.assertIn('TabsNBA minutes:',detail)
            self.assertIn('Blended model:',detail)
            self.assertIn(f"{over['Tabs minutes EV %']:+.2f}% EV",detail)
            # Same projections, better price, even a sub-5% gap can be profitable.
            better=review(14.,price=120.)
            self.assertEqual(better['Minutes flag'],'Clear')
            self.assertGreater(better['Tabs minutes EV %'],0.)
            self.assertFalse(better['Robust play'])
            tabs.loc[0,'PTS']=14.7
            boundary=review()
            self.assertEqual(boundary['Minutes flag'],'Clear')
            self.assertFalse(boundary['Robust play'])
            yours.loc[0,'PTS']=22.
            under=review(20.,'Under',19.5)
            self.assertEqual(under['Minutes flag'],'MIN')
            self.assertLess(under['Your minutes EV %'],0.)
            self.assertGreater(under['Tabs minutes EV %'],0.)
            self.assertEqual(under['Minutes test EV %'],under['Your minutes EV %'])
            missing=review(cases={})
            self.assertEqual(missing['Minutes flag'],'Unchecked');self.assertFalse(missing['Robust play'])
            unpriced=review(price=np.nan)
            self.assertEqual(unpriced['Minutes flag'],'Unchecked')
            self.assertIn('verify EV',minutes_popup(unpriced)['detail'])
            tabs['PTS']=tabs.PTS.astype(object)
            tabs.loc[0,'PTS']=None
            self.assertEqual(review()['Minutes flag'],'Unchecked')
            self.assertEqual(review(20.,'Under',19.5)['Minutes flag'],'MIN')
        self.assertEqual(main.iloc[0].PTS,15.)

    def test_break_even_is_not_a_negative_return(self):
        from prop_distributions import count_tails
        main=finalized(raw_team())
        play=edge(1.,.9,stat='STL')
        play['Book line']=1.
        win, loss, push, _=count_tails(1, 'STL', 1., 1.)
        self.assertGreater(push,0)
        play['Over odds']=100*loss/win
        row=assess_edges(play,main,GAME,pd.DataFrame(),{},reference(),healthy(),NOW,NOW,
                         minutes_cases={'yours':main,'tabs':main}).iloc[0]
        self.assertAlmostEqual(row['Minutes test EV %'],0.)
        self.assertEqual(row['Minutes flag'],'Clear')

    def test_role_is_combined_with_each_source_and_out_is_not_a_safe_under(self):
        main=finalized(raw_team());yours=main.copy();tabs=main.copy()
        signal=dict(ratios={'PTS':.9},trends={'PTS':-.05},detail='Small adverse shift')
        tabs.loc[0,'Pre-market PTS']*=.9
        tabs['PTS']=120*tabs['Pre-market PTS']/tabs['Pre-market PTS'].sum()
        with patch('edge_review.role_evidence',return_value=signal):
            row=assess_edges(edge(15,12.6),main,GAME,pd.DataFrame(),{},reference(),healthy(),NOW,NOW,
                             minutes_cases={'yours':yours,'tabs':tabs}).iloc[0]
        self.assertGreater(row['Minutes test edge %'],5)
        self.assertGreater(row['Recent test edge %'],5)
        self.assertLess(row['Combined test edge %'],5)
        self.assertFalse(row['Robust play'])
        tabs.loc[0,['Projected minutes','PTS']]=0.
        tabs.loc[8,'Projected minutes']=30.
        with patch('edge_review.role_evidence',return_value=dict(ratios={'PTS':1.},trends={'PTS':0.},detail='Stable')):
            under=assess_edges(edge(15,20,'Under'),main,GAME,pd.DataFrame(),{},reference(),healthy(),NOW,NOW,
                               minutes_cases={'yours':yours,'tabs':tabs}).iloc[0]
        self.assertEqual(under['Minutes flag'],'MIN')
        self.assertFalse(under['Robust play'])


if __name__=='__main__':unittest.main()
