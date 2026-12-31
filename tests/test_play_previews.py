from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from import_minutes import TEAM_IDS
from play_previews import preview_game, preview_batch, recheck_saved_plays


class PreviewTests(TestCase):
    def setUp(self):
        self.now = pd.Timestamp('2026-12-01T18:00Z')
        self.tip = self.now + pd.Timedelta(hours=7)
        self.query = dict(event='test-game', game='ATL @ CHI', day='2026-12-01', book='FanDuel')
        self.event = dict(id='test-game', away_team='Atlanta Hawks', home_team='Chicago Bulls',
                          commence_time=self.tip.isoformat())
        self.schedule = pd.DataFrame([dict(TEAM_ID=TEAM_IDS['CHI'], Opponent='ATL', Venue='home',
                                           GameTimeUTC=self.tip, GameStatus='Scheduled')])
        self.frame = pd.DataFrame([dict(PLAYER_ID=12, Player='Example', Team='ATL', Opponent='CHI',
                             PTS=16.114, REB=5.214, AST=4.115, FG3M=1.36, OREB=1.8, DREB=3.414,
                             FG3A=3.73, STL=0., PF=1.74, PRA=25.443,
                             **{'Offensive archetype':'Secondary Playmaker','Projected minutes':31.5})])
        self.project = Mock(return_value=(None,self.frame))
        self.adjust = Mock(return_value=self.frame.assign(**{'Game lines source':'Saved'}))

    def result(self, **changes):
        return preview_game(dict(self.query, **changes),'test',lambda day:self.schedule,
                            self.project,self.adjust,now=self.now)

    def test_batch_scopes_data_and_isolates_failures(self):
        other = dict(self.query,event='other')
        fetch = Mock(side_effect=[ValueError('Missing rates'),{'12':{'minutes':'31.5'}}])
        requests = [None, {}, dict(self.query,book=[]), dict(self.query,player='Private'),self.query,other]
        self.assertEqual(preview_batch(requests,fetch),[
            dict(self.query,cards={}),dict(other,cards={'12':{'minutes':'31.5'}})])
        self.assertEqual(fetch.call_args_list[0].args,(self.query,))
        self.assertEqual(preview_batch([self.query]*33,fetch),[])
        self.assertEqual(preview_batch(None,fetch),[])

    def test_older_pick_uses_exact_event_and_final_unrounded_stats(self):
        with patch('play_previews.cached_feed',side_effect=[None,[self.event]]) as cache:
            card=self.result()['12']
        self.assertEqual(cache.call_count,2)
        self.project.assert_called_once_with('ATL','CHI',self.tip)
        self.assertEqual(self.adjust.call_args.args[2],'fanduel')
        self.assertEqual(card['role'],'Secondary Playmaker')
        stats={s['stat']:s['value'] for s in card['stats']+card['details']}
        self.assertEqual(len(stats),19)
        self.assertEqual((stats['P+R'],stats['R+A'],stats['PRA']),('21.33','9.33','25.44'))
        self.assertEqual((stats['STL'],stats['BLK'],stats['3PA']),('0.00','—','3.73'))
        self.assertEqual(card['basis'],'Current projection')

    def test_other_event_day_and_post_tip_do_not_match(self):
        with patch('play_previews.cached_feed',return_value=self.event):
            for change in [dict(event='test-game-2'),dict(game='CHI @ ATL'),dict(day='2026-12-02')]:
                self.assertEqual(self.result(**change),{})
            self.now=self.tip
            self.assertEqual(self.result(),{})
        self.project.assert_not_called()

    def test_without_cached_targets_show_matchup_only_and_leave_missing_sums_blank(self):
        self.frame['AST']=float('nan')
        with patch('play_previews.cached_feed',side_effect=[None,[],None,[self.event]]):
            card=self.result()['12']
        self.adjust.assert_not_called()
        self.assertIn('Matchup only',card['basis'])
        self.assertEqual([v['value'] for v in card['details'][:3]],['21.33','—','—'])

    def test_conflicting_player_rows_do_not_generate_a_card(self):
        self.project.return_value=(None,pd.concat([self.frame,self.frame]))
        with patch('play_previews.cached_feed',side_effect=[None,[],None,[self.event]]):
            self.assertEqual(self.result(),{})

    def test_existing_plays_recheck_exact_side_in_one_game_without_fetching_new_odds(self):
        game=dict(self.event, Away='ATL', Home='CHI', GameTimeUTC=self.tip)
        pick=dict(self.query,player_id=12,player='Example',stat='REB',id='a',line=5.5,odds=-110,side='Under')
        picks=[pick,dict(pick,id='b',side='Over',line=4.5),dict(pick,id='c',player_id=13)]
        frames = Mock(return_value=dict(game=game,base=self.frame,final=self.frame,lines={}))
        prices=dict(self.event,bookmakers=[dict(key='fanduel',markets=[dict(key='player_rebounds',
            last_update=self.now.isoformat(),outcomes=[dict(name=side,description='Example',point=5.5,
            price=-110) for side in ('Over','Under')])])])
        review=Mock(side_effect=lambda rows,*args,**kw:rows.assign(**{'Injury flag':['Q','Clear'],
            'Injury detail':['Teammate may sit',''], 'Role flag':['ROLE','ROLE'],
            'Minutes flag':['Clear','MIN']}))
        with patch('play_previews.cached_feed',return_value=prices), patch('sportsbook_lines.read_feed') as paid:
            result=recheck_saved_plays(picks,frames,review,'test',None,{},self.now)
        paid.assert_not_called()
        frames.assert_called_once_with('test-game','2026-12-01','ATL @ CHI','FanDuel')
        self.assertEqual(review.call_count,1)
        self.assertEqual(review.call_args.kwargs['cached_lines'],{})
        self.assertEqual(review.call_args.args[0].Play.tolist(),['Under','Over'])
        self.assertEqual(set(result),{'a','b'})
        self.assertIn('Q',[b['label'] for b in result['a']['warnings']])
        self.assertIn('ROLE',[b['label'] for b in result['a']['warnings']])
        self.assertEqual([b['label'] for b in result['b']['warnings']],['Minutes risk','Price checks pending'])

    def test_empty_prices_get_schedule_only_and_starter_source(self):
        with patch('play_previews.cached_feed',return_value=None):
            cards=preview_game(self.query,'test',lambda day:self.schedule,self.project,self.adjust,
                now=self.now,starters=lambda game:{'ATL':('TabsNBA projected',{12})})
            self.assertEqual(cards['12']['lineup'],'Starter · TabsNBA projected')
            self.assertIn('Matchup only',cards['12']['basis'])
            self.adjust.assert_not_called()
            self.assertEqual(self.result(game='CHI @ ATL'),{})
            self.schedule=pd.concat([self.schedule,self.schedule])
            self.assertEqual(self.result(),{})

    def test_stale_event_list_from_another_slate_does_not_hide_current_stats(self):
        stale=dict(self.event, id='old', commence_time='2026-11-30T01:00Z')
        with patch('play_previews.cached_feed',side_effect=[None,[],None,[stale]]):
            self.assertIn('Matchup only',self.result()['12']['basis'])
        self.adjust.side_effect=ValueError('Incomplete totals')
        with patch('play_previews.cached_feed',side_effect=[self.event]):
            self.assertIn('Matchup only',self.result()['12']['basis'])
