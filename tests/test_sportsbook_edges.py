from datetime import datetime, timezone, timedelta
import unittest
import numpy as np
import pandas as pd
from sportsbook_edges import add_play_ev, game_edges, scheduled_book_games, filter_game_edges
from sportsbook_lines import OddsFeedError, implied_total, game_quotes
from import_minutes import TEAM_IDS


class GameEdgeTests(unittest.TestCase):
    def test_ev_selects_best_price_unconditional_tails_and_returns_push_stakes(self):
        quotes = pd.DataFrame([
            # Directional gap, Over price, Under price, P(over), P(under), P(push)
            (12, +150, -190, .40, .50, .10),
            (-9, +150, -125, .35, .60, .05),
            (-3, -150, +125, .50, .40, .10),
            (14, -150, +110, .45, .55, 0.),
            (-8, +130, -160, 0., 0., 1.),
            (0, +110, -130, .50, .50, 0.),
            (12, +150, -190, .30, .60, np.nan),
            (-11, +130, np.nan, .40, .60, 0.),
            (10, +150, -190, .90, .40, 0.),
        ], columns=['Signed edge %','Over odds','Under odds','Exp. P(over)','Exp. P(under)','Exp. P(push)'])
        ev = add_play_ev(quotes)
        self.assertEqual(ev['EV side'].iloc[:4].tolist(), ['Over','Under','Under','Under'])
        self.assertEqual(ev['EV odds'].iloc[:4].tolist(), [150,-125,125,110])
        np.testing.assert_allclose(ev['EV %'].iloc[:5], [10,13,0,15.5,0], atol=1e-12)
        self.assertAlmostEqual(ev['EV %'].iloc[5], 5.)  # Zero projection gap can still offer value.
        self.assertTrue(ev['EV %'].iloc[[6,8]].isna().all())
        self.assertAlmostEqual(ev['EV %'].iloc[7], -8.)  # Missing Under never invents a price.
        self.assertEqual(ev.Play.tolist(), ['Over','Under','','Under','','Over','','',''])

    def test_ev_qualification_ignores_gap_cutoff_and_sorts_by_return(self):
        rows = pd.DataFrame([
            dict(Player='Low gap', Stat='PTS', Play='', **{'Signed edge %':2., 'Edge %':2.,
                'Over odds':120., 'Under odds':-140., 'Exp. P(over)':.5, 'Exp. P(under)':.5, 'Exp. P(push)':0.}),
            dict(Player='Davis', Stat='BLK', Play='Over', **{'Signed edge %':6.93, 'Edge %':6.93,
                'Over odds':138., 'Under odds':-170., 'Exp. P(over)':.404, 'Exp. P(under)':.596, 'Exp. P(push)':0.}),
            dict(Player='Opposite side', Stat='PTS', Play='Over', **{'Signed edge %':12., 'Edge %':12.,
                'Over odds':-150., 'Under odds':110., 'Exp. P(over)':.45, 'Exp. P(under)':.55, 'Exp. P(push)':0.}),
        ])
        original = rows.copy(deep=True)
        scored = add_play_ev(rows)
        shown, count = filter_game_edges(scored, True, 'Both', None, '')
        self.assertEqual(count, 2)
        self.assertEqual(shown.Player.tolist(), ['Opposite side','Low gap'])
        self.assertEqual(shown.Play.tolist(), ['Under','Over'])
        only_under, _ = filter_game_edges(scored, True, 'Under', None, '')
        self.assertEqual(only_under.Player.tolist(), ['Opposite side'])
        self.assertAlmostEqual(scored.loc[1, 'EV %'], -3.848)
        pd.testing.assert_frame_equal(rows, original)
        pd.testing.assert_frame_equal(scored[original.columns.drop('Play')], original.drop(columns='Play'))

    def test_ev_respects_stock_under_price_limit_and_missing_probabilities(self):
        rows = pd.DataFrame([dict(Stat='STL', **{'Signed edge %':-20., 'Over odds':150., 'Under odds':odds,
            'Exp. P(over)':.25, 'Exp. P(under)':.75, 'Exp. P(push)':0.}) for odds in [-160., -161., float('nan')]])
        scored = add_play_ev(rows)
        self.assertEqual(scored.Play.tolist(), ['Under','',''])
        missing = add_play_ev(rows.drop(columns='Exp. P(under)'))
        self.assertTrue(missing['EV %'].isna().all())
        self.assertTrue(missing.Play.eq('').all())

    def test_ev_candidates_include_small_gaps_before_probability_qualification(self):
        rows, _ = game_edges(self.players, self.payload, self.event, 'fanduel', now=self.now,
                             plays_only=False, ev_candidates=True)
        self.assertEqual(len(rows), 25)
        self.assertTrue(rows['Edge %'].le(5).any())

    def test_background_yields_do_not_change_rankings_or_player_values(self):
        args = self.players, self.payload, self.event, 'fanduel'
        options = dict(now=self.now, plays_only=False, ev_candidates=True,
                       quotes_by_player=game_quotes(self.payload, self.players.Player, 'fanduel', now=self.now))
        expected, count = game_edges(*args, **options)
        yields = []
        actual, total = game_edges(*args, **options, yield_control=lambda: yields.append(True))
        self.assertEqual(len(yields), len(self.players))
        self.assertEqual(count, total)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    def test_ev_candidates_do_not_drop_available_over_for_negative_mean_gap(self):
        players = self.players.iloc[:1].assign(FG3M=1.)
        quote = pd.DataFrame([{'Stat': '3PM', 'Book line': 1.5, 'Book implied total': 2.,
            'Over odds': 200., 'Under odds': np.nan, 'Market status': 'Current',
            'Quote basis': 'FanDuel alternate milestone — Over only', 'Updated UTC': self.now, 'Saved UTC': pd.NaT}])
        from unittest.mock import patch
        with patch('sportsbook_edges.player_quotes', return_value=quote):
            rows, _ = game_edges(players, self.payload, self.event, 'fanduel', now=self.now,
                                 plays_only=False, ev_candidates=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.iloc[0]['Signed edge %'], -50.)
        rows = rows.assign(**{'Exp. P(over)': .4, 'Exp. P(under)': .6, 'Exp. P(push)': 0.})
        selected = add_play_ev(rows).iloc[0]
        self.assertEqual(selected.Play, 'Over')
        self.assertAlmostEqual(selected['EV %'], 20.)
        self.assertTrue(pd.isna(selected['Under odds']))

    def test_estimated_stat_profiles_stay_out_of_top_edges(self):
        self.players['Status'] = 'Temporary archetype-average profile'
        ranked, total = game_edges(self.players, self.payload, self.event, 'fanduel', now=self.now)
        self.assertTrue(ranked.empty)
        self.assertEqual(total, 0)

    def setUp(self):
        self.now=datetime(2026,10,19,19,tzinfo=timezone.utc)
        self.event={'id':'game1','Home':'NYK','Away':'PHI','home_team':'New York Knicks',
                    'away_team':'Philadelphia 76ers','commence_time':(self.now+timedelta(days=1)).isoformat()}
        self.payload={**self.event,'bookmakers':[{'key':'fanduel','markets':[
            {'key':'player_threes','last_update':self.now.isoformat(),'outcomes':[
                {'description':f'Player {i}','name':side,'point':2.5,'price':-110}
                for i in range(25) for side in ['Over','Under']]}]}]}
        self.players=pd.DataFrame([{'PLAYER_ID':i,'Player':f'Player {i}','Team':'NYK' if i%2 else 'PHI',
            'Opponent':'PHI' if i%2 else 'NYK','Projected minutes':30.,'FG3M':0.2+i*.3,
            'Status':'Available','Matchup status':'Available','Off samples':50,'Def samples':60,
            'Stat baseline':'2025–26','Matchup data':'2025–26'} for i in range(25)])

    def test_all_qualifying_edges_both_teams_no_duplicates(self):
        ranked,total=game_edges(pd.concat([self.players,self.players]),self.payload,self.event,'fanduel',now=self.now)
        self.assertEqual(total,24)  # One player is within the 5% buffer.
        self.assertEqual(len(ranked),24)
        self.assertEqual(ranked.Rank.tolist(),list(range(1,25)))
        self.assertTrue(ranked['Edge %'].abs().is_monotonic_decreasing)
        self.assertTrue(ranked['Edge %'].abs().gt(5).all())
        self.assertEqual(set(ranked.Team),{'NYK','PHI'})
        self.assertEqual(set(ranked.Play),{'Over','Under'})
        self.assertEqual(set(ranked.Stat),{'3PM'})

    def test_herb_quote_reaches_herbert_edges_with_original_player_identity(self):
        players=self.players.iloc[:1].assign(PLAYER_ID=1630529,Player='Herbert Jones',FG3M=1.8)
        self.payload['bookmakers'][0]['markets'][0]['outcomes']=[
            dict(description='Herb Jones',name=side,point=1.5,price=price)
            for side,price in [('Over',144),('Under',-192)]]
        cached=game_quotes(self.payload,players.Player,'fanduel',now=self.now)
        for quotes in (None,cached):
            ranked,total=game_edges(players,self.payload,self.event,'fanduel',now=self.now,quotes_by_player=quotes)
            self.assertEqual(total,1)
            row=ranked.iloc[0]
            self.assertEqual(row.Player,'Herbert Jones')
            self.assertEqual(row.PLAYER_ID,1630529)
            self.assertEqual(row.Play,'Over')
            self.assertEqual(row.Projected,1.8)
            self.assertEqual(row['Over odds'],144)
            self.assertGreater(row['Edge %'],30)

    def test_matchup_ratings_use_opponent_lift_not_sportsbook_edge(self):
        self.players['FG3A']=8.
        self.players['Baseline FG3A']=8.
        ranked,_=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now)
        self.assertEqual(set(ranked['Matchup rating']),{'3 ↔️'})
        self.assertTrue(ranked['Edge %'].abs().gt(5).all())
        self.players['Baseline FG3A']=8./1.15
        ranked,_=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now)
        self.assertEqual(set(ranked['Matchup rating']),{'5 ⬆️⬆️'})

    def test_export_uses_stat_prior_from_the_projection_snapshot(self):
        market = self.payload['bookmakers'][0]['markets'][0]
        self.payload['bookmakers'][0]['markets'] = [
            dict(market, key=key) for key in ('player_threes', 'player_assists', 'player_rebounds',
                                              'player_steals', 'player_blocks', 'player_points_rebounds_assists')
        ]
        player = self.players.iloc[:1].assign(FG3M=6., AST=6., REB=6., STL=6., BLK=6., PRA=25.)
        player['Matchup prior games'] = 10.
        player['PTS/3PA matchup prior games'] = 5.
        for is_new in (False, True):
            if is_new:
                player['AST/REB matchup prior games'] = 5.
                player['STL/BLK matchup prior games'] = 20.
            ranked, _ = game_edges(player, self.payload, self.event, 'fanduel', now=self.now)
            priors = ranked.set_index('Stat')['Matchup prior games']
            self.assertEqual(priors['3PM'], 5)
            self.assertTrue(priors[['AST', 'REB']].eq(5 if is_new else 10).all())
            self.assertTrue(priors[['STL', 'BLK']].eq(20 if is_new else 10).all())
            self.assertTrue(pd.isna(priors['PRA']))

    def test_points_market_adjustment_does_not_change_matchup_rating(self):
        import copy
        points=copy.deepcopy(self.payload['bookmakers'][0]['markets'][0])
        points['key']='player_points'
        self.payload['bookmakers'][0]['markets'].append(points)
        self.players['PTS']=20.
        self.players['Baseline PTS']=10.
        self.players['Pre-market PTS']=10.
        ranked,_=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,stats=['PTS'])
        self.assertTrue(ranked.Projected.eq(20.).all())
        self.assertEqual(set(ranked['Matchup rating']),{'3 ↔️'})

    def test_threes_edges_use_calibrated_values_and_original_opponent_rating(self):
        self.players=self.players.iloc[:2].copy()
        self.players['Baseline FG3M']=2.
        self.players['Pre-team 3PM']=1.
        self.players['Baseline FG3A']=6.
        self.players['Pre-team 3PA']=6.
        self.players['FG3A']=9.
        self.players['FG3M']=4.
        ranked,_=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,stats=['3PM'])
        self.assertTrue(ranked.Projected.eq(4.).all())
        self.assertTrue(ranked['Pre-team 3PM'].eq(1.).all())
        self.assertEqual(set(ranked['Matchup rating']),{'3 ↔️'})
        self.players['Baseline FG3A']=float('nan')
        ranked,_=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,stats=['3PM'])
        self.assertEqual(set(ranked['Matchup rating']),{'—'})

    def test_assist_and_pra_edges_use_final_totals_but_keep_opponent_ratings(self):
        import copy
        self.players=self.players.iloc[:2].copy()
        for market in ['player_assists','player_points_rebounds_assists']:
            quote=copy.deepcopy(self.payload['bookmakers'][0]['markets'][0])
            quote['key']=market
            self.payload['bookmakers'][0]['markets'].append(quote)
        self.players['Baseline AST']=5.
        self.players['Pre-team AST']=5.
        self.players['AST']=8.
        self.players['Baseline PTS']=10.
        self.players['Baseline REB']=5.
        self.players['Pre-market PRA']=20.
        self.players['PRA']=28.
        ranked,_=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,stats=['AST','PRA'])
        self.assertEqual(set(ranked.Stat),{'AST','PRA'})
        self.assertTrue(ranked.loc[ranked.Stat.eq('AST'),'Projected'].eq(8.).all())
        self.assertTrue(ranked.loc[ranked.Stat.eq('PRA'),'Projected'].eq(28.).all())
        self.assertEqual(set(ranked['Matchup rating']),{'3 ↔️'})
        self.assertTrue(ranked['Pre-team AST'].eq(5.).all())

    def test_direction_and_optional_subthreshold_rows(self):
        under,_=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,direction='Under')
        self.assertTrue(under['Edge %'].gt(5).all())
        self.assertTrue(under['Signed edge %'].lt(-5).all())
        self.assertTrue(under.Play.eq('Under').all())
        all_edges,total=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,plays_only=False)
        self.assertEqual(total,25)
        self.assertEqual(len(all_edges),25)

    def test_price_limit_applies_before_ranking_in_all_edge_views(self):
        players = self.players.iloc[:3].copy()
        mean = implied_total(1.5, 150, -200)
        players['STL'] = [0.4, mean * .99, 3.]
        players['BLK'] = .4
        self.payload['bookmakers'][0]['markets'] = [
            {'key': market, 'last_update': self.now.isoformat(), 'outcomes': [
                {'description': name, 'name': side, 'point': 1.5, 'price': price}
                for name in players.Player for side, price in [('Over', 150), ('Under', under)]]}
            for market, under in [('player_steals', -200), ('player_blocks', -160)]]
        for plays_only in [True, False]:
            ranked, count = game_edges(players, self.payload, self.event, 'fanduel',
                                       now=self.now, plays_only=plays_only)
            self.assertEqual(count, 4)
            self.assertEqual(ranked.Rank.tolist(), [1, 2, 3, 4])
            self.assertEqual(ranked.loc[ranked.Stat.eq('STL'), 'Play'].tolist(), ['Over'])
            self.assertEqual(ranked.loc[ranked.Stat.eq('BLK'), 'Play'].tolist(), ['Under'] * 3)
        found, count = game_edges(players, self.payload, self.event, 'fanduel', now=self.now,
                                  direction='Under', plays_only=False, stats=['STL'], player_search='Player 1')
        self.assertTrue(found.empty)
        self.assertEqual(count, 0)

    def test_player_search_finds_low_ranked_edges_without_changing_projections(self):
        original = self.players.copy(deep=True)
        top,_ = game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,plays_only=False)
        player = self.players[self.players.Player.eq(top.iloc[-1].Player)].iloc[0]
        found,count = game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,
                                 plays_only=False,player_search=f'  {player.Player.upper()}  ')
        self.assertEqual(count,1)
        self.assertEqual(found.Player.tolist(),[player.Player])
        self.assertEqual(found.iloc[0].Projected,player.FG3M)
        pd.testing.assert_frame_equal(self.players,original)
        partial,count = game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,
                                   plays_only=False,player_search='pláyer')
        self.assertEqual(count,25)
        pd.testing.assert_frame_equal(partial,top)
        empty,count = game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,
                                 player_search='Nobody matches')
        self.assertTrue(empty.empty)
        self.assertEqual(count,0)
        cleared,_ = game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,
                               plays_only=False,player_search='  ')
        pd.testing.assert_frame_equal(cleared,top)

    def test_rebounds_and_pra_use_new_projections_and_preserve_original_ratings(self):
        import copy
        self.players = self.players.iloc[:2].copy()
        for market in ['player_rebounds', 'player_points_rebounds_assists']:
            quote = copy.deepcopy(self.payload['bookmakers'][0]['markets'][0])
            quote['key'] = market
            self.payload['bookmakers'][0]['markets'].append(quote)
        self.players['Baseline REB'] = 5.
        self.players['Pre-team REB'] = 5.
        self.players['REB'] = 8.
        self.players['Baseline PTS'] = 10.
        self.players['Baseline AST'] = 5.
        self.players['Pre-market PRA'] = 20.
        self.players['PRA'] = 23.
        ranked, _ = game_edges(self.players, self.payload, self.event, 'fanduel',
                               now=self.now, stats=['REB', 'PRA'])
        self.assertEqual(set(ranked.Stat), {'REB', 'PRA'})
        self.assertEqual(set(ranked['Matchup rating']), {'3 ↔️'})
        self.assertTrue(ranked.loc[ranked.Stat.eq('REB'), 'Projected'].eq(8.).all())
        self.assertTrue(ranked.loc[ranked.Stat.eq('PRA'), 'Projected'].eq(23.).all())
        self.assertTrue(ranked['Pre-team REB'].eq(5.).all())

    def test_stat_selection_filters_all_ranking_and_download_rows(self):
        import copy
        points=copy.deepcopy(self.payload['bookmakers'][0]['markets'][0])
        points['key']='player_points'
        self.payload['bookmakers'][0]['markets'].append(points)
        self.players['PTS']=50.
        ranked,total=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,stats=['3PM'])
        self.assertEqual(total,24)
        self.assertEqual(len(ranked),24)
        self.assertEqual(set(ranked.Stat),{'3PM'})
        empty,count=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,stats=[])
        self.assertTrue(empty.empty)
        self.assertEqual(count,0)
        with self.assertRaises(ValueError):
            game_edges(self.players,self.payload,self.event,'fanduel',now=self.now,stats=['INVALID'])

    def test_missing_stale_wrong_book_wrong_event_and_ineligible_projections(self):
        empty,count=game_edges(self.players,self.payload,self.event,'draftkings',now=self.now)
        self.assertTrue(empty.empty)
        self.assertEqual(count,0)
        stale,_=game_edges(self.players,self.payload,self.event,'fanduel',now=self.now+timedelta(minutes=16))
        self.assertTrue(stale.empty)
        with self.assertRaises(OddsFeedError):
            game_edges(self.players,{**self.payload,'id':'wrong'},self.event,'fanduel',now=self.now)
        invalid=self.players.copy()
        invalid.loc[:,'Opponent']='BOS'
        bad,_=game_edges(invalid,self.payload,self.event,'fanduel',now=self.now)
        self.assertTrue(bad.empty)
        invalid=self.players.copy()
        invalid.loc[:,'Projected minutes']=0
        bad,_=game_edges(invalid,self.payload,self.event,'fanduel',now=self.now)
        self.assertTrue(bad.empty)
        invalid=self.players.copy()
        invalid.loc[:,'Matchup status']='Insufficient archetype matchup history'
        bad,_=game_edges(invalid,self.payload,self.event,'fanduel',now=self.now)
        self.assertTrue(bad.empty)
        invalid.loc[:,'Matchup status']='Baseline fallback — missing matchup history'
        bad,_=game_edges(invalid,self.payload,self.event,'fanduel',now=self.now)
        self.assertTrue(bad.empty)

    def test_game_selector_allows_small_tip_changes_but_rejects_wrong_or_started_games(self):
        scheduled = pd.Timestamp(self.event['commence_time'])
        schedule = pd.DataFrame([{'TEAM_ID':TEAM_IDS['NYK'],'Opponent':'PHI','Venue':'home',
            'GameTimeUTC':scheduled,'GameStatus':'Scheduled'}])
        for minutes in [-30, -20, -15, 9, 10, 15, 20, 30]:
            event = {**self.event,'commence_time':(scheduled+pd.Timedelta(minutes=minutes)).isoformat()}
            games = scheduled_book_games([event],schedule,self.now)
            self.assertEqual(len(games),1)
            self.assertEqual(games[0]['GameTimeUTC'],pd.Timestamp(event['commence_time']))
        for minutes in [-31, 31, 1440]:
            event = {**self.event,'commence_time':(scheduled+pd.Timedelta(minutes=minutes)).isoformat()}
            self.assertEqual(scheduled_book_games([event],schedule,self.now),[])
        event = {**self.event,'commence_time':(scheduled+pd.Timedelta(minutes=9)).isoformat()}
        for status in ['In Progress','Final','Postponed','Delayed','Canceled','Suspended']:
            self.assertEqual(scheduled_book_games([event],schedule.assign(GameStatus=status),scheduled),[])
        wrong = {**event,'away_team':'Boston Celtics'}
        self.assertEqual(scheduled_book_games([wrong],schedule,self.now),[])
        reversed_venue = {**event,'home_team':event['away_team'],'away_team':event['home_team']}
        self.assertEqual(scheduled_book_games([reversed_venue],schedule,self.now),[])

    def test_boston_denver_twenty_minute_feed_difference(self):
        event = dict(id='bos-den', home_team='Denver Nuggets', away_team='Boston Celtics',
                     commence_time='2026-11-19T02:10:00Z')
        schedule = pd.DataFrame([dict(TEAM_ID=TEAM_IDS['DEN'], Opponent='BOS', Venue='home',
                                     GameTimeUTC='2026-11-19T02:30:00Z', GameStatus='Scheduled')])
        games = scheduled_book_games([event], schedule, pd.Timestamp('2026-11-18T20:00Z'))
        self.assertEqual([(g['Away'], g['Home']) for g in games], [('BOS', 'DEN')])
        self.assertEqual(games[0]['GameTimeUTC'], pd.Timestamp(event['commence_time']))

    def test_game_selector_requires_exact_future_scheduled_regular_season_event(self):
        schedule=pd.DataFrame([{'TEAM_ID':TEAM_IDS['NYK'],'Opponent':'PHI','Venue':'home',
            'GameTimeUTC':self.event['commence_time'],'GameStatus':'Scheduled'}])
        games=scheduled_book_games([self.event,self.event],schedule,self.now)
        self.assertEqual(len(games),1)
        self.assertEqual(games[0]['id'],'game1')
        self.assertEqual(scheduled_book_games([self.event],schedule.iloc[:0],self.now),[])
        schedule.GameTimeUTC=(self.now+timedelta(days=2)).isoformat()
        self.assertEqual(scheduled_book_games([self.event],schedule,self.now),[])
        schedule.GameTimeUTC=self.event['commence_time']
        schedule.GameStatus='Postponed'
        self.assertEqual(scheduled_book_games([self.event],schedule,self.now),[])
        schedule.GameStatus='Scheduled'
        self.assertEqual(scheduled_book_games([self.event],schedule,self.now+timedelta(days=2)),[])
