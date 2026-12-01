from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import Mock

import pandas as pd

from sportsbook_lines import (FANDUEL_ALTERNATE_MARKETS, OVER_ONLY_QUOTE_BASES,
    player_quotes, game_quotes, compare_with_book, implied_total)
from sportsbook_edges import game_edges
from todays_plays import edge_pick, clean_picks
from jae_card import card_quotes, DENVER
from edge_rating_table import table_payload
from saved_sportsbook_lines import SOURCE, SAVED


class AlternateFallbackTests(TestCase):
    def setUp(self):
        self.now = datetime(2026,12,1,19,36,tzinfo=timezone.utc)
        self.event = dict(id='88fb69b40d4a7179985fb13ef4952d2e',Away='MIN',Home='POR',
            home_team='Portland Trail Blazers',away_team='Minnesota Timberwolves',
            commence_time='2026-12-02T04:10:00Z')
        self.market = dict(key='player_assists_alternate',last_update=self.now.isoformat(),outcomes=[
            dict(description='Rudy Gobert',name='Over',point=line,price=price)
            for line,price in [(1.5,-142),(3.5,520)]])
        self.payload = dict(self.event,bookmakers=[dict(key='fanduel',markets=[self.market])])
        self.player = pd.DataFrame([dict(PLAYER_ID=203497,Player='Rudy Gobert',Team='MIN',Opponent='POR',
            AST=2.672634734185156,Status='Available',**{'Matchup status':'Available','Projected minutes':31.})])
        self.day = self.now.astimezone(DENVER).date()

    def test_gobert_two_plus_appears_and_sends_at_exact_price(self):
        original=self.player.copy(deep=True)
        edges,count=game_edges(self.player,self.payload,self.event,'fanduel',now=self.now)
        self.assertEqual(count,1)
        row=edges.iloc[0]
        self.assertEqual((row.Stat,row.Play,row['Book line'],row['Over odds']),('AST','Over',1.5,-142))
        self.assertGreater(row['Edge %'],5)
        self.assertTrue(pd.isna(row['Under odds']))
        pick=edge_pick(row,self.event,'FanDuel',self.day)
        pick,=clean_picks(self.day.isoformat(),[dict(pick,status='Confirmed')])
        self.assertIn(pick['quote_basis'],OVER_ONLY_QUOTE_BASES)
        rows,skipped=card_quotes([pick],Mock(return_value=self.payload),lambda:self.now)
        self.assertEqual(skipped,[])
        self.assertEqual((rows[0]['side'],rows[0]['line'],rows[0]['odds'],rows[0]['worst']),('Over',1.5,-142,-147))
        self.assertIsNone(edge_pick(row,self.event,'FanDuel',self.day,reverse=True))
        edges['Book line (Over)']='1.5 -142'
        rendered=table_payload(edges,['Player','Stat','Play','Edge %','Book line (Over)'],self.player,{},'MIN',self.event,'FanDuel',self.day)['rows'][0]
        self.assertEqual(rendered['labels'][-1],'1.5 -142 · 2+ assists')
        self.assertIn('No Under price',rendered['quoteDetail'])
        pd.testing.assert_frame_equal(self.player,original)

    def test_all_seven_stats_select_without_projection_and_never_invent_unders(self):
        self.assertEqual(set(FANDUEL_ALTERNATE_MARKETS.values()),{'PTS','REB','AST','3PM','STL','BLK','PRA'})
        for market,stat in FANDUEL_ALTERNATE_MARKETS.items():
            with self.subTest(stat=stat):
                self.market['key']=market
                q=player_quotes(self.payload,'Rudy Gobert','fanduel',now=self.now).set_index('Stat').loc[stat]
                self.assertEqual((q['Book line'],q['Over odds']),(1.5,-142))
                self.assertTrue(pd.isna(q['Under odds']))
                for mean in [.1,2.67,50.]:
                    compared=compare_with_book(pd.DataFrame([dict(Stat=stat,Projected=mean)]),pd.DataFrame([q.rename(stat)]).reset_index(names='Stat')).iloc[0]
                    self.assertEqual(compared['Book line'],1.5)
                    self.assertNotEqual(compared.Play,'Under')
                self.assertEqual(player_quotes(self.payload,'Rudy Gobert','betonlineag',now=self.now).set_index('Stat').loc[stat,'Market status'],'No posted line')

    def test_main_quotes_win_and_player_stat_aliases_stay_separate(self):
        main=dict(key='player_assists',last_update=self.now.isoformat(),outcomes=[
            dict(description='Rudy Gobert',name=side,point=2.5,price=price) for side,price in [('Over',140),('Under',-180)]])
        self.market['outcomes'] += [dict(description='Other Player',name='Over',point=5.5,price=105)]
        for markets in [[main,self.market],[self.market,main]]:
            self.payload['bookmakers'][0]['markets']=markets
            q=game_quotes(self.payload,['Rudy Gobert','Other Player'],'fanduel',self.now)
            gobert=q['rudy gobert'].set_index('Stat').loc['AST']
            self.assertEqual(gobert['Book line'],2.5)
            self.assertEqual(gobert['Book implied total'],implied_total(2.5,140,-180))
            self.assertEqual(q['other player'].set_index('Stat').loc['AST','Book line'],5.5)
        main['outcomes'].pop()
        self.assertEqual(player_quotes(self.payload,'Rudy Gobert','fanduel',now=self.now).set_index('Stat').loc['AST','Market status'],'Needs matching over/under prices')
        self.payload['bookmakers'][0]['markets']=[self.market]
        self.market['outcomes']=[dict(description='Herb Jones',name='Over',point=1.5,price=140)]
        self.assertEqual(player_quotes(self.payload,'Herbert Jones','fanduel',now=self.now).set_index('Stat').loc['AST','Over odds'],140)

    def test_stale_ambiguous_wrong_book_and_saved_quotes(self):
        def quote(now=None):
            return player_quotes(self.payload,'Rudy Gobert','fanduel',now=now or self.now).set_index('Stat').loc['AST']
        self.assertEqual(quote(self.now+timedelta(minutes=16))['Market status'],'Stale quote — comparison unavailable')
        self.assertEqual(quote(self.now-timedelta(minutes=2))['Market status'],'Stale quote — comparison unavailable')
        self.payload[SOURCE]=dict(saved_at=self.now.isoformat(),fallback=False,reused=True)
        self.assertEqual(quote(self.now+timedelta(minutes=20))['Market status'],SAVED)
        self.payload.pop(SOURCE)
        self.market['outcomes'].append(dict(self.market['outcomes'][0],price=-144))
        self.assertEqual(quote()['Market status'],'Ambiguous alternate prices')
        self.market['outcomes']=[dict(description='Rudy Gobert',name='Over',point=line,price=price) for line,price in [(1.5,-150),(2.5,150)]]
        self.assertEqual(quote()['Market status'],'Ambiguous alternate lines')

    def test_send_preserves_saved_rung_when_preferred_alternate_or_main_changes(self):
        edges,_=game_edges(self.player,self.payload,self.event,'fanduel',now=self.now)
        pick=dict(edge_pick(edges.iloc[0],self.event,'FanDuel',self.day),status='Confirmed')
        # The 4+ rung becomes closest to even; send still checks the saved 2+.
        self.market['outcomes'][1]['price']=110
        rows,skipped=card_quotes([pick],Mock(return_value=self.payload),lambda:self.now,review_changes=[])
        self.assertFalse(skipped)
        self.assertEqual((rows[0]['line'],rows[0]['odds']),(1.5,-142))
        main=dict(key='player_assists',last_update=self.now.isoformat(),outcomes=[
            dict(description='Rudy Gobert',name=side,point=3.5,price=price) for side,price in [('Over',110),('Under',-140)]])
        self.payload['bookmakers'][0]['markets'].append(main)
        rows,skipped=card_quotes([pick],Mock(return_value=self.payload),lambda:self.now,review_changes=[])
        self.assertFalse(skipped);self.assertEqual(rows[0]['line'],1.5)
        self.market['outcomes'][0]['price']=-148
        changes=[]
        rows,_=card_quotes([pick],Mock(return_value=self.payload),lambda:self.now,review_changes=changes)
        self.assertFalse(rows);self.assertEqual(changes[0]['kind'],'price')
        self.assertEqual(changes[0]['odds'],-148)
        self.market['outcomes'].pop(0)
        changes=[]
        rows,_=card_quotes([pick],Mock(return_value=self.payload),lambda:self.now,review_changes=changes)
        self.assertFalse(rows);self.assertEqual(changes[0]['kind'],'line')
        self.assertEqual(changes[0]['current_line'],3.5)
