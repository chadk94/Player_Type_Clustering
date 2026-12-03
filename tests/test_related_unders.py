from copy import deepcopy
from datetime import timedelta
from unittest import TestCase
from unittest.mock import Mock, patch

from tests import test_jae_card
from jae_card import (alternate_quotes, card_quotes, current_event, preview_alternates,
                      related_under_prices, shopping_prices, valid_alt_choice, send_card)


class RelatedUndersTests(TestCase):
    setUp = test_jae_card.JaeCardTests.setUp

    def add_related(self):
        for key, line, price in [('player_points_rebounds', 20.5, -115),
                                 ('player_points_assists', 18.5, -120),
                                 ('player_threes', 1.5, 130),
                                 ('player_points_rebounds_assists', 24.5, -110)]:
            self.event['bookmakers'][0]['markets'].append(dict(
                key=key, last_update=self.now.isoformat(), outcomes=[
                    dict(name='Under', description=self.pick['player'], point=line, price=price)]))

    def test_all_three_under_origins_offer_each_other_scoring_category(self):
        self.add_related()
        for stat, line in [('PTS', 14.5), ('3PM', 1.5), ('PRA', 24.5)]:
            p=dict(self.pick, stat=stat, line=line)
            data, skipped=preview_alternates([p], self.fetch)
            self.assertEqual(skipped, [])
            options=data[p['id']]['options']
            related={o['value'].split(':')[1] for o in options if o['value'].startswith('related:')}
            self.assertEqual(related, {'PTS','PR','PA','3PM','PRA'}-{stat})
            self.assertEqual(data[p['id']]['related_unavailable'], [])
            for option in options:
                self.assertEqual(valid_alt_choice(dict(p, alt_choice=option['value'])), option['value'])
        self.assertEqual(self.fetch.call_args.args[1], {'PTS','PR','PA','3PM','PRA'})
        self.assertEqual(self.fetch.call_args.args[2], {'PRA'})

    def test_each_category_needs_one_fresh_exact_quote_for_this_player(self):
        self.add_related()
        markets=self.event['bookmakers'][0]['markets']
        markets[1]['outcomes'].append(dict(markets[1]['outcomes'][0],price=-118))
        markets[2]['last_update']=(self.now-timedelta(minutes=16)).isoformat()
        markets[3]['outcomes'][0]['description']='Another Player'
        markets[4]['outcomes'].append(dict(markets[4]['outcomes'][0],point=25.5))
        data, _=preview_alternates([self.pick],self.fetch)
        self.assertEqual(data[self.pick['id']]['related_unavailable'], ['P+R','P+A','Threes','P+R+A'])
        self.assertFalse(data[self.pick['id']]['options'])

    def test_selected_related_line_is_not_replaced_if_it_moves(self):
        self.add_related()
        p=dict(self.pick,alt_choice=['related:PR:20.5','related:3PM:1.5'])
        original=deepcopy(p)
        rows,skipped=card_quotes([p],self.fetch,lambda:self.now)
        self.assertEqual(skipped, [])
        self.assertEqual(rows[0]['odds'],102)
        self.assertEqual(rows[0]['worst'], -103)
        self.assertEqual(rows[0]['stat'],'PTS')
        self.assertEqual(rows[0]['alt_choice'],['related:3PM:1.5','related:PR:20.5'])
        self.assertEqual(p,original)
        self.event['bookmakers'][0]['markets'][1]['outcomes'][0]['point']=21.5
        rows,skipped=alternate_quotes([p],self.fetch,lambda:self.now)
        self.assertEqual(rows,[])
        self.assertIn('no fresh FanDuel quote',skipped[0])

    def test_rebounds_and_assists_offer_related_plays_in_the_saved_direction(self):
        self.add_related()
        for side in ('Over', 'Under'):
            for market in self.event['bookmakers'][0]['markets']:
                for outcome in market['outcomes']:
                    outcome['name'] = side
                market['outcomes'] = [market['outcomes'][0]]
            for stat in ('REB', 'AST'):
                p = dict(self.pick, stat=stat, side=side, alt_choice='related:PRA:24.5')
                original = deepcopy(p)
                data, skipped = preview_alternates([p], self.fetch)
                self.assertEqual(skipped, [])
                option = next(o for o in data[p['id']]['options'] if o['value'] == p['alt_choice'])
                self.assertTrue(option['label'].startswith(side + ' 24.5 P+R+A'))
                self.assertEqual(valid_alt_choice(p), p['alt_choice'])
                rows, skipped = alternate_quotes([p], self.fetch, lambda: self.now)
                self.assertEqual(skipped, [])
                self.assertEqual(rows[0]['stat'], stat)
                self.assertEqual(rows[0]['odds'], original['odds'])
                self.assertEqual(p, original)
                self.assertTrue({'PTS', 'PR', 'PA', '3PM', 'PRA', stat} <= self.fetch.call_args.args[1])

    def test_other_stats_and_invalid_related_choices_are_rejected(self):
        self.add_related()
        for p in [dict(self.pick,stat='BLK'), dict(self.pick,stat='STL')]:
            data,_=preview_alternates([p],self.fetch)
            self.assertEqual(data[p['id']]['related_unavailable'],[])
            self.assertFalse(any(o['value'].startswith('related:') for o in data[p['id']]['options']))
            with self.assertRaises(ValueError): valid_alt_choice(dict(p,alt_choice='related:PA:18.5'))
        for choice in ['related:PTS:13.5','related:REB:4.5','related:PR:-1','related:PA:10.2']:
            with self.assertRaises(ValueError): valid_alt_choice(dict(self.pick,alt_choice=choice))

    def test_combination_market_requests_do_not_expand_projection_markets(self):
        from sportsbook_lines import MARKETS
        with patch('FanduelScrape.get_odds_api_key',return_value='test'),patch('jae_card.read_feed') as fetch:
            current_event('a'*32,{'PTS','PR','PA','3PM','PRA'},{'PTS'})
        requested=set(fetch.call_args.kwargs['markets'].split(','))
        self.assertTrue({'player_points_rebounds','player_points_assists','player_threes'}<=requested)
        self.assertNotIn('player_points_rebounds',MARKETS)
        self.assertNotIn('player_points_assists',MARKETS)

    def test_old_sheet_connection_cannot_silently_discard_related_choices(self):
        request=Mock(return_value=dict(existing=[],multipleAlternates=True))
        with self.assertRaisesRegex(ValueError,'related-unders update'):
            send_card(self.day,[dict(self.pick,alt_choice='related:PR:20.5')],'connection',request=request,fetch=self.fetch)
        self.assertEqual(request.call_count,1)

    def test_related_overs_use_over_quotes_and_require_updated_sheet(self):
        self.add_related()
        for market in self.event['bookmakers'][0]['markets']:
            market['outcomes'] += [dict(o,name='Over',price=-105) for o in list(market['outcomes']) if o['name']=='Under']
        p=dict(self.pick,side='Over',alt_choice='related:PRA:24.5')
        data,skipped=preview_alternates([p],self.fetch)
        self.assertEqual(skipped,[])
        option=next(o for o in data[p['id']]['options'] if o['value']=='related:PRA:24.5')
        self.assertEqual(option['label'],'Over 24.5 P+R+A · FD -105')
        self.assertEqual(valid_alt_choice(p),'related:PRA:24.5')
        request=Mock(return_value=dict(existing=[],multipleAlternates=True,relatedUnders=True))
        with self.assertRaisesRegex(ValueError,'related-plays update'):
            send_card(self.day,[p],'connection',request=request,fetch=self.fetch)
