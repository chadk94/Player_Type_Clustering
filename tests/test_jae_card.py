from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import Mock

from jae_card import QuoteReviewRequired, card_quotes, send_card, worst_price


class JaeCardTests(TestCase):
    def test_points_x_plus_wins_over_the_same_line_in_a_player_ladder(self):
        from jae_card import alternate_prices, next_over, shopping_prices

        def offer(player, line, odds, market, selection, side='Over'):
            return dict(name=side, description=player, point=line, price=odds,
                        link=f'https://sportsbook.fanduel.com/addToBetslip?marketId={market}&selectionId={selection}')

        player = self.pick['player']
        pick = dict(self.pick, side='Over', line=6.5)
        native_ten = offer(player, 9.5, 265, '42.10', '1001')
        ladder = [
            offer(player, 9.5, 300, '42.100', '2010'), offer(player, 10.5, 400, '42.100', '2011'),
            native_ten, offer('Other Player', 9.5, 125, '42.10', '1002'),
            offer(player, 14.5, 970, '42.15', '1001'),  # Only this player at 15+.
            offer(player, 14.5, 920, '42.100', '2015'),
            offer(player, 9.5, -325, '42.200', '3010', 'Under'),
        ]
        market = dict(key='player_points_alternate', last_update=self.now.isoformat(), outcomes=ladder)
        self.event['bookmakers'][0]['markets'].append(market)
        prices = alternate_prices(self.event, self.now)
        self.assertEqual(next_over(pick, prices), {'line':9.5, 'odds':265})
        self.assertEqual(shopping_prices(pick, prices)['offers'], [
            {'line':9.5,'odds':265}, {'line':10.5,'odds':400}, {'line':14.5,'odds':970}])
        self.assertEqual(prices['sample player','PTS','Under'][9.5], {-325})
        ladder.append(dict(native_ten, price=270))
        self.assertNotIn(9.5, [o['line'] for o in shopping_prices(pick, alternate_prices(self.event,self.now))['offers']])

    def test_request_source_market_links_for_points_alternates(self):
        from unittest.mock import patch
        from jae_card import current_event
        with patch('FanduelScrape.get_odds_api_key', return_value='test'), patch('jae_card.read_feed') as fetch:
            current_event('a'*32, {'PTS'}, {'PTS'})
        self.assertEqual(fetch.call_args.kwargs['includeLinks'], 'true')
        self.assertIn('player_points_alternate', fetch.call_args.kwargs['markets'].split(','))

    def test_rebound_x_plus_price_keeps_six_plus_instead_of_skipping_to_eight(self):
        from jae_card import alternate_prices, next_over, shopping_prices, current_event
        from unittest.mock import patch
        def offer(line, odds, market, selection):
            return dict(name='Over',description='Sidy Cissoko',point=line,price=odds,
                        link=f'https://sportsbook.fanduel.com/addToBetslip?marketId={market}&selectionId={selection}')
        # One runner across fixed milestone markets identifies Rebounds X+;
        # the ordinary ladder has a different runner at each threshold.
        six=offer(5.5,560,'42.6','milestone-runner')
        outcomes=[offer(3.5,140,'42.4','milestone-runner'),six,
                  offer(7.5,1700,'42.8','milestone-runner'),
                  offer(4.5,280,'42.ladder','ladder-5'),offer(5.5,550,'42.ladder','ladder-6')]
        market=dict(key='player_rebounds_alternate',last_update=self.now.isoformat(),outcomes=outcomes)
        self.event['bookmakers'][0]['markets'].append(market)
        pick=dict(self.pick,player='Sidy Cissoko',side='Over',stat='REB',line=3.5)
        prices=alternate_prices(self.event,self.now)
        self.assertEqual(next_over(pick,prices),dict(line=5.5,odds=560))
        self.assertIn(dict(line=5.5,odds=560),shopping_prices(pick,prices)['offers'])
        outcomes.append(dict(six,price=570))
        self.assertNotIn(5.5,[o['line'] for o in shopping_prices(pick,alternate_prices(self.event,self.now))['offers']])
        with patch('FanduelScrape.get_odds_api_key',return_value='test'), patch('jae_card.read_feed') as fetch:
            current_event('a'*32,{'REB'},{'REB'})
        self.assertEqual(fetch.call_args.kwargs['includeLinks'],'true')

    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.start = self.now + timedelta(days=1)
        from jae_card import DENVER
        self.day = self.start.astimezone(DENVER).date().isoformat()
        self.pick = dict(id='a'*64, event='a'*32, day=self.day, book='FanDuel', stat='PTS', side='Under',
                         game='OKC @ SAC', player_id=1, player='Sample Player', line=14.5, status='Confirmed',odds=102)
        self.market = dict(key='player_points',last_update=self.now.isoformat(),
                           outcomes=[dict(name=s,description=self.pick['player'],point=14.5,price=o)
                                     for s,o in [('Under',102),('Over',-115)]])
        self.event = dict(id='a'*32, home_team='Sacramento Kings', away_team='Oklahoma City Thunder',
                          commence_time=self.start.isoformat(),bookmakers=[dict(key='fanduel',markets=[self.market])])
        self.fetch = Mock(return_value=self.event)

    def test_assists_x_plus_resolves_the_missing_four_plus_rung(self):
        from unittest.mock import patch
        from jae_card import alternate_prices, shopping_prices, current_event
        def offer(line,price,market,selection):
            return dict(name='Over',description='Caleb Martin',point=line,price=price,
                link=f'https://sportsbook.fanduel.com/addToBetslip?marketId={market}&selectionId={selection}')
        outcomes=[offer(3.5,210,'42.ladder','ladder-4'),offer(4.5,470,'42.ladder','ladder-5'),
                  offer(3.5,215,'42.x4','caleb'),offer(5.5,1000,'42.x6','caleb')]
        self.event['bookmakers'][0]['markets']=[dict(key='player_assists_alternate',last_update=self.now.isoformat(),outcomes=outcomes)]
        p=dict(self.pick,player='Caleb Martin',stat='AST',side='Over',line=2.5)
        offers=shopping_prices(p,alternate_prices(self.event,self.now))['offers']
        self.assertEqual(offers,[{'line':3.5,'odds':215},{'line':4.5,'odds':470},{'line':5.5,'odds':1000}])
        outcomes.append(offer(3.5,220,'42.x4','caleb'))
        self.assertNotIn(3.5,[o['line'] for o in shopping_prices(p,alternate_prices(self.event,self.now))['offers']])
        with patch('FanduelScrape.get_odds_api_key',return_value='test'), patch('jae_card.read_feed') as feed:
            current_event('a'*32,{'AST'},{'AST'})
        self.assertEqual(feed.call_args.kwargs['includeLinks'],'true')

    def test_model_override_sends_selected_side_and_price_with_same_confidence_rules(self):
        p=dict(self.pick,side='Over',odds=-115,edge=-8.,model_override=True,model_side='Under',
               confidence_cents=10,alt_choice='none')
        rows,skipped=card_quotes([p],self.fetch,lambda:self.now,review_changes=[])
        self.assertFalse(skipped)
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]['side'],rows[0]['odds'],rows[0]['worst']),('Over',-115,-125))
        self.assertEqual(rows[0]['id'],p['id'])

    def test_multiple_alternates_validate_send_and_resend_without_new_main_rows(self):
        from jae_card import valid_alt_choice
        p=dict(self.pick,side='Over',line=14.5,alt_choice=['line:24.5','dd','line:19.5'],alt_edited=True)
        self.event['bookmakers'][0]['markets']=[
            dict(key='player_points_alternate',last_update=self.now.isoformat(),outcomes=[
                dict(name='Over',description=p['player'],point=l,price=o) for l,o in [(19.5,200),(24.5,500)]]),
            dict(key='player_double_double',last_update=self.now.isoformat(),outcomes=[dict(name='Yes',description=p['player'],price=700)])]
        expected=['dd','line:19.5','line:24.5']
        self.assertEqual(valid_alt_choice(p),expected)
        req=Mock(side_effect=[dict(existing=[p['id']],alternateEdits=True,multipleAlternates=True,altChoices={}),
            dict(added=0,altUpdated=1,altAccepted=[p['id']])])
        _,skipped,_,synced=send_card(self.day,[p],'test',req,self.fetch)
        self.assertFalse(skipped);self.assertEqual(synced,{p['id']:expected})
        self.assertEqual(req.call_args.kwargs['rows'],[])
        self.assertEqual(req.call_args.kwargs['alt_edits'][0]['alt_choice'],expected)
        req=Mock(return_value=dict(existing=[p['id']],alternateEdits=True,multipleAlternates=True,altChoices={p['id']:expected}))
        self.fetch.reset_mock()
        send_card(self.day,[p],'test',req,self.fetch)
        self.fetch.assert_not_called();req.assert_called_once()
        for bad in [[],['auto','dd'],['none','dd'],[None],['line:10.5','dd']]:
            with self.assertRaises(ValueError): valid_alt_choice(dict(p,alt_choice=bad))
        req=Mock(return_value=dict(existing=[p['id']],alternateEdits=True))
        with self.assertRaisesRegex(ValueError,'multiple-alternate update'):
            send_card(self.day,[p],'test',req,self.fetch)

    def test_five_cent_ticks_and_current_price(self):
        for quote, worst in [(-110,-115),(130,125),(105,100),(102,-103),(100,-105),(-100,-105)]:
            self.assertEqual(worst_price(quote),worst)
        rows, skipped = card_quotes([self.pick],self.fetch,lambda:self.now)
        self.assertFalse(skipped)
        row, = rows
        self.assertEqual((row['odds'],row['worst'],row['line'],row['start'],row['sent']),
                         (102,-103,14.5,self.start.isoformat(),self.now.isoformat()))
        self.assertAlmostEqual(row['breakeven'],103/203)

    def test_verified_aliases_reach_primary_and_alternate_quotes_with_saved_identity(self):
        for book_name,model_name in [('Herb Jones','Herbert Jones'),('Paul Reed Jr','Paul Reed'),
                                     ('Derrick Jones','Derrick Jones Jr.')]:
            with self.subTest(player=model_name):
                pick=dict(self.pick,player=model_name,side='Over',stat='3PM',line=1.5)
                self.market.update(key='player_threes',outcomes=[
                    dict(name=side,description=book_name,point=1.5,price=price)
                    for side,price in [('Over',144),('Under',-192)]])
                alternate=dict(key='player_threes_alternate',last_update=self.now.isoformat(),outcomes=[
                    dict(name='Over',description=book_name,point=2.5,price=350)])
                self.event['bookmakers'][0]['markets']=[self.market,alternate]
                rows,skipped=card_quotes([pick],self.fetch,lambda:self.now)
                self.assertEqual(skipped,[])
                row,=rows
                self.assertEqual(row['player'],model_name)
                self.assertEqual(row['id'],pick['id'])
                self.assertEqual((row['odds'],row['worst']),(144,139))
                self.assertEqual(row['alt'],dict(line=2.5,odds=350))
                self.assertEqual(row['shopping']['offers'],[dict(line=2.5,odds=350)])

    def test_new_only_and_retry(self):
        calls=[]
        written={}
        def request(connection,action,day,ids=(),rows=()):
            calls.append(action)
            if action=='check': return dict(existing=[pid for pid in ids if pid in written])
            for r in rows: written.setdefault(r['id'],r)
            return dict(added=len(rows))
        picks=[self.pick,dict(self.pick,id='b'*64,status='Review')]
        self.assertIn('1 added',send_card(self.day,picks,'test',request,self.fetch)[0])
        self.assertIn('1 already sent',send_card(self.day,picks,'test',request,self.fetch)[0])
        self.assertEqual(calls,['check','append','check'])
        self.fetch.assert_called_once()
        self.assertEqual(list(written),[self.pick['id']])

    def test_changed_prices_pause_the_entire_send_until_reviewed(self):
        # Both worse and better prices need review; unchanged plays and existing
        # confidence edits must not leak through while the batch is paused.
        for saved, current in [(-128,-154),(-136,-170),(-150,120)]:
            with self.subTest(saved=saved,current=current):
                self.market['outcomes'][0]['price']=current
                p=dict(self.pick,odds=saved)
                stable=dict(p,id='b'*64,player='Other Player',odds=102)
                existing=dict(p,id='c'*64,confidence_cents=10,confidence_edited=True)
                self.market['outcomes']=[o for o in self.market['outcomes'] if o['description']==p['player']]
                self.market['outcomes'] += [dict(o,description=stable['player'],price=102 if o['name']=='Under' else -115)
                                           for o in self.market['outcomes'][:2]]
                req=Mock(return_value=dict(existing=[existing['id']],confidenceEdits=True))
                with self.assertRaises(QuoteReviewRequired) as caught:
                    send_card(self.day,[p,stable,existing],'test',req,self.fetch)
                req.assert_called_once()
                change,=caught.exception.changes
                self.assertEqual((change['kind'],change['saved_odds'],change['odds']),('price',saved,current))
                self.assertEqual(change['worst'],worst_price(current))
                accepted=dict(p,send_quote={'odds':current,'quoted':self.now.isoformat()})
                req=Mock(side_effect=[dict(existing=[]),dict(added=1)])
                send_card(self.day,[accepted],'test',req,self.fetch)
                self.assertEqual(req.call_args.kwargs['rows'][0]['odds'],current)
                self.assertEqual(accepted['odds'],saved)
                # Another five-cent move from the accepted quote needs review.
                self.market['outcomes'][0]['price']=current-5
                req=Mock(return_value=dict(existing=[]))
                with self.assertRaises(QuoteReviewRequired):
                    send_card(self.day,[accepted],'test',req,self.fetch)
                req.assert_called_once()

    def test_price_review_threshold_and_even_money_crossings(self):
        from jae_card import price_move_cents
        for saved,current,distance in [(-110,-112,2),(-110,-114,4),(-110,-115,5),
                                        (-110,-105,5),(130,126,4),(130,125,5),
                                        (102,-102,4),(102,-103,5),(-100,100,0)]:
            with self.subTest(saved=saved,current=current):
                self.assertEqual(price_move_cents(saved,current),distance)
                self.market['outcomes'][0]['price']=current
                p=dict(self.pick,odds=saved)
                req=Mock(side_effect=[dict(existing=[]),dict(added=1)])
                if distance>=5:
                    with self.assertRaises(QuoteReviewRequired):
                        send_card(self.day,[p],'test',req,self.fetch)
                    req.assert_called_once()
                else:
                    send_card(self.day,[p],'test',req,self.fetch)
                    row,=req.call_args.kwargs['rows']
                    self.assertEqual((row['odds'],row['worst']),(current,worst_price(current)))
                    self.assertEqual(p['odds'],saved)

    def test_small_moves_use_reviewed_anchor_without_creeping_tolerance(self):
        p=dict(self.pick,odds=-110,send_quote={'odds':-120,'quoted':self.now.isoformat()})
        for current in (-122,-124,-125):
            self.market['outcomes'][0]['price']=current
            req=Mock(side_effect=[dict(existing=[]),dict(added=1)])
            if current == -125:
                with self.assertRaises(QuoteReviewRequired):
                    send_card(self.day,[p],'test',req,self.fetch)
            else:
                send_card(self.day,[p],'test',req,self.fetch)
            self.assertEqual(p['send_quote']['odds'],-120)

    def test_moved_line_is_reported_and_never_sent_as_the_saved_bet(self):
        for o in self.market['outcomes']: o['point']=15.5
        req=Mock(return_value=dict(existing=[]))
        with self.assertRaises(QuoteReviewRequired) as caught:
            send_card(self.day,[self.pick],'test',req,self.fetch)
        change,=caught.exception.changes
        self.assertEqual((change['kind'],change['line'],change['current_line']),('line',14.5,15.5))
        req.assert_called_once()

    def test_cross_book_review_targets_the_original_browser_pick(self):
        from play_identity import prop_id
        p=dict(self.pick,book='DraftKings',odds=-130)
        p['id']=prop_id(p)
        req=Mock(return_value=dict(existing=[]))
        with self.assertRaises(QuoteReviewRequired) as caught:
            send_card(self.day,[p],'test',req,self.fetch)
        self.assertEqual(caught.exception.changes[0]['id'],p['id'])

    def test_pb_only_line_uses_pb_price_and_keeps_its_identity(self):
        from jae_card import PB_BOOK
        from play_identity import prop_id
        pick = dict(self.pick, book=PB_BOOK, alt_choice='none', confidence_cents=10)
        pick['id'] = prop_id(pick)
        self.event['bookmakers'][0]['key'] = 'betonlineag'
        req = Mock(side_effect=[dict(existing=[], sourceBooks=True), dict(added=1)])
        message, skipped, synced, _ = send_card(self.day, [pick], 'test', req, self.fetch)
        self.assertFalse(skipped)
        row, = req.call_args.kwargs['rows']
        self.assertEqual((row['id'], row['book'], row['odds'], row['worst']),
                         (pick['id'], PB_BOOK, 102, -108))
        self.assertIn(pick['id'], synced)
        self.assertEqual(self.fetch.call_count, 1)
        self.fetch.assert_called_with(pick['event'], {'PTS'}, set())

    def test_pb_missing_price_never_substitutes_fanduel(self):
        from jae_card import PB_BOOK
        pick = dict(self.pick, book=PB_BOOK, alt_choice='none')
        req = Mock(return_value=dict(existing=[], sourceBooks=True))
        _, skipped, synced, _ = send_card(self.day, [pick], 'test', req, self.fetch)
        self.assertTrue(skipped)
        self.assertFalse(synced)
        req.assert_called_once()

    def test_source_specific_fetch_and_parallel_games(self):
        from jae_card import prepared_events, current_event, PB_BOOK
        from unittest.mock import patch
        from threading import Barrier
        import copy
        other = dict(self.pick, event='b'*32, book=PB_BOOK, alt_choice='none')
        picks = [dict(self.pick, alt_choice='none'), other]
        barrier = Barrier(2)
        def independent(event, stats, alts):
            barrier.wait(timeout=2)  # A serial implementation cannot finish this.
            return event
        result = prepared_events(picks, independent)
        self.assertEqual(set(result.values()), {'a'*32, 'b'*32})
        with patch('FanduelScrape.get_odds_api_key', return_value='test'), patch('jae_card.read_feed') as feed:
            prepared_events([other], current_event)
        self.assertEqual(feed.call_args.kwargs['bookmakers'], 'betonlineag')
        self.assertEqual(feed.call_args.kwargs['markets'], 'player_points')

    def test_confidence_sets_play_to_from_the_fresh_side_price(self):
        for cents, limit in [(5,-115),(10,-120),(15,-125)]:
            self.assertEqual(worst_price(-110,cents),limit)
            row, = card_quotes([dict(self.pick,confidence_cents=cents)],self.fetch,lambda:self.now)[0]
            self.assertEqual(row['odds'],102)
            self.assertEqual(row['worst'],-(98+cents))
            self.assertAlmostEqual(row['breakeven'],(98+cents)/(198+cents))
        with self.assertRaises(ValueError):
            worst_price(-110,7)

    def test_stale_moved_or_started_held_for_review(self):
        for pick in [dict(self.pick,line=15.5),dict(self.pick,day='2020-01-01')]:
            rows, skipped=card_quotes([pick],self.fetch,lambda:self.now)
            self.assertEqual((len(rows),len(skipped)),(0,1))
        self.market['last_update']=(self.now-timedelta(minutes=16)).isoformat()
        self.assertFalse(card_quotes([self.pick],self.fetch,lambda:self.now)[0])
        self.event['commence_time']=self.now.isoformat()
        self.assertFalse(card_quotes([self.pick],self.fetch,lambda:self.now)[0])

    def test_exact_threes_alt_uses_one_sided_fresh_fanduel_market(self):
        pick = dict(self.pick,stat='3PM',side='Over',line=1.5,book='DraftKings')
        self.market['key'] = 'player_threes'
        for outcome in self.market['outcomes']:
            outcome['point'] = 1.5
        alt = dict(key='player_threes_alternate', last_update=self.now.isoformat(),
                   outcomes=[dict(name='Over',description=pick['player'],point=line,price=odds)
                             for line,odds in [(1.5,-115),(2.5,400),(3.5,1000)]])
        self.event['bookmakers'][0]['markets'].append(alt)
        self.event['bookmakers'].append(dict(key='draftkings',markets=[dict(alt,outcomes=[
            dict(name='Over',description=pick['player'],point=2.5,price=550)])]))
        def row():
            rows, skipped=card_quotes([pick],self.fetch,lambda:self.now)
            self.assertFalse(skipped)
            return rows[0]
        self.assertEqual((row()['book'],row()['odds'],row()['alt']),('FanDuel',-115,{'line':2.5,'odds':400}))
        alt['outcomes'].append(dict(alt['outcomes'][1],price=420))
        self.assertIsNone(row()['alt']['odds'])
        alt['outcomes'] = [alt['outcomes'][2]]
        self.assertEqual(row()['alt'],{'line':2.5,'odds':None})
        alt['last_update']=(self.now-timedelta(minutes=16)).isoformat()
        self.assertIsNone(row()['alt']['odds'])
        from jae_card import next_over
        self.assertEqual(next_over(dict(pick,stat='PTS',line=14.5),
                         {('sample player','PTS','Over'):{19.5:{180},24.5:{400}}}),{'line':19.5,'odds':180})

    def test_cross_book_saves_use_one_fanduel_id_and_recognize_legacy_rows(self):
        from play_identity import prop_id
        original=dict(self.pick,book='DraftKings')
        original['id']=prop_id(original)
        fd=dict(original,book='FanDuel')
        fd['id']=prop_id(fd)
        req=Mock(side_effect=[dict(existing=[]),dict(added=1)])
        sent,_,_,_=send_card(self.day,[dict(original,confidence_cents=10),dict(fd,confidence_cents=15)],'test',req,self.fetch)
        self.assertIn('1 added',sent)
        frozen,=req.call_args.kwargs['rows']
        self.assertEqual((frozen['id'],frozen['book']),(fd['id'],'FanDuel'))
        self.assertEqual(frozen['worst'],-108)
        self.fetch.reset_mock()
        req=Mock(return_value=dict(existing=[original['id']]))
        self.assertIn('1 already sent',send_card(self.day,[fd],'test',req,self.fetch)[0])
        self.fetch.assert_not_called()

    def test_resending_an_edit_targets_original_row_without_requoting(self):
        req=Mock(side_effect=[dict(existing=[self.pick['id']],confidenceEdits=True),dict(added=0,updated=1)])
        p=dict(self.pick,confidence_cents=15,confidence_edited=True)
        message,skipped,synced,_=send_card(self.day,[p],'test',req,self.fetch)
        self.assertEqual(req.call_args.kwargs,dict(rows=[],edits=[dict(id=p['id'],cents=15)]))
        self.assertEqual((skipped,synced),([],{p['id']:15}))
        self.assertIn('1 updated',message)
        self.fetch.assert_not_called()

    def test_common_points_and_rebound_alt_milestones(self):
        from jae_card import next_over
        for stat, line, ladder, expected in [
            ('PTS', 6.5, {7.5:{120},9.5:{180}}, 9.5),
            ('REB', 3.5, {4.5:{120},5.5:{180}}, 5.5),
            ('REB', 3.5, {4.5:{120},5.5:{150,180}}, 4.5),
        ]:
            result = next_over(dict(self.pick,stat=stat,side='Over',line=line),{('sample player',stat,'Over'):ladder})
            self.assertEqual(result,{'line':expected,'odds':next(iter(ladder[expected]))})

    def test_alternate_edit_requotes_only_the_alt_and_retry_does_not_duplicate(self):
        from jae_card import preview_alternates
        p=dict(self.pick,side='Over',line=14.5,alt_choice='dd',alt_edited=True)
        # The original main line is no longer in the feed. Its sent price must survive.
        self.event['bookmakers'][0]['markets']=[dict(key='player_double_double',last_update=self.now.isoformat(),outcomes=[
            dict(name='Yes',description=p['player'],price=275)])]
        req=Mock(side_effect=[dict(existing=[p['id']],alternateEdits=True,altChoices={}),
            dict(added=0,updated=0,altUpdated=1,altAccepted=[p['id']])])
        message,skipped,_,synced=send_card(self.day,[p],'test',req,self.fetch)
        self.assertFalse(skipped)
        edit,=req.call_args.kwargs['alt_edits']
        self.assertEqual(edit['shopping']['double'],275)
        self.assertEqual(edit['alt_choice'],'dd')
        self.assertEqual(req.call_args.kwargs['rows'],[])
        self.assertEqual(synced,{p['id']:'dd'})
        self.assertIn('1 alternate(s) updated',message)
        options,_=preview_alternates([p],self.fetch)
        self.assertIn({'value':'dd','odds':275,'group':'alts','label':'Double-double · FD +275'},options[p['id']]['options'])
        self.fetch.reset_mock()
        req=Mock(return_value=dict(existing=[p['id']],alternateEdits=True,altChoices={p['id']:'dd'}))
        self.assertEqual(send_card(self.day,[p],'test',req,self.fetch)[3],{p['id']:'dd'})
        self.fetch.assert_not_called();req.assert_called_once()

    def test_missing_requested_alt_does_not_replace_existing_card(self):
        p=dict(self.pick,side='Over',alt_choice='dd',alt_edited=True)
        req=Mock(return_value=dict(existing=[p['id']],alternateEdits=True,altChoices={}))
        _,skipped,_,synced=send_card(self.day,[p],'test',req,self.fetch)
        self.assertIn('selected alternate',skipped[0]);self.assertFalse(synced)
        req.assert_called_once()
        rows,skipped=card_quotes([p],self.fetch,lambda:self.now)
        self.assertFalse(rows);self.assertIn('play not sent',skipped[0])

    def test_double_double_for_other_over_props_previews_and_updates_only_the_alt(self):
        from unittest.mock import patch
        from jae_card import current_event, preview_alternates, valid_alt_choice
        for stat in ('PRA', 'BLK', 'AST', '3PM', 'STL', 'TOV'):
            with self.subTest(stat=stat):
                p = dict(self.pick, stat=stat, side='Over', alt_choice='dd', alt_edited=True)
                with patch('FanduelScrape.get_odds_api_key', return_value='test'), patch('jae_card.read_feed') as feed:
                    current_event(p['event'], {stat}, {stat})
                self.assertIn('player_double_double', feed.call_args.kwargs['markets'].split(','))
                self.event['bookmakers'][0]['markets'] = [dict(
                    key='player_double_double', last_update=self.now.isoformat(), outcomes=[
                        dict(name='Yes', description=p['player'], price=275)])]
                options, skipped = preview_alternates([p], self.fetch)
                self.assertFalse(skipped)
                self.assertEqual(options[p['id']]['options'], [{'value':'dd', 'odds':275, 'group':'alts', 'label':'Double-double · FD +275'}])
                req = Mock(side_effect=[dict(existing=[p['id']], alternateEdits=True, altChoices={}),
                    dict(added=0, altUpdated=1, altAccepted=[p['id']])])
                _, skipped, _, synced = send_card(self.day, [p], 'test', req, self.fetch)
                self.assertFalse(skipped)
                self.assertEqual(synced, {p['id']:'dd'})
                self.assertEqual(req.call_args.kwargs['rows'], [])
                edit, = req.call_args.kwargs['alt_edits']
                self.assertEqual((edit['stat'], edit['shopping']['double']), (stat, 275))
                with self.assertRaises(ValueError):
                    valid_alt_choice(dict(p, side='Under'))
                self.event['bookmakers'][0]['markets'][0]['last_update'] = (self.now - timedelta(minutes=16)).isoformat()
                req = Mock(return_value=dict(existing=[p['id']], alternateEdits=True, altChoices={}))
                _, skipped, _, synced = send_card(self.day, [p], 'test', req, self.fetch)
                self.assertIn('selected alternate has no fresh', skipped[0])
                self.assertFalse(synced)
                req.assert_called_once()

    def test_unders_only_use_fresh_same_side_fd_alternates(self):
        from jae_card import alternate_prices, shopping_prices
        p = dict(self.pick, line=10.5)
        market = dict(key='player_points_alternate', last_update=self.now.isoformat(), outcomes=[
            dict(name=s, description=p['player'], point=9.5, price=o) for s,o in [('Over',-150),('Under',125)]])
        self.event['bookmakers'][0]['markets'].append(market)
        get = lambda: shopping_prices(p,alternate_prices(self.event,self.now))
        self.assertEqual(get()['offers'],[{'line':9.5, 'odds':125}])
        market['last_update'] = (self.now - timedelta(minutes=16)).isoformat()
        self.assertEqual(get()['offers'],[])

class SheetRequestReliabilityTests(TestCase):
    def test_only_explicit_prewrite_busy_reply_is_retried(self):
        from unittest.mock import patch
        from jae_card import sheet_request
        connection='https://script.google.com/macros/s/'+'x'*40+'/exec#'+'a'*64
        response=Mock(status_code=200)
        response.json.side_effect=[dict(ok=False,code='TRACKER_BUSY',retryable=True),dict(ok=True,existing=[])]
        with patch('requests.post',return_value=response) as post,patch('time.sleep') as sleep:
            self.assertTrue(sheet_request(connection,'check','2026-11-29')['ok'])
        self.assertEqual(post.call_count,2)
        self.assertEqual(post.call_args_list[0],post.call_args_list[1])
        sleep.assert_called_once_with(1)

    def test_persistent_busy_is_bounded_and_specific(self):
        from unittest.mock import patch
        from jae_card import sheet_request
        connection='https://script.google.com/macros/s/'+'x'*40+'/exec#'+'a'*64
        response=Mock(status_code=200)
        response.json.return_value=dict(ok=False,code='TRACKER_BUSY',retryable=True)
        with patch('requests.post',return_value=response) as post,patch('time.sleep'):
            with self.assertRaisesRegex(ValueError,'busy refreshing'):
                sheet_request(connection,'append','2026-11-29')
        self.assertEqual(post.call_count,3)

    def test_ambiguous_failure_or_validation_error_is_never_replayed(self):
        from unittest.mock import patch
        import requests
        from jae_card import sheet_request
        connection='https://script.google.com/macros/s/'+'x'*40+'/exec#'+'a'*64
        with patch('requests.post',side_effect=requests.Timeout) as post:
            with self.assertRaisesRegex(ValueError,'did not confirm delivery'):
                sheet_request(connection,'append','2026-11-29')
        self.assertEqual(post.call_count,1)
        response=Mock(status_code=200)
        response.json.return_value=dict(ok=False,code='ALT_IDENTITY',detail='do not display private diagnostics')
        with patch('requests.post',return_value=response) as post:
            with self.assertRaisesRegex(ValueError,'does not match its saved player'):
                sheet_request(connection,'append','2026-11-29')
        self.assertEqual(post.call_count,1)
