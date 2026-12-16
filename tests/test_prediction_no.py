from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import patch, Mock

from jae_card import send_card
import prediction_no as pm


class NoPriceTests(TestCase):
    def setUp(self):
        start = datetime.now(timezone.utc)+timedelta(days=1)
        self.p = dict(id='a'*64, event='b'*32, day=start.date().isoformat(), game='MIL @ NYK',
                      player_id=1, player='Sample Tëst Jr.', stat='PRA', side='Under', line=22.5,
                      start=start.isoformat(), status='Confirmed', book='FanDuel', odds=-125, alt_choice='none')
        self.key='KXNBAPRA-'+pm._event(self.p)[0]
        self.market=dict(event_ticker=self.key,status='active',market_type='binary',strike_type='greater',
            yes_sub_title='Sample Test Jr.: 25+',floor_strike=24.5,no_ask_dollars='0.6200',yes_bid_size_fp='20')
        self.slug=pm._event(self.p)[1]

    def test_validated_market_only(self):
        for changes in [dict(yes_bid_size_fp='0'),dict(no_ask_dollars=None),dict(status='closed'),
                        dict(floor_strike=25),dict(event_ticker='different'),dict(yes_sub_title='Sample Test: 25+')]:
            with patch.object(pm,'_request',return_value={'markets':[dict(self.market,**changes)]}):
                self.assertFalse(pm.quote_no([self.p]))
        with patch.object(pm,'_request',return_value={'markets':[self.market]}):
            q=pm.quote_no([self.p])[self.p['id']][0]
            self.assertEqual((q['n'],q['stat'],q['cents'],q['odds'],q['kind']),(25,'PRA',62,-163,'Nearby'))
            self.assertFalse(pm.quote_no([dict(self.p,side='Over')]))
            self.assertFalse(pm.quote_no([dict(self.p,no_refs=[{'stat':'PRA','n':20}])],sending=True))

    def test_poly_negative_token_and_lower_ask_on_equal_line(self):
        m=dict(question='Sample Test Jr.: Points O/U 9.5',sportsMarketType='points',line=9.5,
               active=True,acceptingOrders=True,outcomes='["No","Yes"]',clobTokenIds='["123","999"]',
               description='This market will resolve to "Yes" if Sample Test Jr. scores more than 9.5 points.')
        def fetch(url,**kw):
            if url==pm.BOOKS:
                self.assertEqual(kw['json'],[{'token_id':'123'}])
                return [dict(asset_id='123',asks=[dict(price='0.78',size=4),dict(price='0.42',size=2)])]
            if url==pm.KALSHI:
                return {'markets':[dict(self.market,event_ticker=self.key.replace('PRA','PTS'),
                                       floor_strike=9.5,yes_sub_title='Sample Test Jr.: 10+')]}
            return dict(slug=self.slug,markets=[m])
        with patch.object(pm,'_request',side_effect=fetch):
            p=dict(self.p,stat='PTS',line=9.5)
            q=pm.quote_no([p])[p['id']][0]
            self.assertEqual((q['n'],q['kind'],q['venue'],q['cents']),(10,'Exact','Polymarket',42))
            m['description']='Resolves Yes for fewer than 9.5.'
            self.assertEqual(pm.quote_no([p])[p['id']][0]['venue'],'Kalshi')

    def test_only_related_points_if_pra_missing(self):
        p=dict(self.p,shopping={'related':[dict(stat='PTS',line=10.5)]})
        with patch.object(pm,'_poly',return_value={}), patch.object(pm,'_kalshi',side_effect=lambda ticker:
                {('sample test jr',10):.46} if 'PTS' in ticker else {}):
            self.assertFalse(pm.quote_no([self.p]))
            q=pm.quote_no([p])[p['id']][0]
            self.assertEqual((q['kind'],q['stat'],q['n']),('Related','PTS',10))
            with patch.object(pm,'_kalshi',side_effect=TimeoutError):
                self.assertEqual(pm.quote_no([p]),{})

    def test_recover_nearby_asks_after_one_failed_market_lookup(self):
        p=dict(self.p,stat='AST',line=8.5)
        name='sample test jr'
        with patch.object(pm,'_poly',return_value={(name,'AST',9):'123'}), \
             patch.object(pm,'_books',return_value={'123':.99}), \
             patch.object(pm,'_kalshi',side_effect=[TimeoutError(),{(name,8):.47}]) as fetch:
            options=pm.quote_no([p])[p['id']]
            self.assertEqual(fetch.call_count,2)
            self.assertEqual([(o['n'],o['kind'],o['venue'],o['cents']) for o in options],
                             [(9,'Exact','Polymarket',99),(8,'Nearby','Kalshi',47)])

    def test_no_repeat_on_empty_market_or_when_sending_and_only_one_retry(self):
        p=dict(self.p,no_refs=[dict(stat='PRA',n=25)])
        for failure,sending,count in [(None,False,1),(TimeoutError,True,1),(TimeoutError,False,2)]:
            with patch.object(pm,'_poly',return_value={}), \
                 patch.object(pm,'_kalshi',return_value={},side_effect=failure) as fetch:
                self.assertEqual(pm.quote_no([p],sending=sending),{})
                self.assertEqual(fetch.call_count,count)

    def test_existing_quote_is_separate_from_alt_and_main(self):
        p=dict(self.p,no_refs=[dict(stat='PRA',n=25,start=self.p['start'])])
        request=Mock(side_effect=[dict(existing=[p['id']],noQuotes=True),dict(added=0,noSaved=1)])
        with patch.object(pm,'_request',return_value={'markets':[self.market]}):
            receipts=[]
            msg,skips,_,_=send_card(p['day'],[p],'test',request,no_receipts=receipts)
        self.assertEqual(receipts,[p['id']+':PRA:25'])
        self.assertFalse(skips)
        args=request.call_args.kwargs
        self.assertEqual(args['rows'],[])
        self.assertNotIn('alt_edits',args)
        self.assertEqual(args['no_quotes'][0]['n'],25)
        self.assertIn('1 NO quote',msg)

    def test_checkout_validates_selections_without_accepting_client_prices(self):
        from todays_plays import clean_picks, prop_id
        from zoneinfo import ZoneInfo
        day=datetime.fromisoformat(self.p['start']).astimezone(ZoneInfo('America/Denver')).date().isoformat()
        refs=[dict(stat=s,n=n,start=self.p['start'],cents=1) for s,n in [('PRA',20),('PRA',25),('PTS',15)]]
        p=dict(self.p,day=day,projected=20,edge=5,quoted=self.p['start'],no_refs=refs)
        p['id']=prop_id(p)
        cleaned=clean_picks(day,[p])[0]
        self.assertEqual([r['n'] for r in cleaned['no_refs']],[20,25,15])
        self.assertFalse(any('cents' in r for r in cleaned['no_refs']))
        for bad in [refs+refs[:1], [dict(refs[0],stat='AST')], [dict(refs[0],n=0)],
                    [dict(refs[0],start='2000-01-01T12:15:00Z')]]:
            with self.assertRaises(ValueError):
                clean_picks(day,[dict(p,no_refs=bad)])


    def test_multiple_milestones_and_no_replacement_when_one_disappears(self):
        name='sample test jr'
        p=dict(self.p,shopping={'related':[dict(stat='PTS',line=15.5)]})
        pra={(name,25):.62,(name,20):.37,(name,15):.16,(name,30):.82}
        pts={(name,15):.45,(name,20):.71,(name,10):.19}
        with patch.object(pm,'_poly',return_value={(name,'PTS',16):'123'}), \
             patch.object(pm,'_books',return_value={'123':.59}), \
             patch.object(pm,'_kalshi',side_effect=lambda k: pra if 'PRA' in k else pts):
            options=pm.quote_no([p])[p['id']]
            self.assertEqual([(q['stat'],q['n']) for q in options],
                             [('PRA',25),('PRA',20),('PTS',16),('PTS',15)])
            refs=[dict(stat=q['stat'],n=q['n'],start=p['start']) for q in options if q['n']!=16]
            del pra[name,25]
            pts[name,15]=.43
            request=Mock(side_effect=[dict(existing=[p['id']],noQuotes=True),dict(added=0,noSaved=2)])
            _,skips,_,_=send_card(p['day'],[dict(self.p,no_refs=refs)],'test',request)
            saved=request.call_args.kwargs['no_quotes']
            self.assertEqual([(q['stat'],q['n'],q['cents']) for q in saved],[('PRA',20,37),('PTS',15,43)])
            self.assertIn('NO 25+ PRA unavailable',skips[0])
            self.assertFalse(request.call_args.kwargs['rows'])
