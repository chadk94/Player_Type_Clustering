import {test} from 'node:test';
import assert from 'node:assert/strict';
import {noLabel,relatedNoQuotes,withNoReferences} from '../todays_plays.mjs';
test('quote choices opt in by milestone and never send cached prices',()=>{
    const p={id:'player',side:'Under',stat:'PRA',alt_choice:'none'};
    const quotes=[{stat:'PRA',n:25},{stat:'PRA',n:20},{stat:'PTS',n:15}].map(
        q=>({...q,kind:q.stat==='PTS'?'Related':'Nearby',cents:37,odds:170,venue:'Kalshi',start:'start'}));
    assert.equal(withNoReferences(p,quotes,new Set()),p);
    assert.match(noLabel(quotes[1]),/NO 20\+ PRA \(U19.5\).*37¢/);
    assert.match(noLabel(quotes[2]),/NO 15\+ PTS \(U14.5\)/);
    const ids=new Set(['player:PTS:15','player:PRA:20']);
    assert.deepEqual(withNoReferences(p,quotes,ids),{...p,no_refs:[
        {n:20,stat:'PRA',start:'start'},{n:15,stat:'PTS',start:'start'}]});
    assert.deepEqual(withNoReferences(p,[quotes[0]],ids),p);
    assert.equal(withNoReferences({...p,side:'Over'},quotes,ids).no_refs,undefined);
});

test('Related Plays puts exact NO quotes first for current unders without mixing them into bet choices',()=>{
    const p={id:'reb',side:'Under',stat:'REB',alt_choice:['related:PTS:20.5']};
    const exact={kind:'Exact',stat:'REB',n:4,venue:'Kalshi',cents:57,odds:-133,start:'start'};
    const nearby={...exact,kind:'Nearby',n:2,venue:'Polymarket',cents:18,odds:456};
    const points={...exact,kind:'Related',stat:'PTS',n:15};
    const quotes=Object.freeze([points,nearby,exact]);
    assert.deepEqual(relatedNoQuotes(p,true,quotes),[exact,nearby,points]);
    assert.equal(noLabel(exact),'NO 4+ REB (U3.5) · Kalshi 57¢ (-133)');
    assert.deepEqual(relatedNoQuotes(p,false,quotes),[]);
    assert.deepEqual(relatedNoQuotes({...p,side:'Over'},true,quotes),[]);
    assert.deepEqual(relatedNoQuotes(p,true,undefined),[]);
    const sent=withNoReferences(p,quotes,new Set(['reb:REB:4']));
    assert.deepEqual(sent.no_refs,[{n:4,stat:'REB',start:'start'}]);
    assert.deepEqual(sent.alt_choice,['related:PTS:20.5']);
});
