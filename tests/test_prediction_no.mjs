import {test} from 'node:test';
import assert from 'node:assert/strict';
import {noLabel,withNoReferences} from '../todays_plays.mjs';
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
