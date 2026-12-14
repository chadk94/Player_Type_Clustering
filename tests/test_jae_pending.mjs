import test from 'node:test';
import assert from 'node:assert/strict';
import {expireJaeRequest} from '../todays_plays.mjs';
test('lost replies release controls without clearing picks or initiating a send',()=>{
 const ui={day:'2026-12-08',jaePending:'nonce',jaeType:'send',jaeStarted:1000,picks:[{id:'saved'}]};
 assert.equal(expireJaeRequest(ui,90000),false);
 assert.equal(expireJaeRequest(ui,91000),true);
 assert.equal(ui.jaePending,null);assert.equal(ui.picks[0].id,'saved');
 assert.match(ui.jaeFeedback.error,/check the sheet first/);
 assert.equal(expireJaeRequest(ui,200000),false);
});
test('alt timeout does not claim a send failed or discard selected alts',()=>{
 const ui={day:'2026-12-08',jaePending:'nonce',jaeType:'alternates',jaeStarted:1,altOptions:{a:['dd']}};
 assert.equal(expireJaeRequest(ui,90001),true);assert.match(ui.altFeedback.error,/Alt prices/);
 assert.deepEqual(ui.altOptions,{a:['dd']});assert.equal(ui.jaeFeedback,undefined);
});

import {deliveryGroups} from '../todays_plays.mjs';
import {saveConfidence,setPickStatus,recordDelivered,savedPlay,acknowledgeConfidence,
        acknowledgeAlternates,saveAlternate,allPicks} from '../play_storage.mjs';
test('checked is not delivered; only acknowledged rows collapse and edits reappear',()=>{
 const store={getItem(k){return this[k]??null;},setItem(k,v){this[k]=v;}};
 for(const id of ['one','two','three']) saveConfidence(store,{id,status:'Review'},5);
 for(const id of ['one','two']) setPickStatus(store,id,'Confirmed');
 const groups=()=>deliveryGroups(allPicks(store));
 const ids=rows=>rows.map(p=>p.id);
 assert.deepEqual(ids(groups().unsent),['one','two','three']);
 assert.deepEqual(ids(groups().ready),['one','two']);
 // A partial success must leave the second play ready and the third unchecked.
 recordDelivered(store,['one']);acknowledgeConfidence(store,{one:5});
 acknowledgeAlternates(store,{one:'none'});
 assert.deepEqual(ids(groups().sent),['one']);
 assert.deepEqual(ids(groups().ready),['two']);
 const before=savedPlay(store,'one');
 saveConfidence(store,before,15);
 assert.deepEqual(ids(groups().edits),['one']);
 assert.deepEqual(ids(groups().ready),['one','two']);
 acknowledgeConfidence(store,{one:5});
 assert.deepEqual(ids(groups().edits),['one']);
 acknowledgeConfidence(store,{one:15});
 saveAlternate(store,before,'dd');
 assert.deepEqual(ids(groups().edits),['one']);
 setPickStatus(store,'one','Review');
 assert.deepEqual(ids(groups().ready),['two']);
 acknowledgeAlternates(store,{one:'dd'});
 assert.deepEqual(ids(groups().sent),['one']);
 recordDelivered(store,['missing']);
 assert.equal(allPicks(store).length,3);
});
test('existing receipts and NO quote edits are distinguished from new plays',()=>{
 const p={id:'a',status:'Confirmed',confidence_edited:false};
 const a={a:{no_prices:[{stat:'PTS',n:15}]}};
 const k=new Set(['a:PTS:15']);
 assert.deepEqual(deliveryGroups([p],a).sent,[p]);
 assert.deepEqual(deliveryGroups([p],a,k).edits,[p]);
 assert.deepEqual(deliveryGroups([p],a,k).ready,[p]);
 assert.deepEqual(deliveryGroups([p],a,k,k).ready,[]);
 assert.deepEqual(deliveryGroups([p],a,k,k).sent,[p]);
 assert.equal(deliveryGroups([{id:'b',status:'Confirmed',confidence_edited:true}]).sent.length,0);
});
