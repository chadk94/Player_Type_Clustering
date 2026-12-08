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
