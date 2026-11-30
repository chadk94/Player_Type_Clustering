import assert from 'node:assert/strict';
import test from 'node:test';
import {normalizeAltChoice,toggleAlternate} from '../play_storage.mjs';
import {savedAlternateLabel} from '../todays_plays.mjs';
const p={side:'Under',stat:'PTS'};

test('checkbox choices persist multiple related stats and clear with No alt',()=>{
  let c=toggleAlternate('none','related:PR:20.5',true);
  c=toggleAlternate(c,'related:3PM:1.5',true);
  assert.deepEqual(c,['related:3PM:1.5','related:PR:20.5']);
  assert.equal(toggleAlternate(c,'related:PR:20.5',false),'related:3PM:1.5');
  assert.equal(toggleAlternate(c,'none',true),'none');
  assert.equal(savedAlternateLabel('related:PA:18.5',p),'Under 18.5 P+A — refresh price');
  for(const c of ['related:REB:4.5','related:PR:20.2','related:PR:-1']) assert.throws(()=>normalizeAltChoice(c));
});
