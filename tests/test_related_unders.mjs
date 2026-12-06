import assert from 'node:assert/strict';
import test from 'node:test';
import {normalizeAltChoice,toggleAlternate} from '../play_storage.mjs';
import {savedAlternateLabel,isRelatedOption,selectedRelatedChoices,showExtraPlayOption} from '../todays_plays.mjs';
const p={side:'Under',stat:'PTS'};

test('checkbox choices persist multiple related stats and clear with No alt',()=>{
  let c=toggleAlternate('none','related:PR:20.5',true);
  c=toggleAlternate(c,'related:3PM:1.5',true);
  assert.deepEqual(c,['related:3PM:1.5','related:PR:20.5']);
  assert.equal(toggleAlternate(c,'related:PR:20.5',false),'related:3PM:1.5');
  assert.equal(toggleAlternate(c,'none',true),'none');
  assert.equal(savedAlternateLabel('related:PA:18.5',p),'Under 18.5 P+A — refresh price');
  for(const c of ['related:STL:4.5','related:PR:20.2','related:PR:-1']) assert.throws(()=>normalizeAltChoice(c));
  assert.equal(normalizeAltChoice('related:REB:9.5'),'related:REB:9.5');
  assert.equal(savedAlternateLabel('related:REB:9.5',{side:'Over',stat:'REB'}),'Over 9.5 Rebounds — refresh price');
});

test('related grouping preserves lower-priced same-stat and double-double selections',()=>{
  const options=[{value:'line:9.5',group:'related'},{value:'line:11.5',group:'alts'},
    {value:'dd',group:'related'},{value:'related:PTS:4.5',group:'related'}];
  assert.deepEqual(options.filter(isRelatedOption).map(o=>o.value),['line:9.5','dd','related:PTS:4.5']);
  assert.deepEqual(selectedRelatedChoices(['line:9.5','line:11.5','dd'],options),['line:9.5','dd']);
  assert.equal(normalizeAltChoice('related:PTS:4.5'),'related:PTS:4.5');
});

test('related odds filter excludes -200 and worse while retaining saved choices',()=>{
  for(const value of ['related:PTS:4.5','related:REB:9.5','line:9.5','dd']) {
    for(const odds of [-200,-300,-2000]) {
      const option={value,group:'related',odds};
      assert.equal(showExtraPlayOption(option,[]),false);
      assert.equal(showExtraPlayOption(option,[value]),true);
    }
    for(const odds of [-199,-164,-100,100,129])
      assert.equal(showExtraPlayOption({value,group:'related',odds},[]),true);
  }
  assert.equal(showExtraPlayOption({value:'line:11.5',group:'alts',odds:130},[]),true);
  assert.equal(showExtraPlayOption({value:'none'},[]),true);
  assert.equal(showExtraPlayOption({value:'related:PTS:4.5'},[]),true);
});
