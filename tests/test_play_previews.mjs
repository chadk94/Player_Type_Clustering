import {test} from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import render from '../play_previews.mjs';

test('only return the most recently requested game and refresh when projections change',()=>{
    const listeners={}, sent=[], views=[], parentElement={};
    const window={addEventListener:(key,fn)=>listeners[key]=fn,removeEventListener:key=>delete listeners[key]};
    const component=vm.runInNewContext('('+render.toString()+')',{window,crypto});
    const run=(revision,reply)=>component({data:{revision,reply},parentElement,setStateValue:(k,v)=>sent.push(v)});
    const hover=(event,book='FanDuel')=>listeners['nba-props:preview-game']({detail:{
        day:'2026-12-16',game:'NYK @ NOP',event,book,show:cards=>views.push(cards)}});
    const first=run('one');
    hover('a');hover('a');hover('b');
    assert.equal(sent.length,2);
    first();
    run('one',{nonce:sent[0].nonce,cards:{old:true}})();
    assert.equal(views.length,0);
    const stop=run('one',{nonce:sent[1].nonce,cards:{current:true}});
    hover('b');
    assert.equal(views.length,2);
    assert.ok(views.every(cards=>cards.current));
    hover('b','Propbuilder (BetOnline)');
    assert.equal(sent.length,3);
    stop();
    const cleanup=run('two');hover('b');
    assert.equal(sent.length,4);
    cleanup();
    assert.deepEqual(listeners,{});
});
