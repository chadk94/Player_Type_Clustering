import {test} from 'node:test';
import assert from 'node:assert/strict';
import {loadPreviewGames,previewGames} from '../play_storage.mjs';

test('load each applicable matchup once, without any pick or watch details',()=>{
    const day='2026-12-16', game={event:'a',day,game:'NYK @ NOP',book:'FanDuel'};
    const other={...game,book:'Propbuilder (BetOnline)'};
    const picks=[{...game,player:'Guard',line:10,condition:'Available'},game,
                 {...game,day:'2026-12-17'},other];
    assert.deepEqual(previewGames(picks,day),[game,other]);
    const ui={}, calls=[];
    const run=(previews)=>loadPreviewGames(ui,{previews},(...args)=>calls.push(args),picks,day);
    run(null);run([]);run([]);run([{...other,cards:{}},{...game,cards:{}}]);
    assert.deepEqual(calls,[['matchups',[game,other]]]);
    run([]);
    assert.equal(calls.length,2);
    assert.equal(previewGames(Array.from({length:400},(_,i)=>({...game,event:String(i)}))).length,32);
});
