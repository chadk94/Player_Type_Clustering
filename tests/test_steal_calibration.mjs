import test from 'node:test';
import assert from 'node:assert/strict';
import render, {update} from '../steal_calibration.mjs';

test('newest pregame approvals persist across sessions without a current-day result', () => {
    const values = new Map();
    globalThis.localStorage = {
        setItem: (k,v)=>values.set(k,v), getItem:k=>values.get(k) ?? null,
        key:i=>[...values.keys()][i], get length(){return values.size;}
    };
    const game = '2026-12-27/ATL/HOU';
    const first = {captured:'2026-12-27T22:00Z',approved:['2026-12-27T21:00Z','2026-12-27T19:00Z']};
    const latest = {captured:'2026-12-27T23:00Z',approved:['2026-12-27T22:55Z','2026-12-27T19:00Z']};
    const data = {namespace:'test', day:'2026-12-27', snapshots:{[game]:first}};
    assert.equal(update(localStorage, data), '{}');
    update(localStorage,{...data,snapshots:{[game]:latest}});
    update(localStorage,{...data,snapshots:{[game]:{...first,captured:'2026-12-27T23:30Z'}}});
    const parentElement = {};
    const responses = [];
    const next = {namespace:'test',day:'2026-12-28',snapshots:{}};
    const read = () => render({data:next, parentElement, setStateValue:(_,v)=>responses.push(JSON.parse(v))});
    read();
    read();
    assert.deepEqual(responses,[{[game]:latest}]);
    assert.equal(update(localStorage,{...next,namespace:'next-season'}),'{}');
});
