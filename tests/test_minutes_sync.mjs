import test from 'node:test';
import assert from 'node:assert/strict';
import render from '../minutes_sync.mjs';

test('missed connection responses retry once per request and stop on acknowledgement', () => {
    globalThis.window = new EventTarget();
    globalThis.document = {createElement: () => ({style: {}, append() {}, setAttribute() {}})};
    let value = 'saved';
    globalThis.localStorage = {getItem: () => value};
    const host = {replaceChildren() {}, append() {}};
    const replies = [];
    const show = attempt => render({
        data: {restore_attempt: attempt}, parentElement: host,
        setStateValue: (_, reply) => replies.push(reply.connection),
    });
    show(0);
    show(0);
    assert.deepEqual(replies, ['saved']);
    show(1); // first reply was lost
    show(1);
    value = 'changed';
    show(2);
    show(0); // acknowledged
    show(0);
    window.dispatchEvent(new Event('focus'));
    assert.deepEqual(replies, ['saved', 'saved', 'changed']);
    value = null;
    window.dispatchEvent(new Event('focus'));
    assert.equal(replies.at(-1), null);
    host.connectionCleanup();
});
