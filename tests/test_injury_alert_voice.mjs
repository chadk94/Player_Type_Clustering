import assert from 'node:assert/strict';
import {test} from 'node:test';
import render from '../injury_alert_voice.mjs';

function fixture(t) {
    const spoken = [], audio = [];
    const clock = t.mock.timers;
    clock.enable({apis: ['Date', 'setTimeout']});
    const synth = {
        cancellations: 0,
        speak(line) { spoken.push(line); line.onstart(); },
        cancel() { this.cancellations++; },
    };
    globalThis.window = Object.assign(new EventTarget(), {
        speechSynthesis: synth,
        SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
        Audio: class {
            constructor(src) { this.src = src; }
            async play() { audio.push(this); this.onplaying(); }
            pause() { this.paused = true; }
        },
    });
    const preview = {parentElement: {}, dataset: {clip: 'test clip'}}, mute = {}, status = {};
    const elements = {'.preview': preview, '.mute': mute, '[role=status]': status};
    const update = (report = null, messages = [], games = ['a', 'b'], clips = []) =>
        render({parentElement: {querySelector: key => elements[key]}, data: {games, report, messages, clips}});
    function finish(line) {
        clock.tick(2000);
        if (line.onended) line.onended();
        else line.onend();
    }
    return {spoken, audio, synth, preview, mute, status, update, finish, clock};
}

test('new reports speak automatically, once each, across fragment remounts', t => {
    const {spoken, status, update, finish} = fixture(t);
    const cle = 'Cleveland Cavaliers. First is now out.';
    const nyk = 'New York Knicks. Second is now off the injury report.';
    update();
    assert.equal(status.textContent, 'Voice on');
    assert.equal(spoken.length, 0);
    update('new', [cle, nyk])();
    update('new', [cle, nyk]);
    assert.equal(spoken.length, 1);
    finish(spoken[0]);
    finish(spoken[1]);
    update('new', [cle, nyk]);
    assert.deepEqual(spoken.map(s => s.text), [cle, nyk]);
    assert.equal(status.textContent, 'Voice on');
});

test('watch decisions queue behind injury announcements and respect mute', t => {
    const {spoken, update, mute, finish} = fixture(t);
    update('initial', ['Injury alert']);
    window.nbaInjuryVoiceV2.watchAlert('Watch cleared');
    assert.equal(spoken.length,1);
    finish(spoken[0]);
    assert.equal(spoken[1].text,'Watch cleared');
    finish(spoken[1]);
    mute.onclick();
    window.nbaInjuryVoiceV2.watchAlert('New report');
    assert.equal(spoken.length,2);
});

test('changes since approval speak even on the first render', t => {
    const {spoken, update} = fixture(t);
    update('initial', ['First']);
    assert.equal(spoken[0].text, 'First');
});

test('changing scope or muting stops speech and discards muted updates', t => {
    const {spoken, synth, preview, mute, update, finish} = fixture(t);
    update();
    preview.onclick();
    assert.match(spoken[0].text, /^Voice test/);
    finish(spoken[0]);
    update('one', ['First', 'Second']);
    update(null, [], []);
    assert.equal(synth.cancellations, 1);
    assert.equal(preview.parentElement.hidden, true);
    spoken.at(-1).onend();
    assert.equal(spoken.length, 2);
    update('two', ['Third'], ['b']);
    mute.onclick();
    update('three', ['Fourth'], ['b']);
    assert.equal(synth.cancellations, 2);
    assert.equal(spoken.length, 3);
    mute.onclick();
    update('three', ['Fourth'], ['b']);
    update('four', ['Fifth'], ['b']);
    assert.equal(spoken[3].text, 'Fifth');
});

test('a blocked announcement retries on an ordinary click, with its queue intact', t => {
    const {spoken, status, update, finish} = fixture(t);
    update('one', ['First', 'Second'])();
    spoken[0].onerror({error: 'not-allowed'});
    update('one', ['First', 'Second']);
    assert.match(status.textContent, /Voice pending/);
    window.dispatchEvent(new Event('click'));
    window.dispatchEvent(new Event('keydown'));
    finish(spoken[1]);
    finish(spoken[2]);
    assert.equal(status.textContent, 'Voice on');
    assert.deepEqual(spoken.map(s => s.text), ['First', 'First', 'Second']);
});

test('silent browser completion switches to the correct clip, then keeps playing in order', t => {
    const {spoken, synth, audio, update, finish, preview} = fixture(t);
    synth.speak = line => { spoken.push(line); line.onend(); };
    update('one', ['First', 'Second'], ['b'], ['first clip','second clip']);
    assert.deepEqual(audio.map(a => a.src), ['first clip']);
    finish(audio[0]);
    finish(audio[1]);
    preview.onclick();
    assert.deepEqual(audio.map(a => a.src), ['first clip', 'second clip', 'test clip']);
    assert.equal(spoken.length, 1);
});

test('a stuck voice times out and fallback audio can be muted', t => {
    const {synth, audio, update, clock, mute} = fixture(t);
    synth.speak = () => {};
    update('report', ['Text'], ['b'], ['clip']);
    clock.tick(8001);
    assert.equal(synth.cancellations, 1);
    assert.equal(audio.length, 1);
    mute.onclick();
    assert.equal(audio[0].paused, true);
});

test('blocked audio can retry by keyboard and Off removes that listener', async t => {
    const {update, audio} = fixture(t);
    delete window.speechSynthesis;
    const play = window.Audio.prototype.play;
    window.Audio.prototype.play = async () => { throw new DOMException('activation', 'NotAllowedError'); };
    update('first', ['First'], ['a'], ['first clip']);
    await Promise.resolve();
    window.Audio.prototype.play = play;
    window.dispatchEvent(new Event('keydown'));
    assert.equal(audio[0].src, 'first clip');
    audio[0].onerror();
    update(null, [], []);
    window.dispatchEvent(new Event('click'));
    assert.equal(audio.length, 1);
});

test('unsupported voice is visible and never throws', t => {
    const {update, preview, status} = fixture(t);
    delete window.speechSynthesis;
    delete window.Audio;
    update('first', ['First']);
    assert.equal(preview.disabled, true);
    assert.match(status.textContent, /unavailable/);
});
