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
    const update = (report = null, messages = [], games = ['a', 'b'], clips = [], events = []) =>
        render({parentElement: {querySelector: key => elements[key]}, data: {games, report, messages, clips, events}});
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

test('different feeds, report times and tab remounts read a status once but allow reversals', t => {
    const {update, spoken, finish} = fixture(t);
    function report(status, at, early=false) {
        const prefix=early?'Tabs early alert. ':'';
        update(String(at),[prefix+'Pelicans. Player is now '+status+'.'], ['a'], [],
            [{key:'today:NYK@NOP:NOP:Player',status,at}]);
    }
    report('questionable', 10, true);
    report('questionable', 12);
    finish(spoken[0]);
    report('questionable', 14);
    assert.equal(spoken.length,1);
    report('out', 16);
    finish(spoken[1]);
    report('questionable', 13);
    assert.equal(spoken.length,2);
    report('questionable', 17);
    assert.equal(spoken.length,3);
});

test('two sessions sharing the same browser speak once, including after reload', async t => {
    const {update, spoken, finish} = fixture(t);
    const storage = new Map();
    window.localStorage={getItem:k=>storage.get(k), setItem:(k,v)=>storage.set(k,v)};
    let lock=Promise.resolve();
    window.navigator={locks:{request:(key,fn)=>lock=lock.then(fn)}};
    function alert(key) {
        delete window.nbaInjuryVoiceV2;
        update('report',['Example is now out'],['a'],[],[{key,status:'Out',at:1000}]);
    }
    alert('today:player'); alert('today:player');
    await lock;
    assert.equal(spoken.length,1);
    finish(spoken[0]);
    alert('today:player'); alert('tomorrow:player');
    await lock;
    assert.equal(spoken.length,2);
});

test('fast completion after actual speech start does not play a second audio clip', t => {
    const {update,spoken,audio}=fixture(t);
    update('new',['Availability change'],['a'],['backup clip']);
    spoken[0].onend();
    assert.equal(audio.length,0);
});

test('waiting on news is deduplicated separately from injury speech', t => {
    const {update,spoken,finish}=fixture(t);
    update('new',['Out']);
    const alert=window.nbaInjuryVoiceV2.watchAlert;
    alert('Cleared',{key:'watch:a',status:'Cleared',at:123});
    alert('Cleared',{key:'watch:a',status:'Cleared',at:124});
    finish(spoken[0]);finish(spoken[1]);
    assert.deepEqual(spoken.map(s=>s.text),['Out','Cleared']);
});
