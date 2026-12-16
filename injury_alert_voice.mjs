const previewText = 'Voice test. Spoken alerts are on.';

export default function render({data, parentElement}) {
    // The server sends changes, not every player in the initial report.
    // Keep playback and pending retries alive across fragment and tab remounts.
    const voice = window.nbaInjuryVoiceV2 ??= {
        enabled: true, queue: [], current: null, message: '',
    };
    voice.last ??= new Map();
    voice.generation ??= 0;
    const synth = window.speechSynthesis;
    const Utterance = window.SpeechSynthesisUtterance;
    const native = !!(synth && Utterance);
    const preview = parentElement.querySelector('.preview');
    const mute = parentElement.querySelector('.mute');
    const status = parentElement.querySelector('[role=status]');
    preview.parentElement.hidden = !data.games.length;

    function refresh() {
        mute.hidden = !native && !(window.Audio && preview.dataset?.clip);
        preview.disabled = mute.hidden || !voice.enabled;
        mute.textContent = voice.enabled ? 'Mute voice' : 'Unmute voice';
        status.textContent = mute.hidden ? 'Spoken alerts unavailable in this browser.' :
            !voice.enabled ? 'Voice muted' : voice.message || 'Voice on';
    }
    voice.refresh = refresh;

    function stop() {
        voice.generation++;
        clearTimeout(voice.timer);
        voice.clearRetry?.();
        voice.queue.length = 0;
        const current = voice.current;
        voice.current = null;
        current?.cancel();
        voice.message = '';
    }
    function waitForInteraction() {
        // A normal interaction anywhere in the dashboard retries blocked audio.
        const controller = new AbortController();
        const resume = () => {
            voice.clearRetry();
            speakNext();
        };
        voice.clearRetry = () => {
            controller.abort();
            voice.clearRetry = null;
        };
        const options = {capture: true, signal: controller.signal};
        window.addEventListener('click', resume, options);
        window.addEventListener('keydown', resume, options);
    }
    function speakNext() {
        if (!voice.enabled || voice.current || voice.clearRetry || !voice.queue.length) return;
        const item = voice.queue.shift();
        play(item, !native || (voice.preferClip && !!item.clip));
    }
    function play(item, useClip) {
        const attempt = {cancel: () => {}};
        voice.current = attempt;
        let started = false;
        const requested = Date.now();
        function start() {
            if (voice.current !== attempt) return;
            started = true;
            clearTimeout(voice.timer);
            voice.timer = setTimeout(() => finish(true), 30000);
            voice.message = 'Speaking…';
            voice.refresh?.();
        }
        function finish(failed, blocked = false) {
            if (voice.current !== attempt) return;
            clearTimeout(voice.timer);
            voice.current = null;
            // Some Chrome voices emit only "end", within milliseconds, with
            // no sound. All announcements are several words long.
            const silent = blocked || (!started && (failed || Date.now() - requested < 200));
            if (failed) attempt.cancel();
            if (silent && !useClip && item.clip && window.Audio) {
                voice.preferClip = !blocked;
                play(item, true);
                return;
            }
            if (silent && !item.test && (blocked || !item.retried)) {
                item.retried = true;
                voice.queue.unshift(item);
                voice.message = 'Voice pending. Click anywhere to retry.';
                waitForInteraction();
            } else {
                voice.message = failed || silent ? 'Voice unavailable. Check browser sound settings.' : '';
                speakNext();
            }
            voice.refresh?.();
        }
        voice.timer = setTimeout(() => finish(true), 8000);
        try {
            if (useClip) {
                const audio = new window.Audio(item.clip);
                attempt.cancel = () => audio.pause();
                audio.onplaying = start;
                audio.onended = () => finish(false);
                audio.onerror = () => finish(true);
                audio.play().catch(err => finish(true, err.name === 'NotAllowedError'));
            } else {
                const line = new Utterance(item.text);
                line.lang = 'en-US';
                attempt.cancel = () => synth.cancel();
                line.onstart = start;
                line.onend = () => finish(false);
                line.onerror = e => finish(true, e?.error === 'not-allowed');
                if (synth.paused) synth.resume();
                synth.speak(line);
            }
        } catch { finish(true); }
    }
    // The same update can reach different tabs, books, or feeds. Claim it once
    // per player and fixture, independent of the report or the spoken wording.
    function enqueue(text, clip, event) {
        const key = event?.key || text.replace(/^Tabs early alert\. /i,'').toLowerCase();
        const status = event?.status || key;
        const at = Number.isFinite(event?.at) ? event.at : Date.now();
        const generation = voice.generation;
        const storageKey = 'nba-props.voice.states.v1';
        function claim() {
            if (generation !== voice.generation) return;
            const now = Date.now(), cutoff = now - 86400000;
            let ledger = {};
            try {
                const raw = JSON.parse(window.localStorage?.getItem(storageKey) || '{}');
                ledger = Object.fromEntries(Object.entries(raw).filter(([,v])=>v?.time >= cutoff));
            } catch { /* Private browsing may allow only this window's history. */ }
            const old = ledger[key] || voice.last.get(key);
            if (old?.time >= cutoff && (old.at > at || (old.status === status &&
                (event?.key || now - old.time < 60000)))) return;
            const record = {status, at, time:now};
            voice.last.set(key,record);
            if (!voice.enabled || !(native || (window.Audio && clip))) return;
            ledger[key] = record;
            try { window.localStorage?.setItem(storageKey,JSON.stringify(ledger)); } catch {}
            voice.queue.push({text,clip});
            speakNext();
        }
        // Serialize the read and write across Chrome tabs. Hold no lock during playback.
        function reserve() {
            const locks = window.navigator?.locks;
            if (locks?.request) locks.request(storageKey,claim).catch(claim);
            else claim();
        }
        // Prefer the active tab, which is more likely to have audio permission.
        if (window.document?.visibilityState === 'hidden') setTimeout(reserve,300);
        else reserve();
    }
    voice.watchAlert = (text,event) => {
        if(!voice.enabled || !native || typeof text!=='string') return;
        enqueue(text,null,event);
    };
    const scope = JSON.stringify(data.games);
    if (scope !== voice.scope) {
        stop();
        voice.scope = scope;
    }
    preview.onclick = () => {
        if (preview.disabled || voice.current) return;
        voice.clearRetry?.();
        voice.queue.push({text: previewText, clip: preview.dataset?.clip, test: true});
        speakNext();
    };
    mute.onclick = () => {
        stop();
        voice.enabled = !voice.enabled;
        refresh();
    };
    if (data.games.length && data.messages.length) {
        data.messages.forEach((text, index) => {
            enqueue(text,data.clips?.[index],data.events?.[index]);
        });
    }
    refresh();
    return () => {
        if (voice.refresh === refresh) voice.refresh = null;
    };
}
