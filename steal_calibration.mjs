// The server supplies only eligible forecasts, with a scheduled cutoff.
// One key per matchup keeps separate tabs from clobbering unrelated games.
export function update(storage, {namespace, day, snapshots}) {
    const prefix = namespace + '/';
    for (const [game, next] of Object.entries(snapshots)) {
        const key = prefix + game;
        const old = JSON.parse(storage.getItem(key));
        if (old && (Date.parse(old.captured) >= Date.parse(next.captured) ||
            old.approved.some((t, i) => Date.parse(t) > Date.parse(next.approved[i])))) continue;
        storage.setItem(key, JSON.stringify(next));
    }
    const previous = {};
    for (let i = 0; i < storage.length; i++) {
        const key = storage.key(i);
        if (!key?.startsWith(prefix)) continue;
        const game = key.slice(prefix.length);
        if (game.slice(0,10) < day) previous[game] = JSON.parse(storage.getItem(key));
    }
    return JSON.stringify(previous);
}

export default function({data, parentElement, setStateValue}) {
    let reply;
    try {
        reply = update(localStorage, data);
    } catch (_) {
        reply = 'unavailable';
    }
    if (reply !== (parentElement.stealsHistory ?? '{}')) {
        parentElement.stealsHistory = reply;
        setStateValue('reply', reply);
    }
}
