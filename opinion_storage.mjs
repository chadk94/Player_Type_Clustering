// Browser-private daily research. No posts or sources are sent to Python.
export const OP_SOURCES = 'nba-props.opinions.v1.sources';
export const OP_KEY = day => 'nba-props.opinions.v1.' + day;
export const OP_STATS = ['PTS','REB','AST','3PM','STL','BLK','PRA','P+R','P+A','R+A','TOV'];
const OP_HANDLE = /^[a-zA-Z0-9_]{1,15}$/;

export function parseSources(input) {
    const sources = new Map();
    for (const part of input.trim().split(/[\s,]+/).filter(Boolean)) {
        const name = part.replace(/^(?:https?:\/\/)?(?:www\.)?(?:x|twitter)\.com\//i, '')
            .replace(/^@/, '').replace(/\/$/, '');
        if (!OP_HANDLE.test(name)) throw Error('Use X handles or profile links only.');
        sources.set(name.toLowerCase(), name);
    }
    if (!sources.size || sources.size > 12) throw Error('Choose between 1 and 12 sources.');
    return [...sources.values()];
}

export function opinionSources(storage) {
    const text = storage.getItem(OP_SOURCES);
    return text ? parseSources(text) : [];
}

export function postLink(value, handle) {
    const match = String(value).trim().match(/^https:\/\/(?:www\.|mobile\.)?(?:x|twitter)\.com\/([a-zA-Z0-9_]{1,15})\/status\/(\d{1,20})(?:\/(?:photo|video)\/\d+)?\/?(?:[?#]\S*)?$/i);
    if (!match || match[1].toLowerCase() !== handle.toLowerCase()) return '';
    return 'https://x.com/' + handle + '/status/' + match[2];
}

export function sourceURL(platform, value, handle='') {
    if (platform==='X') return postLink(value,handle);
    let url;
    try { url=new URL(value); } catch { return ''; }
    if (url.protocol!=='https:' || url.username || url.password || url.port) return '';
    const domain = url.hostname.replace(/^(?:www|m)\./,'');
    if (platform==='ETR' && /(^|\.)establishtherun\.com$/.test(domain)) return url.href;
    if (platform!=='YouTube') return '';
    const id = domain==='youtu.be' ? url.pathname.slice(1) :
        domain==='youtube.com' ? (url.pathname==='/watch' ? url.searchParams.get('v') :
        url.pathname.match(/^\/(?:live|shorts|embed)\/([\w-]+)/)?.[1]) : '';
    if (!/^[a-zA-Z0-9_-]{11}$/.test(id||'')) return '';
    const time=url.searchParams.get('t') || url.searchParams.get('start') || '';
    return 'https://www.youtube.com/watch?v='+id+(/^(?:\d+h)?(?:\d+m)?\d+s?$/.test(time)?'&t='+time:'');
}

export function validOpinion(o, day) {
    const text = (v, n) => typeof v === 'string' && v.length <= n;
    return !!o && o.day === day && text(o.id,64) && !!o.id &&
        ['X','ETR','YouTube'].includes(o.platform) &&
        text(o.handle,80) && !!o.handle && (o.platform!=='X' || OP_HANDLE.test(o.handle)) &&
        Number.isSafeInteger(o.pid) && o.pid >= 0 && text(o.player,100) &&
        text(o.game,12) && (/^[A-Z]{2,3} @ [A-Z]{2,3}$/.test(o.game) || (o.game==='Full slate' && !o.pid)) &&
        ['Play','Lean','Context'].includes(o.kind) &&
        (o.kind === 'Context' ? !o.stat && !o.side && o.line === null && (!!o.note || !!o.url) :
            o.pid > 0 && OP_STATS.includes(o.stat) && ['Over','Under'].includes(o.side) &&
            ((o.kind === 'Lean' && o.line === null) ||
                (Number.isFinite(o.line) && o.line > 0 && o.line <= 200 && Number.isInteger(o.line * 2)))) &&
        (o.odds === null || (Number.isInteger(o.odds) && Math.abs(o.odds)>=100 && Math.abs(o.odds)<=100000)) &&
        text(o.book,24) && text(o.note,900) && text(o.url,800) &&
        (!o.url || o.url===sourceURL(o.platform,o.url,o.handle)) &&
        Number.isSafeInteger(o.time) && o.time > 0 && o.time < 1e13;
}

export function readOpinions(storage, day) {
    const items = JSON.parse(storage.getItem(OP_KEY(day)) ?? '[]');
    if (!Array.isArray(items) || !items.every(o => validOpinion(o,day))) {
        throw Error('Could not read saved opinions for this date.');
    }
    return items;
}

export function saveOpinions(storage,day,edits) {
    const saved=readOpinions(storage,day);
    for (const o of edits) {
        if (!validOpinion(o,day)) throw Error('Check the source, game, player, line and odds.');
        const i=saved.findIndex(r=>r.id===o.id || (o.platform===r.platform && o.pid===r.pid &&
            o.game===r.game && o.handle.toLowerCase()===r.handle.toLowerCase() &&
            o.stat===r.stat && o.kind===r.kind && o.url===r.url && o.side===r.side &&
            o.line===r.line && o.odds===r.odds && o.book===r.book && o.note===r.note));
        if (i<0) saved.push(o);
        else if (saved[i].id===o.id) saved[i]=o;
    }
    storage.setItem(OP_KEY(day),JSON.stringify(saved));
}

export function opinionQuote(o) {
    if (o.kind === 'Context') return o.pid ? 'Player note' : o.game==='Full slate'?'Slate note':'Matchup';
    return [o.side, o.line ?? '', o.stat, o.odds ? (o.odds>0?'+':'')+o.odds : '', o.book].filter(Boolean).join(' ');
}

const opTime = new Intl.DateTimeFormat('en-US', {timeZone:'America/Denver',hour:'numeric',minute:'2-digit'});
export function opinionTime(o) {
    const date = new Date(o.time);
    const d = date.toLocaleDateString('sv-SE',{timeZone:'America/Denver'});
    return (o.posted ? '' : 'Added ') + (d===o.day ? '' : d.slice(5)+' ') + opTime.format(date) + ' MT';
}

// One current vote per author, player and market. Keep the underlying notes visible.
export function opinionCounts(items) {
    const seen=new Set(), counts=new Map();
    for(const o of [...items].sort((a,b)=>b.time-a.time)){
        if(o.kind==='Context') continue;
        const key=[o.day,o.game,o.pid,o.stat].join('|');
        const author=key+'|'+o.platform+'|'+o.handle.toLowerCase();
        if(seen.has(author)) continue;
        seen.add(author);
        if(o.kind!=='Play') continue;
        const market=key+'|'+o.line;
        const count=counts.get(market) || {Over:0,Under:0,line:o.line,stat:o.stat};
        count[o.side]++;
        counts.set(market,count);
    }
    return [...counts.values()].filter(c=>c.Over+c.Under>=2);
}
