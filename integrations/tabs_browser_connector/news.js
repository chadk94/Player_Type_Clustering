// Read only explicit, player-tagged availability statements on The Feed.
// All times on a card's clock are in this browser's local time.
const easternDate=new Intl.DateTimeFormat('sv-SE',{timeZone:'America/New_York'});
const easternWeekday=new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',weekday:'long'});
function newsTime(title) {
    const m=/^([A-Z]{3}) (\d{1,2}) (\d{4})\s+(\d{1,2}):(\d{2}) (AM|PM)$/.exec(title?.trim().toUpperCase());
    if (!m) return;
    const month='JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split(' ').indexOf(m[1]);
    if (month<0 || +m[4]<1 || +m[4]>12 || +m[5]>59) return;
    const d=new Date(+m[3],month,+m[2],+m[4]%12+(m[6]==='PM'?12:0),+m[5]);
    if (d.getMonth()===month && d.getDate()===+m[2]) return d;
}

const normalizeNews=s=>s.normalize('NFD').replace(/\p{M}/gu,'').replace(/[.’']/g,'')
    .replace(/[‐‑–—-]/g,' ').trim().toLowerCase().replace(/\s+/g,' ');
function newsStatus(text,player) {
    const body=' '+normalizeNews(text.replace(/[“”"]/g,''));
    const name=' '+normalizeNews(player);
    const i=body.indexOf(name);
    if (i<0) return;
    // Never bind another player's status, a past-tense comment or an injury reason to this name.
    const suffix=body.slice(i+name.length);
    const match=/^(?:\s+|:\s*)(?:\([^()]{1,65}\) )?(?:is |has been |will be )?(?:listed as |ruled |upgraded to |downgraded to |now )?(questionable|doubtful|probable|available|out|will not play|wont play|will play|(?:a )?game time decision)\b(?! (?:of|last|yesterday|if|unless|for warmups)\b)/.exec(suffix);
    if (!match) return;
    const value=match[1];
    if (value.includes('decision')) return 'Game-time decision';
    if (value==='will not play' || value==='wont play') return 'Out';
    if (value==='will play') return 'Available';
    return value[0].toUpperCase()+value.slice(1);
}
// A new Alerts document has no starting fives. Read the separate Lineups page
// even before the stats page publishes a slate.
function lineupCards(doc, now) {
    const day=easternDate.format(now);
    const heading=doc.querySelector('#ldate')?.textContent?.trim().toUpperCase()||'';
    const short=new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',
        weekday:'short',month:'short',day:'numeric'}).format(now).toUpperCase();
    if (heading.split('·')[0].trim()!==short ||
        !/\bLIVE\b/i.test(doc.querySelector('#lineups-live')?.textContent||'')) return [];
    const lineups=[];
    for (const game of doc.querySelectorAll('article.lineup-game')) {
        const title=game.querySelector('.lineup-game-title h2')?.textContent||'';
        const match=/^([A-Z]{2,3})\s+(?:@|VS\.?)\s+([A-Z]{2,3})$/.exec(title.trim().toUpperCase());
        if (!match || match[1]===match[2]) continue;
        for (const side of game.querySelectorAll('.lineup-team')) {
            const team=/^lt-([A-Z]{2,3})$/.exec(side.id)?.[1];
            if (team!==match[1] && team!==match[2]) continue;
            const status=side.querySelector('.lineup-team-heading strong')?.textContent?.trim().toLowerCase();
            if (status!=='projected' && status!=='confirmed') continue;
            const names=Array.from(side.querySelectorAll('.lineup-starters .lineup-starter > b'),
                node=>node.textContent.trim());
            if (names.length!==5 || names.some(n=>!n||n.length>80) || new Set(names).size!==5) continue;
            lineups.push({day,team,opponent:team===match[1]?match[2]:match[1],status,names});
        }
    }
    return lineups.length<=30?lineups:[];
}

function newsSnapshot(doc,now=new Date()) {
    const feed=doc.querySelector('#afeed');
    const live=doc.querySelector('#v-alerts .alerts-live')?.innerText;
    if (!feed || !/\bLIVE\b/i.test(live||'') || doc.querySelector('#aq')?.value?.trim())
        return {ok:false,loading:true};
    const day=easternDate.format(now), weekday=easternWeekday.format(now).toLowerCase();
    const opponents=new Map();
    for (const game of doc.querySelectorAll('#v-alerts article.alerts-game')) {
        const m=/^ag-rtnews-(\d{4}-\d{2}-\d{2})-([A-Z]{2,3})-([A-Z]{2,3})$/.exec(game.id);
        if (!m || m[1]!==day) continue;
        opponents.set(m[2],m[3]);
        opponents.set(m[3],m[2]);
    }
    const events=[];
    for (const article of feed.querySelectorAll('article.scrap')) {
        const at=newsTime(article.querySelector('.cam')?.title);
        if (!at || now<at || now-at>=1800000 || easternDate.format(at)!==day) continue;
        const team=article.querySelector('.team')?.innerText.trim().toUpperCase();
        const text=article.querySelector('.q')?.innerText||'';
        if (!/^[A-Z]{2,3}$/.test(team||'') || !text || /\b(tomorrow|yesterday|last night|next week|next game)\b/i.test(text)) continue;
        const days=text.toLowerCase().match(/\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b/g)||[];
        if (days.some(d=>d!==weekday) || (text.match(/\b\d{4}-\d{2}-\d{2}\b/g)||[]).some(d=>d!==day)) continue;
        const opponent=opponents.get(team);
        if (!opponent && !days.length && !/\b(today|tonight)\b/i.test(text)) continue;
        for (const tag of article.querySelectorAll('.ptag')) {
            const player=tag.innerText.trim();
            if (!player || player.length>80) continue;
            const status=newsStatus(text,player);
            if (status) events.push({team,opponent:opponent||null,day,player,status,at:at.toISOString()});
        }
    }
    // The Feed has multiple columns. Do not rely on DOM order.
    events.sort((a,b)=>b.at.localeCompare(a.at) || a.player.localeCompare(b.player));
    return {ok:true,events:events.slice(0,60)};
}

function lineupSnapshot(doc,now=new Date()) {
    const lineups=lineupCards(doc,now);
    return lineups.length ? {ok:true,lineups} : {ok:false,loading:true};
}

if (typeof chrome!=='undefined' && chrome.runtime && location.pathname==='/') {
    const origin=chrome.runtime.getURL('').slice(0,-1);
    const kind=location.hash==='#lineups'?'lineups':'news';
    const capture=()=>{
        if (location.hash!==(kind==='lineups'?'#lineups':'#alerts')) return {ok:false,loading:true};
        try {return kind==='lineups' ? lineupSnapshot(document) : newsSnapshot(document);}
        catch {return {ok:false};}
    };
    if (window.top===window) {
        chrome.runtime.onMessage.addListener((message,sender,reply)=>{
            if (message?.type==='tabs-'+kind+'-capture-v1' && sender.id===chrome.runtime.id) reply(capture());
        });
    } else if (location.ancestorOrigins[0]===origin) {
        const {port1,port2}=new MessageChannel();
        port1.onmessage=({data})=>{
            if (data?.type==='tabs-frame-capture-v1' && typeof data.id==='string')
                port1.postMessage({type:'tabs-frame-result-v1',id:data.id,result:capture()});
        };
        window.parent.postMessage({type:'tabs-'+kind+'-ready-v1'},origin,[port2]);
    }
}
