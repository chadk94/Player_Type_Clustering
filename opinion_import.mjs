// Suggest drafts only. Every row must be reviewed before being saved.
const OP_MARKETS = [
    ['PRA',/\b(?:pra|p\+r\+a|(?:pts?|points?)\s*\+\s*(?:rebs?|rebounds?)\s*\+\s*(?:asts?|assists?))\b/i],
    ['P+R',/\b(?:pr|p\+r|(?:pts?|points?)\s*\+\s*(?:rebs?|rebounds?))\b/i],
    ['P+A',/\b(?:pa|p\+a|(?:pts?|points?)\s*\+\s*(?:asts?|assists?))\b/i],
    ['R+A',/\b(?:ra|r\+a|(?:rebs?|rebounds?)\s*\+\s*(?:asts?|assists?))\b/i],
    ['3PM',/\b(?:3pm|3ptm?|3s|3['’]s|threes?|3[- ]?pointers?)\b/i],
    ['REB',/\b(?:rebs?|rebounds?|boards?)\b/i],
    ['AST',/\b(?:asts?|assists?|dimes?)\b/i],
    ['STL',/\b(?:stls?|steals?)\b/i],
    ['BLK',/\b(?:blks?|blocks?)\b/i],
    ['TOV',/\b(?:tovs?|turnovers?)\b/i],
    ['PTS',/\b(?:pts?|points?)\b/i]
];

export function opinionSearch(sources,day) {
    if(!sources.length || sources.length>12 || sources.some(s=>!/^[a-zA-Z0-9_]{1,15}$/.test(s)))
        throw Error('Choose valid X accounts first.');
    let query='('+sources.map(s=>'from:'+s).join(' OR ')+') -filter:retweets';
    if(day) {
        const next = new Date(Date.parse(day)+86400000).toISOString().slice(0,10);
        query+=' since:'+day+' until:'+next;
    }
    return 'https://x.com/search?f=live&q='+encodeURIComponent(query);
}

// X renders its own Latest results. Never read the window or navigate it
// again on a timer, since the user may have opened a thread or started typing.
export function openOpinionFeed(sources, browser) {
    const href=opinionSearch(sources);
    const {availWidth,availHeight,availLeft=0,availTop=0}=browser.screen;
    const width=Math.min(620,Math.max(400,Math.round(availWidth*.36)),availWidth);
    const height=Math.min(950,availHeight);
    const left=availLeft+availWidth-width;
    browser.open(href,'_blank','popup,noopener,noreferrer,resizable,scrollbars,'+
        'width='+width+',height='+height+',left='+left+',top='+availTop);
}

export function postTime(url) {
    // X Snowflake timestamp, used only for reviewed links.
    if (!url) return null;
    const id = url.split('/').at(-1);
    if (!/^\d{16,20}$/.test(id)) return null;
    const time = Number(BigInt(id)>>22n)+1288834974657;
    return time <= Date.now()+60000 ? time : null;
}

function opinionName(s) {
    return ' '+s.normalize('NFKD').toLowerCase().replace(/[\u0300-\u036f'.’]/g,'')
        .replace(/[^a-z0-9]+/g,' ').trim()+' ';
}

export function suggestOpinion(text) {
    const clean = text.replace(/[−–]/g,'-').replace(/(\d)([a-z])/gi,'$1 $2')
        .replace(/(\d)\s+(pm|ptm?|s)\b/gi,'$1$2');
    const quote = clean.match(/\b(over|under|o|u)\s*(\d{1,2}(?:\.5)?)(?!\d|\.\d)/i);
    const threshold = !quote && clean.match(/\b(\d{1,2})\+(?=\s|$)/);
    const odds = clean.match(/(?:^|[^0-9])([+-]\d{3,5})\b/);
    const stat = OP_MARKETS.find(([,pattern])=>pattern.test(clean))?.[0] || '';
    const side = quote ? (/^o/i.test(quote[1]) ? 'Over':'Under') :
        threshold || /\bover\b/i.test(clean) ? 'Over' : /\bunder\b/i.test(clean) ? 'Under':'';
    const line = quote ? Number(quote[2]) : threshold ? Number(threshold[1])-.5 : null;
    const uncertain = /\b(?:pass|avoid|recap|cash(?:ed)?|won|lost|fade|no bet|yesterday|not|don't|live|1h|1q|first (?:quarter|half))\b|\?/i.test(clean);
    const lean = /\b(?:like|lean\w*|considering|looking at|might)\b/i.test(clean);
    const kind = !uncertain && stat && side && (line || lean) ? lean?'Lean':'Play' : 'Context';
    return {kind,stat,side,line,odds:odds ? Number(odds[1]):null,
            book:clean.match(/\b(FD|FanDuel|DraftKings|DK|PB|BetOnline|BetMGM|Caesars|Fanatics|Pinnacle)\b/i)?.[1] || ''};
}

export function opinionDrafts(text, sources, players, links=[], fallback='') {
    const source = s=>sources.find(v=>v.toLowerCase()===s?.toLowerCase());
    const status = /https:\/\/(?:(?:www|mobile)\.)?(?:x|twitter)\.com\/(\w{1,15})\/status\/\d+/gi;
    const known = players.map(p=>[p,[p.name,...p.aliases].map(opinionName)]);
    function matchPlayer(line) {
        const name = opinionName(line);
        const found=known.filter(([,aliases])=>aliases.some(a=>name.includes(a)));
        return found.length===1 ? found[0][0] : null;
    }
    const blocks=[];
    let block={handle:source(fallback),lines:[]};
    for (const raw of text.replace(/\r/g,'').split('\n')) {
        const line=raw.trim();
        if (!line || /^(?:·|Show more|Translate post|[\d,.]+[KMB]?|·?\s*\d+[smhd]|·?\s*[a-z]{3}\s+\d{1,2})$/i.test(line)) continue;
        const header=line.match(/^@(\w{1,15})\b\s*(?:[·:]\s*(?:\d+[smhd]\b)?\s*)?(.*)$/i);
        if (header) {
            if (block.lines.length) blocks.push(block);
            block={handle:source(header[1]),unknown:!source(header[1]),lines:[]};
            if (header[2]) block.lines.push(header[2]);
        } else block.lines.push(line);
    }
    if (block.lines.length) blocks.push(block);
    const drafts=[];
    for (const b of blocks) {
        if (b.unknown) continue;
        const raw=b.lines.join('\n');
        const explicit=[...raw.matchAll(status)];
        const handle=b.handle || source(explicit[0]?.[1]) || '';
        const matches=links.filter(link=>link.split('/').at(-3).toLowerCase()===handle.toLowerCase());
        const url=explicit[0]?.[0] || matches.shift() || '';
        if (url) links=links.filter(l=>l!==url);
        const lines=raw.replace(status,'').split('\n').map(l=>l.trim()).filter(Boolean);
        const named=lines.map((l,i)=>matchPlayer(l) ? i:-1).filter(i=>i>=0);
        if (!b.handle && !explicit.length && !named.length && blocks.length>1) continue;
        // A single post can contain multiple plays. Never carry an ambiguous name over.
        const parts=named.length>1 ? named.map((n,i)=>lines.slice(n,named[i+1])) : [lines];
        for (const part of parts) {
            const note=part.join('\n');
            const player=matchPlayer(note);
            const pickLine=part.find(l=>suggestOpinion(l).kind!=='Context') || note;
            drafts.push({handle,pid:player?.id || null,url,note:note.slice(0,600),...suggestOpinion(pickLine)});
        }
    }
    return drafts;
}

// Keep complete sentences and their qualifiers. Don't turn matchup commentary into picks.
export function researchSummary(text, players) {
    const raw=text.replace(/^[ \t]*\[?(?:\d{1,2}:)?\d{1,2}:\d\d\]?[ \t]*/gm,'');
    const clean=raw.replace(/\s+/g,' ').trim();
    let sentences=Array.from(new Intl.Segmenter('en',{granularity:'sentence'}).segment(clean),
        s=>s.segment.trim()).filter(Boolean);
    if(sentences.length<2 && clean.length>350) {
        // Auto-captioned transcripts frequently have no sentence boundaries.
        sentences=raw.split(/\n+/).map(l=>l.trim()).filter(Boolean);
    }
    const names=players.map(p=>[p,[p.name,...p.aliases].map(opinionName)]);
    const lines=sentences.map((line,i)=>{
        const normalized=opinionName(line);
        const matches=names.filter(([,aliases])=>aliases.some(a=>normalized.includes(a))).map(([p])=>p);
        const signal=/\b(plays?|guard|matchup|allow\w*|attempt\w*|per game|rate|pace|minutes?|usage|limit\w*|starter|benched|out|questionable|injury|defen\w*|rotation|opportunit\w*)\b/i;
        const score=3*Number(!!matches.length)+2*Number(signal.test(line))+
            2*Number(OP_MARKETS.some(([,re])=>re.test(line)))+Number(/\d/.test(line));
        return {line,i,score,matches};
    });
    const top=lines.sort((a,b)=>b.score-a.score).slice(0,2).sort((a,b)=>a.i-b.i);
    const unique=new Map(top.flatMap(l=>l.matches).map(p=>[p.id,p]));
    const games=new Set([...unique.values()].map(p=>p.game));
    const excerpt=top.map(l=>l.line).join(' ');
    return {game:games.size===1?[...games][0]:'',pid:unique.size===1?[...unique.keys()][0]:null,
        kind:'Context',note:excerpt.length>650?excerpt.slice(0,649)+'…':excerpt};
}
