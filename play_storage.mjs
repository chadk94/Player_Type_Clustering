// Each prop has its own key so selecting two different plays in two tabs is safe.
const PICK_PREFIX = 'nba-props.plays.v1.pick.';
const SHARE_PREFIX = 'nba-props.plays.v1.share.';
const PICK_EVENT = 'nba-props:plays-changed';
const WATCH_PREFIX = 'nba-props.waiting.v1.';
const WATCH_OPEN = 'nba-props:wait-for-news';
export function heldPlay(storage,id) {
    return JSON.parse(storage.getItem(WATCH_PREFIX+id) || 'null')?.active === true;
}
export function watchRecords(storage) {
    return Object.keys(storage).filter(k=>k.startsWith(WATCH_PREFIX))
        .map(k=>JSON.parse(storage.getItem(k))).filter(r=>r?.pick?.id && Array.isArray(r.history));
}
export function askForNews(pick) {
    window.dispatchEvent(new CustomEvent(WATCH_OPEN,{detail:pick}));
}
export function waitForNews(storage, pick, target, want, tip, now=Date.now()) {
    const saved=savedPlay(storage,pick.id);
    if(saved?.jae_sent || saved?.confidence_edited===false)
        throw new Error('This play was already sent. It cannot be moved to Waiting on news.');
    const key=WATCH_PREFIX+pick.id;
    const previous=JSON.parse(storage.getItem(key) || 'null');
    if(!['In','Out'].includes(want) || !target?.name || !target.id || !pick.game.split(' @ ').includes(target.team)
        || !(tip>now)) throw new Error('Choose a player from this upcoming game.');
    const snapshot={alt_choice:'none',...(saved || previous?.active && previous.pick || pick),status:'Review'};
    const history=previous?.history || [];
    const condition={id:target.id,team:target.team,name:target.name,want};
    history.push({at:now,text:target.name+' '+want+' · watching'});
    // Demote even a previously checked play before moving it out of the send queue.
    if(saved?.status==='Confirmed') storage.setItem(PICK_PREFIX+pick.id,JSON.stringify(snapshot));
    const record={pick:snapshot,condition,tip,active:true,created:now,history,state:'Waiting'};
    storage.setItem(key,JSON.stringify(record));
    return record;
}
export function updateWatch(storage, record, observation, now=Date.now()) {
    const key=WATCH_PREFIX+record.pick.id;
    const r=JSON.parse(storage.getItem(key) || 'null');
    if(!r?.active || r.created!==record.created || r.state==='Expired') return;
    const before=r.state;
    if(now>=r.tip) {
        r.state='Expired';
    } else {
        if(!observation || observation.id!==r.condition.id || observation.team!==r.condition.team ||
            observation.game!==r.pick.game || observation.day!==r.pick.day ||
            !['NBA','TabsNBA','Both'].includes(observation.source) ||
            !Number.isFinite(observation.at) || observation.at>now || now-observation.at>=1800000 ||
            r.latest && (observation.at<r.latest.at || observation.at===r.latest.at &&
                (observation.status===r.latest.status || observation.source!=='Both'))) return;
        r.latest=observation;
        const result=observation.status==='Available'?'In':observation.status==='Out'?'Out':null;
        r.state=!result?'Waiting':result===r.condition.want?'Cleared':'Not cleared';
    }
    if(before!==r.state) {
        const detail=r.state==='Expired'?'Tipoff reached':r.latest.source+' · '+r.latest.status;
        r.history.push({at:now,text:r.state+' · '+detail});
        if(r.state!=='Expired' || before==='Waiting') r.alert=now;
        else delete r.alert;
    }
    storage.setItem(key,JSON.stringify(r));
    return r;
}
export function finishWatch(storage,record,action,now=Date.now()) {
    const key=WATCH_PREFIX+record.pick.id;
    const r=JSON.parse(storage.getItem(key) || 'null');
    if(!r?.active || r.created!==record.created || r.alert!==record.alert || r.state!==record.state)
        throw new Error('The news changed. Review the latest status first.');
    if(action==='dismiss') {
        delete r.alert;
    } else {
        if(action==='release') {
            if(r.state!=='Cleared' || now>=r.tip) throw new Error('This condition has not cleared before tip.');
            const saved=savedPlay(storage,r.pick.id) || r.pick;
            storage.setItem(PICK_PREFIX+r.pick.id,JSON.stringify({...saved,status:'Review'}));
        } else if(action!=='stop') throw new Error('Unknown watch action.');
        r.active=false;
        delete r.alert;
        r.history.push({at:now,text:action==='release'?'Moved to Today’s Plays for review':'Stopped watching'});
    }
    storage.setItem(key,JSON.stringify(r));
}
export const CONFIDENCE_TIERS = new Map([
    [5,{label:'Low',fill:'#edf0f3',ink:'#45515d'}],
    [10,{label:'Medium',fill:'#ffe4a3',ink:'#633d00'}],
    [15,{label:'High',fill:'#166449',ink:'#ffffff'}],
]);

function colorConfidence(select) {
    const tier=CONFIDENCE_TIERS.get(Number(select.value));
    select.style.backgroundColor=tier?.fill || '';
    select.style.color=tier?.ink || '';
    select.style.fontWeight=Number(select.value)===15?'bold':'';
}

function confidenceSelect(label, allowRemove) {
    const select = document.createElement('select');
    select.setAttribute('aria-label', label);
    if (allowRemove) select.add(new Option('Save…', ''));
    for (const [cents, tier] of CONFIDENCE_TIERS) select.add(new Option(tier.label+' · '+cents+'¢', String(cents)));
    return select;
}

export function saveConfidence(storage, pick, cents) {
    if(heldPlay(storage,pick.id)) throw new Error('Review the watch first.');
    if (!CONFIDENCE_TIERS.has(cents)) throw new Error('Choose a valid confidence tier.');
    const saved = savedPlay(storage, pick.id) || {alt_choice:'none', ...pick};
    // Older clients cleared the edit flag only on a successful sheet acknowledgement.
    if (saved.confidence_edited===false) saved.jae_sent=true;
    storage.setItem(PICK_PREFIX + pick.id, JSON.stringify({...saved, confidence_cents:cents, confidence_edited:true}));
}
export function recordDelivered(storage, ids) {
    for(const id of ids) {
        const pick=savedPlay(storage,id);
        if(pick && !pick.jae_sent)
            storage.setItem(PICK_PREFIX+id,JSON.stringify({...pick,jae_sent:true}));
    }
}
export function acknowledgeConfidence(storage, synced) {
    for (const [id,cents] of Object.entries(synced)) {
        const p=savedPlay(storage,id);
        if (p && p.confidence_cents===cents && p.confidence_edited!==false)
            storage.setItem(PICK_PREFIX+id,JSON.stringify({...p,confidence_edited:false}));
    }
}
export function normalizeAltChoice(choice) {
    if(Array.isArray(choice)) {
        if(!choice.length || choice.length>20 || choice.some(c=>typeof c!=='string' || ['auto','none'].includes(c)))
            throw new Error('Choose up to 20 alternates.');
        const choices=[...new Set(choice.map(normalizeAltChoice))].sort();
        return choices.length===1 ? choices[0] : choices;
    }
    if (typeof choice!=='string' || (!['auto','none','dd'].includes(choice) && !/^(?:line:|related:(?:PTS|PR|PA|3PM|PRA|REB):)\d+(?:\.5)?$/.test(choice)))
        throw new Error('Choose a valid alternate.');
    return choice;
}
export function toggleAlternate(choice, value, checked) {
    if(checked && ['auto','none'].includes(value)) return value;
    const choices=(Array.isArray(choice)?choice:[choice]).filter(c=>!['auto','none',value].includes(c));
    if(checked) choices.push(value);
    return choices.length ? normalizeAltChoice(choices) : 'none';
}
export function saveAlternate(storage, pick, choice) {
    choice=normalizeAltChoice(choice);
    const saved=savedPlay(storage,pick.id) || pick;
    storage.setItem(PICK_PREFIX+pick.id,JSON.stringify({...saved,alt_choice:choice,alt_edited:true}));
}
export function acknowledgeAlternates(storage, synced) {
    for (const [id,choice] of Object.entries(synced)) {
        const p=savedPlay(storage,id);
        if (p && JSON.stringify(normalizeAltChoice(p.alt_choice || 'auto'))===JSON.stringify(normalizeAltChoice(choice)))
            storage.setItem(PICK_PREFIX+id,JSON.stringify({...p,alt_edited:false}));
    }
}
export function savedPlay(storage, id) {
    const raw = storage.getItem(PICK_PREFIX + id);
    return raw === null ? null : JSON.parse(raw);
}
export function acceptSendQuote(storage, change) {
    const p=savedPlay(storage,change.id);
    if (!p || p.status!=='Confirmed' || change.kind!=='price' || p.line!==change.current_line
            || p.line!==change.line || p.odds!==change.saved_odds
            || (p.send_quote?.odds ?? p.odds)!==change.previous_odds
            || !Number.isInteger(change.odds) || Math.abs(change.odds)<100
            || typeof change.quoted!=='string' || !change.quoted)
        throw new Error('This saved play changed. Click Send again to recheck its price.');
    // Keep the originally selected quote and edge for an honest audit trail.
    storage.setItem(PICK_PREFIX+p.id,JSON.stringify({...p,send_quote:{odds:change.odds,quoted:change.quoted}}));
}
export function alternatesDue(picks, attempted, day, today, now=Date.now()) {
    if(day<today) return [];
    return picks.filter(p=>p.day===day && (attempted[p.id]===undefined || now-attempted[p.id]>=300000));
}
export function setPick(storage, pick, selected) {
    if(heldPlay(storage,pick.id)) return;
    if (!selected) storage.removeItem(PICK_PREFIX + pick.id);
    else if (!savedPlay(storage, pick.id)) storage.setItem(PICK_PREFIX + pick.id, JSON.stringify({alt_choice:'none',...pick}));
}
export function setPickStatus(storage, id, status) {
    const pick = savedPlay(storage, id);
    if (pick && !heldPlay(storage,id) && ['Review', 'Confirmed'].includes(status)) {
        storage.setItem(PICK_PREFIX + id, JSON.stringify({...pick, status}));
    }
}
export function allPicks(storage) {
    return Object.keys(storage).filter(k => k.startsWith(PICK_PREFIX))
        .map(k => savedPlay(storage, k.slice(PICK_PREFIX.length))).filter(p=>p && !heldPlay(storage,p.id));
}
function notifyPicks(day) {
    window.dispatchEvent(new CustomEvent(PICK_EVENT, {detail: day}));
}
function watchPicks(update) {
    const changed = e => {
        if (e.key == null || e.key.startsWith(PICK_PREFIX) || e.key.startsWith(SHARE_PREFIX) || e.key.startsWith(WATCH_PREFIX)) update();
    };
    window.addEventListener(PICK_EVENT, update);
    window.addEventListener('storage', changed);
    return () => {
        window.removeEventListener(PICK_EVENT, update);
        window.removeEventListener('storage', changed);
    };
}

// Only the game and its book are needed to hydrate older single-stat picks.
export function previewGames(picks,day) {
    const ids=new Set();
    for(const {event,game,book,day:d} of picks) {
        if(day && d!==day || ![event,game,book,d].every(x=>typeof x==='string' && x.length && x.length<=120)) continue;
        ids.add(JSON.stringify({event,day:d,game,book}));
    }
    return [...ids].sort().slice(0,32).map(x=>JSON.parse(x));
}
export function loadPreviewGames(ui,data,setStateValue,picks,day) {
    if(!Array.isArray(data.previews))return;
    const games=previewGames(picks,day);
    const key=JSON.stringify(games);
    if(key===JSON.stringify(previewGames(data.previews))) {
        ui.requestedPreviews=null;
    } else if(ui.requestedPreviews!==key) {
        ui.requestedPreviews=key;
        setStateValue('matchups',games);
    }
}

export function projectionName(p,previews) {
    const holder=document.createElement('span'), name=document.createElement('button');
    holder.className='saved-name';
    name.type='button';
    name.textContent=p.player;
    name.setAttribute('aria-label','Saved projection for '+p.player+' '+p.stat);
    const tip=document.createElement('div');
    tip.setAttribute('popover','manual');
    tip.className='saved-preview';
    tip.setAttribute('role','tooltip');
    const part=(tag,text,where=tip)=>{
        const el=document.createElement(tag);el.textContent=text;where.append(el);return el;
    };
    const timestamp=p.savedAt?new Date(p.savedAt).toLocaleTimeString('en-US',{hour:'numeric',minute:'2-digit',timeZone:'America/Denver'})+' MT':'';
    const saved=Number(p.projected).toFixed(2);
    function paint(current,loading) {
        const card=current || p.projectionCard;
        tip.replaceChildren();
        const items=[...(card?.stats || []),...(card?.details || [])];
        const values=new Map(items.map(x=>[x.stat,x.value]));
        const value=current?values.get(p.stat) ?? '—':saved;
        part('small',current?card.basis:['Saved projection',timestamp].filter(Boolean).join(' · '));
        part('strong',p.player+' · '+value+' '+p.stat);
        part('small',[p.game,card?.minutes && card.minutes+' min',card?.role].filter(Boolean).join(' · '));
        if(card?.lineup)part('small',card.lineup);
        if(items.length) {
            const grid=part('div','');
            for(const stat of ['PTS','REB','AST','3PM','P+R','P+A','R+A','PRA','STL','BLK','TOV','PF',
                              'OREB','DREB','3PA','MIN','FGM','FGA','FTM','FTA']) {
                if(stat!=='MIN' && !values.has(stat))continue;
                const cell=part('span',stat,grid);
                if(stat===p.stat)cell.className='chosen-stat';
                part('b',stat==='MIN'?card.minutes:values.get(stat),cell);
            }
        }
        if(current && saved!==value)part('small','At selection'+(timestamp?' · '+timestamp:'')+' · '+saved+' '+p.stat);
        if(!items.length)part('small',loading?'Loading full projection…':'Full projection unavailable for this game.');
    }
    const match=previews?.find(q=>q.event===p.event && q.day===p.day && q.book===p.book && q.game===p.game);
    paint(match?.cards?.[String(p.player_id)],Array.isArray(previews) && !match && p.event && p.player_id);
    bindPlayTip(name,tip);
    holder.append(name,tip);
    return holder;
}

export function bindPlayTip(name,tip) {
    function position() {
        const r=name.getBoundingClientRect();
        tip.style.left=Math.max(6,Math.min(r.left,innerWidth-tip.offsetWidth-8))+'px';
        tip.style.top=Math.max(6,r.bottom+tip.offsetHeight+10<innerHeight?r.bottom+6:r.top-tip.offsetHeight-6)+'px';
    }
    const close=()=>{if(tip.showPopover && tip.matches(':popover-open'))tip.hidePopover();};
    const open=()=>{
        if(!tip.showPopover || tip.matches(':popover-open')) return;
        tip.showPopover();
        position();
    };
    if(!tip.showPopover) {name.title=tip.innerText || tip.textContent;tip.hidden=true;}
    name.onpointerenter=e=>{if(e.pointerType!=='touch') open();};
    name.onpointerleave=()=>{if(!name.matches(':focus-visible'))close();};
    name.onfocus=name.onclick=open;
    name.onblur=close;
    name.onkeydown=e=>{if(e.key==='Escape')close();};
}
