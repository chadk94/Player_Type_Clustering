export function googleDocsTable(day, picks, tiers) {
    const headings = ['Player / Game', 'Prop / Sportsbook', 'Projected', 'Projection gap', 'Status', 'Confidence', 'Partner feedback'];
    const rows = [headings];
    const colors = [null];
    for (const status of ['Review', 'Confirmed']) {
        for (const p of picks.filter(p => p.day === day && p.status === status)) {
            const odds = (p.odds > 0 ? '+' : '') + p.odds;
            const cents = p.confidence_cents ?? 5;
            const tier=tiers.get(cents);
            colors.push(tier);
            rows.push([`${p.player}\n${p.game}`, `${p.side} ${p.line} ${p.stat} (${odds})\n${p.book}`,
                p.projected.toFixed(2), p.edge.toFixed(2) + '%', status === 'Review' ? 'In review' : status,
                tier.label+' · '+cents+'¢', '']);
        }
    }
    const escape = value => value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
    const title = "Today's Plays · " + day;
    const htmlRows = rows.map((row, i) => {
        const tag = i === 0 ? 'th' : 'td';
        const color = i === 0 ? 'background:#e7eff4;' : '';
        return '<tr>' + row.map((value,col) => {
            const fill=colors[i] && col===headings.indexOf('Confidence')
                ? 'background-color:'+colors[i].fill+';color:'+colors[i].ink+';font-weight:bold;' : color;
            return `<${tag} style="border:1px solid #a5b3be;padding:4px;text-align:left;vertical-align:top;${fill}">${escape(value).replaceAll('\n', '<br>') || '<br>'}</${tag}>`;
        }).join('') + '</tr>';
    });
    return {
        html: '<p><b>' + escape(title) + '</b></p><table style="border-collapse:collapse">' + htmlRows.join('') + '</table>',
        text: [title, ...rows.map(row => row.map(value => value.replaceAll('\n', ' · ').replaceAll('\t', ' ')).join('\t'))].join('\n'),
    };
}

export function priceMoveNeedsReview(previous, current, threshold=5) {
    if (![previous,current].every(n=>Number.isInteger(n) && Math.abs(n)>=100)) return true;
    const ticks = n => n>0 ? n-100 : n+100;
    return Math.abs(ticks(current)-ticks(previous)) >= threshold;
}

export function savedAlternateLabel(choice, pick) {
    const related=/^related:(PTS|PR|PA|3PM|PRA|REB):(\d+(?:\.5)?)$/.exec(choice);
    if(related) return `${pick.side} ${related[2]} ${{PTS:'Points',PR:'P+R',PA:'P+A','3PM':'Threes',PRA:'P+R+A',REB:'Rebounds'}[related[1]]} — refresh price`;
    return `${pick.side} ${choice.slice(5)} ${pick.stat} — refresh price`;
}

export function isRelatedOption(option) {
    return option.group==='related' || option.value.startsWith('related:');
}

export function selectedRelatedChoices(choices, options) {
    return choices.filter(value=>isRelatedOption(options.find(o=>o.value===value) || {value}));
}

export function showExtraPlayOption(option, choices) {
    return !isRelatedOption(option) || !(option.odds<=-200) || choices.includes(option.value);
}

export function expireJaeRequest(ui, now=Date.now()) {
    if(!ui.jaePending || now-(ui.jaeStarted || now)<90000) return false;
    const type=ui.jaeType;
    const reply={day:ui.jaeDay || ui.day,error:type==='alternates'
        ? 'Alt prices did not finish loading. Your selections are saved; use Refresh to retry.'
        : 'Delivery is not confirmed. Click Send again to check the sheet first; saved plays will not be duplicated.'};
    if(type==='alternates') ui.altFeedback=reply;else ui.jaeFeedback=reply;
    ui.jaePending=null;ui.jaeType=null;ui.jaeStarted=null;
    return true;
}

export function noLabel(q) {
    const price=(q.odds>0?'+':'')+q.odds;
    return `NO ${q.n}+ ${q.stat} (U${q.n-.5}) · ${q.venue} ${q.cents}¢ (${price})`;
}

export function relatedNoQuotes(p, today, quotes) {
    if (!today || p.side!=='Under' || !quotes?.length) return [];
    const priority={Exact:0, Nearby:1, Related:2};
    return [...quotes].sort((a,b)=>priority[a.kind]-priority[b.kind]);
}

const noKey=(p,q)=>[p.id,q.stat,q.n].join(':');
export function deliveryGroups(rows, options={}, selected=new Set(), saved=new Set()) {
    const unsent=[], edits=[], sent=[], ready=[];
    for (const p of rows) {
        const delivered=p.jae_sent || p.confidence_edited===false;
        const newQuote=options[p.id]?.no_prices?.some(q=>selected.has(noKey(p,q)) && !saved.has(noKey(p,q)));
        const changed=p.confidence_edited || p.alt_edited || newQuote;
        if(!delivered) unsent.push(p);
        else if(changed) edits.push(p);
        else sent.push(p);
        if(p.status==='Confirmed' && (!delivered || changed)) ready.push(p);
    }
    return {unsent,edits,sent,ready};
}

export function withNoReferences(p, quotes, selected) {
    if(p.side!=='Under' || !quotes?.length) return p;
    const refs=quotes.filter(q=>selected.has(noKey(p,q))).map(({stat,n,start})=>({stat,n,start}));
    return refs.length ? {...p,no_refs:refs} : p;
}

// Keep private review text and full player cards out of outgoing requests.
export function playTerms({savedWarnings,projectionCard,...terms}) {
    return terms;
}

export function appendPlayWarnings(cell, pick, recheck) {
    const saved=Array.isArray(pick.savedWarnings);
    const badges=saved ? pick.savedWarnings : recheck?.odds===pick.odds ? recheck.warnings : null;
    if(!badges?.length) return;
    const group=document.createElement('div');
    group.className='play-warnings';
    const stamp=saved ? pick.savedAt : recheck.at;
    const clock=stamp ? ' · '+new Date(stamp).toLocaleTimeString('en-US',{
        timeZone:'America/Denver',hour:'numeric',minute:'2-digit'})+' MT' : '';
    const source=(saved?'At selection':'Rechecked')+clock;
    group.setAttribute('role','group');
    group.setAttribute('aria-label',pick.player+' '+pick.side+' '+pick.line+' '+pick.stat+' · '+source);
    const when=document.createElement('small');
    when.textContent=source;
    group.append(when);
    for(const {label,color,detail} of badges) {
        const chip=document.createElement('button'), tip=document.createElement('div');
        chip.type='button';
        chip.textContent=label;
        chip.className='review-'+color;
        chip.title='';
        chip.setAttribute('aria-label',label+' · '+source+' · '+detail);
        tip.setAttribute('popover','manual');
        tip.setAttribute('role','tooltip');
        tip.className='saved-preview warning-tip';
        const heading=document.createElement('strong');
        heading.textContent=label+' · '+source;
        const body=document.createElement('span');
        body.textContent=detail;
        tip.append(heading,body);
        bindPlayTip(chip,tip);
        group.append(chip,tip);
    }
    cell.append(group);
}

export default function({data, parentElement, setStateValue}) {
    const root = parentElement.querySelector('section');
    const ui = parentElement.playsUI ||= {day: data.today, pending: null};
    ui.altAttempted ||= {};
    ui.noSelected ||= new Set();
    ui.noSynced ||= new Set();
    ui.showSent ||= {};
    let disposed=false;
    const oddsText = n => (n>0?'+':'')+n;
    const make = (tag, text) => {
        const e = document.createElement(tag);
        if (text != null) e.textContent = text;
        return e;
    };
    const button = (label, click) => {
        const b = make('button', label);
        b.type = 'button';
        b.onclick = click;
        return b;
    };
    const stateFor = day => JSON.parse(localStorage.getItem(SHARE_PREFIX + day) || '{}');
    const store = (day, state) => localStorage.setItem(SHARE_PREFIX + day, JSON.stringify(state));
    const storageFailure = () => {
        root.replaceChildren(make('p', 'This browser could not read or save your shortlist. Allow site storage and reopen Today’s Plays.'));
    };
    function send(type, picks) {
        try {
            const saved = stateFor(ui.day);
            if (!saved.owner) {
                saved.owner = Array.from(crypto.getRandomValues(new Uint8Array(32)), b => b.toString(16).padStart(2,'0')).join('');
                store(ui.day, saved);
            }
            ui.pending = crypto.randomUUID();
            ui.message = '';
            setStateValue('action', {type, nonce: ui.pending, owner:saved.owner, day:ui.day,
                                     picks: type === 'publish' ? picks.map(playTerms) : undefined});
            draw();
        } catch { storageFailure(); }
    }
    const result = data.result;
    if (result && result.nonce !== parentElement.seenPlayReply) {
        parentElement.seenPlayReply = result.nonce;
        ui.pending = null;
        ui.message = result.error || '';
        if (result.url) {
            try {
                const saved = stateFor(result.day);
                // Retain replies already read on this device if the review host restarts.
                const notes = new Map([...(saved.notes || []), ...result.notes].map(n=>[n.id,n]));
                store(result.day, {...saved, url:result.url, notes:[...notes.values()]});
            } catch { storageFailure(); return; }
        }
    }
    const connectionKey = 'nba-props.jae.connection.v1';
    const jaeReply = data.jae;
    if (jaeReply && jaeReply.nonce === ui.jaePending) {
        if (jaeReply.connected) localStorage.setItem(connectionKey, ui.jaeCandidate);
        if (jaeReply.delivered) recordDelivered(localStorage,jaeReply.delivered);
        if (jaeReply.synced) recordDelivered(localStorage,Object.keys(jaeReply.synced));
        for(const key of jaeReply.no_synced || []) ui.noSynced.add(key);
        if (jaeReply.synced) acknowledgeConfidence(localStorage,jaeReply.synced);
        if (jaeReply.alt_synced) acknowledgeAlternates(localStorage,jaeReply.alt_synced);
        if (jaeReply.alt_options) ui.altOptions={...(ui.altOptions || {}),...jaeReply.alt_options};
        if (ui.jaeType==='alternates') ui.altFeedback=jaeReply;
        else ui.jaeFeedback=jaeReply;
        ui.jaeCandidate = null;
        ui.jaePending = null;
        ui.jaeType = null;
    }
    function requestJae(type, connection, picks) {
        if(ui.jaePending) return;
        if(type==='send' && picks.some(p=>heldPlay(localStorage,p.id) ||
            savedPlay(localStorage,p.id)?.status!=='Confirmed')) {draw();return;}
        if(type==='alternates') connection=localStorage.getItem(connectionKey) || '';
        if(type==='send') picks=picks.map(p=>{
            const quotes=ui.altOptions?.[p.id]?.no_prices;
            if(!quotes?.some(q=>ui.noSelected.has(noKey(p,q)) && !ui.noSynced.has(noKey(p,q)))) return p;
            return withNoReferences(p,quotes,ui.noSelected);
        });
        ui.jaePending = crypto.randomUUID();
        ui.jaeType = type;
        ui.jaeStarted = Date.now();ui.jaeDay=ui.day;
        if(type==='alternates') {
            for(const p of picks) ui.altAttempted[p.id]=Date.now();
            ui.altFeedback=null;
        } else ui.jaeFeedback = null;
        if (type === 'connect') ui.jaeCandidate = connection;
        const request={type, nonce:ui.jaePending, day:ui.day, connection, picks:picks.map(playTerms)};
        if(type==='alternates') {
            request.matchups=previewGames(allPicks(localStorage),ui.day);
            request.recheck=picks.filter(p=>!Array.isArray(p.savedWarnings) && !p.jae_sent &&
                p.confidence_edited!==false && data.rechecks?.[p.id]?.odds!==p.odds).map(p=>p.id);
        }
        setStateValue('jae',request);
        draw();
    }
    function maybeLoadAlts() {
        if(disposed || ui.jaePending || !root.getClientRects().length) return;
        const all=allPicks(localStorage);
        const due=alternatesDue(all,ui.altAttempted,ui.day,data.today);
        if(due.length) requestJae('alternates','',due);
        else if(ui.day>=data.today)loadPreviewGames(ui,data,setStateValue,all,ui.day);
    }
    function renderJae(confirmed, hasPicks, allSent) {
        const connection = localStorage.getItem(connectionKey);
        const bar = make('div'); bar.className = 'tools';
        const settings = make('details');
        settings.append(make('summary', connection ? 'Jae sheet connection' : 'Connect Jae’s Google Sheet'));
        const instructions = make('p', 'In the prepared Google Sheet, choose Jae card → Show dashboard connection. Paste it here once per browser.');
        const input = make('input'); input.type = 'password'; input.autocomplete = 'off';
        input.placeholder = 'Private sheet connection'; input.setAttribute('aria-label',input.placeholder);
        const connect = button('Connect sheet', () => requestJae('connect', input.value.trim(), []));
        connect.disabled = !!ui.jaePending;
        settings.append(instructions,input,connect);
        if (allSent) {
            bar.append(make('strong','All plays sent to Jae'));
        } else if (hasPicks) {
            let action;
            if (!confirmed.length) {
                action = button('Choose plays for Jae', () => root.querySelector('.jae-pick')?.focus());
                bar.append(action, make('span', 'Check For Jae beside each play you want to send.'));
            } else if (!connection) {
                action = button('Connect sheet to send', () => {
                    settings.open = true;
                    input.focus();
                });
                bar.append(action, make('span', 'Connect Jae’s Google Sheet in this browser.'));
            } else {
                const count = confirmed.length;
                action = button(`Send ${count} confirmed ${count === 1 ? 'play' : 'plays'} to Jae`, () =>
                    requestJae('send', connection, confirmed));
                action.title = `Checks the selected sportsbook’s price first. Review odds moves of ${data.price_review_cents ?? 5}¢ or more and any prop-line change. Smaller odds moves use the fresh quote.`;
                action.className = 'jae-send';
                bar.append(action);
            }
            action.disabled = !!ui.jaePending;
        }
        root.append(bar,settings);
        if ((ui.jaePending && ui.jaeType!=='alternates') || ui.jaeFeedback?.day === ui.day) {
            const info = make('div'); info.setAttribute('role','status');
            const feedback=ui.jaeFeedback?.day===ui.day ? ui.jaeFeedback : {};
            const changes=feedback.quote_changes || [];
            const unresolved=changes.filter(c=>{
                const p=savedPlay(localStorage,c.id);
                return p?.status==='Confirmed' && (c.kind==='line' ||
                    priceMoveNeedsReview(p.send_quote?.odds ?? p.odds,c.odds,data.price_review_cents ?? 5));
            });
            info.append(make('p', ui.jaePending && ui.jaeType!=='alternates' ? 'Checking sportsbook prices and saving to Jae’s sheet…'
                : changes.length && !unresolved.length ? 'No remaining price changes to review. Click Send again to recheck prices and send.'
                : feedback.error || feedback.message));
            if(unresolved.length) {
                const review=make('div');review.className='quote-review';
                review.append(make('strong','Price / line changes — send paused'));
                for(const c of unresolved) {
                    const item=make('div');item.className='quote-change';
                    item.append(make('p',`${c.player} · ${c.side} ${c.line} ${c.stat}`));
                    item.append(make('p',c.kind==='line'
                        ? `Saved: ${c.side} ${c.line} at ${oddsText(c.saved_odds)} → ${c.book || 'FanDuel'} now: ${c.side} ${c.current_line} at ${oddsText(c.odds)}. Select the new line from Edges if you still want it.`
                        : `Saved: ${oddsText(c.saved_odds)} → ${c.book || 'FanDuel'} now: ${oddsText(c.odds)}. Play-to: ${oddsText(c.saved_worst)} → ${oddsText(c.worst)} if accepted.`));
                    if(c.kind==='price') {
                        const accept=button(`Use ${oddsText(c.odds)} for ${c.player}`,()=>{
                            try { acceptSendQuote(localStorage,c);notifyPicks(ui.day); }
                            catch(error) {ui.jaeFeedback={day:ui.day,error:error.message};draw();}
                        });
                        accept.disabled=!!ui.jaePending;item.append(accept);
                    }
                    const skip=button('Leave off this send',()=>{setPickStatus(localStorage,c.id,'Review');notifyPicks(ui.day);});
                    skip.setAttribute('aria-label','Leave '+c.player+' '+c.side+' '+c.line+' '+c.stat+' off this send');
                    skip.disabled=!!ui.jaePending;item.append(skip);review.append(item);
                }
                info.append(review);
            }
            for (const reason of feedback.skipped || []) info.append(make('p',reason));
            root.append(info);
        }
    }
    const workbook = data.workbook;
    const exportReady = workbook && workbook.nonce === ui.exportNonce && workbook.day === ui.day;
    if (exportReady) {
        ui.exportNonce = null;
        ui.workbook = workbook;
    }
    function resetExport() {
        ui.exportNonce = null;
        ui.workbook = null;
    }
    function draw() {
        try { render(); } catch { storageFailure(); }
    }
    function render() {
        root.replaceChildren();
        const picks = allPicks(localStorage);
        const days = [...new Set([data.today, ui.day, ...picks.map(p => p.day),
            ...Object.keys(localStorage).filter(k=>k.startsWith(SHARE_PREFIX)).map(k=>k.slice(SHARE_PREFIX.length))])].sort().reverse();
        const bar = make('div'); bar.className='tools';
        const dateLabel = make('label','Slate ');
        const dateSelect = make('select');
        for (const day of days) dateSelect.add(new Option(day===data.today ? day+' · Today' : day, day));
        dateSelect.value = ui.day;
        dateSelect.onchange = () => { ui.day=dateSelect.value; ui.message=''; resetExport(); draw(); };
        dateLabel.append(dateSelect); bar.append(dateLabel); root.append(bar);
        const watching=watchRecords(localStorage).filter(r=>r.active && r.pick.day===ui.day);
        if(watching.length) {
            const show=button('Waiting on news ('+watching.length+')',()=>askForNews(null));
            show.title='View private watches. These plays are excluded from sends.';
            bar.append(show);
        }
        const rows = picks.filter(p=>p.day===ui.day).sort((a,b)=>
            a.game.localeCompare(b.game) || b.edge-a.edge);
        const {unsent,edits,sent,ready}=deliveryGroups(rows,ui.altOptions,ui.noSelected,ui.noSynced);
        if(rows.length) {
            bar.append(make('strong',unsent.length+' not sent'),
                make('span',ready.length+' checked for this send'),
                make('span',(sent.length+edits.length)+' already sent'));
            if(edits.length) bar.append(make('strong',edits.length+' with changes'));
        } else root.append(make('p','Choose a confidence level beside a prop in Top Sportsbook Edges to save it here.'));
        renderJae(ready,rows.length>0,rows.length>0 && rows.length===sent.length);
        if (rows.length) {
            const altTools=make('div');altTools.className='tools';
            const loadAlts=button('Refresh alt / related prices',()=>requestJae('alternates','',rows));
            loadAlts.disabled=!!ui.jaePending;
            altTools.append(loadAlts,make('span','Prices load automatically. Check any alts, related plays or NO quotes to include on the card.'));
            root.append(altTools);
            if(ui.jaeType==='alternates') root.append(make('p','Checking prices and delivery status…'));
            else if(ui.altFeedback?.day===ui.day) {
                root.append(make('p',ui.altFeedback.error || ui.altFeedback.message));
                if(ui.altFeedback.check_failed) root.append(make('small','Tracker unavailable. Showing saved delivery confirmations. Refresh prices to retry.'));
                if(ui.altFeedback.skipped?.length) {
                    const details=make('details');details.append(make('summary','Unavailable alt prices'));
                    for(const reason of ui.altFeedback.skipped) details.append(make('p',reason));
                    root.append(details);
                }
            }
            function makeGroup(title, plays, archived=false) {
                if(!plays.length) return;
                const day=ui.day;
                const group=make(archived?'details':'div');
                group.className=archived?'delivery sent':'delivery';
                const heading=make(archived?'summary':'div',title+' ('+plays.length+')');
                heading.className='delivery-title';
                group.append(heading);
                if(archived) {
                    group.open=!!ui.showSent[day];
                    group.ontoggle=()=>{if(group.isConnected) ui.showSent[day]=group.open;};
                    group.append(make('small','Edit confidence, alts or related plays here. Changes move up for your next send.'));
                } else {
                    const checked=plays.filter(p=>p.status==='Confirmed').length;
                    heading.append(make('span',checked+' checked · '+(plays.length-checked)+' unchecked'));
                }
                const scroll=make('div'); scroll.className='play-table';
                const table=make('table'); table.setAttribute('aria-label',title);
                scroll.append(table);group.append(scroll);root.append(group);
                const header=table.createTHead().insertRow();
                for (const title of [archived?'Status':'For Jae','Confidence','Player','Game','Prop','Saved odds','Alts & Related Plays','Sportsbook','Projection','Saved projection gap','Actions']) {
                    const th=make('th',title); th.scope='col'; header.append(th);
                }
                const body=table.createTBody();
                for (const p of plays) {
                    const tr=body.insertRow();
                    if(!archived && p.status==='Confirmed') tr.className='ready';
                    const prop=p.side+' '+p.line+' '+p.stat;
                    const statusCell=tr.insertCell();
                    if(archived) statusCell.append(make('strong','✓ Sent'));
                    else {
                        const check=make('input');
                        check.type='checkbox'; check.className='jae-pick';
                        check.checked=p.status==='Confirmed';
                        check.dataset.pickId=p.id;
                        check.setAttribute('aria-label','For Jae: '+p.player+' '+prop+' ('+p.book+')');
                        check.onchange=()=>{
                            try {
                                setPickStatus(localStorage,p.id,check.checked?'Confirmed':'Review');
                                notifyPicks(p.day);
                                root.querySelector(`.jae-pick[data-pick-id="${CSS.escape(p.id)}"]`)?.focus({preventScroll:true});
                            } catch { storageFailure(); }
                        };
                        statusCell.append(check);
                        if(plays===unsent) {
                            const watch=button('Watch',()=>askForNews(p));
                            watch.disabled=ui.jaeType==='send' && !!ui.jaePending;
                            watch.setAttribute('aria-label','Move '+p.player+' '+prop+' to Waiting on news');
                            statusCell.append(watch);
                        }
                    }
                    const confidence=confidenceSelect('Confidence for '+p.player+' '+prop+' ('+p.book+')', false);
                    confidence.title='Price movement allowed from the main quoted price when sent';
                    confidence.value=String(p.confidence_cents ?? 5);
                    colorConfidence(confidence);
                    confidence.dataset.pickId=p.id;
                    confidence.onchange=()=>{
                        try {
                            saveConfidence(localStorage,p,Number(confidence.value));
                            notifyPicks(p.day);
                            root.querySelector(`select[data-pick-id="${CSS.escape(p.id)}"]`)?.focus({preventScroll:true});
                        } catch { storageFailure(); }
                    };
                    tr.insertCell().append(confidence);
                    const playerCell=tr.insertCell();
                    playerCell.append(projectionName(p,data.previews));
                    appendPlayWarnings(playerCell,p,data.rechecks?.[p.id]);
                    for (const text of [p.game,prop,(p.odds>0?'+':'')+p.odds]) {
                        tr.insertCell().textContent=text;
                    }
                    if(p.model_override) {
                        tr.cells[4].append(make('small','⇄ Your override · model favors '+p.model_side));
                    }
                    if(p.send_quote) tr.cells[5].append(make('small','Reviewed: '+oddsText(p.send_quote.odds)));
                    tr.title=p.quoted ? 'Quote updated '+p.quoted : 'Saved sportsbook quote';
                    const alternate=make('div');alternate.className='alt-options';
                    alternate.append(make('strong','Alts'));
                    alternate.setAttribute('role','group');
                    alternate.setAttribute('aria-label','Alternates for '+p.player+' '+prop);
                    alternate.title=ui.altOptions?.[p.id]?.quoted ? 'FanDuel quotes checked '+ui.altOptions[p.id].quoted : 'Prices load automatically; Refresh retries unavailable prices.';
                    const options=[{label:'Auto — closest standard alt',value:'auto'},...(ui.altOptions?.[p.id]?.options || [])];
                    if(p.side==='Over' && !options.some(o=>o.value==='dd'))
                        options.push({label:'Double-double — check price on Send',value:'dd'});
                    options.push({label:'No alt',value:'none'});
                    const rawChoice=p.alt_choice || 'auto', choices=Array.isArray(rawChoice)?rawChoice:[rawChoice];
                    for(const choice of choices) if(!options.some(o=>o.value===choice))
                        options.push({label:savedAlternateLabel(choice,p),value:choice});
                    const related=make('div');related.className='alt-options';related.setAttribute('role','group');
                    related.append(make('strong','Related Plays'));
                    related.setAttribute('aria-label','Related Plays for '+p.player+' '+prop);
                    const quotes=relatedNoQuotes(p,ui.day===data.today,ui.altOptions?.[p.id]?.no_prices);
                    for (const q of quotes) {
                        const label=make('label'), box=make('input'), key=noKey(p,q);
                        const time=new Date(q.checked).toLocaleTimeString('en-US',{hour:'numeric',minute:'2-digit'});
                        label.title='Checked '+time+' before fees.';
                        box.type='checkbox';box.checked=ui.noSelected.has(key);box.disabled=!!ui.jaePending;
                        box.setAttribute('aria-label',p.player+' · Include NO quote · '+noLabel(q));
                        box.onchange=()=>{
                            if(box.checked) ui.noSelected.add(key);
                            else {ui.noSelected.delete(key);ui.noSynced.delete(key);}
                            if(archived || plays===edits) draw();
                        };
                        label.append(box,make('span',noLabel(q)));
                        related.append(label);
                    }
                    if(quotes.length) {
                        const hint=quotes.every(q=>q.kind==='Related')?'Points only. ':'';
                        related.append(make('small',hint+'NO prices are before fees. Quotes only, no extra bets.'));
                    }
                    const visibleOptions=options.filter(o=>showExtraPlayOption(o,choices));
                    for(const o of visibleOptions) {
                        const isRelated=isRelatedOption(o),target=isRelated?related:alternate;
                        const label=make('label'), box=make('input');box.type='checkbox';
                        box.checked=o.value==='none' ? choices.filter(c=>c!=='none').length===selectedRelatedChoices(choices,options).length : choices.includes(o.value);
                        box.disabled=!!ui.jaePending;
                        box.setAttribute('aria-label',`${p.player} ${prop}: ${o.label}`);
                        box.onchange=()=>{
                            try {
                                const current=savedPlay(localStorage,p.id)?.alt_choice || 'none';
                                let next;
                                if(o.value==='none' && box.checked) {
                                    const keep=selectedRelatedChoices(Array.isArray(current)?current:[current],options);
                                    next=keep.length?keep:'none';
                                } else next=toggleAlternate(current,o.value,box.checked);
                                saveAlternate(localStorage,p,next);notifyPicks(p.day);
                            } catch(error) {ui.jaeFeedback={day:ui.day,error:error.message};draw();}
                        };
                        if(isRelated) label.title=alternate.title;
                        label.append(box,make('span',o.label));target.append(label);
                    }
                    const unavailable=ui.altOptions?.[p.id]?.related_unavailable || [];
                    if(p.side==='Under' && ui.day===data.today && !quotes.length && ui.jaeType!=='alternates')
                        related.append(make('small','No current NO quote. Refresh prices to retry.'));
                    if(unavailable.length) related.append(make('small','No current FD quote: '+unavailable.join(', ')));
                    if(['PTS','REB','AST','3PM','PRA'].includes(p.stat)) {
                        related.append(make('small','FD related plays are graded separately from Alts.'));
                        if(options.some(isRelatedOption) && !visibleOptions.some(isRelatedOption))
                            related.append(make('small','Current FD related prices are −200 or more expensive.'));
                        else if(!options.some(isRelatedOption) && !unavailable.length)
                            related.append(make('small','No FD related prices loaded. Refresh alt / related prices to check availability.'));
                    } else related.append(make('small','No FD related markets for this prop.'));
                    const selection=make('div');selection.className='extra-play-options';selection.append(alternate,related);
                    const selectionCell=tr.insertCell();
                    selectionCell.append(selection);
                    if(plays===edits) {const pending=make('small','Main play sent · changes pending');pending.className='alt-pending';selectionCell.append(pending);}
                    for(const text of [p.book,p.projected.toFixed(2),p.edge.toFixed(2)+'%']) tr.insertCell().textContent=text;
                    if(p.model_override) tr.cells[9].title='Model projection gap for your chosen side at selection; negative means the model favors the other side.';
                    const actions=tr.insertCell();
                    const remove=button('Remove',()=>{
                        try {
                            setPick(localStorage,p,false);
                            notifyPicks(p.day);
                        } catch { storageFailure(); }
                    });
                    remove.setAttribute('aria-label','Remove '+p.player+' '+prop);
                    actions.append(remove);
                }
            }
            makeGroup('Not sent to Jae',unsent);
            makeGroup('Updates to send',edits);
            makeGroup('Sent to Jae',sent,true);

            const docs = make('div');
            docs.className = 'tools';
            const feedback = make('div');
            feedback.setAttribute('role', 'status');
            const copy = button('Copy table for Google Docs', async () => {
                const {html, text} = googleDocsTable(ui.day, rows, CONFIDENCE_TIERS);
                feedback.replaceChildren();
                try {
                    await navigator.clipboard.write([new ClipboardItem({
                        'text/html': new Blob([html], {type: 'text/html'}),
                        'text/plain': new Blob([text], {type: 'text/plain'}),
                    })]);
                    feedback.textContent = 'Table copied. Paste into Google Docs and give partners Editor access to type in the feedback column.';
                } catch {
                    const preview = make('div');
                    preview.className = 'play-table';
                    preview.innerHTML = html;
                    feedback.append(make('p', 'Copy the table below with Ctrl+C or ⌘C, then paste it into your document.'), preview);
                    const range = document.createRange();
                    range.selectNodeContents(preview);
                    const selection = window.getSelection();
                    selection?.removeAllRanges();
                    selection?.addRange(range);
                }
            });
            const newDoc = make('a', 'New Google Doc ↗');
            newDoc.href = 'https://docs.google.com/create';
            newDoc.target = '_blank';
            newDoc.rel = 'noopener noreferrer';
            let excel;
            if (ui.workbook?.base64) {
                excel = make('a', 'Download Excel');
                excel.download = 'Todays-Plays-' + ui.day + '.xlsx';
                excel.href = 'data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,' + ui.workbook.base64;
                feedback.textContent = 'Workbook ready. If the download didn’t start, click Download Excel.';
            } else {
                excel = button(ui.exportNonce ? 'Preparing Excel…' : 'Download Excel', () => {
                    ui.exportNonce = crypto.randomUUID();
                    ui.workbook = null;
                    setStateValue('excel', {nonce: ui.exportNonce, day: ui.day, picks: rows.map(playTerms)});
                    draw();
                });
                excel.disabled = !!ui.exportNonce;
            }
            if (ui.workbook?.error) feedback.textContent = ui.workbook.error;
            docs.append(copy, newDoc, excel);
            root.append(docs, feedback);
        }
        const saved=stateFor(ui.day);
        if (rows.length || saved.url) {
            const share=make('div');share.className='tools';
            const publish=button(saved.url?'Update shared list':'Share app review link',()=>send('publish',rows));
            publish.disabled=!!ui.pending;share.append(publish);
            if (saved.url) {
                const open=make('a','Open partner review');open.href=saved.url;open.target='_blank';open.rel='noopener noreferrer';share.append(open);
                const copy=button('Copy review link',async()=>{
                    try { await navigator.clipboard.writeText(saved.url); copy.textContent='Copied'; }
                    catch {
                        const link=make('input');link.value=saved.url;link.readOnly=true;link.setAttribute('aria-label','Partner review link');
                        share.append(link);link.select();
                    }
                });share.append(copy);
                const refresh=button('Refresh feedback',()=>send('feedback',rows));refresh.disabled=!!ui.pending;share.append(refresh);
            }
            root.append(share,make('p',saved.url?'Partners see the last shared version. Update it after editing picks. The link lasts seven days from the latest update.':
                'Share this slate to let anyone with the link view the saved prices and comment. Only you can confirm or remove picks.'));
            if (saved.notes?.length) {
                const visible = saved.notes.filter(n=>rows.some(p=>p.id===n.play));
                if (visible.length) root.append(make('h4','Partner feedback'));
                for (const item of visible) {
                    const p=rows.find(p=>p.id===item.play);
                    root.append(make('p',item.author+' · '+p.player+' '+p.side+' '+p.line+' '+p.stat+' · '+item.note));
                }
            } else if (saved.url) root.append(make('p','No partner feedback yet.'));
        }
        if(ui.message || ui.pending) {
            const message=make('p',ui.message || 'Updating shared review…');message.setAttribute('role','status');root.append(message);
        }
        // Mark attempts before requesting, so a rerender or unavailable feed
        // cannot create an automatic retry loop. New picks still load promptly.
        queueMicrotask(maybeLoadAlts);
    }
    const onPicks = e => {
        // Follow the slate just selected on Edges, including tomorrow's games.
        if (e?.detail && typeof e.detail==='string') ui.day=e.detail;
        resetExport();
        draw();
    };
    const cleanup=watchPicks(onPicks);
    ui.jaeStarted ||= Date.now();
    const deliveryWatch = setInterval(()=>{if(expireJaeRequest(ui)) draw();},1000);
    const onConnection = e => { if (e.key === connectionKey) draw(); };
    window.addEventListener('storage', onConnection);
    // Streamlit mounts inactive tabs too. Opening Today's Plays changes its
    // size from zero, even when no Python or component rerun occurs.
    const visible=new ResizeObserver(maybeLoadAlts);
    visible.observe(root);
    draw();
    if (exportReady && workbook.base64) root.querySelector('a[download]')?.click();
    return () => { disposed=true;clearInterval(deliveryWatch);visible.disconnect();cleanup(); window.removeEventListener('storage', onConnection); };
}
