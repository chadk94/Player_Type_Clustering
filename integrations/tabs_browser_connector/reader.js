/* Read projection controls only. No network calls, cookies or hidden application state. */
function tabsSnapshot(doc, now = new Date(), allowSaved = false) {
    const text = doc.body.innerText;
    if (text.includes('No projections yet')) {
        const release=text.match(/They drop at (\d{1,2}:\d{2} [AP]M [PMCE]T) on game days/i);
        const when=release ? ' Scheduled for '+release[1]+'.' : '';
        throw Object.assign(Error('Tabs has not published this slate yet.'+when+' Minutes checks are pending.'), {unpublished:true});
    }
    if (!text.includes('No changes yet: these are Tabs numbers'))
        throw Error('Tabs has personal edits, or the projections are not loaded. Use an unedited Tabs view for an independent comparison.');
    if (doc.querySelector('#sd')?.checked)
        throw Error('Turn off Showdown CPT in Tabs before comparing minutes.');
    const chips = doc.querySelector('#scenChips');
    if (!chips) throw Error('The Tabs scenario controls have changed; comparison is unchecked.');
    const scenario = chips.innerText.replace(/[×✕]/g, '').replace(/\s+/g, ' ').trim() || 'Default';
    const months = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'];
    const clock = text.match(/\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+(\d{1,2})\s+(\d{4})\s+(\d{1,2}):(\d{2})\s*(AM|PM)\b/);
    const slate = text.match(/\b(?:MON|TUE|WED|THU|FRI|SAT|SUN),\s*(\d{1,2})\/(\d{1,2})\s*·/);
    const published = text.match(/Last updated\s+(\d{1,2}):(\d{2})\s*(AM|PM)\s+(MST|MDT|EST|EDT|PST|PDT|CST|CDT)\b/i);
    if (!clock || !slate || !published) throw Error('Could not verify the Tabs slate date and update time.');
    const offsets = {MST:7,MDT:6,EST:5,EDT:4,PST:8,PDT:7,CST:6,CDT:5};
    const hour = (h, ampm) => Number(h)%12 + (ampm.toUpperCase()==='PM' ? 12 : 0);
    const year = Number(clock[3]), month = months.indexOf(clock[1]), day = Number(clock[2]);
    const localDay = Date.UTC(year, month, day);
    // Match the selected slate across New Year rather than silently assigning today's date.
    const candidates = [year-1,year,year+1].map(y=>Date.UTC(y,Number(slate[1])-1,Number(slate[2])));
    candidates.sort((a,b)=>Math.abs(a-localDay)-Math.abs(b-localDay));
    const slateDate = new Date(candidates[0]).toISOString().slice(0,10);
    const offset = offsets[published[4].toUpperCase()];
    let updated = localDay + (hour(published[1],published[3])+offset)*3600000 + Number(published[2])*60000;
    // A previous day's last update can remain visible after local midnight.
    if (hour(published[1],published[3])*60+Number(published[2]) > hour(clock[4],clock[6])*60+Number(clock[5])) updated -= 86400000;
    const age=now.getTime()-updated;
    const savedOnly=age>7200000;
    if (age<0 || age>12*3600000 || (savedOnly && (!allowSaved || candidates[0]!==localDay)))
        throw Object.assign(Error('Tabs has no recent update for this slate. Live checks are pending.'),{expired:true});
    const table = [...doc.querySelectorAll('table')].find(t=>{
        const head=[...t.querySelectorAll('tr')[0]?.querySelectorAll('th')||[]].map(c=>c.innerText.trim());
        return head.includes('PLAYER') && head.includes('TEAM') && head.includes('OPP') && head.some(h=>/^MIN\b/.test(h));
    });
    if (!table) throw Error('The Tabs minutes table is not available.');
    const allRows=[...table.querySelectorAll('tr')];
    const headers=[...allRows[0].querySelectorAll('th')].map(c=>c.innerText.replace(/[▾▴▼▲↑↓↕]/g,'').trim());
    const col = name=>headers.indexOf(name), rows=[];
    for (const tr of allRows.slice(1)) {
        if (!tr.getClientRects().length) continue;
        const cells=[...tr.querySelectorAll('td')];
        if (!cells.length) continue;
        const label=cells[col('PLAYER')]?.innerText.trim();
        const input=tr.querySelector('input[aria-label^="Minutes for "]');
        // Status badges can touch the surname in innerText ("MobleyOUT").
        // Read the explicit badge and name separately, excluding photo initials.
        const badge=cells[col('PLAYER')]?.querySelector('.tag.out');
        const out=!input && (badge?.innerText.trim()==='OUT' || /\bOUT\b/.test(label || ''));
        // Only explicitly labeled OUT rows get zero. Omitted/unknown rows stay absent.
        if (!input && !out) throw Error('A Tabs player row has no verifiable minutes.');
        const playerName=cells[col('PLAYER')]?.querySelector('[data-pn]')?.innerText.trim();
        const Player=input ? input.getAttribute('aria-label').slice(12).trim() : playerName || label.split(/\bOUT\b/)[0].trim();
        const raw=input ? input.value.trim() : '0';
        const minutes=Number(raw);
        const Team=cells[col('TEAM')]?.innerText.trim(), Opp=cells[col('OPP')]?.innerText.trim();
        if (!Player || Player.length>100 || !raw || !Number.isFinite(minutes) || minutes<0 || minutes>48 || !/^[A-Z]{2,3}$/.test(Team||'') || !/^[A-Z]{2,3}$/.test(Opp||''))
            throw Error('A Tabs minutes row could not be verified.');
        // Use displayed raw stat totals, never FPTS, percentages or prop edges.
        // Missing cells stay missing so an older connector still supplies minutes.
        const stats={};
        for (const stat of ['PTS','REB','AST','3PM','STL','BLK','TOV']) {
            const rawStat=cells[col(stat)]?.innerText.trim();
            if (!out && rawStat && /^\d+(?:\.\d+)?$/.test(rawStat)) {
                const value=Number(rawStat);
                if (Number.isFinite(value)) stats[stat]=value;
            }
        }
        rows.push({Player,Team,Opp,minutes,status:out?'Out':'Projected',...stats});
    }
    if (!rows.length || rows.length>600) throw Error('No usable players are displayed in Tabs. Clear its player/team filters.');
    const scope=doc.querySelector('#game');
    return {schema:1,source:'TabsNBA',source_url:'https://app.tabsnba.com/projections',connector_version:'0.5.6',
        ...(savedOnly?{saved_only:true}:{}),
        slate_date:slateDate,scenario,source_updated_at:new Date(updated).toISOString(),
        observed_at:now.toISOString(),manual_edits:false,
        scope:scope?.options[scope.selectedIndex]?.textContent?.trim()||'Displayed players',rows};
}

function tabsCapture(doc, now = new Date(), allowSaved = false) {
    const projections = doc.querySelector('[aria-label="View"] button[data-v="proj"]');
    const active = doc.querySelector('[aria-label="View"] button[aria-pressed="true"]') ||
        doc.querySelector('[aria-label="View"] button[data-v="props"]');
    if (active===projections || active?.getAttribute('aria-pressed') !== 'true')
        return tabsSnapshot(doc, now, allowSaved);
    if (!projections) throw Error('Tabs view controls have changed; minutes could not be verified.');
    const win = doc.defaultView;
    const x = win?.scrollX, y = win?.scrollY, focus = doc.activeElement;
    const scrollers = [...doc.querySelectorAll('.scroll')].map(element=>({element,
        left:element.scrollLeft,top:element.scrollTop}));
    // Props omits players without lines and OUT players. Read the complete projection
    // table through Tabs' own view controls, then restore the view in this same task,
    // before the browser paints. Never change filters, scenario or minute inputs.
    // Do not await here or substitute an older snapshot on failure: new publication
    // times and availability changes must come from the fresh full table.
    try {
        projections.click();
        if (projections.getAttribute('aria-pressed') !== 'true')
            throw Error('Tabs could not open its full minutes table. Comparison remains unchecked.');
        return tabsSnapshot(doc, now, allowSaved);
    } finally {
        active.click();
        for (const {element,left,top} of scrollers) {
            if (element.isConnected) {element.scrollLeft=left;element.scrollTop=top;}
        }
        if (focus?.isConnected && doc.activeElement !== focus) focus.focus({preventScroll:true});
        if (win && (win.scrollX !== x || win.scrollY !== y)) win.scrollTo({left:x,top:y,behavior:'instant'});
    }
}

function readTable() {
    try {
        const now=new Date();
        const snapshot=tabsCapture(document,now,true);
        const today=new Intl.DateTimeFormat('sv-SE',{timeZone:'America/New_York',
            year:'numeric',month:'2-digit',day:'2-digit'}).format(now);
        const result={ok:true,snapshot};
        if (snapshot.slate_date!==today) result.wrongSlate=true;
        if (typeof performance!=='undefined' && performance.now()>=300000) result.agingPage=true;
        return result;
    }
    catch(error) {
        const result={ok:false,error:String(error.message).slice(0,250),unpublished:error.unpublished===true};
        if (error.expired) result.expired=true;
        if (typeof performance!=='undefined' && performance.now()>=300000) result.agingPage=true;
        return result;
    }
}

if (typeof chrome !== 'undefined' && chrome.runtime && /^\/projections\/?$/.test(location.pathname)) {
    const extensionOrigin=chrome.runtime.getURL('').slice(0,-1);
    if (window.top===window) {
        chrome.runtime.onMessage.addListener((message,sender,reply)=>{
            if (message?.type==='tabs-minutes-capture-v1' && sender.id===chrome.runtime.id) reply(readTable());
        });
    } else if (location.ancestorOrigins[0]===extensionOrigin) {
        // Bind requests to this document, not a window that can navigate away.
        const {port1,port2}=new MessageChannel();
        port1.onmessage=({data:msg})=>{
            if (msg?.type!=='tabs-frame-capture-v1' || typeof msg.id!=='string') return;
            const result=readTable();
            if (!result.ok && !document.body.innerText.includes('No projections yet') &&
                !document.querySelector('input[aria-label^="Minutes for "]')) result.loading=true;
            port1.postMessage({type:'tabs-frame-result-v1',id:msg.id,result});
        };
        window.parent.postMessage({type:'tabs-frame-ready-v1'},extensionOrigin,[port2]);
    }
}
