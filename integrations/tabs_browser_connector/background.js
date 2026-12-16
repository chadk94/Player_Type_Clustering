// The default reader runs only in response to a request from the props app.
// Clicking the action on Tabs explicitly pins one tab, including its If/Then choice.
const isSource = url => {try {const u=new URL(url);return u.origin==='https://app.tabsnba.com' && u.pathname.replace(/\/$/,'')==='/projections';}catch{return false;}};
const isModel = url => {try{return new URL(url).origin==='https://cktest2.streamlit.app';}catch{return false;}};
const projectionsUrl='https://app.tabsnba.com/projections';
const projectionTabs=async ()=>(await chrome.tabs.query({url:projectionsUrl+'*'})).filter(tab=>isSource(tab.url));
const session=chrome.storage.session;
let pending, generation=0, retryAfter=0, opening;
function resetRead(){
    generation++;
    pending=null;
    retryAfter=0;
    newsRetryAfter=0;
    lineupRetryAfter=0;
}
chrome.action.onClicked.addListener(async tab=>{
    if (!isSource(tab.url) && !isModel(tab.url)) return;
    const {sourceTab,needsSource}=await session.get(['sourceTab','needsSource']);
    resetRead();
    if (sourceTab!=null && sourceTab!==tab.id) {
        await chrome.action.setBadgeText({tabId:sourceTab,text:''}).catch(()=>{});
        await chrome.action.setTitle({tabId:sourceTab,title:''}).catch(()=>{});
    }
    await session.remove(['sourceTab','pinnedSlate']);
    if (isModel(tab.url)) {
        // Only an explicit toolbar click can open a page. Rechecking the
        // connection, closing the helper or switching games never opens one.
        if (sourceTab!=null || !needsSource) return;
        opening ??= (async()=>{
            if (!(await projectionTabs()).length) {
                await chrome.tabs.create({url:projectionsUrl,windowId:tab.windowId,active:false});
            }
            await session.remove('needsSource');
            retryAfter=Date.now()+60000;
        })().finally(()=>{opening=null;});
        await opening;
        return;
    }
    await session.set({sourceTab:tab.id,needsSource:false});
    await chrome.action.setBadgeBackgroundColor({tabId:tab.id,color:'#177b54'});
    await chrome.action.setBadgeText({tabId:tab.id,text:'ON'});
    await chrome.action.setTitle({tabId:tab.id,title:'Using this scenario. Click the connector on the props dashboard to return to automatic sync.'});
});
chrome.tabs.onRemoved.addListener(async id=>{
    if ((await session.get('sourceTab')).sourceTab===id) {
        await session.remove('sourceTab');
        resetRead();
    }
});

async function captureTab(id){
    const tab=await chrome.tabs.get(id);
    if (!isSource(tab.url)) throw Error('Source moved');
    return chrome.tabs.sendMessage(id,{type:'tabs-minutes-capture-v1'},{frameId:0});
}

async function ensureDocument(){
    const url='offscreen.html';
    const contexts=await chrome.runtime.getContexts({
        contextTypes:['OFFSCREEN_DOCUMENT'],documentUrls:[chrome.runtime.getURL(url)]
    });
    if (!contexts.length) {
        await chrome.offscreen.createDocument({url,reasons:['DOM_SCRAPING'],
            justification:'Read signed-in TabsNBA projections, starting lineups or injury updates while your props dashboard is open.'});
    }
}
let creating;
async function captureBackground(type='tabs-offscreen-read-v1'){
    // Both components may start at the same time. Chrome permits one document.
    creating ??= ensureDocument().finally(()=>{creating=null;});
    await creating;
    return chrome.runtime.sendMessage({type});
}

let pendingNews, newsRetryAfter=0;
async function readNews(){
    // A separate frame avoids reading a user's search results or changing their filters.
    if (Date.now()>=newsRetryAfter) {
        try {
            const result=await captureBackground('tabs-offscreen-news-v1');
            if (result?.ok && Array.isArray(result.events)) return result;
        } catch { /* use an open unfiltered page if embedding fails */ }
        newsRetryAfter=Date.now()+60000;
    }
    for (const tab of await chrome.tabs.query({url:'https://app.tabsnba.com/*'})) {
        if (tab.url!=='https://app.tabsnba.com/#alerts') continue;
        try {
            const result=await chrome.tabs.sendMessage(tab.id,{type:'tabs-news-capture-v1'},{frameId:0});
            if (result?.ok) return result;
        } catch { /* page was closed or extension was reloaded */ }
    }
    return {ok:false};
}

// Keep the 30-second lineup check separate from the 5-second injury feed.
let pendingLineups, lineupRetryAfter=0;
async function readLineups(){
    const valid=r=>r?.ok && Array.isArray(r.lineups) && r.lineups.length>0 && r.lineups.length<=30;
    if (Date.now()>=lineupRetryAfter) {
        try {
            const result=await captureBackground('tabs-offscreen-lineups-v1');
            if (valid(result)) return result;
        } catch { /* use an open lineup page if embedding fails */ }
        lineupRetryAfter=Date.now()+60000;
    }
    for (const tab of await chrome.tabs.query({url:'https://app.tabsnba.com/*'})) {
        if (tab.url!=='https://app.tabsnba.com/#lineups') continue;
        try {
            const result=await chrome.tabs.sendMessage(tab.id,{type:'tabs-lineups-capture-v1'},{frameId:0});
            if (valid(result)) return {...result,connection:'open'};
        } catch { /* stale page after an extension reload */ }
    }
    return {ok:false};
}

const failed=error=>({ok:false,error});
async function compare(token){
    const {sourceTab,pinnedSlate,needsSource}=await session.get(['sourceTab','pinnedSlate','needsSource']);
    let result, connection;
    if (sourceTab!=null) {
        connection='selected';
        try { result=await captureTab(sourceTab); }
        catch {return failed('Refresh the selected TabsNBA page, or click the connector on the props dashboard to return to automatic sync.');}
        if (token===generation && result?.ok && result.snapshot?.slate_date) {
            const day=result.snapshot.scenario==='Default' ? null : result.snapshot.slate_date;
            if (day!==pinnedSlate) await session.set({pinnedSlate:day});
        }
    } else {
        // Prefer one open, unedited default slate. A filtered view or an
        // unpinned scenario must not replace a working default comparison.
        const tabs=await projectionTabs();
        let openResult;
        if (tabs.length===1) {
            try {openResult=await captureTab(tabs[0].id);} catch { /* try the hidden reader */ }
            const snapshot=openResult?.snapshot;
            if (openResult?.unpublished || (openResult?.ok && snapshot?.scenario==='Default' &&
                snapshot.scope==='All games' && !snapshot.saved_only && !snapshot.manual_edits)) {
                result=openResult;
                connection='open';
            }
        }
        if (!result && Date.now()>=retryAfter) {
            connection='background';
            try { result=await captureBackground(); } catch { /* embedded page unavailable */ }
            if (!result || result.frameUnavailable) retryAfter=Date.now()+60000;
        }
        if (!result || result.frameUnavailable) {
            // A failed background check alone never opens a page or selects a scenario.
            if (tabs.length>1) return failed('Background sync unavailable. Click the connector on the TabsNBA tab with your chosen scenario.');
            if (!tabs.length) {
                if (pinnedSlate) return failed('Your selected scenario tab closed. Reconnect that scenario or click the connector on this dashboard to use automatic sync.');
                if (token===generation && !needsSource) await session.set({needsSource:true});
                return failed('Background sync unavailable. Click the T extension on this dashboard to open TabsNBA Projections in an inactive tab. Check your TabsNBA sign-in if prompted.');
            }
            if (!openResult) return failed('Refresh the open TabsNBA projections page to reconnect it.');
            connection='open';
            result=openResult;
        }
        if (pinnedSlate && result?.snapshot?.slate_date===pinnedSlate) {
            return failed('Your selected scenario tab closed. Reconnect that scenario or click the connector on this dashboard to use automatic sync.');
        }
    }
    if (token!==generation) return failed('Tabs source changed. Checking again shortly.');
    if (!result || JSON.stringify(result).length>300000) return failed('Tabs returned an invalid comparison.');
    if (needsSource) await session.remove('needsSource');
    if (result.unpublished && !result.ok) {
        const via={background:'background sync',open:'open tab',selected:'selected tab'}[connection];
        return failed('TabsNBA connected via '+via+' · Connector '+chrome.runtime.getManifest().version+'. '+result.error);
    }
    return {...result,connection};
}

function readOnce(){
    if (pending) return pending;
    let timer;
    const timeout=new Promise(resolve=>{
        timer=setTimeout(()=>resolve(failed('TabsNBA is taking too long. Retrying automatically.')),16000);
    });
    const read=Promise.race([compare(generation),timeout])
        .catch(()=>failed('Chrome could not read TabsNBA. Check the connector and your TabsNBA sign-in.'))
        .finally(()=>{clearTimeout(timer);if(pending===read) pending=null;});
    pending=read;
    return read;
}
chrome.runtime.onMessage.addListener((message,sender,reply)=>{
    if (sender.id!==chrome.runtime.id || !isModel(sender.url) ||
        (sender.tab?.url && !isModel(sender.tab.url))) return;
    if (message?.type==='tabs-lineups-read-v1') {
        pendingLineups ??= readLineups().catch(()=>({ok:false})).finally(()=>{pendingLineups=null;});
        pendingLineups.then(reply);
    } else if (message?.type==='tabs-news-read-v1') {
        pendingNews ??= readNews().catch(()=>({ok:false})).finally(()=>{pendingNews=null;});
        pendingNews.then(reply);
    } else if (message?.type==='tabs-minutes-read-v1') readOnce().then(reply);
    else return;
    return true;
});
