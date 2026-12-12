// The default reader runs only in response to a request from the props app.
// Clicking the action on Tabs explicitly pins one tab, including its If/Then choice.
const isSource = url => {try {const u=new URL(url);return u.origin==='https://app.tabsnba.com' && u.pathname.replace(/\/$/,'')==='/projections';}catch{return false;}};
const isModel = url => {try{return new URL(url).origin==='https://cktest2.streamlit.app';}catch{return false;}};
const session=chrome.storage.session;
let pending, generation=0, retryAfter=0;
function resetRead(){
    generation++;
    pending=null;
    retryAfter=0;
}
chrome.action.onClicked.addListener(async tab=>{
    if (!isSource(tab.url) && !isModel(tab.url)) return;
    const {sourceTab}=await session.get('sourceTab');
    resetRead();
    if (sourceTab!=null && sourceTab!==tab.id) {
        await chrome.action.setBadgeText({tabId:sourceTab,text:''}).catch(()=>{});
        await chrome.action.setTitle({tabId:sourceTab,title:''}).catch(()=>{});
    }
    await session.remove(['sourceTab','pinnedSlate']);
    if (isModel(tab.url)) return;
    await session.set({sourceTab:tab.id});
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

async function captureBackground(){
    const url='offscreen.html';
    const contexts=await chrome.runtime.getContexts({
        contextTypes:['OFFSCREEN_DOCUMENT'],documentUrls:[chrome.runtime.getURL(url)]
    });
    if (!contexts.length) {
        await chrome.offscreen.createDocument({url,reasons:['DOM_SCRAPING'],
            justification:'Read the signed-in TabsNBA projections table while your props dashboard is open.'});
    }
    return chrome.runtime.sendMessage({type:'tabs-offscreen-read-v1'});
}

const failed=error=>({ok:false,error});
async function compare(token){
    const {sourceTab,pinnedSlate}=await session.get(['sourceTab','pinnedSlate']);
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
        connection='background';
        if (Date.now()>=retryAfter) {
            try { result=await captureBackground(); } catch { /* embedded page unavailable */ }
            if (!result || result.frameUnavailable) retryAfter=Date.now()+60000;
        }
        if (!result || result.frameUnavailable) {
            // Some profiles block embedded sign-in. Never open a visible tab or
            // guess which of several existing scenarios the user wants.
            const tabs=(await chrome.tabs.query({url:'https://app.tabsnba.com/projections*'})).filter(tab=>isSource(tab.url));
            if (tabs.length>1) return failed('Background sync unavailable. Click the connector on the TabsNBA tab with your chosen scenario.');
            if (!tabs.length) return failed('Background sync unavailable. Check your TabsNBA sign-in in this Chrome profile. If embedded access is blocked, keep Projections open.');
            connection='open';
            try {result=await captureTab(tabs[0].id);}
            catch {return failed('Refresh the open TabsNBA projections page to reconnect it.');}
        }
        if (pinnedSlate && result?.snapshot?.slate_date===pinnedSlate) {
            return failed('Your selected scenario tab closed. Reconnect that scenario or click the connector on this dashboard to use automatic sync.');
        }
    }
    if (token!==generation) return failed('Tabs source changed. Checking again shortly.');
    if (!result || JSON.stringify(result).length>300000) return failed('Tabs returned an invalid comparison.');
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
    if (message?.type!=='tabs-minutes-read-v1' || sender.id!==chrome.runtime.id || !isModel(sender.url) ||
        (sender.tab?.url && !isModel(sender.tab.url))) return;
    readOnce().then(reply);
    return true;
});
