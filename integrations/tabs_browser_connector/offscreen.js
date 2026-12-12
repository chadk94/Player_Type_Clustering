// A normal signed-in projections page. Never alter framing rules or read credentials.
const SITE='https://app.tabsnba.com';
let page, opened=0, idle, pending;
function release(){
    page?.remove();
    page=null;
}
function read(){
    clearTimeout(idle);
    idle=setTimeout(release, 120000);
    if (!page || Date.now()-opened>=300000) {
        release();
        page=document.createElement('iframe');
        page.width='1700';
        page.height='1100';
        page.src=SITE+'/projections';
        opened=Date.now();
        document.body.appendChild(page);
    }
    return new Promise(resolve=>{
        const id=crypto.randomUUID();
        const finish=result=>{
            clearTimeout(timeout);
            clearInterval(timer);
            window.removeEventListener('message',receive);
            resolve(result);
        };
        const receive=event=>{
            if (event.source!==page?.contentWindow || event.origin!==SITE ||
                event.data?.type!=='tabs-frame-result-v1' || event.data.id!==id) return;
            const result=event.data.result;
            if (result && !result.loading) finish(result);
        };
        const ask=()=>page?.contentWindow.postMessage({type:'tabs-frame-capture-v1',id},SITE);
        window.addEventListener('message',receive);
        const timer=setInterval(ask,350);
        const timeout=setTimeout(()=>{
            release();
            finish({ok:false,frameUnavailable:true});
        },9500);
        ask();
    });
}
chrome.runtime.onMessage.addListener((msg,sender,reply)=>{
    if (msg?.type!=='tabs-offscreen-read-v1' || sender.id!==chrome.runtime.id ||
        sender.tab || (sender.url && sender.url!==chrome.runtime.getURL('background.js'))) return;
    pending ??= read().finally(()=>{ pending=null; });
    pending.then(reply,()=>reply({ok:false,frameUnavailable:true}));
    return true;
});
