// Isolated readers for the normal signed-in projections and news pages. Never alter framing rules or read credentials.
const SITE='https://app.tabsnba.com';
function makeReader(path, readyType) {
    let page, opened=0, idle, pending, port, request;
    function release(){
        port?.close();
        port=null;
        page?.remove();
        page=null;
    }

    // The initial iframe belongs to the extension, and a blocked or redirected
    // frame may never belong to Tabs. Only the loaded reader can supply this port.
    window.addEventListener('message',event=>{
        if (!page || event.source!==page.contentWindow || event.origin!==SITE ||
            event.data?.type!==readyType || event.ports?.length!==1) return;
        port?.close();
        const reader=port=event.ports[0];
        reader.onmessage=({data})=>{
            if (reader!==port || !request || data?.type!=='tabs-frame-result-v1' ||
                data.id!==request.id || !data.result) return;
            if (data.result.loading) request.retry();
            else request.finish(data.result);
        };
        request?.ask();
    });

    function read(){
        clearTimeout(idle);
        idle=setTimeout(release, 120000);
        if (!page || Date.now()-opened>=300000) {
            release();
            page=document.createElement('iframe');
            page.width='1700';
            page.height='1100';
            page.src=SITE+path;
            opened=Date.now();
            document.body.appendChild(page);
        }
        return new Promise(resolve=>{
            const id=crypto.randomUUID();
            let retry;
            const finish=result=>{
                clearTimeout(timeout);
                clearTimeout(retry);
                request=null;
                resolve(result);
            };
            const ask=()=>{
                clearTimeout(retry);
                port?.postMessage({type:'tabs-frame-capture-v1',id});
            };
            const timeout=setTimeout(()=>{
                release();
                finish({ok:false,frameUnavailable:true});
            },9500);
            request={id,ask,finish,retry:()=>{clearTimeout(retry);retry=setTimeout(ask,350);}};
            ask();
        });
    }
    return () => pending ??= read().finally(()=>{ pending=null; });
}
const projections=makeReader('/projections','tabs-frame-ready-v1');
const lineups=makeReader('/#lineups','tabs-lineups-ready-v1');
const news=makeReader('/#alerts','tabs-news-ready-v1');
chrome.runtime.onMessage.addListener((msg,sender,reply)=>{
    if (sender.id!==chrome.runtime.id || sender.tab ||
        (sender.url && sender.url!==chrome.runtime.getURL('background.js'))) return;
    const capture=msg?.type==='tabs-offscreen-lineups-v1' ? lineups :
        msg?.type==='tabs-offscreen-news-v1' ? news :
        msg?.type==='tabs-offscreen-read-v1' ? projections : null;
    if (!capture) return;
    capture().then(reply,()=>reply({ok:false,frameUnavailable:true}));
    return true;
});
