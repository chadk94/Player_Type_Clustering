// Every valid request gets a reply, including rerenders during a pending read.
let pending, lastRequest=0;
window.addEventListener('message',async event=>{
    const msg=event.data;
    if (event.source!==window || event.origin!==location.origin || msg?.channel!=='nba-tabs-minutes-v1' || msg.type!=='request' || typeof msg.id!=='string' || !msg.id || msg.id.length>80) return;
    if (!pending || (pending.done && Date.now()-lastRequest>=1000)) {
        const read={done:false};
        lastRequest=Date.now();
        read.promise=Promise.resolve().then(()=>chrome.runtime.sendMessage({type:'tabs-minutes-read-v1'}))
            .catch(()=>({ok:false,error:'Refresh the prop model to reconnect the Chrome extension.'}))
            .finally(()=>{read.done=true;});
        pending=read;
    }
    const result=await pending.promise;
    window.postMessage({channel:'nba-tabs-minutes-v1',type:'response',id:msg.id,result},location.origin);
});
