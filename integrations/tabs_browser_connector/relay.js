// Every valid request gets a reply, including rerenders during a pending read.
const requests=new Map();
chrome.runtime.onMessage?.addListener((msg,sender,reply)=>{
    const channel='nba-tabs-minutes-v1';
    if (sender.id!==chrome.runtime.id || sender.tab || msg?.type!=='tabs-toolbar-sync-v1' ||
        !requests.has(channel)) return;
    requests.delete(channel);
    window.postMessage({channel,type:'retry'},location.origin);
    reply({requested:true});
});
const channels=new Map([
    ['nba-tabs-minutes-v1','tabs-minutes-read-v1'],
    ['nba-tabs-news-v1','tabs-news-read-v1'],
    ['nba-tabs-lineups-v1','tabs-lineups-read-v1']
]);
window.addEventListener('message',async event=>{
    const msg=event.data;
    if (event.source!==window || event.origin!==location.origin || !channels.has(msg?.channel) || msg.type!=='request' || typeof msg.id!=='string' || !msg.id || msg.id.length>80) return;
    const channel=msg.channel;
    let pending=requests.get(channel);
    if (!pending || (pending.done && Date.now()-pending.started>=1000)) {
        const read={done:false,started:Date.now()};
        const reconnect={ok:false,error:'Refresh the prop model and any open TabsNBA Projections page after reloading the extension.'};
        read.promise=Promise.resolve().then(()=>chrome.runtime?.id ?
            chrome.runtime.sendMessage({type:channels.get(channel)}) : reconnect)
            .catch(()=>reconnect)
            .finally(()=>{read.done=true;});
        requests.set(channel,read);
        pending=read;
    }
    const result=await pending.promise;
    window.postMessage({channel,type:'response',id:msg.id,result},location.origin);
});
