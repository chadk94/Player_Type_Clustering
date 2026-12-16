// Share the existing signed-in Feed reader, including when projections are unpublished.
// Only a change to the starting groups wakes the full dashboard.
export default function({data,setStateValue}) {
    const channel='nba-tabs-news-v1';
    const fingerprint=rows=>JSON.stringify(rows,['team','opponent','day','status','names']);
    let previous=fingerprint(data.previous), waiting, timer, failures=0, closed=false;
    function publish(rows) {
        const next=fingerprint(rows);
        if(next!==previous && next.length<=30000) {
            previous=next;
            setStateValue('lineups',JSON.parse(next));
        }
    }
    function unavailable() {
        waiting=null;
        if(++failures>=3)publish([]);
    }
    function request() {
        if(closed || waiting)return;
        waiting=crypto.randomUUID();
        timer=setTimeout(unavailable,15000);
        window.postMessage({channel,type:'request',id:waiting},location.origin);
    }
    function receive(event) {
        const msg=event.data;
        if(!waiting || closed || event.source!==window || event.origin!==location.origin ||
           msg?.channel!==channel || msg.type!=='response' || msg.id!==waiting)return;
        clearTimeout(timer);
        waiting=null;
        const cards=msg.result?.lineups;
        if(!msg.result?.ok || !Array.isArray(cards) || !cards.length || cards.length>30)return unavailable();
        failures=0;
        publish(cards);
    }
    window.addEventListener('message',receive);
    window.addEventListener('focus',request);
    const poll=setInterval(request,30000);
    request();
    return ()=>{
        closed=true;
        clearTimeout(timer);
        clearInterval(poll);
        window.removeEventListener('message',receive);
        window.removeEventListener('focus',request);
    };
}
