// Keep polling in Chrome. Only a change in structured status events wakes Streamlit.
export default function({data,parentElement,setStateValue}) {
    const channel='nba-tabs-news-v1';
    const status=parentElement.querySelector('[role=status]');
    window.nbaTabsNewsCleanup?.();
    const fingerprint=events=>JSON.stringify(events,['team','opponent','day','player','status','at']);
    let previous=fingerprint(data.previous),waiting=null,timeout,closed=false;
    function request() {
        if (closed || waiting) return;
        waiting=crypto.randomUUID();
        timeout=setTimeout(()=>{
            waiting=null;
            status.textContent='The Feed unavailable · Check connector 0.5.0 or newer. NBA checks continue.';
        },12000);
        window.postMessage({channel,type:'request',id:waiting},location.origin);
    }
    function receive(event) {
        const msg=event.data;
        if (closed || !waiting || event.source!==window || event.origin!==location.origin ||
            msg?.channel!==channel || msg.type!=='response' || msg.id!==waiting) return;
        clearTimeout(timeout);
        waiting=null;
        const result=msg.result;
        if (!result?.ok || !Array.isArray(result.events) || result.events.length>60) {
            status.textContent='The Feed unavailable · Check your TabsNBA sign-in or open Alerts. NBA checks continue.';
            return;
        }
        status.textContent='TabsNBA · The Feed connected · Early alerts only';
        const current=fingerprint(result.events);
        if (current!==previous && current.length<20000) {
            previous=current;
            setStateValue('result',JSON.parse(current));
        }
    }
    window.addEventListener('message',receive);
    window.addEventListener('focus',request);
    const timer=setInterval(request,5000);
    window.nbaTabsNewsCleanup=()=>{
        closed=true;
        clearInterval(timer);
        clearTimeout(timeout);
        window.removeEventListener('message',receive);
        window.removeEventListener('focus',request);
    };
    request();
    return window.nbaTabsNewsCleanup;
}
