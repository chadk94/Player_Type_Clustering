export const SAVED_TABS_KEY='nba-tabs-last-valid-minutes-v1';

export function readSavedTabs(storage) {
    try {
        const text=storage?.getItem(SAVED_TABS_KEY);
        if (!text || text.length>900000) return null;
        const snapshot=JSON.parse(text);
        return (snapshot?.schema===1 && Array.isArray(snapshot.rows)) ||
            (snapshot?.schema===2 && Array.isArray(snapshot.snapshots) && snapshot.snapshots.length<=90) ? snapshot : null;
    } catch {return null;}
}

export function saveValidatedTabs(storage,snapshot) {
    // Only the Python-validated acknowledgement is persisted, never a raw feed reply.
    try {if (snapshot) storage?.setItem(SAVED_TABS_KEY,JSON.stringify(snapshot));} catch {}
}

export default function({data,parentElement,setStateValue}) {
    const status=parentElement.querySelector('[role=status]');
    const button=parentElement.querySelector('button');
    // One listener across rerenders; heartbeats do not rerun the dashboard.
    window.nbaTabsBridgeCleanup?.();
    const canonical=value=>value && typeof value==='object' ? (Array.isArray(value) ? value.map(canonical) : Object.fromEntries(Object.keys(value).sort().map(key=>[key,canonical(value[key])]))) : value;
    const snapshotKey=snapshot=>snapshot?.schema===2 ? {...snapshot,snapshots:snapshot.snapshots.map(snapshotKey)} : snapshot ? {...snapshot,observed_at:null,
        rows:[...(snapshot.rows||[])].sort((a,b)=>JSON.stringify(canonical(a)).localeCompare(JSON.stringify(canonical(b))))} : snapshot;
    const fingerprint=value=>JSON.stringify(canonical(value ? {...value,
        snapshot:snapshotKey(value.snapshot),saved_snapshot:snapshotKey(value.saved_snapshot)} : value));
    let storage;try {storage=localStorage;} catch {}
    const saved=data.saved_snapshot || readSavedTabs(storage);
    saveValidatedTabs(storage,data.saved_snapshot);
    let last=fingerprint(data.previous),waiting=null,timeout,disposed=false;
    const announce=(state,message,extra={})=>window.dispatchEvent?.(new CustomEvent('nba-tabs-minutes-status',{detail:{state,message,...extra}}));
    announce('ready','',{rows:data.metadata||[]});
    function publish(value) {
        const hash=fingerprint(value);
        if (hash!==last) {last=hash;setStateValue('result',value);}
    }
    function unavailable(message) {
        status.textContent=message;
        publish({ok:false,error:message,...(saved?{saved_snapshot:saved}:{})});
        announce('unavailable',message);
    }
    function request() {
        if (disposed || waiting) return;
        waiting=crypto.randomUUID();
        announce('checking','Checking TabsNBA…');
        window.postMessage({channel:'nba-tabs-minutes-v1',type:'request',id:waiting},location.origin);
        timeout=setTimeout(()=>{waiting=null;unavailable('Chrome connector did not reply. Enable Tabs minutes comparison in Chrome and refresh this dashboard.');},20000);
    }
    function retry() {
        // A toolbar action changes the source. Ignore any reply still in flight for the old one.
        clearTimeout(timeout);
        waiting=null;
        request();
    }
    function receive(event) {
        const msg=event.data;
        if (event.source!==window || event.origin!==location.origin || msg?.channel!=='nba-tabs-minutes-v1') return;
        if (msg.type==='retry') {retry();return;}
        if (!waiting || msg.type!=='response' || msg.id!==waiting) return;
        clearTimeout(timeout);waiting=null;
        const value=msg.result;
        if (!value?.ok || !value.snapshot) {unavailable(value?.error||'Tabs comparison unavailable.');return;}
        const s=value.snapshot;
        if (JSON.stringify(s).length>300000) {unavailable('Tabs comparison too large.');return;}
        const version=/^\d+\.\d+\.\d+$/.test(s.connector_version||'') ? ` · Connector ${s.connector_version}` : ' · Connector version not reported';
        const mode={background:'Background sync',selected:'Selected tab',open:'Open tab'}[value.connection];
        const at=new Date(s.source_updated_at).toLocaleTimeString('en-US',{hour:'numeric',minute:'2-digit',timeZone:'America/Denver',timeZoneName:'short'});
        const stale=s.saved_only===true ? ' · Over two hours old. Live checks pending.' : '';
        status.textContent=['Connected',mode].filter(Boolean).join(' · ')+version+' · '+s.scope+' · '+s.scenario+' · Tabs updated '+at+stale;
        publish({...value,...(saved?{saved_snapshot:saved}:{})});
        announce('checked',stale ? 'Connected. Tabs last published at '+at+'. Live checks pending.' : 'Tabs checked. Times show when Tabs published the projections.');
    }
    window.addEventListener('message',receive);
    button.onclick=request;
    window.nbaTabsMinutesRefresh=request;
    const timer=setInterval(request,30000);
    const focus=()=>request();window.addEventListener('focus',focus);
    window.nbaTabsBridgeCleanup=()=>{disposed=true;clearInterval(timer);clearTimeout(timeout);window.removeEventListener('message',receive);window.removeEventListener('focus',focus);if(window.nbaTabsMinutesRefresh===request)delete window.nbaTabsMinutesRefresh;};
    if (!data.previous && saved) unavailable('Reconnecting to Tabs…');
    request();
    return window.nbaTabsBridgeCleanup;
}
