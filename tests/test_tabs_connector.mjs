import assert from 'node:assert/strict';
import {test} from 'node:test';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import render, {readSavedTabs, SAVED_TABS_KEY} from '../tabs_browser_bridge.mjs';

const source=readFileSync(new URL('../integrations/tabs_browser_connector/reader.js',import.meta.url),'utf8');
const context=vm.createContext({Date,Error});vm.runInContext(source,context);
const capture=(doc,now='2026-11-18T01:05:00Z')=>context.tabsSnapshot(doc,new Date(now));
function doc({edited=false,scenario='POR: Avdija OUT (Q) ×',published='5:57 PM MST',date='NOV 17 2026 6:05 PM',slate='TUE, 11/17',missingChips=false,empty=false,minutes='28.0',joinedBadge=false,missingOut=false,stats={}}={}) {
    const head=['PLAYER','POS','TEAM','OPP','MIN ▾',...Object.keys(stats)].map(innerText=>({innerText}));
    const row=(name,min,hidden=false)=>({getClientRects:()=>hidden?[]:[{}],querySelectorAll:()=>[
        {innerText:(joinedBadge?'DA\n':'')+name+(min==null?(missingOut?'':joinedBadge?'OUT':' OUT')+'\n8:00 pm ET':' START\n8:00 pm ET'),
         querySelector:key=>joinedBadge?(key==='[data-pn]'?{innerText:name}:key==='.tag.out'&&!missingOut&&min==null?{innerText:'OUT'}:null):null},
        {innerText:'PG'},{innerText:'POR'},{innerText:'MIN'},{},...Object.values(stats).map(innerText=>({innerText}))],
        querySelector:()=>min==null?null:{value:min,getAttribute:()=>`Minutes for ${name}`}});
    const rows=[{querySelectorAll:()=>head},...empty?[]:[row('Jrue Holiday',minutes),row('Deni Avdija',null),row('Hidden player','48',true)]];
    const table={querySelectorAll:()=>rows};
    return {body:{innerText:`${date}\n${slate} · 5 GAMES\nLast updated ${published}\n${edited?'Your changes':'No changes yet: these are Tabs numbers'}`},
        querySelectorAll:()=>[table],querySelector:key=>key==='#scenChips'?(missingChips?null:{innerText:scenario}):key==='#game'?{selectedIndex:0,options:[{textContent:'POR @ MIN'}]}:null};
}

test('rendered inputs and explicit OUT rows retain chosen scenario and source timestamp',()=>{
    const snapshot=capture(doc());
    const manifest=JSON.parse(readFileSync(new URL('../integrations/tabs_browser_connector/manifest.json',import.meta.url),'utf8'));
    assert.equal(snapshot.connector_version,manifest.version);
    assert.equal(snapshot.rows.length,2);assert.equal(snapshot.rows[0].Player,'Jrue Holiday');
    assert.equal(snapshot.rows[0].minutes,28);assert.equal(snapshot.rows[1].minutes,0);
    assert.equal(snapshot.scenario,'POR: Avdija OUT (Q)');assert.equal(snapshot.slate_date,'2026-11-17');
    assert.equal(snapshot.source_updated_at,'2026-11-18T00:57:00.000Z');
});
test('joined OUT badges preserve the player name without photo initials; missing status is not zero',()=>{
    const out=capture(doc({joinedBadge:true})).rows[1];
    assert.equal(out.Player,'Deni Avdija');
    assert.equal(out.status,'Out');assert.equal(out.minutes,0);
    assert.throws(()=>capture(doc({joinedBadge:true,missingOut:true})),/no verifiable minutes/);
});
test('manual edits, stale source, changed controls, empty tables and invalid minutes do not clear checks',()=>{
    for (const options of [{edited:true},{published:'2:00 PM MST'},{missingChips:true},{empty:true},{minutes:''},{minutes:'NaN'},{minutes:'49'}])
        assert.throws(()=>capture(doc(options)));
    const unpublished=doc();unpublished.body.innerText='No projections yet';
    assert.throws(()=>capture(unpublished),/not published this slate/);
});
test('default after news, midnight and year boundaries retain correct date',()=>{
    assert.equal(capture(doc({scenario:''})).scenario,'Default');
    const s=capture(doc({date:'JAN 1 2027 12:05 AM',slate:'THU, 12/31',published:'11:57 PM MST'}),'2027-01-01T07:05:00Z');
    assert.equal(s.slate_date,'2026-12-31');assert.equal(s.source_updated_at,'2027-01-01T06:57:00.000Z');
});

test('raw stat totals travel with minutes; missing, percent, invalid and OUT cells stay absent',()=>{
    const rows=capture(doc({stats:{'PTS ↓':'18.2','REB':'5.1','AST':'4.0','3PM':'2.2',STL:'0.0',BLK:'—',TOV:'-1',FPTS:'40.0','DD%':'10%'}})).rows;
    assert.equal(rows[0].PTS,18.2);assert.equal(rows[0].REB,5.1);assert.equal(rows[0].AST,4);
    assert.equal(rows[0]['3PM'],2.2);assert.equal(rows[0].STL,0);
    for (const key of ['BLK','TOV','FPTS','DD%']) assert.equal(rows[0][key],undefined);
    assert.equal(rows[1].PTS,undefined);assert.equal(rows[1].status,'Out');
    for (const value of ['', 'NaN', '2.2%', '2.2 10%', 'Infinity'])
        assert.equal(capture(doc({stats:{'3PM':value}})).rows[0]['3PM'],undefined);
});

function propsDoc(options={}) {
    let view='props', current=doc(options);
    const clicks=[], scroll={isConnected:true,scrollLeft:420,scrollTop:160};
    const focus={isConnected:true,focus:()=>{page.activeElement=focus;}};
    const buttons=Object.fromEntries(['proj','props'].map(name=>[name,{
        getAttribute:()=>String(view===name),
        click:()=>{clicks.push(name);view=name;page.activeElement=null;
            scroll.scrollLeft=0;scroll.scrollTop=0;page.defaultView.scrollY=0;}
    }]));
    const page={get body(){return view==='proj'?current.body:{innerText:'Props table has no full rotation'};},
        activeElement:focus,defaultView:{scrollX:0,scrollY:700,scrollTo:({left,top})=>{
            page.defaultView.scrollX=left;page.defaultView.scrollY=top;}},
        querySelector:key=>key.includes('data-v="props"')?buttons.props:key.includes('data-v="proj"')?buttons.proj:current.querySelector(key),
        querySelectorAll:key=>key==='.scroll'?[scroll]:view==='proj'?current.querySelectorAll(key):[]};
    return {page,clicks,scroll,focus,view:()=>view,update:next=>{current=doc(next);}};
}

test('Props reads the full fresh rotation including OUT rows and restores view, focus and scroll',()=>{
    const source=propsDoc();
    const captureProps=()=>context.tabsCapture(source.page,new Date('2026-11-18T01:05:00Z'));
    const first=captureProps();
    assert.deepEqual(JSON.parse(JSON.stringify(first)),JSON.parse(JSON.stringify(capture(doc()))));
    assert.equal(first.rows[1].status,'Out');
    assert.deepEqual(source.clicks,['proj','props']);
    assert.equal(source.view(),'props');assert.equal(source.page.activeElement,source.focus);
    assert.equal(source.scroll.scrollLeft,420);assert.equal(source.scroll.scrollTop,160);
    assert.equal(source.page.defaultView.scrollY,700);
    // A newer publication / scenario is captured, not a cached prior rotation.
    source.update({minutes:'32.0',scenario:'Default',published:'6:04 PM MST'});
    const second=captureProps();
    assert.equal(second.rows[0].minutes,32);assert.equal(second.scenario,'Default');
    assert.equal(second.source_updated_at,'2026-11-18T01:04:00.000Z');
    assert.equal(source.view(),'props');
});

test('Props restores the selected view even when edited, stale or incomplete data is rejected',()=>{
    for (const options of [{edited:true},{published:'2:00 PM MST'},{missingChips:true},{empty:true},{minutes:'NaN'}]) {
        const source=propsDoc(options);
        assert.throws(()=>context.tabsCapture(source.page,new Date('2026-11-18T01:05:00Z')));
        assert.equal(source.view(),'props');assert.deepEqual(source.clicks,['proj','props']);
        assert.equal(source.scroll.scrollLeft,420);assert.equal(source.page.defaultView.scrollY,700);
    }
    assert.deepEqual(JSON.parse(JSON.stringify(context.tabsCapture(doc(),new Date('2026-11-18T01:05:00Z')))),
        JSON.parse(JSON.stringify(capture(doc()))));
});

test('Props captures the same stat projection and restores the view',()=>{
    const source=propsDoc({stats:{PTS:'18.2','3PM':'2.2'}});
    const snapshot=context.tabsCapture(source.page,new Date('2026-11-18T01:05:00Z'));
    assert.equal(snapshot.rows[0].PTS,18.2);assert.equal(snapshot.rows[0]['3PM'],2.2);
    assert.equal(source.view(),'props');assert.deepEqual(source.clicks,['proj','props']);
});

test('only changed snapshots update Python; disconnect clears; cleanup stops polling',()=>{
    const handlers={},requests=[],saved=[],timers=new Map();let tid=0;
    globalThis.location={origin:'https://cktest2.streamlit.app'};
    globalThis.window={addEventListener:(name,cb)=>handlers[name]=cb,removeEventListener:(name,cb)=>{if(handlers[name]===cb)delete handlers[name];},postMessage:msg=>requests.push(msg)};
    const real={setTimeout,clearTimeout,setInterval,clearInterval};
    globalThis.setTimeout=globalThis.setInterval=cb=>{timers.set(++tid,cb);return tid;};
    globalThis.clearTimeout=globalThis.clearInterval=id=>timers.delete(id);
    const status={},button={},snapshot=JSON.parse(JSON.stringify(capture(doc())));
    const reply=result=>handlers.message({source:window,origin:location.origin,data:{channel:'nba-tabs-minutes-v1',type:'response',id:requests.at(-1).id,result}});
    try {
        const cleanup=render({data:{previous:{ok:true,snapshot}},parentElement:{querySelector:k=>k==='button'?button:status},setStateValue:(_key,value)=>saved.push(value)});
        reply({ok:true,snapshot:{...snapshot,observed_at:'2026-11-18T01:05:30Z'}});
        assert.equal(saved.length,0);assert.match(status.textContent,/Connected/);
        assert.ok(status.textContent.includes('Connector '+snapshot.connector_version));
        button.onclick();
        const old=requests.at(-1);
        const retry=origin=>handlers.message({source:window,origin,data:{channel:old.channel,type:'retry'}});
        retry('https://other.example');
        assert.equal(requests.at(-1),old);
        retry(location.origin);
        assert.notEqual(requests.at(-1).id,old.id);
        handlers.message({source:window,origin:location.origin,data:{...old,type:'response',result:{ok:false}}});
        assert.equal(saved.length,0);
        reply({ok:true,snapshot:{...snapshot,connector_version:undefined}});
        assert.match(status.textContent,/Connector version not reported/);
        // Restore the initial state before checking unchanged refreshes.
        button.onclick();reply({ok:true,snapshot});saved.length=0;
        button.onclick();reply({ok:true,snapshot:{...snapshot,rows:[...snapshot.rows].reverse()}});
        assert.equal(saved.length,0); // Sorting Tabs does not rerun the dashboard.
        button.onclick();reply({ok:true,snapshot:{...snapshot,scenario:'Default'}});assert.equal(saved.length,1);
        button.onclick();reply({ok:true,snapshot:{...snapshot,scenario:'Default',rows:snapshot.rows.map(r=>({...r,PTS:18.2}))}});
        assert.equal(saved.length,2); // A stat-only update refreshes flags even with unchanged minutes.
        button.onclick();reply({ok:false,error:'Source tab closed'});assert.equal(saved.length,3);assert.equal(saved.at(-1).ok,false);
        cleanup();assert.equal(timers.size,0);assert.equal(handlers.message,undefined);
    } finally {Object.assign(globalThis,real);}
});

test('validated minutes persist through disconnect, timeout and reload; raw replies never replace backup',()=>{
    const handlers={},requests=[],saved=[],timers=new Map(),items=new Map();let tid=0;
    const real={setTimeout,clearTimeout,setInterval,clearInterval,localStorage:globalThis.localStorage};
    globalThis.localStorage={getItem:key=>items.get(key),setItem:(key,value)=>items.set(key,value)};
    globalThis.location={origin:'https://cktest2.streamlit.app'};
    globalThis.window={addEventListener:(name,cb)=>handlers[name]=cb,removeEventListener:(name,cb)=>{if(handlers[name]===cb)delete handlers[name];},postMessage:msg=>requests.push(msg)};
    globalThis.setTimeout=globalThis.setInterval=cb=>{timers.set(++tid,cb);return tid;};
    globalThis.clearTimeout=globalThis.clearInterval=id=>timers.delete(id);
    const status={},button={},snapshot=JSON.parse(JSON.stringify(capture(doc())));
    const mount=data=>render({data,parentElement:{querySelector:k=>k==='button'?button:status},setStateValue:(_key,value)=>saved.push(value)});
    const reply=result=>handlers.message({source:window,origin:location.origin,data:{channel:'nba-tabs-minutes-v1',type:'response',id:requests.at(-1).id,result}});
    try {
        let cleanup=mount({previous:{ok:true,snapshot},saved_snapshot:snapshot});
        reply({ok:false,error:'Source tab closed'});
        assert.deepEqual(saved.at(-1).saved_snapshot,snapshot);assert.equal(saved.at(-1).ok,false);
        assert.equal(status.textContent,'Source tab closed'); // A backup may be for a different game.
        assert.deepEqual(readSavedTabs(localStorage),snapshot);
        cleanup();saved.length=0;
        cleanup=mount({}); // A completely new Streamlit/browser page restores its private backup.
        assert.deepEqual(saved[0].saved_snapshot,snapshot);
        const raw={...snapshot,manual_edits:true,rows:[]};
        reply({ok:true,snapshot:raw});
        assert.deepEqual(readSavedTabs(localStorage),snapshot);
        assert.deepEqual(saved.at(-1).saved_snapshot,snapshot); // Fresh reply cannot race away restored teams.
        button.onclick();timers.get(tid)();
        assert.deepEqual(saved.at(-1).saved_snapshot,snapshot);
        assert.equal(saved.at(-1).saved_snapshot.source_updated_at,snapshot.source_updated_at);
        cleanup();
        const newer={...snapshot,scenario:'Default'};
        cleanup=mount({previous:{ok:true,snapshot:newer},saved_snapshot:newer});
        assert.deepEqual(readSavedTabs(localStorage),newer);cleanup();
        const teams={schema:2,snapshots:[snapshot,newer]};
        cleanup=mount({saved_snapshot:teams});cleanup();saved.length=0;
        cleanup=mount({});
        assert.deepEqual(saved[0].saved_snapshot,teams);
        reply({ok:true,snapshot:newer});
        assert.deepEqual(saved.at(-1).saved_snapshot,teams);
        assert.deepEqual(readSavedTabs(localStorage),teams);cleanup();
        items.set(SAVED_TABS_KEY,'broken');assert.equal(readSavedTabs(localStorage),null);
        assert.equal(readSavedTabs({getItem:()=>{throw Error('Blocked storage');}}),null);
    } finally {Object.assign(globalThis,real);}
});

test('extension permissions are limited to the two sites, session storage and offscreen reading',()=>{
    const manifest=JSON.parse(readFileSync(new URL('../integrations/tabs_browser_connector/manifest.json',import.meta.url)));
    assert.deepEqual(manifest.permissions,['storage','offscreen']);
    assert.deepEqual(manifest.host_permissions,['https://app.tabsnba.com/*','https://cktest2.streamlit.app/*']);
    assert.equal(manifest.content_scripts[0].all_frames,true);
    assert.equal(manifest.content_scripts[1].all_frames,true);
    for (const name of ['reader.js','relay.js','background.js','offscreen.js','news.js']) {
        const code=readFileSync(new URL('../integrations/tabs_browser_connector/'+name,import.meta.url),'utf8');
        assert.doesNotMatch(code,/fetch\(|XMLHttpRequest|document\.cookie|localStorage|webRequest/);
    }
});

test('explicitly selected Tabs tab takes precedence over background sync for the prop app',async()=>{
    let selected,click,removed,message;const calls=[];
    const chrome={storage:{session:{get:async()=>({sourceTab:selected}),set:async v=>{selected=v.sourceTab;},remove:async()=>{selected=undefined;}}},
        action:{onClicked:{addListener:cb=>click=cb},setBadgeText:async()=>{},setBadgeBackgroundColor:async()=>{},setTitle:async()=>{}},
        tabs:{onRemoved:{addListener:cb=>removed=cb},query:async()=>[],get:async id=>({id,url:'https://app.tabsnba.com/projections'}),
              sendMessage:async id=>{calls.push(id);return {ok:true,snapshot:{scenario:'Selected tab only'}};}},
        runtime:{onMessage:{addListener:cb=>message=cb}}};
    const sandbox=vm.createContext({chrome,URL,JSON,Error,setTimeout,clearTimeout});
    vm.runInContext(readFileSync(new URL('../integrations/tabs_browser_connector/background.js',import.meta.url),'utf8'),sandbox);
    await click({id:10,url:'https://app.tabsnba.com/projections'});
    const ask=sender=>new Promise(resolve=>{const keep=message({type:'tabs-minutes-read-v1'},sender,resolve);if(!keep)resolve(null);});
    assert.equal(await ask({frameId:0,url:'https://other.example'}),null);
    assert.equal(await ask({frameId:1,url:'https://other.example'}),null);
    assert.equal((await ask({frameId:1,url:'https://cktest2.streamlit.app/~/+/'})).ok,true);
    assert.deepEqual(calls,[10]);
    await click({id:20,url:'https://app.tabsnba.com/projections'});
    await ask({frameId:0,url:'https://cktest2.streamlit.app/'});assert.deepEqual(calls,[10,20]);
    await removed(20);
    assert.equal((await ask({frameId:0,url:'https://cktest2.streamlit.app/'})).ok,false);
    assert.deepEqual(calls,[10,20]);
});

test('old same-day release is marked saved only and retains the original publication time',()=>{
    const read=options=>context.tabsCapture(doc(options),new Date('2026-11-18T01:05:00Z'),true);
    const old=read({published:'1:00 PM MST'});
    assert.equal(old.saved_only,true);
    assert.equal(old.source_updated_at,'2026-11-17T20:00:00.000Z');
    assert.equal(read({published:'6:00 PM MST'}).saved_only,undefined);
    assert.throws(()=>read({published:'1:00 PM MST',edited:true}));
    assert.throws(()=>read({published:'5:00 AM MST'}));
    assert.throws(()=>read({published:'1:00 PM MST',slate:'MON, 11/16'}));
});

const connectorFile=name=>readFileSync(new URL('../integrations/tabs_browser_connector/'+name,import.meta.url),'utf8');
const modelUrl='https://cktest2.streamlit.app/';
const sourceUrl='https://app.tabsnba.com/projections';
function worker({embedded=true,tabs=[],tableResult,readPage}={}){
    let click,removed,message,contexts=[];
    const calls=[],state={};
    const chrome={
        runtime:{id:'test',getURL:path=>'chrome-extension://test/'+path,
            getManifest:()=>JSON.parse(connectorFile('manifest.json')),
            getContexts:async()=>contexts,onMessage:{addListener:cb=>message=cb},
            sendMessage:async request=>{
                calls.push(request.type);
                if (embedded && request.type==='tabs-offscreen-news-v1') return {ok:true,events:[]};
                if (embedded && request.type==='tabs-offscreen-lineups-v1') return {ok:true,lineups:[{team:'NOP'}]};
                return embedded?(tableResult??{ok:true,snapshot:capture(doc({scenario:''}))}):{ok:false,frameUnavailable:true};
            }},
        offscreen:{createDocument:async opts=>{calls.push(opts.url);contexts=[{}];}},
        storage:{session:{get:async()=>({...state}),set:async obj=>Object.assign(state,obj),
            remove:async keys=>{for (const key of [keys].flat()) delete state[key];}}},
        action:{onClicked:{addListener:cb=>click=cb},setBadgeText:async()=>{},setBadgeBackgroundColor:async()=>{},setTitle:async()=>{}},
        tabs:{onRemoved:{addListener:cb=>removed=cb},query:async()=>tabs,
            create:async opts=>{calls.push({...opts});tabs.push({id:52,url:opts.url});},
            get:async id=>({id,url:sourceUrl}),sendMessage:async (id,msg)=>{calls.push(id);if(readPage)return readPage(id,msg);return tableResult??{ok:true,snapshot:capture(doc())};}}
    };
    vm.runInNewContext(connectorFile('background.js'),{chrome,URL,setTimeout,clearTimeout});
    const ask=(sender={},type='tabs-minutes-read-v1')=>new Promise(resolve=>{
        if (!message({type},{id:'test',url:modelUrl+'~/+/',tab:{url:modelUrl},...sender},resolve)) resolve(null);
    });
    return {click,removed,calls,ask};
}

test('one offscreen read serves simultaneous dashboard requests without a source tab',async()=>{
    const w=worker();
    assert.equal(await w.ask({id:'wrong'}),null);
    assert.equal(await w.ask({tab:{url:'https://other.example/'}}),null);
    assert.equal(await w.ask({url:'https://cktest2.streamlit.app.example/'}),null);
    assert.deepEqual(w.calls,[]);
    const replies=await Promise.all([w.ask(),w.ask()]);
    assert.equal(replies[0].connection,'background');
    assert.equal(replies[1].snapshot.scenario,'Default');
    assert.deepEqual(w.calls,['offscreen.html','tabs-offscreen-read-v1']);
    assert.equal((await w.ask()).ok,true);
    assert.equal(w.calls.filter(c=>c==='offscreen.html').length,1);
    await w.click({id:16,url:sourceUrl});
    assert.equal((await w.ask()).connection,'selected');
    assert.equal(w.calls.at(-1),16);
    await w.removed(16);
    assert.match((await w.ask()).error,/scenario tab closed/);
    await w.click({id:42,url:modelUrl});
    assert.equal((await w.ask()).connection,'background');
});

test('blocked embedding uses a single matching page, never guesses among multiple pages',async()=>{
    const tab={id:3,url:sourceUrl};
    const w=worker({embedded:false,tabs:[tab,{id:4,url:sourceUrl+'Other'}]});
    assert.equal((await w.ask()).connection,'open');
    assert.equal((await w.ask()).ok,true);
    assert.deepEqual(w.calls,[3,'offscreen.html','tabs-offscreen-read-v1',3]);
    assert.match((await worker({embedded:false,tabs:[tab,tab]}).ask()).error,/chosen scenario/);
    assert.match((await worker({embedded:false}).ask()).error,/sign-in/);
});

test('an open default slate skips the hidden page; an unselected custom scenario does not replace the default',async()=>{
    const tabs=[{id:3,url:sourceUrl}];
    const snapshot={...capture(doc({scenario:''})),scope:'All games'};
    const w=worker({tabs,tableResult:{ok:true,snapshot}});
    assert.equal((await w.ask()).connection,'open');
    assert.deepEqual(w.calls,[3]);
    const unpinned=worker({tabs});
    assert.equal((await unpinned.ask()).snapshot.scenario,'Default');
    assert.deepEqual(unpinned.calls,[3,'offscreen.html','tabs-offscreen-read-v1']);
});

test('only a dashboard click after a failed check opens a single inactive page',async()=>{
    const tabs=[],w=worker({embedded:false,tabs}), dashboard={id:1,windowId:7,url:modelUrl};
    const created=()=>w.calls.filter(x=>typeof x==='object');
    await w.click(dashboard);
    assert.match((await w.ask()).error,/inactive tab/);
    await w.ask();
    await w.click({id:9,url:'https://other.example/'});
    assert.deepEqual(created(),[]);
    await Promise.all([w.click(dashboard),w.click(dashboard)]);
    assert.deepEqual(created(),[{url:sourceUrl,active:false,windowId:7}]);
    assert.equal((await w.ask()).connection,'open');
    tabs.length=0;
    await w.removed(52);
    await w.ask();
    await w.ask();
    assert.equal(created().length,1);
    tabs.push({id:8,url:sourceUrl});
    await w.click(dashboard);
    assert.equal((await w.ask()).connection,'open');
    assert.equal(w.calls.at(-1),8);
    assert.equal(created().length,1);
});

test('unpublished slates report how the page was reached, without passing any checks',async()=>{
    const document=doc();
    document.body.innerText='No projections yet\nThey drop at 12:00 PM PT on game days, then update as news hits.';
    const sandbox={document};vm.runInNewContext(source,sandbox);
    const tableResult=sandbox.readTable();
    for (const embedded of [true,false]){
        const w=worker({embedded,tabs:embedded?[]:[{id:8,url:sourceUrl}],tableResult});
        const reply=await w.ask();
        assert.equal(reply.ok,false);
        assert.equal(reply.snapshot,undefined);
        assert.match(reply.error,embedded?/via background sync/:/via open tab/);
        assert.ok(reply.error.includes('Connector '+JSON.parse(connectorFile('manifest.json')).version));
        assert.match(reply.error,/not published.*12:00 PM PT/);
        if (!embedded) assert.deepEqual(w.calls,[8]);
    }
});

test('relay replies to every overlapping refresh ID even before the first read finishes',async()=>{
    let receive,reads=0;
    const responses=[];
    const window={addEventListener:(_,cb)=>receive=cb,postMessage:data=>responses.push(data)};
    const chrome={runtime:{id:'test',sendMessage:async()=>{reads++;return {ok:true};}}};
    const location={origin:new URL(modelUrl).origin};
    vm.runInNewContext(connectorFile('relay.js'),{chrome,window,location});
    const ask=(id,origin=location.origin)=>receive({source:window,origin,data:{channel:'nba-tabs-minutes-v1',type:'request',id}});
    await Promise.all([ask('a'),ask('b'),ask('x','https://other.example')]);
    await ask('c');
    assert.equal(reads,1);
    assert.deepEqual(responses.map(x=>x.id).sort(),['a','b','c']);
});

test('a stale dashboard after extension reload prompts a refresh without messaging an invalid context',async()=>{
    let receive,response,attempts=0;
    const window={addEventListener:(_,cb)=>receive=cb,postMessage:data=>{response=data.result;}};
    const chrome={runtime:{sendMessage:()=>{attempts++;throw Error('Extension context invalidated');}}};
    const location={origin:new URL(modelUrl).origin};
    vm.runInNewContext(connectorFile('relay.js'),{chrome,window,location});
    await receive({source:window,origin:location.origin,data:{channel:'nba-tabs-minutes-v1',type:'request',id:'test'}});
    assert.equal(attempts,0);
    assert.match(response.error,/Refresh the prop model/);
});

test('offscreen waits for a trusted reader, reuses its port, and never posts to a blank or blocked window',async()=>{
    const origin='chrome-extension://test',site=new URL(sourceUrl).origin;
    const listeners=[];
    const receive=event=>listeners.forEach(fn=>fn(event));
    let handle,expire,timeout,removed=0,loads=0,retries=0;
    const parent={postMessage:(data,target,ports)=>{
        assert.equal(target,origin);
        receive({origin:site,source:child,data,ports:structuredClone(ports,{transfer:ports})});
    }};
    const child={top:parent,parent,postMessage:()=>assert.fail('posted into a window before Tabs was ready')};
    const chrome={runtime:{id:'test',getURL:path=>origin+'/'+path,onMessage:{addListener:fn=>handle=fn}}};
    const document=doc({published:'6:04 PM MST'});
    class Clock extends Date {constructor(...args){super(...(args.length?args:['2026-11-18T01:05:00Z']));}}
    vm.runInNewContext(connectorFile('offscreen.js'),{chrome,crypto,document:{
        createElement:()=>({contentWindow:child,remove:()=>removed++}),
        body:{appendChild:frame=>{loads++;assert.equal(frame.src,sourceUrl);}}},
        window:{addEventListener:(_,cb)=>listeners.push(cb),removeEventListener:()=>{}},
        clearTimeout,setTimeout:(cb,ms)=>{
            if(ms===120000){expire=cb;return;}
            if(ms===9500){timeout=cb;return;}
            if(ms===350){retries++;document.body.innerText=readyText;return setTimeout(cb,0);}
            return setTimeout(cb,ms);
        }});
    const read=sender=>new Promise(resolve=>{if(!handle({type:'tabs-offscreen-read-v1'},sender,resolve))resolve(null);});
    assert.equal(await read({id:'test',tab:{url:modelUrl}}),null);
    const sender={id:'test',url:origin+'/background.js'};
    const blocked=read(sender);
    const spoof={data:{type:'tabs-frame-ready-v1'},ports:[{postMessage:()=>assert.fail('untrusted port')}]};
    receive({...spoof,origin:'https://other.example',source:child});
    receive({...spoof,origin:site,source:{}});
    timeout();
    assert.equal((await blocked).frameUnavailable,true);
    assert.equal(removed,1);
    const waiting=read(sender);
    // Even after the reader loads, the table itself may be delayed.
    const readyText=document.body.innerText;
    document.body.innerText='Loading projections';
    vm.runInNewContext(source,{chrome,MessageChannel,window:child,document,Date:Clock,location:{pathname:'/projections',ancestorOrigins:[origin]}});
    const result=await waiting;
    assert.equal(retries,1);
    assert.equal(result.ok,true);
    assert.equal(result.snapshot.rows[0].minutes,28);
    assert.equal((await read(sender)).ok,true);
    assert.equal(loads,2);
    expire();assert.equal(removed,2);
});

test('lineups share a single read without waiting on news or minutes and never use an Alerts tab',async()=>{
    const w=worker();
    const request='tabs-lineups-read-v1';
    assert.equal(await w.ask({id:'other'},request),null);
    const [a,b,feed]=await Promise.all([w.ask({},request),w.ask({},request),w.ask({},'tabs-news-read-v1')]);
    assert.deepEqual(a,{ok:true,lineups:[{team:'NOP'}]});
    assert.deepEqual(b,a);
    assert.deepEqual(feed,{ok:true,events:[]});
    assert.equal(w.calls.filter(x=>x==='tabs-offscreen-lineups-v1').length,1);
    assert.equal(w.calls.filter(x=>x==='offscreen.html').length,1);
    const fallback=worker({embedded:false,tabs:[{id:6,url:'https://app.tabsnba.com/#alerts'},
        {id:7,url:'https://app.tabsnba.com/#lineups'}],tableResult:{ok:true,lineups:[{team:'NOP'}]}});
    assert.equal((await fallback.ask({},request)).lineups[0].team,'NOP');
    assert.deepEqual(fallback.calls,['offscreen.html','tabs-offscreen-lineups-v1',7]);
});

test('news and projections share one Chrome document with isolated requests and sender checks',async()=>{
    const w=worker();
    const ask=sender=>w.ask(sender,'tabs-news-read-v1');
    assert.equal(await ask({id:'other'}),null);
    assert.equal(await ask({tab:{url:'https://other.example/'}}),null);
    const [a,b,c]=await Promise.all([ask(),w.ask(),ask()]);
    assert.deepEqual(a,{ok:true,events:[]});
    assert.equal(b.snapshot.scenario,'Default');
    assert.deepEqual(a,c);
    assert.equal(w.calls.filter(x=>x==='offscreen.html').length,1);
    assert.equal(w.calls.filter(x=>x==='tabs-offscreen-news-v1').length,1);
    const fallback=worker({embedded:false,tabs:[{id:6,url:sourceUrl},{id:9,url:'https://app.tabsnba.com/#alerts'}],
        tableResult:{ok:true,events:[]}});
    assert.deepEqual(await fallback.ask({},'tabs-news-read-v1'),{ok:true,events:[]});
    assert.deepEqual(fallback.calls,['offscreen.html','tabs-offscreen-news-v1',9]);
});

test('multiple pages use the newest live All games default, excluding stale, edited and custom tabs',async()=>{
    const tabs=[1,2,3,4,5,6,7,8].map(id=>({id,url:sourceUrl,discarded:id===8}));
    const current={...capture(doc({scenario:''})),scope:'All games'};
    const newer={...current,source_updated_at:'2026-11-18T01:01:00.000Z'};
    const pages={1:{ok:true,snapshot:current},2:{ok:true,snapshot:newer},
        3:{ok:true,snapshot:{...newer,manual_edits:true}},4:{ok:true,snapshot:{...newer,scenario:'What if'}},
        5:{ok:true,snapshot:{...newer,slate_date:'2026-11-16'},wrongSlate:true},
        6:{ok:true,snapshot:{...newer,scope:'POR only'}},7:{ok:false,expired:true}};
    const w=worker({tabs,embedded:false,readPage:id=>pages[id]});
    const result=await w.ask();
    assert.equal(result.connection,'open');
    assert.equal(result.snapshot,newer);
    assert.deepEqual(w.calls,[1,2,3,4,5,6,7]);
    pages[1]={ok:true,snapshot:{...newer,rows:[...newer.rows].reverse()}};
    assert.equal((await w.ask()).ok,true);
    pages[1].snapshot.rows=[{...newer.rows[0],minutes:13}];
    assert.match((await w.ask()).error,/chosen scenario/);
    await w.click(tabs[3]);
    assert.equal((await w.ask()).snapshot.scenario,'What if');
});

test('dashboard, Alerts, Lineups and Projections icon clicks wake an open dashboard',async()=>{
    const dashboard={id:90,url:modelUrl};
    const notified=[];
    const w=worker({tabs:[dashboard],readPage:(id,msg)=>{notified.push([id,msg.type]);return {requested:true};}});
    for(const tab of [dashboard,{id:1,url:sourceUrl},{id:3,url:'https://app.tabsnba.com/#alerts'},
        {id:4,url:'https://app.tabsnba.com/#lineups'},{id:5,url:'https://example.org'}])await w.click(tab);
    assert.deepEqual(notified,Array.from({length:4},()=>[90,'tabs-toolbar-sync-v1']));
});

test('the toolbar wakes only a connected dashboard frame, with a fresh request even mid-read',async()=>{
    let receive,notify,reads=0,confirmed=0;
    const posted=[];
    const window={addEventListener:(_,cb)=>receive=cb,postMessage:data=>posted.push(data)};
    const chrome={runtime:{id:'test',onMessage:{addListener:cb=>notify=cb},sendMessage:async()=>{reads++;return {ok:true};}}};
    const location={origin:new URL(modelUrl).origin};
    vm.runInNewContext(connectorFile('relay.js'),{chrome,window,location});
    const click=sender=>notify({type:'tabs-toolbar-sync-v1'},sender,()=>confirmed++);
    const request=id=>receive({source:window,origin:location.origin,data:{channel:'nba-tabs-minutes-v1',type:'request',id}});
    click({id:'test'});
    const pending=request('first');
    click({id:'other'});click({id:'test',tab:{id:3}});
    assert.equal(confirmed,0);
    click({id:'test'});
    assert.equal(confirmed,1);
    assert.equal(posted[0].type,'retry');
    await Promise.all([pending,request('second')]);
    assert.equal(reads,2);
});

test('the projection reader identifies yesterday even if the publication still looks recent',()=>{
    const Clock=class extends Date {constructor(...args){super(...(args.length?args:['2026-11-18T01:05:00Z']));}};
    const page=slate=>vm.runInNewContext(source+'\nreadTable()',{
        document:doc({slate,scenario:''}), Date:Clock,performance:{now:()=>310000}});
    const today=page('TUE, 11/17');
    assert.equal(today.wrongSlate,undefined);
    assert.equal(today.agingPage,true);
    assert.equal(page('MON, 11/16').wrongSlate,true);
});
