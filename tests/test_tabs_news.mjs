import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import render from '../tabs_news_bridge.mjs';

const script=readFileSync(new URL('../integrations/tabs_browser_connector/news.js',import.meta.url),'utf8');
const {newsSnapshot,newsStatus,newsTime}=vm.runInNewContext(script+'\n;({newsSnapshot,newsStatus,newsTime})',{Date});
const now=new Date('2026-12-15T20:07:00Z');
function clock(when) {
    return when.toLocaleDateString('en-US',{month:'short',day:'numeric',year:'numeric'}).replace(',','').toUpperCase()+
        '  '+when.toLocaleTimeString('en-US',{hour:'numeric',minute:'2-digit'});
}
function card(text,names,ago=1) {
    const elements={'.cam':{title:clock(new Date(now-ago*60000))},'.team':{innerText:'BOS'},'.q':{innerText:text}};
    return {querySelector:s=>elements[s],querySelectorAll:s=>s==='.ptag'?names.map(innerText=>({innerText})):[]};
}
function page(cards,{live=true,search='',games=true}={}) {
    const elements={'#afeed':{querySelectorAll:s=>s==='article.scrap'?cards:[]},
        '#v-alerts .alerts-live':{innerText:live?'● LIVE · 3:07 PM ET':'Connecting'},'#aq':{value:search}};
    return {querySelector:s=>elements[s],querySelectorAll:s=>games && s==='#v-alerts article.alerts-game'?
        [{id:'ag-rtnews-2026-12-15-BOS-DET'}]:[]};
}

test('multi-player and single The Feed cards keep distinct players, correct timestamp and no article copy',()=>{
    const result=newsSnapshot(page([
        card('"2 BOS status changes Jo Jones — Out (leg) Pat Smith — Probable (ankle)"',['Jo Jones','Pat Smith'],4),
        card('"Ren Cole questionable Tuesday. New report."',['Rén Cole'])
    ]),now);
    assert.deepEqual(JSON.parse(JSON.stringify(result)),{ok:true,events:[
        {player:'Rén Cole',status:'Questionable',team:'BOS',opponent:'DET',day:'2026-12-15',at:'2026-12-15T20:06:00.000Z'},
        {player:'Jo Jones',status:'Out',team:'BOS',opponent:'DET',day:'2026-12-15',at:'2026-12-15T20:03:00.000Z'},
        {player:'Pat Smith',status:'Probable',team:'BOS',opponent:'DET',day:'2026-12-15',at:'2026-12-15T20:03:00.000Z'}]});
    assert.equal(newsTime('FEB 29 2026  1:23 PM'),undefined);
    assert.equal(newsTime('1m ago'),undefined);
});

test('past, ambiguous, stale, wrong day and unrelated comments cannot set a status',()=>{
    const data=['A B was out Tuesday','A B out tomorrow','A B questionable Wednesday','A B would be out',
        'A B on track to play','A B expected to miss','A B out of the rotation','A B said C D is out',
        'A B was injured. C D: Out', 'A B out 2026-12-16'].map(t=>card(t,['A B']));
    data.push(card('A B Out',['A B'],30),card('A B Out',['A B'],-1),card('A B Out',[]));
    assert.equal(newsSnapshot(page(data),now).events.length,0);
    assert.equal(newsSnapshot(page([],{live:false}),now).ok,false);
    assert.equal(newsSnapshot(page([],{search:'filter'}),now).ok,false);
    assert.equal(newsSnapshot(page([card('A B Out',['A B'])],{games:false}),now).events.length,0);
    assert.equal(newsStatus('Jo Smith a game-time decision Tuesday.','Jo Smith'),'Game-time decision');
    assert.equal(newsStatus('Jo Smith (illness) ruled out tonight.','Jo Smith'),'Out');
    assert.equal(newsStatus('Jo Smith will not play tonight.','Jo Smith'),'Out');
    assert.equal(newsStatus('Jo Smith — Available.','Jo Smith'),'Available');
});

test('hidden Alerts frame delivers tagged statuses through its own trusted port', {timeout:2000}, async()=>{
    const origin='chrome-extension://test', site='https://app.tabsnba.com';
    const offscreen=readFileSync(new URL('../integrations/tabs_browser_connector/offscreen.js',import.meta.url),'utf8');
    const listeners=[];
    let handler,expiry;
    const chrome={runtime:{id:'test',getURL:path=>origin+'/'+path,onMessage:{addListener:cb=>handler=cb}}};
    const parent={postMessage:(data,target,ports)=>{
        assert.equal(data.type,'tabs-news-ready-v1');
        assert.equal(target,origin);
        for (const fn of listeners) fn({source:child,origin:site,data,ports});
    }};
    const child={top:parent,parent};
    const doc={createElement:()=>({contentWindow:child,remove:()=>{}}),
        body:{appendChild:frame=>assert.equal(frame.src,site+'/#alerts')}};
    vm.runInNewContext(offscreen,{chrome,crypto,document:doc,window:{addEventListener:(_,cb)=>listeners.push(cb)},
        clearTimeout,setTimeout:(cb,ms)=>ms===120000?(expiry=cb):setTimeout(cb,Math.min(ms,1000))});
    const waiting=new Promise(resolve=>handler({type:'tabs-offscreen-news-v1'},
        {id:'test',url:origin+'/background.js'},resolve));
    class Clock extends Date {constructor(...args){super(...(args.length?args:[now]));}}
    const env={chrome,window:child,document:page([card('Jo Smith questionable Tuesday.',['Jo Smith'])]),
        location:{pathname:'/',hash:'#alerts',ancestorOrigins:[origin]},MessageChannel,Date:Clock};
    vm.runInNewContext(script,env);
    const response=await waiting;
    expiry();
    assert.equal(response.ok,true);
    assert.equal(response.events[0].status,'Questionable');
    assert.equal(response.events[0].opponent,'DET');
});

test('bridge ignores unrelated replies, strips non-status details, suppresses repeat reads and stops on unmount',()=>{
    const listeners={},sent=[],changes=[],status={};
    let poll;
    const window={addEventListener:(k,v)=>listeners[k]=v,removeEventListener:k=>delete listeners[k],
        postMessage:msg=>sent.push(msg)};
    const renderBridge=vm.runInNewContext('('+render.toString()+')',{window,location:{origin:'https://cktest2.streamlit.app'},
        crypto,clearTimeout,setTimeout,clearInterval,setInterval:(f,ms)=>{assert.equal(ms,5000);poll=f;}});
    const cleanup=renderBridge({data:{previous:[]},parentElement:{querySelector:()=>status},
        setStateValue:(name,payload)=>changes.push([name,payload])});
    function reply(events,extra={}) {
        listeners.message({source:window,origin:'https://cktest2.streamlit.app',
            data:{...sent.at(-1),type:'response',result:{ok:true,events}},...extra});
    }
    reply([{status:'Out'}],{origin:'https://outside.example'});
    reply([]);assert.equal(changes.length,0);
    assert.match(status.textContent,/connected/);
    poll();reply([{player:'Jo Jones',status:'Out',text:'do not send'}]);
    poll();reply([{status:'Out',player:'Jo Jones'}]);
    assert.equal(changes.length,1);
    assert.equal(changes[0][1][0].text,undefined);
    assert.equal(sent.length,3);
    cleanup();poll();assert.equal(sent.length,3);assert.deepEqual(listeners,{});
});

test('Lineups uses the explicit starting five for each side and stays independent of alerts',()=>{
    const doc=page([card('Jo Smith out Tuesday.',['Jo Smith'])]);
    const get=doc.querySelector, all=doc.querySelectorAll;
    const pelicans=['Jeremiah Fears','Jalen Green','Michael Porter Jr.','Zion Williamson','Yves Missi'];
    const nodes={'#ldate':{textContent:'Tue, Dec 15 · 12 games'},'#lineups-live':{textContent:'● LIVE · 3:07 PM ET'}};
    const side={id:'lt-NOP',querySelector:()=>({textContent:'Projected'}),
        querySelectorAll:s=>s==='.lineup-starters .lineup-starter > b'?pelicans.map(textContent=>({textContent})):[]};
    const game={querySelector:()=>({textContent:'NYK @ NOP'}),querySelectorAll:()=>[side]};
    doc.querySelector=s=>nodes[s]||get(s);
    doc.querySelectorAll=s=>s==='article.lineup-game'?[game]:all(s);
    const read=()=>JSON.parse(JSON.stringify(newsSnapshot(doc,now)));
    assert.deepEqual(read().lineups,[{team:'NOP',opponent:'NYK',day:'2026-12-15',status:'projected',names:pelicans}]);
    side.querySelector=()=>({textContent:'Confirmed'});
    assert.equal(read().lineups[0].status,'confirmed');
    nodes['#ldate'].textContent='Mon, Dec 14 · 12 games';
    assert.equal(read().lineups,undefined);
    nodes['#ldate'].textContent='Tue, Dec 15 · 12 games';
    pelicans.pop();
    assert.equal(read().lineups,undefined);
    assert.equal(read().events[0].status,'Out');
});

import readLineups from '../tabs_lineups.mjs';

test('the separate lineup listener drops unrelated messages, deduplicates updates and retires stale cards',()=>{
    const listeners={},sent=[],changes=[];
    let poll;
    const window={addEventListener:(k,v)=>listeners[k]=v,removeEventListener:k=>delete listeners[k],
        postMessage:msg=>sent.push(msg)};
    const bridge=vm.runInNewContext('('+readLineups.toString()+')',{window,location:{origin:'https://cktest2.streamlit.app'},
        crypto,clearTimeout,setTimeout,clearInterval,setInterval:(f,ms)=>{assert.equal(ms,30000);poll=f;}});
    const cleanup=bridge({data:{previous:[]},setStateValue:(key,payload)=>changes.push([key,payload])});
    const cards=[{day:'2026-12-16',team:'NOP',opponent:'NYK',status:'projected',names:['A','B','C','D','E'],extra:'ignore'}];
    const reply=(lineups,origin='https://cktest2.streamlit.app')=>listeners.message({source:window,origin,
        data:{...sent.at(-1),type:'response',result:{ok:true,lineups}}});
    reply(cards,'https://other.example');
    assert.equal(changes.length,0);
    reply(cards);poll();reply(cards);
    assert.equal(changes.length,1);
    assert.equal(changes[0][1][0].names.length,5);
    assert.equal(changes[0][1][0].extra,undefined);
    poll();reply(null);poll();reply(null);
    assert.equal(changes.length,1);
    poll();reply(null);
    assert.equal(changes[1][1].length,0);
    cleanup();
    assert.deepEqual(listeners,{});
});
