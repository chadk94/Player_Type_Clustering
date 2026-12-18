import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {opinionDrafts,opinionSearch,openOpinionFeed,researchSummary,suggestOpinion,postTime} from '../opinion_import.mjs';
import {OP_KEY,parseSources,sourceURL,saveOpinions,readOpinions,opinionCounts,validOpinion} from '../opinion_storage.mjs';

const day='2026-12-15',sources=['testA','testB','testC','testD'];
const players=[{id:1,name:'Nikola Jokić',aliases:[],game:'DEN @ POR'},
    {id:2,name:'Jamal Murray',aliases:[],game:'DEN @ POR'},
    {id:3,name:'Herbert Jones',aliases:['herb jones'],game:'LAL @ NOP'}];
const post={day,id:'a',pid:1,player:'Nikola Jokić',platform:'X',kind:'Play',stat:'REB',game:'DEN @ POR',
    handle:'testA',side:'Over',line:12.5,book:'FD',odds:-110,note:'sample',url:'',time:1000};

test('normalize links and construct one date-limited four-author search',()=>{
    assert.deepEqual(parseSources('@testA, https://x.com/testB/ testC\n@testD @testA'),sources);
    assert.throws(()=>parseSources('not-a-handle'));
    const query=new URL(opinionSearch(sources,day)).searchParams.get('q');
    assert.match(query,/from:testA OR from:testB OR from:testC OR from:testD/);
    assert.match(query,/since:2026-12-15 until:2026-12-16/);
});

test('a single private companion opens all authors in Latest across dates',()=>{
    const authors=Array.from({length:8},(_,i)=>'author_'+i);
    const opens=[],browser={screen:{availWidth:1400,availHeight:820},open:(...args)=>opens.push(args)};
    openOpinionFeed(authors,browser);
    assert.equal(opens.length,1);
    const [url,target,features]=opens[0],feed=new URL(url);
    assert.equal(feed.origin+feed.pathname,'https://x.com/search');
    assert.equal(feed.searchParams.get('f'),'live');
    assert.equal(feed.searchParams.get('q'),'('+authors.map(h=>'from:'+h).join(' OR ')+') -filter:retweets');
    assert.equal(target,'_blank');
    assert.match(features,/popup,noopener,noreferrer/);
    assert.throws(()=>openOpinionFeed([],browser));
    assert.throws(()=>openOpinionFeed(['abc OR something'],browser));
    assert.equal(opens.length,1);
});

test('bulk import matches reviewed authors, milestones, aliases and roster IDs',()=>{
    const rows=opinionDrafts('Display name\n@testA\n·\n12m\nNikola Jokic 13+ rebounds −105 FD\n'+
        'Jamal Murray u2.5 3PM +130\n@testB · 3h\nHerb Jones over 10.5 pts\n@unknown\nOther text',sources,players);
    assert.deepEqual(rows.map(o=>[o.handle,o.pid,o.side,o.stat,o.line,o.odds]),[
        ['testA',1,'Over','REB',12.5,-105],['testA',2,'Under','3PM',2.5,130],['testB',3,'Over','PTS',10.5,null]]);
    assert.equal(opinionDrafts('Jamal Murray and Nikola Jokic o30.5 pts',sources,players)[0].pid,null);
    assert.equal(suggestOpinion('PRA over 35.5.').line,35.5);
    assert.equal(suggestOpinion('Lean under 10.5 assists').kind,'Lean');
    assert.equal(suggestOpinion('Pass on under 10.5 assists').kind,'Context');
});

test('one latest position per source, separate prices, lines, players and notes',()=>{
    const b={...post,handle:'testB',odds:110,side:'Under'};
    const changed={...post,time:1100,side:'Under'};
    const comment={...post,stat:'',kind:'Context',time:1200};
    assert.deepEqual(opinionCounts([post,{...post,handle:'TESTA'},b,comment]),
        [{stat:'REB',line:12.5,Over:1,Under:1}]);
    assert.equal(opinionCounts([post,b,changed])[0].Under,2);
    for(const patch of [{line:11.5},{pid:5},{kind:'Lean'},{stat:'AST'},{day:'2026-12-16'},{game:'DEN @ LAL'}])
        assert.deepEqual(opinionCounts([post,{...b,...patch}]),[]);
});

test('extractive summary preserves conditions and ambiguity, omits transcript timestamps',()=>{
    const summary=researchSummary('0:00\nWelcome. 0:09\nNikola Jokic might get 35 minutes if active. Jamal Murray could take more threes. Thanks!',players);
    assert.equal(summary.kind,'Context');
    assert.equal(summary.game,'DEN @ POR');
    assert.equal(summary.pid,null);
    assert.match(summary.note,/might get 35 minutes if active/);
    assert.doesNotMatch(summary.note,/Thanks!/);
    const single=researchSummary('0:09\nNikola Jokic O12.5 rebounds.',players);
    assert.equal(single.pid,1);
    assert.equal(single.kind,'Context');
    assert.doesNotMatch(single.note,/0:09/);
});

test('only direct, matching links are accepted and video timestamps survive',()=>{
    assert.equal(sourceURL('X','https://x.com/testA/status/123?s=1','testA'),'https://x.com/testA/status/123');
    assert.equal(sourceURL('X','https://x.com/testB/status/123','testA'),'');
    assert.equal(sourceURL('YouTube','https://youtu.be/123456789ab?si=code&t=93'),'https://www.youtube.com/watch?v=123456789ab&t=93');
    assert.equal(sourceURL('ETR','https://establishtherun.com/nba/'),'https://establishtherun.com/nba/');
    for(const url of ['https://establishtherun.com.evil.example','javascript:alert(1)','https://establishtherun.com@evil.example/'])
        assert.equal(sourceURL('ETR',url),'');
    assert.equal(postTime('https://x.com/user/status/123'),null);
});

test('daily local storage deduplicates, edits and fails closed on bad or missing data',()=>{
    const map=new Map(),storage={getItem:k=>map.get(k),setItem:(k,v)=>map.set(k,v)};
    saveOpinions(storage,day,[post,{...post,id:'b',time:2000}]);
    assert.deepEqual([...map.keys()],[OP_KEY(day)]);
    assert.deepEqual(readOpinions(storage,day),[post]);
    assert.deepEqual(readOpinions(storage,'2026-12-16'),[]);
    saveOpinions(storage,day,[{...post,note:'Edited'}]);
    assert.equal(readOpinions(storage,day)[0].note,'Edited');
    assert.ok(validOpinion({...post,kind:'Context',platform:'ETR',game:'Full slate',pid:0,player:'',stat:'',side:'',line:null},day));
    assert.throws(()=>saveOpinions(storage,day,[{...post,odds:40}]));
    assert.throws(()=>saveOpinions(storage,day,[{...post,game:'Full slate'}]));
    map.set(OP_KEY(day),'[{}]');
    assert.throws(()=>readOpinions(storage,day));
});

test('combined Streamlit module has no backend writes, HTML injection or network reads',async()=>{
    const js=['opinion_storage.mjs','opinion_import.mjs','opinions.mjs'].map(f=>readFileSync(new URL('../'+f,import.meta.url),'utf8')).join('\n');
    assert.doesNotMatch(js,/setStateValue|setTriggerValue|innerHTML|fetch\(|XMLHttpRequest|sendBeacon/);
    assert.equal(typeof (await import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'))).default,'function');
});
