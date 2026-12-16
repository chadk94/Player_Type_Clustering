import {test} from 'node:test';
import assert from 'node:assert/strict';
import {waitForNews,watchRecords,heldPlay,finishWatch,updateWatch,allPicks,setPick,setPickStatus,savedPlay,saveConfidence} from '../play_storage.mjs';
class Store {
    getItem(k){return this[k]??null;}
    setItem(k,v){this[k]=String(v);}
    removeItem(k){delete this[k];}
}
const p={id:'m',player:'Example Wing',day:'2026-11-16',game:'ATL @ CHI',status:'Confirmed',odds:-115,line:6.5,
    projected:5.12,stat:'REB',side:'Under',confidence_cents:10,alt_choice:'line:4.5'};
const guard={name:'Álex Guárd',team:'ATL',id:1};
const news=(status,at=250,source='TabsNBA')=>({...guard,game:p.game,day:p.day,source,status,at});
test('hold checked play, reject stale and unresolved reports, release unchecked with original terms',()=>{
    const s=new Store();setPick(s,p,true);
    const r=waitForNews(s,p,guard,'In',3000,200);
    assert.equal(heldPlay(s,p.id),true);
    setPickStatus(s,p.id,'Confirmed');
    assert.equal(savedPlay(s,p.id).status,'Review');
    assert.deepEqual(allPicks(s),[]);
    assert.throws(()=>saveConfidence(s,p,5));
    for(const status of ['Probable','Doubtful','Questionable','Game-time decision','Conflicting reports']) {
        const temp=new Store(),initial=waitForNews(temp,p,guard,'In',3000,200);
        assert.equal(updateWatch(temp,initial,news(status),350).state,'Waiting');
    }
    for(const key of ['day','game','team','id','source'])assert.equal(updateWatch(s,r,{...news('Available'),[key]:'other'},350),undefined);
    assert.throws(()=>finishWatch(s,r,'release',250));
    const yes=updateWatch(s,r,news('Available'),350);
    assert.equal(yes.state,'Cleared');assert.equal(yes.alert,350);
    assert.deepEqual(allPicks(s),[]);
    assert.equal(updateWatch(s,r,news('Available'),360),undefined);
    assert.equal(updateWatch(s,r,news('Out',225,'NBA'),360),undefined);
    finishWatch(s,yes,'release',400);
    assert.deepEqual(allPicks(s),[{...p,status:'Review'}]);
    assert.equal(watchRecords(s)[0].active,false);
});
test('opposite news, later reversal and reopened watch are recorded and alerted once',()=>{
    const s=new Store(),r=waitForNews(s,p,guard,'Out',3000,200);
    const no=updateWatch(s,r,news('Available',250,'NBA'),350);
    assert.equal(no.state,'Not cleared');
    finishWatch(s,no,'dismiss',370);
    assert.equal(updateWatch(s,r,news('Available',380),390).alert,undefined);
    const yes=updateWatch(s,r,news('Out',391),400);
    assert.equal(yes.state,'Cleared');
    const back=updateWatch(s,r,news('Questionable',410,'NBA'),420);
    assert.equal(back.state,'Waiting');assert.equal(back.alert,420);
    assert.throws(()=>finishWatch(s,yes,'release',440));
    assert.equal(back.history.length,4);
    const gone=updateWatch(s,r,news('Out',2950),3000);
    assert.equal(gone.state,'Expired');assert.throws(()=>finishWatch(s,gone,'release',3100));
    finishWatch(s,gone,'stop',3200);
    assert.equal(watchRecords(s)[0].active,false);assert.deepEqual(allPicks(s),[]);
});
test('sent plays stay put, stale reports fail closed, no cross-matchup alerts',()=>{
    const s=new Store();setPick(s,{...p,jae_sent:true},true);
    assert.throws(()=>waitForNews(s,p,guard,'In',3000,200));
    const t=new Store();assert.throws(()=>waitForNews(t,p,{...guard,team:'BOS'},'In',3000,200));
    const r=waitForNews(t,p,guard,'In',4000000,200);
    assert.equal(updateWatch(t,r,news('Available'),2000000),undefined);
    assert.equal(updateWatch(t,r,news('Available',2000),1000),undefined);
    assert.deepEqual(allPicks(t),[]);
});
