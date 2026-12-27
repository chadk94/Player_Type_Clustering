import assert from 'node:assert/strict';
import test from 'node:test';
import render from '../edge_rating_table.mjs';
import {CONFIDENCE_TIERS,saveConfidence,savedPlay,setPick,heldPlay,projectionName,bindPlayTip,saveAlternate,setPickStatus} from '../play_storage.mjs';
import {appendPlayWarnings,playTerms} from '../todays_plays.mjs';

// Minimal DOM for exercising the real component's event handlers without feeds.
class Element {
    constructor(tag) {
        this.tag = tag; this.children = []; this.attributes = {}; this.style = {}; this.dataset = {};
        this.open = false; this.shows = 0; this.hides = 0;
        this.classes = new Set();
        this.classList = {add: name => this.classes.add(name),
            toggle: (name, enabled) => enabled ? this.classes.add(name) : this.classes.delete(name)};
    }
    append(...children) { for (const child of children) { child.parentElement = this; this.children.push(child); } }
    replaceChildren(...children) { this.children = []; this.text = ''; this.append(...children); }
    set textContent(text) { this.text = text; }
    get textContent() { return [this.text ?? '', ...this.children.map(child => child.textContent)].join(' '); }
    setAttribute(key, value) { this.attributes[key] = value; }
    getAttribute(key) { return this.attributes[key]; }
    removeAttribute(key) { delete this.attributes[key]; }
    hasAttribute(key) { return key in this.attributes; }
    get tBodies() { return this.children.filter(child => child.tag === 'tbody'); }
    get cells() { return this.children; }
    insert(tag) { const child = new Element(tag); this.append(child); return child; }
    createTHead() { return this.insert('thead'); }
    createTBody() { return this.insert('tbody'); }
    insertRow() { return this.insert('tr'); }
    insertCell() { return this.insert('td'); }
    contains(target) { return this === target || this.children.some(child => child.contains(target)); }
    find(predicate) { return predicate(this) ? this : this.children.map(child => child.find(predicate)).find(Boolean); }
    querySelector(selector) {
        return this.find(el => selector.startsWith('.') ? el.className === selector.slice(1) : el.tag === selector);
    }
    getBoundingClientRect() { return {left:900, right:950, top:100, bottom:130, width:600, height:400}; }
    getRootNode() { return document; }
    closest(tag) { return this.tag===tag ? this : this.parentElement?.closest(tag); }
    focus() { document.activeElement = this; this.onfocus?.(); }
    matches() { return this.open; }
    showPopover() { this.open = true; this.shows++; }
    hidePopover() { this.open = false; this.hides++; }
}

function fixture(shared = false, reviews = false, picks = null) {
    if (!shared) {
        globalThis.document = new EventTarget();
        document.createElement = tag => new Element(tag);
        globalThis.window = new EventTarget();
    }
    window.requestIdleCallback = () => 1; window.cancelIdleCallback = () => {};
    globalThis.innerWidth = 1600; globalThis.innerHeight = 900;
    globalThis.watchPicks = () => () => {};
    const root = new Element('section');
    const data = {team:'Demo', columns:['Player','Stat','Matchup rating'], rows:[]};
    for (const [player, role] of [['Guard','Playmaker'],['Center','Stretch Big']]) {
        const values = [player,'3PM','4'];
        data.rows.push({values, labels:values, styles:[], playerRowSpan:1, detail:role,
            matchup:{opponent:'MIA', note:'Test only', panels:[{title:role,columns:['Player','MIN','3PA'],
                rows:Array.from({length:10},(_,i) => ({player:role+' peer '+i,date:'Nov 18',values:['30','5']}))}]}});
    }
    if (reviews) {
        data.columns.push('Review flags');
        data.rows.forEach((row, i) => {
            row.values.push('History'); row.labels = [...row.values];
            row.reviewBadges = [{label:i ? 'History −' : 'History +',
                color:i ? 'history' : 'history-support', popupStyle:'history',
                detail:i ? 'Opposes Under · 4/5 over 4.5' : 'Supports Over · 4/5 over 4.5', technical:'Sample rules'}];
        });
    }
    if(picks) Object.assign(data.rows[0],picks);
    const cleanup = render({data, parentElement:root});
    const button = name => root.find(el => el.getAttribute('aria-label') === name+' 3PM matchup rating 4');
    const tip = root.find(el => el.hasAttribute('popover'));
    const dispatch = (type, values) => {
        const event = new Event(type); Object.assign(event, values); document.dispatchEvent(event);
    };
    const hover = button => button.onpointerenter({pointerType:'mouse'});
    return {root,tip,guard:button('Guard'),center:button('Center'),cleanup,dispatch,hover};
}

test('saved names show the exact projection on hover, including older single-stat picks',()=>{
    const f=fixture();
    try {
        for (const card of [undefined,{minutes:'28.5',stats:[{stat:'PTS',value:'18.22'}]}]) {
            const wrapper=projectionName({player:'Guard',game:'Demo',stat:'AST',projected:6.128,projectionCard:card});
            const [name,tip]=wrapper.children;
            assert.equal(tip.open,false);
            name.onpointerenter({pointerType:'mouse'});
            assert.equal(tip.open,true);
            assert.match(tip.textContent,/6\.13 AST/);
            if(card) assert.match(tip.textContent,/28\.5 min.*18\.22/);
            name.onpointerleave();
            assert.equal(tip.open,false);
            name.onfocus();
            name.onkeydown({key:'Escape'});
            assert.equal(tip.open,false);
        }
    } finally { f.cleanup(); }
});

test('older single-stat picks have the full current matchup on first hover without a network request',()=>{
    const f=fixture();
    try {
        const query={event:'a',game:'NYK @ NOP',day:'2026-12-16',book:'FanDuel'};
        const pick={...query,player_id:12,player:'Guard',stat:'PRA',projected:22.21};
        const stats='PTS REB AST 3PM P+R P+A R+A PRA STL BLK TOV PF OREB DREB 3PA FGM FGA FTM FTA'
            .split(' ').map(stat=>({stat,value:stat==='PRA'?'22.55':'1.20'}));
        const cards={12:{minutes:'28',role:'Secondary Playmaker',basis:'Current projection',stats}};
        const [name,tip]=projectionName(pick,[{...query,cards}]).children;
        name.onpointerenter({pointerType:'mouse'});
        assert.match(tip.textContent,/Current projection.*22\.55 PRA.*Secondary Playmaker.*At selection.*22\.21 PRA/);
        assert.equal(tip.children.find(el=>el.tag==='div').children.length,20);
        for(const wrong of [{event:'b'},{book:'other'},{day:'2026-12-17'},{game:'NOP @ NYK'},{cards:{13:cards[12]}}])
            assert.doesNotMatch(projectionName(pick,[{...query,cards,...wrong}]).textContent,/Secondary Playmaker/);
    } finally { f.cleanup(); }
});

test('check, edit, hover and watch preserve only the warnings for the chosen prop and side',()=>{
    let watched;
    Object.assign(globalThis,{CONFIDENCE_TIERS,saveConfidence,savedPlay,setPick,heldPlay,bindPlayTip,
        notifyPicks:()=>{},askForNews:p=>{watched=p;}});
    globalThis.localStorage={getItem(k){return this[k]??null;},setItem(k,v){this[k]=String(v);},removeItem(k){delete this[k];}};
    const pick={id:'under',player:'Guard',side:'Under',stat:'3PM',line:2.5,odds:110,edge:12,day:'2026-12-01',status:'Review'};
    const reversePick={...pick,id:'over',side:'Over',odds:-140,edge:-12,model_override:true,model_side:'Under'};
    const pickWarnings=[{label:'Q',color:'injury',detail:'A teammate may sit.'}];
    const reverseWarnings=[{label:'Negative EV',color:'negative-ev',detail:'Over price is too short.'}];
    const f=fixture(false,false,{pick,reversePick,pickWarnings,reverseWarnings,projection:{minutes:'30.5'}});
    try {
        const check=f.root.find(el=>el.getAttribute('aria-label')==='High confidence (15¢) for Guard Under 2.5 3PM');
        check.checked=true;check.onchange();
        saveAlternate(localStorage,pick,'line:1.5');
        setPickStatus(localStorage,pick.id,'Confirmed');
        saveConfidence(localStorage,{...pick,savedWarnings:[]},10);
        const p=savedPlay(localStorage,pick.id);
        assert.deepEqual(p.savedWarnings,pickWarnings);
        assert.equal(p.status,'Confirmed');
        assert.equal(p.projectionCard.minutes,'30.5');
        assert.equal('savedWarnings' in playTerms(p),false);
        assert.equal('projectionCard' in playTerms(p),false);
        const td=new Element('td');
        appendPlayWarnings(td,p,{odds:p.odds,warnings:reverseWarnings});
        const chip=td.find(el=>el.className==='review-injury');
        const tip=td.find(el=>el.getAttribute('role')==='tooltip');
        chip.onpointerenter({pointerType:'mouse'});
        assert.equal(tip.open,true);
        assert.match(tip.textContent,/At selection.*A teammate may sit/);
        assert.doesNotMatch(td.textContent,/Negative EV/);
        chip.onkeydown({key:'Escape'});
        assert.equal(tip.open,false);
        f.root.find(el=>el.className==='reverse-pick').onclick();
        f.root.find(el=>el.className==='watch-pick').onclick();
        assert.deepEqual(watched.savedWarnings,reverseWarnings);
        const older=new Element('td');
        appendPlayWarnings(older,pick,{odds:115,warnings:pickWarnings});
        assert.equal(older.children.length,0);
        appendPlayWarnings(older,pick,{odds:110,warnings:pickWarnings});
        assert.match(older.textContent,/Rechecked/);
    } finally {f.cleanup();}
});

test('reverse control saves the selected side without changing model cells or sending',()=>{
    Object.assign(globalThis,{CONFIDENCE_TIERS,saveConfidence,savedPlay,setPick,heldPlay,notifyPicks:()=>{}});
    globalThis.localStorage={getItem(k){return this[k]??null;},setItem(k,v){this[k]=String(v);},removeItem(k){delete this[k];}};
    const pick={id:'under',player:'Guard',side:'Under',stat:'3PM',line:2.5,odds:110,edge:12,day:'2026-12-01',status:'Review'};
    const reversePick={...pick,id:'over',side:'Over',odds:-140,edge:-12,model_override:true,model_side:'Under'};
    let f=fixture(false,false,{pick,reversePick});
    try {
        const reverse=f.root.find(el=>el.className==='reverse-pick');
        reverse.onclick();
        assert.equal(savedPlay(localStorage,'over'),null,'switching does not save/send');
        assert.equal(reverse.getAttribute('aria-pressed'),'true');
        const input=f.root.find(el=>el.getAttribute('aria-label')==='High confidence (15¢) for Guard Over 2.5 3PM');
        input.checked=true;input.onchange();
        assert.deepEqual(savedPlay(localStorage,'over'),{alt_choice:'none',...reversePick,confidence_cents:15,confidence_edited:true});
        assert.equal(savedPlay(localStorage,'under'),null);
        assert.match(f.root.textContent,/Your override/);
        reverse.onclick();
        assert.equal(reverse.getAttribute('aria-pressed'),'false');
        assert.equal(savedPlay(localStorage,'over').odds,-140,'switching back never deletes a saved override');
    } finally {f.cleanup();}
    f=fixture(false,false,{pick,reversePick});
    try {
        assert.equal(f.root.find(el=>el.className==='reverse-pick').getAttribute('aria-pressed'),'true');
        const input=f.root.find(el=>el.getAttribute('aria-label')==='High confidence (15¢) for Guard Over 2.5 3PM');
        assert.equal(input.checked,true,'saved override survives remount');
        input.checked=false;input.onchange();
        assert.equal(savedPlay(localStorage,'over'),null);
    } finally {f.cleanup();}
    f=fixture(false,false,{pick,reversePick:null});
    try {assert.equal(f.root.find(el=>el.className==='reverse-pick').disabled,true);}
    finally {f.cleanup();}
});

test('missing game history suggests a retry only when opponent data is unavailable', () => {
    for (const historyUnavailable of [true, false]) {
        const matchup = {opponent:'LAL', historyUnavailable, note:'Test',
            panels:[{title:'Primary Ball Handler', columns:[], rows:[]}]};
        const f = fixture(false, false, {matchup});
        try {
            f.hover(f.guard);
            assert.match(f.tip.textContent, historyUnavailable ? /Refresh live data/ : /No qualifying/);
            assert.doesNotMatch(f.tip.textContent, historyUnavailable ? /No qualifying/ : /Refresh live data/);
        } finally { f.cleanup(); }
    }
});

test('expansion stays in the top layer and keeps its archetype under stray hover events', () => {
    const f = fixture();
    try {
        f.hover(f.guard);
        assert.match(f.tip.textContent, /Showing 3 of 10/);
        assert.equal(f.tip.shows, 1);
        f.tip.querySelector('.matchup-more').onclick();
        assert.equal(f.tip.hides, 0, 'expansion must not expose underlying rows');
        assert.equal(f.tip.shows, 1, 'no hide/reopen cycle');
        assert.match(f.tip.textContent, /Showing 10 of 10/);
        f.hover(f.center); f.center.onfocus();
        assert.match(f.tip.textContent, /Playmaker peer 9/);
        assert.doesNotMatch(f.tip.textContent, /Stretch Big/);
        f.tip.querySelector('.matchup-more').onclick();
        assert.match(f.tip.textContent, /Showing 3 of 10/);
        assert.equal(f.tip.hides, 0);
        f.hover(f.center);
        assert.match(f.tip.textContent, /Playmaker/);
    } finally { f.cleanup(); }
});

test('deliberate selection and dismissal still allow another matchup', () => {
    const f = fixture();
    try {
        f.guard.onclick();
        f.dispatch('pointerdown', {composedPath:() => [f.center]});
        f.center.onclick();
        assert.match(f.tip.textContent, /Stretch Big peer 9/);
        f.dispatch('keydown', {key:'Escape'});
        assert.equal(f.tip.open, false);
        f.hover(f.guard);
        assert.match(f.tip.textContent, /Playmaker/);
        f.tip.querySelector('.matchup-close').onclick();
        assert.equal(f.tip.open, false);
        f.hover(f.center);
        assert.match(f.tip.textContent, /Stretch Big/);
    } finally { f.cleanup(); }
});

test('a second team table cannot replace a pinned matchup on passive hover', () => {
    const first = fixture(), second = fixture(true);
    try {
        first.guard.onclick();
        second.hover(second.center);
        assert.equal(first.tip.open, true);
        assert.equal(second.tip.open, false);
        assert.match(first.tip.textContent, /Playmaker peer 9/);
        // Explicit click switches ownership even across components.
        second.dispatch('pointerdown', {composedPath:() => [second.center]});
        second.center.onclick();
        assert.equal(first.tip.open, false);
        assert.equal(second.tip.open, true);
        assert.match(second.tip.textContent, /Stretch Big peer 9/);
    } finally { first.cleanup(); second.cleanup(); }
});

test('negative EV warning opens its explanation without saving a play', () => {
    const f = fixture(false, true, {reviewBadges:[{label:'Negative EV', color:'negative-ev',
        detail:'Model win chance: 40.4%. Break-even: 42.0%. Expected return: -3.85% per unit risked.',
        technical:'Pushes return the stake. Projections and rankings unchanged.'}]});
    try {
        const button = f.root.find(el => el.tag === 'button' && el.textContent === 'Negative EV');
        assert.match(button.className, /review-negative-ev/);
        f.hover(button);
        assert.match(f.tip.textContent, /40.4%/);
        assert.match(f.tip.textContent, /-3.85%/);
        button.onclick();
        assert.equal(document.activeElement.textContent, 'Technical details');
        assert.match(f.tip.textContent, /Pushes return the stake/);
        assert.equal(f.root.find(el => el.className === 'reverse-pick'), undefined);
    } finally { f.cleanup(); }
});

test('player alerts follow the name with independent details and blowout stays in prop flags', () => {
    const f = fixture(false, true, {
        reviewBadges:[{label:'Blowout risk',color:'blowout',detail:'MEM +10',technical:'Overs only'}],
        playerBadges:[
            {label:'Q',color:'injury',detail:'Under 6.5 REB\nTeammate questionable'},
            {label:'Forecast volatility',color:'volatility',detail:'5.9 min',technical:'9 matched forecasts'},
            {label:'Minutes unverified',color:'unchecked',detail:'Waiting for TabsNBA',technical:'Incomplete rotation'}
        ]
    });
    try {
        const group = f.root.querySelector('.player-with-badges');
        const name = group.querySelector('.player-identity');
        assert.equal(group.children[0], name);
        const flags = group.children[1];
        assert.deepEqual(flags.children.map(b => b.textContent), ['Q','Forecast volatility','Minutes unverified']);
        assert.equal(name.getAttribute('aria-label'), 'Full projection for Guard');
        f.hover(name);
        assert.match(f.tip.textContent, /Guard’s full game projection/);
        flags.children[0].onclick();
        assert.match(f.tip.textContent, /Under 6.5 REB\nTeammate questionable/);
        assert.equal(flags.closest('td').dataset.column, 'Player');
        for (const [label,column,text,detail] of [['Blowout risk','Review flags','MEM +10','Overs only'],
                                           ['Minutes unverified','Player','Waiting for TabsNBA','Incomplete rotation'],
                                           ['Forecast volatility','Player','5.9 min','9 matched forecasts']]) {
            const button = f.root.find(el => el.tag === 'button' && el.textContent === label);
            assert.equal(button.closest('td').dataset.column, column);
            f.hover(button);
            assert.ok(f.tip.textContent.includes(text));
            button.onclick();
            assert.ok(f.tip.textContent.includes(detail));
            assert.equal(document.activeElement.textContent, 'Technical details');
            assert.equal(f.root.find(el => el.className === 'reverse-pick'), undefined);
        }
    } finally { f.cleanup(); }
});

test('ROLE + has a separate color and opens the favorable prop comparison', () => {
    const f = fixture(false, true, {reviewBadges:[{label:'ROLE +',color:'role-support',
        detail:'Recent attempts support this Under.',technical:'Three-point attempts −15%'}]});
    try {
        const button = f.root.find(el => el.tag === 'button' && el.textContent === 'ROLE +');
        assert.equal(button.className, 'review-badge review-role-support');
        assert.match(button.getAttribute('aria-label'), /support this Under/);
        f.hover(button);
        assert.match(f.tip.textContent, /support this Under/);
        button.onclick();
        assert.equal(document.activeElement.textContent, 'Technical details');
        assert.match(f.tip.textContent, /Three-point attempts −15%/);
    } finally { f.cleanup(); }
});

test('both history colors use compact popups and reset style for other details', () => {
    const f = fixture(false, true);
    try {
        for (const sign of ['+', '−']) {
            const button = f.root.find(el => el.tag === 'button' && el.textContent === 'History '+sign);
            f.hover(button);
            assert.equal(f.tip.classes.has('history-popup'), true);
            assert.match(f.tip.textContent, sign === '+' ? /Supports Over/ : /Opposes Under/);
            button.onclick();
            assert.equal(document.activeElement.tag, 'summary');
            assert.equal(document.activeElement.textContent, 'Technical details');
            f.dispatch('keydown', {key:'Escape'});
        }
        f.hover(f.guard);
        assert.equal(f.tip.classes.has('history-popup'), false);
        assert.match(f.tip.textContent, /Playmaker peer/);
    } finally { f.cleanup(); }
});
