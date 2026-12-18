export default function({data:{day,players},parentElement}) {
    const root=parentElement.querySelector('.op-board');
    const q=s=>root.querySelector(s);
    const all=s=>Array.from(root.querySelectorAll(s));
    const make=(tag,text,style)=>{
        const el=document.createElement(tag);
        if(text!=null) el.textContent=text;
        if(style) el.className=style;
        return el;
    };
    function link(title,href) {
        const a=make('a',title);
        a.href=href; a.target='_blank'; a.rel='noopener noreferrer';
        return a;
    }
    function action(title,fn) {
        const b=make('button',title,'link');
        b.type='button'; b.onclick=fn;
        return b;
    }
    function options(el,values,empty='',value=el.value) {
        el.replaceChildren();
        if(empty) el.add(new Option(empty,''));
        for(const v of values) el.add(Array.isArray(v)?new Option(v[1],v[0]):new Option(v,v));
        if([...el.options].some(o=>o.value===String(value))) el.value=value;
    }
    function message(text,error=false) {
        q('#message').textContent=text;
        q('#message').classList.toggle('error',error);
    }
    function guard(fn) {
        return event=>{
            event?.preventDefault();
            try { fn(); }
            catch(e) { message(e.name==='Error'?e.message:'Could not save. Check site storage in this browser.',true); }
        };
    }
    const unique=values=>[...new Set(values)];
    const games=unique(players.map(p=>p.game)).sort();
    const compose=q('#composer'), review=q('#review-form'), drafts=q('#drafts'), textarea=q('#content');
    let platform='X', sources=[], items=[], links=[];
    function panel(el,button,open) {
        el.hidden=!open;
        button.setAttribute('aria-expanded',String(open));
    }
    function accounts(open) {
        panel(q('#accounts'),q('#sources'),open);
        q('#handles').value=sources.map(h=>'@'+h).join(' ');
    }
    function add(open) {
        panel(compose,q('#add'),open);
        q('#add').textContent=open?'Close editor':'+ Add opinion';
    }
    q('#add').onclick=()=>{if(!review.hidden) return; add(compose.hidden);message('');};
    q('#sources').onclick=()=>accounts(q('#accounts').hidden);
    q('#x-open').onclick=guard(()=>openOpinionFeed(opinionSources(localStorage),window));
    q('#accounts').onsubmit=guard(()=>{
        sources=parseSources(q('#handles').value);
        localStorage.setItem(OP_SOURCES,sources.join(','));
        accounts(false);sourceView();add(true);
        message(sources.length+' X accounts saved in this browser.');
    });
    function sourceView() {
        q('#x-feed').hidden=!sources.length;
        if(sources.length) {
            q('#x-count').textContent='Latest on X · '+sources.length+(sources.length===1?' account':' accounts');
            q('#x-tab').href=opinionSearch(sources);
        } else q('#x-tab').removeAttribute('href');
        const x=platform==='X', video=platform==='YouTube';
        for(const b of all('[data-source]')) b.setAttribute('aria-pressed',String(b.dataset.source===platform));
        const quick=q('#quick');
        quick.replaceChildren();
        if(x && sources.length) {
            quick.append(link('Search '+day+' on X ↗',opinionSearch(sources,day)));
            for(const s of sources) quick.append(link('@'+s,'https://x.com/'+s));
        }
        options(q('#author'),sources.map(s=>[s,'@'+s]),'Detect from text');
        q('#authorLabel').hidden=!x;
        q('#channelLabel').hidden=!video;
        q('#urlLabel span').textContent=video?'Video link · timestamps supported':x?'Post link · optional':'ETR article link · optional';
        q('#url').placeholder=video?'https://youtu.be/…?t=90':x?'https://x.com/…/status/…':'https://establishtherun.com/…';
        q('#hint').textContent=x ? 'Copy posts with their @handles, or select one account for a single post. Review the player and line before saving.' :
            'Paste one matchup or segment at a time. Review two key sentences extracted here in your browser, or write your own note. Links are saved for reference.';
        q('#prompt').textContent=x?'Post text':video?'Transcript or notes':'Matchup column or notes';
        textarea.placeholder=x?'Paste one or several posts. Use Add manually for an image or link.':
            'Paste text to summarize or add a link and choose Add manually.';
        q('#review').textContent=x?'Review posts':'Preview summary';
        q('#review').disabled=q('#manual').disabled=x&&!sources.length;
    }
    const inputs={};
    for(const button of all('[data-source]')) button.onclick=()=>{
        inputs[platform]={text:textarea.value,url:q('#url').value,links};
        platform=button.dataset.source;
        textarea.value=inputs[platform]?.text||'';
        q('#url').value=inputs[platform]?.url||'';
        links=inputs[platform]?.links||[];
        sourceView();message('');
    };
    // Only inspect status links in clipboard HTML. Never insert pasted markup.
    textarea.onpaste=e=>{
        const html=e.clipboardData?.getData('text/html')||'';
        links=unique(html.match(/https:\/\/(?:x|twitter)\.com\/\w{1,15}\/status\/\d+/gi)||[]);
    };
    function draftForm(d) {
        const card=make('div',null,'draft');
        const fields=make('div',null,'fields'), quote=make('div',null,'fields quote');
        card.append(fields,quote);
        function field(parent,label,el) {
            const wrap=make('label',label);
            wrap.append(el);parent.append(wrap);
            return el;
        }
        function select(parent,label,values,value,empty) {
            const el=field(parent,label,make('select'));
            options(el,values,empty,value);
            return el;
        }
        function input(parent,label,value,max) {
            const el=field(parent,label,make('input'));
            el.value=value??'';el.maxLength=max;
            return el;
        }
        const author=d.platform==='X' ?
            select(fields,'Account',unique([...sources,d.handle].filter(Boolean)),d.handle,'Choose account') :
            input(fields,d.platform==='ETR'?'Source':'Channel',d.handle,80);
        author.required=true;
        if(d.platform==='ETR') author.readOnly=true;
        const slate=d.game||players.find(p=>p.id===d.pid)?.game;
        const game=select(fields,'Game',unique([...games,slate,'Full slate'].filter(Boolean)),slate,'Select game');
        game.required=true;
        const player=field(fields,'Player',make('select'));
        const kind=select(fields,'Type',['Context','Play','Lean'],d.kind);
        function loadPlayers(id) {
            const pool=players.filter(p=>!game.value||p.game===game.value).map(p=>[p.id,p.name+' · '+p.team]);
            if(d.id && d.pid && d.game===game.value && !pool.some(([pid])=>pid===d.pid)) pool.push([d.pid,d.player]);
            options(player,pool,kind.value==='Context'?(game.value==='Full slate'?'All games':'Whole game'):'Select player',id);
        }
        game.onchange=()=>{if(game.value==='Full slate') {kind.value='Context';typeView(0);} else loadPlayers(0);};
        player.onchange=()=>{
            const match=players.find(p=>p.id===Number(player.value));
            if(match && !game.value) {game.value=match.game;loadPlayers(match.id);}
        };
        const stat=select(quote,'Stat',OP_STATS,d.stat,'Choose stat');
        const side=select(quote,'Side',['Over','Under'],d.side,'Choose side');
        const line=input(quote,'Line',d.line,5);
        line.inputMode='decimal';
        const odds=input(quote,'Odds',d.odds,7),book=input(quote,'Book',d.book,24);
        function typeView(pid) {
            const context=kind.value==='Context';
            if(!context && game.value==='Full slate') game.value='';
            quote.hidden=context;
            player.required=stat.required=side.required=!context;
            line.required=kind.value==='Play';
            loadPlayers(pid);
        }
        kind.onchange=()=>typeView(player.value);
        typeView(d.pid);
        const note=field(card,'Summary or note',make('textarea'));
        note.value=d.note||''; note.maxLength=900;note.rows=2;
        const row=make('div',null,'actions');card.append(row);
        const url=input(row,'Source link',d.url,800);
        url.parentElement.className='grow';
        const remove=action('Skip',()=>{card.remove();if(!drafts.childElementCount) closeReview();});
        if(!d.id) row.append(remove);
        card.read=()=>{
            const pid=Number(player.value),handle=author.value.trim(),context=kind.value==='Context';
            const href=sourceURL(d.platform,url.value.trim(),handle);
            if(url.value.trim()&&!href) throw Error('Check the '+d.platform+' link and author. Use a direct HTTPS link.');
            const posted=d.platform==='X' && postTime(href);
            const o={id:d.id||crypto.randomUUID(),platform:d.platform,day,game:game.value,
                pid,player:pid?(players.find(p=>p.id===pid)?.name||d.player):'',handle,kind:kind.value,
                stat:context?'':stat.value,side:context?'':side.value,
                line:context||!line.value.trim()?null:Number(line.value),
                odds:context||!odds.value.trim()?null:Number(odds.value.replace(/[−–]/g,'-')),
                book:context?'':book.value.trim(),url:href,note:note.value.trim(),
                time:posted||d.time||Date.now(),posted:!!posted};
            if(!validOpinion(o,day)) throw Error(context?'Include a note or a valid link.':'Check player, stat and side. Use whole or half lines and American odds, or leave odds blank.');
            return o;
        };
        drafts.append(card);
    }
    function startReview(rows) {
        if(!rows.length) throw Error('No matching posts. Include a saved @handle or select an account.');
        if(rows.length>40) throw Error('Review up to 40 entries at a time.');
        drafts.replaceChildren();
        rows.forEach(draftForm);
        const editing=!!rows[0].id;
        q('#review-title').textContent=(editing?'Edit opinion':'Review · '+rows.length+' suggested')+' · '+day;
        q('#review-help').textContent='Check the source, game and any betting terms before saving. Only plays count toward a shared line. Context stays a note.';
        add(false);accounts(false);review.hidden=false;
        q('#add').disabled=q('#sources').disabled=true;
        message('');
    }
    function closeReview() {
        const adding=!drafts.editing;
        review.hidden=true;drafts.replaceChildren();
        q('#add').disabled=q('#sources').disabled=false;
        add(adding);
        message('');
    }
    function prepare(manual) {
        const handle=platform==='X'?q('#author').value:platform==='ETR'?'ETR':q('#channel').value.trim();
        const url=q('#url').value.trim(),text=textarea.value.trim();
        if(!manual && !text) throw Error('Paste text to review, or choose Add manually to save a link.');
        let rows;
        if(manual) rows=[{handle,url,note:text.slice(0,900),kind:'Context'}];
        else if(platform==='X') {
            rows=opinionDrafts(text,sources,players,links,handle);
            if(url && rows.length===1) rows[0].url=url;
        } else rows=[{handle,url,...researchSummary(text,players)}];
        drafts.editing=false;
        startReview(rows.map(r=>({...r,platform})));
    }
    q('#review').onclick=guard(()=>prepare(false));
    q('#manual').onclick=guard(()=>prepare(true));
    q('#cancel').onclick=closeReview;
    review.onsubmit=guard(()=>{
        const next=[...drafts.children].map(c=>c.read());
        saveOpinions(localStorage,day,next);
        if(!drafts.editing) {textarea.value=q('#url').value='';links=[];}
        closeReview();add(false);
        for(const filter of all('#filters input,#filters select')) filter.value='';
        refresh();message('Saved in this browser. Exact duplicates are skipped.');
    });
    function entry(o) {
        const row=make('div',null,'entry'),origin=make('div',null,'origin');
        const label=o.platform==='X'?'@'+o.handle:o.platform==='ETR'?'ETR':o.handle+' · YouTube';
        const title=make('strong');
        if(o.url) title.append(link(label+' ↗',o.url));
        else title.textContent=label;
        origin.append(title,make('span',opinionTime(o)));
        const body=make('div'), type=o.kind==='Context'?'':o.kind+' · ';
        body.append(make('span',type+opinionQuote(o),'tag '+(o.kind==='Play'?o.side:o.kind)));
        if(o.note) body.append(make('p',o.note));
        const controls=make('div',null,'actions');
        const edit=action('Edit',()=>{
            if(!review.hidden) return message('Finish your current review first.',true);
            drafts.editing=true;startReview([o]);review.scrollIntoView({block:'nearest'});
        });
        const remove=action('Remove',guard(()=>{
            if(remove.textContent==='Remove'){
                remove.textContent='Confirm removal';
                setTimeout(()=>{remove.textContent='Remove';},4500);
                return;
            }
            localStorage.setItem(OP_KEY(day),JSON.stringify(readOpinions(localStorage,day).filter(r=>r.id!==o.id)));
            refresh();message('Removed from this slate.');
        }));
        controls.append(edit,remove);row.append(origin,body,controls);
        return row;
    }
    const authorKey=o=>o.platform+'/'+o.handle.toLowerCase();
    function draw() {
        const feed=q('#feed'),search=q('input[type=search]').value.trim().toLowerCase();
        const source=q('#by').value;
        const visible=items.filter(o=>(!source||source===o.platform||source===authorKey(o)) &&
            (!q('#games').value||q('#games').value===o.game) && (!q('#kinds').value||q('#kinds').value===o.kind) &&
            [o.player,o.game,o.handle,o.note,opinionQuote(o)].join(' ').toLowerCase().includes(search));
        feed.replaceChildren();
        q('#filters').hidden=!items.length;
        const total=unique(visible.map(authorKey)).length;
        q('#count').textContent=items.length ? visible.length+' of '+items.length+' '+(items.length===1?'opinion':'opinions')+' · '+total+(total===1?' source':' sources') : 'Your slate';
        if(!visible.length) {
            feed.append(make('p',items.length?'No results for these filters.':'No opinions saved for this date.','empty'));
            return;
        }
        for(const game of unique(visible.map(o=>o.game))) {
            const group=make('section',null,'game'),rows=visible.filter(o=>o.game===game);
            group.append(make('h3',game));
            for(const pid of unique(rows.map(o=>o.pid)).sort((a,b)=>Number(!b)-Number(!a))) {
                const same=rows.filter(o=>o.pid===pid);
                const heading=make('div',null,'player');
                heading.append(make('strong',same[0].player||(game==='Full slate'?'Slate notes':'Game notes')));
                for(const c of opinionCounts(same)){
                    const split=c.Over&&c.Under;
                    const text=split?c.Over+' over · '+c.Under+' under':c.Over?c.Over+' over':c.Under+' under';
                    const badge=make('span',c.line+' '+c.stat+' · '+text,'tag '+(split?'Split':c.Over?'Over':'Under'));
                    badge.title='Latest position per source on this player and stat, counting only confirmed plays at this line.';
                    heading.append(badge);
                }
                group.append(heading,...same.map(entry));
            }
            feed.append(group);
        }
    }
    function refresh(){
        items=readOpinions(localStorage,day).reverse().sort((a,b)=>b.time-a.time);
        options(q('#games'),unique(items.map(o=>o.game)).sort(),'All games');
        const authors=new Map(items.filter(o=>o.platform!=='ETR').map(o=>[authorKey(o),(o.platform==='X'?'@':'')+o.handle]));
        options(q('#by'),[...unique(items.map(o=>o.platform)),...authors],'All sources');
        draw();
    }
    for(const el of all('#filters input,#filters select')) el.oninput=draw;
    const load=guard(()=>{
        sources=opinionSources(localStorage);
        sourceView();refresh();
    });
    load();accounts(!sources.length);add(!items.length);
    const changed=e=>{if([null,OP_SOURCES,OP_KEY(day)].includes(e.key)) load();};
    window.addEventListener('storage',changed);
    return ()=>window.removeEventListener('storage',changed);
}
