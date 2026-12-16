export default function({data,parentElement,setStateValue}) {
    const root=parentElement.querySelector('section');
    const monitor=data.mode==='monitor';
    const ui=parentElement.watchUI ??= {};
    const el=(tag,text,cls)=>{
        const n=document.createElement(tag);
        if(text!=null)n.textContent=text;
        if(cls)n.className=cls;
        return n;
    };
    const button=(text,fn,cls)=>{
        const b=el('button',text,cls);b.type='button';b.onclick=fn;return b;
    };
    const time=at=>new Date(at).toLocaleTimeString('en-US',{hour:'numeric',minute:'2-digit',timeZone:'America/Denver'})+' MT';
    const price=p=>p.side+' '+p.line+' '+p.stat+' · '+p.book+' '+(p.odds>0?'+':'')+p.odds;
    const condition=r=>r.condition.name+' '+r.condition.want.toUpperCase();
    const detail=r=>r.latest ? r.latest.status+' · '+r.latest.source+' · '+time(r.latest.at) : 'No explicit update yet';
    const records=()=>watchRecords(localStorage).sort((a,b)=>b.created-a.created);
    const error=msg=>{const n=el('div',msg,'failure');n.setAttribute('role','alert');root.prepend(n);};
    const announce=r=>{
        const subject=r.pick.player+' '+r.pick.side+' '+r.pick.line+' '+r.pick.stat;
        const reason=r.state==='Expired'?'No decision by tipoff.':r.condition.name+' is '+r.latest.status+'.';
        window.nbaInjuryVoiceV2?.watchAlert?.(subject+'. '+r.state+'. '+reason,
            {key:'watch:'+r.pick.id+':'+r.created,status:r.state,at:r.alert});
    };
    function finish(r,action) {
        try {
            finishWatch(localStorage,r,action);
            notifyPicks(r.pick.day);
        } catch(e){ error(e.message); }
    }
    function list(where,rows,archive=false) {
        for(const r of rows) {
            const p=r.pick, item=el('article',null,'entry');
            const bet=el('div');
            bet.append(projectionName(p,data.previews),el('div',price(p)),el('small',p.day.slice(5)+' · '+p.game+' · '+time(r.tip)));
            const info=el('div');
            const state=el('strong',r.state,r.state==='Cleared'?'clear':r.state==='Not cleared'?'failed':'pending');
            info.append(state,el('div','If '+condition(r)),el('small',detail(r)));
            const trail=el('details');
            trail.append(el('summary','History'));
            for(const step of r.history)trail.append(el('small',time(step.at)+' · '+step.text));
            info.append(trail);
            item.append(bet,info);
            const actions=el('div',null,'actions');
            if(!archive) {
                if(r.state==='Cleared' && Date.now()<r.tip)
                    actions.append(button('Move to Today’s Plays',()=>finish(r,'release'),'primary'));
                if(Date.now()<r.tip)actions.append(button('Edit condition',()=>askForNews(p)));
                actions.append(button(r.state==='Expired'?'Archive':'Stop watching',()=>finish(r,'stop')));
                if(r.alert)actions.append(button('Dismiss alert',()=>finish(r,'dismiss')));
            } else actions.append(el('small',r.history.at(-1)?.text));
            item.append(actions);
            where.append(item);
        }
    }
    function ledger(where,day) {
        const all=records();
        const current=all.filter(r=>r.active && (!day || r.pick.day===day));
        loadPreviewGames(ui,data,setStateValue,current.map(r=>r.pick),day);
        const head=el('div',null,'headline');
        head.append(el('strong','My watches · '+current.length));
        where.append(head);
        if(!current.length)where.append(el('p','Choose Watch beside a prop or an unsent play. Pick a player and whether you need them in or out.'));
        list(where,current);
        const prior=all.filter(r=>!current.includes(r));
        if(prior.length) {
            const archive=el('details');
            archive.append(el('summary','Other dates & past watches ('+prior.length+')'));
            for(const r of prior)list(archive,[r],!r.active);
            where.append(archive);
        }
        where.append(el('small','Saved prices · Check the current line before betting. NBA or TabsNBA can resolve a condition. Watches stay private in this browser. Alerts run while the dashboard is open. Nothing sends automatically.'));
    }
    function draw() {
        try {
            if(!monitor) {
                root.replaceChildren();
                ledger(root,data.day);
                return;
            }
            const rows=records().filter(r=>r.active);
            const live=rows.some(r=>Date.now()<r.tip);
            if(live!==data.active && ui.requested!==live) {
                ui.requested=live;
                setStateValue('active',live);
            } else if(live===data.active) ui.requested=undefined;
            const banner=el('div');
            for(const r of rows.filter(r=>r.alert)) {
                const alert=el('div',null,'alert '+(r.state==='Cleared'?'yes':r.state==='Not cleared'?'no':''));
                alert.setAttribute('role','alert');
                alert.append(el('strong',r.state+' · '+r.pick.player+' '+price(r.pick)),
                    el('span','If '+condition(r)+' · '+detail(r)),
                    button('Review watch',()=>askForNews(null)),
                    button('Dismiss',()=>finish(r,'dismiss')));
                banner.append(alert);
            }
            if(ui.message)banner.append(el('div',ui.message,'message'));
            if(ui.banner?.parentNode===root)ui.banner.replaceWith(banner);else root.prepend(banner);
            ui.banner=banner;
            if(ui.list?.isConnected) {
                ui.list.replaceChildren();
                ledger(ui.list,null);
            }
        } catch {error('Waiting on news needs browser storage. Reopen the dashboard to retry.');}
    }
    function preview(event) {
        const pick=event.detail;
        ui.dialog?.close();
        const dialog=el('dialog');
        ui.dialog=dialog;
        const heading=el('div',null,'headline');
        heading.append(el('strong','Waiting on news'),button('Close',()=>dialog.close()));
        dialog.setAttribute('aria-label','Waiting on news');
        dialog.append(heading);
        root.append(dialog);
        dialog.onclose=()=>dialog.remove();
        if(!pick) {
            ui.list=el('div');
            dialog.append(ui.list);
            ledger(ui.list,null);
        } else {
            const game=data.games.find(g=>g.day===pick.day && g.game===pick.game && g.tip>Date.now());
            dialog.append(el('h3',pick.player+' · '+price(pick)),el('small',pick.game+' · '+pick.day));
            if(!game || !game.players?.length) {
                dialog.append(el('p','Waiting for a verified upcoming game and roster. Check the slate, then try again.'));
            } else {
                const record=records().find(r=>r.pick.id===pick.id && r.active);
                const sorted=[...game.players].sort((a,b)=>Number(!!b.news)-Number(!!a.news) || a.team.localeCompare(b.team) || a.name.localeCompare(b.name));
                const select=el('select');
                select.setAttribute('aria-label','Player to watch');
                select.add(new Option('Choose a player…',''));
                for(const p of sorted)select.add(new Option(p.name+' · '+p.team+(p.news?' · '+p.news.status:''),String(p.id)));
                if(record)select.value=String(record.condition.id);
                const side=el('select');
                side.setAttribute('aria-label','Required availability');
                for(const s of ['In','Out'])side.add(new Option('is '+s.toUpperCase(),s));
                if(record)side.value=record.condition.want;
                const controls=el('div',null,'criteria');
                controls.append(el('b','If'),select,side);
                dialog.append(controls,el('p','Only Available or Out from TabsNBA or the NBA resolves this watch. You’ll get an alert here while the dashboard is open.'),
                    el('small','This play stays off Jae’s card. Releasing it to Today’s Plays leaves it unchecked.'));
                const failure=el('div',null,'failure');
                const save=button(record?'Update watch':'Save watch',()=>{
                    const player=game.players.find(p=>String(p.id)===select.value);
                    if(!player)return;
                    try {
                        waitForNews(localStorage,pick,player,side.value,game.tip);
                        dialog.close();
                        ui.message='Watching '+pick.player+' '+pick.side+' '+pick.line+' '+pick.stat+' if '+player.name+' is '+side.value.toUpperCase()+' · Waiting on news';
                        notifyPicks(pick.day);
                        clearTimeout(ui.timer);
                        ui.timer=setTimeout(()=>{ui.message='';draw();},5500);
                        reconcile();
                    } catch(e){ failure.textContent=e.message; }
                },'primary');
                save.disabled=!select.value;
                select.onchange=()=>{save.disabled=!select.value;};
                dialog.append(failure,save);
            }
        }
        dialog.showModal();
    }
    function reconcile() {
        try {
            let updated=false;
            for(const r of records().filter(r=>r.active && r.state!=='Expired')) {
                const game=data.games.find(g=>g.day===r.pick.day && g.game===r.pick.game);
                const target=game?.players.find(p=>p.id===r.condition.id && p.team===r.condition.team);
                const next=updateWatch(localStorage,r,target?.news);
                if(!next)continue;
                updated=true;
                if(next.alert && next.state!==r.state)announce(next);
            }
            if(updated)notifyPicks();else draw();
        } catch {error('Unable to update watches. Check the dashboard connection and browser storage.');}
    }
    const cleanup=watchPicks(draw);
    if(monitor) {
        window.addEventListener(WATCH_OPEN,preview);
        reconcile();
    } else draw();
    return ()=>{
        cleanup();
        if(monitor)window.removeEventListener(WATCH_OPEN,preview);
    };
}
