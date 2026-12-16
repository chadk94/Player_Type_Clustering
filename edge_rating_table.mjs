export default function({data, parentElement}) {
    const root = parentElement.querySelector('section');
    const make = (tag, text) => {
        const el = document.createElement(tag);
        if (text != null) el.textContent = text;
        return el;
    };
    root.replaceChildren();
    const scroll = make('div');
    scroll.className = 'edges-scroll';
    const table = make('table');
    table.setAttribute('aria-label', data.team + ' sportsbook edges');
    const headers = table.createTHead().insertRow();
    scroll.append(table);
    const tip = make('div');
    tip.id = 'rating-detail-' + data.team;
    tip.setAttribute('role', 'tooltip');
    tip.setAttribute('popover', 'manual');
    root.append(scroll, tip);
    let active, closeTimer, restoringFocus = false, pinned = false;
    function hide() {
        clearTimeout(closeTimer);
        if (active) {
            active.removeAttribute('aria-describedby');
            if (active.hasAttribute('aria-expanded')) active.setAttribute('aria-expanded', 'false');
        }
        active = null;
        pinned = false;
        if (tip.matches(':popover-open')) tip.hidePopover();
    }
    function position() {
        if (!active) return;
        tip.style.maxHeight = '';
        const b = active.getBoundingClientRect(), t = tip.getBoundingClientRect();
        let left = Math.max(8, Math.min(b.left, innerWidth - t.width - 8)), top;
        const above = b.top - 14, below = innerHeight - b.bottom - 14;
        if (t.height <= above) top = b.top - t.height - 6;
        else if (t.height <= below) top = b.bottom + 6;
        else if (b.left >= t.width + 14 || innerWidth - b.right >= t.width + 14) {
            // Tall panels must not cover the trigger between pointer-enter and click.
            left = b.left >= t.width + 14 ? b.left - t.width - 6 : b.right + 6;
            top = Math.max(8, Math.min(b.top, innerHeight - t.height - 8));
        } else {
            tip.style.maxHeight = Math.max(60, Math.max(above, below)) + 'px';
            top = below >= above ? b.bottom + 6 : 8;
        }
        tip.style.left = left + 'px'; tip.style.top = top + 'px';
    }
    function show(button, text, technical, projection, matchup, expanded = false, pin = false) {
        clearTimeout(closeTimer);
        // A clicked panel owns its matchup until it is dismissed or another
        // trigger is deliberately clicked. Passing over other rows must not
        // replace it, including pointer-enter events caused by its own resize.
        if ((active === button && !pin) || restoringFocus || (pinned && active !== button && !pin)) return;
        // Team tables are separate components in the same page. Respect a
        // pinned panel in another table too, instead of layering over it.
        if (!window.dispatchEvent(new CustomEvent('nba-props:edge-popover-request', {
            cancelable: true, detail: {owner: tip, explicit: pin},
        }))) return;
        const updatingOpenPanel = active === button && tip.matches(':popover-open');
        // Expanding in place avoids briefly exposing/clicking the row beneath.
        // Hiding/reopening the top-layer popover also causes stray hover events.
        if (!updatingOpenPanel) hide();
        active = button;
        pinned = pin || (updatingOpenPanel && pinned);
        tip.replaceChildren(make('div', text));
        tip.classList.toggle('role-popup', !!technical);
        tip.classList.toggle('history-popup', button.dataset.popupStyle === 'history');
        tip.classList.toggle('projection-popup', !!projection);
        tip.classList.toggle('matchup-popup', !!matchup);
        tip.setAttribute('role', technical || projection || matchup ? 'dialog' : 'tooltip');
        if (matchup) {
            tip.setAttribute('aria-label', 'Recent similar-player performances vs ' + matchup.opponent);
            const heading = make('div'), title = make('strong', 'Recent similar players vs ' + matchup.opponent);
            heading.className = 'matchup-heading';
            const close = make('button', 'Close');
            close.type = 'button'; close.className = 'matchup-close';
            close.onclick = () => {
                hide(); restoringFocus = true; button.focus(); restoringFocus = false;
            };
            heading.append(title, close);
            tip.replaceChildren(heading);
            tip.append(make('div', 'Same archetype · actual game totals'));
            const usualHint = make('small', '“Usual” compares each player at the minutes shown.');
            tip.append(usualHint);
            for (const panel of matchup.panels) {
                const section = make('section');
                section.className = 'matchup-peer-section';
                section.append(make('strong', panel.title));
                if (!panel.rows.length) {
                    section.append(make('p', matchup.historyUnavailable
                        ? 'Game history is unavailable. Use Refresh live data to retry.'
                        : 'No qualifying performances for this role in the loaded games.'));
                } else {
                    const viewport = make('div'), peers = make('table');
                    viewport.className = 'matchup-peer-scroll';
                    peers.setAttribute('aria-label', panel.title + ' recent performances');
                    const header = peers.createTHead().insertRow();
                    panel.columns.forEach((col, index) => {
                        const th = make('th', col); th.scope = 'col';
                        if (index === 2) th.className = 'peer-primary';
                        header.append(th);
                    });
                    const body = peers.createTBody();
                    for (const peer of panel.rows.slice(0, expanded ? 10 : 3)) {
                        const tr = body.insertRow(), name = tr.insertCell();
                        name.append(make('span', peer.player), make('small', peer.date));
                        peer.values.forEach((value, index) => {
                            const cell = tr.insertCell(); cell.textContent = value;
                            if (index === 1) cell.className = 'peer-primary';
                        });
                    }
                    viewport.append(peers); section.append(viewport);
                    const count = Math.min(panel.rows.length, expanded ? 10 : 3);
                    const caption = make('small', `Showing ${count} of ${panel.rows.length} available appearances${panel.rows.length === 10 ? ' (latest 10)' : ''}.`);
                    section.append(caption);
                }
                tip.append(section);
            }
            if (matchup.panels.some(panel => panel.rows.length > 3)) {
                const more = make('button', expanded ? 'Show 3 recent performances' : 'Show up to 10 performances');
                more.type = 'button'; more.className = 'matchup-more';
                more.setAttribute('aria-expanded', String(expanded));
                more.onclick = () => {
                    show(button, text, null, null, matchup, !expanded, true);
                    tip.querySelector('.matchup-more').focus();
                };
                tip.append(more);
            }
            const details = make('details');
            details.append(make('summary', 'Technical details'), make('div', matchup.note + '\n\n' + text));
            details.ontoggle = position;
            tip.append(details);
            button.setAttribute('aria-expanded', 'true');
        } else if (projection) {
            tip.setAttribute('aria-label', projection.player + ' full projection');
            const title = make('strong', projection.player);
            title.className = 'projection-title';
            const context = make('div', `${projection.team} vs ${projection.opponent} · ${projection.minutes} projected minutes`);
            context.className = 'projection-context';
            const stats = make('dl');
            stats.className = 'projection-stats';
            for (const {stat, value} of projection.stats) {
                const cell = make('div');
                cell.append(make('dt', stat), make('dd', value));
                stats.append(cell);
            }
            const caption = make('div', 'Current game projections, including stats without a qualifying edge. PF = fouls; — = unavailable.');
            caption.className = 'projection-caption';
            tip.replaceChildren(title, context, stats, caption);
            button.setAttribute('aria-expanded', 'true');
        } else if (technical) {
            tip.setAttribute('aria-label', 'Play review details');
            const details = make('details');
            details.append(make('summary', 'Technical details'), make('div', technical));
            details.ontoggle = position;
            tip.append(details);
            button.setAttribute('aria-expanded', 'true');
        } else tip.removeAttribute('aria-label');
        button.setAttribute('aria-describedby', tip.id);
        if (!tip.matches(':popover-open')) tip.showPopover();
        position();
    }
    function leaveInteractive() {
        clearTimeout(closeTimer);
        closeTimer = setTimeout(() => {
            if (!pinned && !tip.contains(tip.getRootNode().activeElement)) hide();
        }, 200);
    }
    tip.onpointerenter = () => clearTimeout(closeTimer);
    tip.onpointerleave = leaveInteractive;
    tip.onfocusout = e => { if (!pinned && !tip.contains(e.relatedTarget) && e.relatedTarget !== active) hide(); };
    const sort = data.columns.indexOf('EV %');
    const note = make('div');
    note.setAttribute('role', 'status');
    root.append(note);
    const selectors = new Map();
    const portraits = new Map();
    let portraitObserver;
    function reviewButton(badge) {
        const button = make('button', badge.label);
        button.type = 'button';
        button.className = 'review-badge review-' + badge.color;
        button.dataset.popupStyle = badge.popupStyle || '';
        button.setAttribute('aria-label', badge.label + ': ' + badge.detail);
        const preview = () => show(button, badge.detail, badge.technical);
        button.onpointerenter = e => { if (e.pointerType !== 'touch') preview(); };
        button.onfocus = preview;
        if (badge.technical) {
            button.setAttribute('aria-haspopup', 'dialog');
            button.setAttribute('aria-controls', tip.id);
            button.setAttribute('aria-expanded', 'false');
            button.onclick = () => {
                preview();
                tip.querySelector('summary').focus();
            };
            button.onpointerleave = leaveInteractive;
            button.onblur = e => { if (active === button && !tip.contains(e.relatedTarget)) hide(); };
        } else {
            button.onclick = preview;
            button.onpointerleave = button.onblur = () => { if (active === button) hide(); };
        }
        return button;
    }
    function playerIdentity(name, id, plays, projection, playerBadges) {
        const identity = make('button'), avatar = make('span');
        identity.type = 'button';
        identity.setAttribute('aria-label', 'Full projection for ' + name);
        identity.setAttribute('aria-haspopup', 'dialog');
        identity.setAttribute('aria-controls', tip.id);
        identity.setAttribute('aria-expanded', 'false');
        const openProjection = () => show(identity, name + '’s full game projection is unavailable.', null, projection);
        identity.onpointerenter = e => { if (e.pointerType !== 'touch') openProjection(); };
        identity.onfocus = identity.onclick = openProjection;
        identity.onpointerleave = leaveInteractive;
        identity.onblur = e => { if (active === identity && !tip.contains(e.relatedTarget)) hide(); };
        identity.className = 'player-identity';
        if (plays > 1) identity.classList.add('multiple-plays');
        if (plays > 2) identity.classList.add('many-plays');
        avatar.className = 'player-avatar';
        avatar.setAttribute('aria-hidden', 'true');
        const parts = name.trim().split(/\s+/);
        const initials = make('span', (parts[0]?.[0] || '') + (parts.length > 1 ? parts.at(-1)[0] : ''));
        initials.className = 'player-initials';
        avatar.append(initials);
        if (Number.isSafeInteger(id) && id > 0) {
            const img = make('img');
            img.alt = '';
            img.width = 44; img.height = 32;
            img.loading = 'lazy'; img.decoding = 'async'; img.fetchPriority = 'low';
            img.referrerPolicy = 'no-referrer';
            img.onload = () => avatar.classList.add('photo-loaded');
            img.onerror = () => img.remove();
            // No request until the table is rendered and this portrait nears view.
            portraits.set(img, `https://cdn.nba.com/headshots/nba/latest/260x190/${id}.png`);
            avatar.append(img);
        }
        const playerName = make('span', name);
        playerName.className = 'player-name';
        if (plays > 1) identity.append(playerName, avatar);
        else identity.append(avatar, playerName);
        if (!playerBadges?.length) return identity;
        const group = make('span'), flags = make('span');
        group.className = 'player-with-badges';
        flags.className = 'player-badges';
        for (const badge of playerBadges) flags.append(reviewButton(badge));
        group.append(identity, flags);
        return group;
    }
    function loadVisiblePortraits() {
        const load = img => {
            img.src = portraits.get(img);
            portraits.delete(img);
        };
        if ('IntersectionObserver' in window) {
            portraitObserver = new IntersectionObserver(entries => {
                for (const entry of entries) if (entry.isIntersecting) {
                    portraitObserver.unobserve(entry.target);
                    load(entry.target);
                }
            }, {rootMargin: '100px'});
            for (const img of portraits.keys()) portraitObserver.observe(img);
        } else {
            // Older browsers still get native lazy loading and low priority.
            for (const img of portraits.keys()) load(img);
        }
    }
    function updateChecks() {
        try {
            for (const [group, {pick, inputs, watch}] of selectors) {
                const saved = savedPlay(localStorage, pick.id);
                const held = heldPlay(localStorage,pick.id);
                watch.textContent = held ? 'Watching' : 'Watch';
                watch.disabled = !!(saved?.jae_sent || saved?.confidence_edited===false);
                watch.setAttribute('aria-pressed',String(held));
                for (const [cents, input] of inputs) {
                    input.disabled = held;
                    input.checked = !held && !!saved && Number(saved.confidence_cents ?? 5) === cents;
                    input.parentElement.classList.toggle('selected', input.checked);
                }
                group.closest('tr').classList.toggle('saved-play', !!saved || held);
            }
        } catch { note.textContent = 'Allow site storage to save plays in this browser.'; }
    }
    function render() {
        selectors.clear();
        hide();
        for (const body of [...table.tBodies]) body.remove();
        for (const [i, th] of [...headers.cells].slice(1).entries()) {
            th.setAttribute('aria-sort', i === sort ? 'other' : 'none');
        }
        let body, groupProjection;
        // The payload groups players by their best EV, then their props by EV.
        for (const row of data.rows) {
            if (row.playerRowSpan) {
                body = table.createTBody();
                groupProjection = row.projection;
            }
            const tr = body.insertRow();
            const saveCell = tr.insertCell();
            let pick = row.pick || row.reversePick;
            if (pick) {
                const group = make('div'), inputs = new Map();
                const saveChoice = make('div'), choiceLabel = make('span'), reverse = make('button','⇄');
                saveChoice.className = 'save-side';
                reverse.type = 'button'; reverse.className = 'reverse-pick';
                reverse.disabled = !row.pick || !row.reversePick;
                reverse.title = reverse.disabled ? 'Opposite price unavailable or excluded by your steals/blocks Under price limit.'
                    : 'Switch the side to save. Choose Lo, Med or Hi afterward; this does not send a play.';
                const watch = make('button','Watch');
                watch.type='button';watch.className='watch-pick';
                watch.title='Waiting on news · Choose a player who needs to be in or out. Nothing is sent.';
                const snapshot=groupProjection;
                const selection=()=>{
                    const warnings=pick.model_override ? row.reverseWarnings : row.pickWarnings;
                    if(!snapshot && !warnings) return pick;
                    return {...pick,projectionCard:snapshot,savedAt:Date.now(),savedWarnings:warnings};
                };
                watch.onclick=()=>askForNews(selection());
                const choice = {pick,inputs,watch};
                function showChoice() {
                    choice.pick = pick;
                    const description = pick.player+' '+pick.side+' '+pick.line+' '+pick.stat;
                    choiceLabel.textContent = pick.side+' '+(pick.odds>0?'+':'')+pick.odds+(pick.model_override?' · Your override':'');
                    choiceLabel.title = pick.model_override
                        ? 'Model favors '+pick.model_side+'. Model projection gap for this '+pick.side+': '+pick.edge.toFixed(2)+'%. Table ratings and flags describe the model’s side.'
                        : 'Side and price to save. Table ratings and flags describe the model’s side.';
                    group.setAttribute('aria-label','Save '+description);
                    watch.setAttribute('aria-label','Waiting on news for '+description);
                    reverse.setAttribute('aria-label','Reverse side for '+pick.player+' '+pick.stat);
                    reverse.setAttribute('aria-pressed',String(!!pick.model_override));
                    for(const [cents,input] of inputs)
                        input.setAttribute('aria-label',CONFIDENCE_TIERS.get(cents).label+' confidence ('+cents+'¢) for '+description);
                    updateChecks();
                }
                reverse.onclick = () => {
                    pick = pick === row.reversePick ? row.pick : row.reversePick;
                    showChoice();
                };
                group.className = 'confidence-checks';
                group.setAttribute('role', 'group');
                for (const [cents, tier] of CONFIDENCE_TIERS) {
                    const label = make('label'), input = make('input');
                    label.className = 'confidence-choice confidence-'+cents;
                    label.title = tier.label+' confidence · '+cents+'¢ play-to allowance. Choose one; uncheck to remove.';
                    input.type = 'checkbox';
                    input.onchange = () => {
                        try {
                            if (input.checked) saveConfidence(localStorage, selection(), cents);
                            else {
                                const saved = savedPlay(localStorage, pick.id);
                                if (saved && Number(saved.confidence_cents ?? 5) === cents) setPick(localStorage, pick, false);
                            }
                            updateChecks();
                            const saved = savedPlay(localStorage, pick.id);
                            note.textContent = pick.player+' '+pick.side+' '+pick.line+' '+pick.stat + (saved ? " saved to Today's Plays · "+CONFIDENCE_TIERS.get(Number(saved.confidence_cents ?? 5))?.label : " removed from Today's Plays") + ' · '+pick.day;
                            notifyPicks(pick.day);
                        } catch { updateChecks(); note.textContent='Could not save this change. Check your browser storage.'; }
                    };
                    inputs.set(cents,input);
                    label.append(input, make('span', cents === 5 ? 'Lo' : cents === 10 ? 'Med' : 'Hi'));
                    group.append(label);
                }
                selectors.set(group,choice);
                saveChoice.append(choiceLabel,watch,reverse);saveCell.append(saveChoice,group);
                try {
                    if(row.reversePick && savedPlay(localStorage,row.reversePick.id) && (!row.pick || !savedPlay(localStorage,row.pick.id))) pick=row.reversePick;
                } catch { /* Storage errors are shown by updateChecks. */ }
                showChoice();
            }
            for (const [i, label] of row.labels.entries()) {
                const playerCell = ['Rank', 'Player'].includes(data.columns[i]);
                if (playerCell && !row.playerRowSpan) continue;
                const td = tr.insertCell();
                td.dataset.column = data.columns[i];
                if (playerCell) {
                    td.rowSpan = row.playerRowSpan;
                    td.classList.add('player-group');
                }
                if (typeof row.values[i] === 'number' || data.columns[i] === 'Book line (Over)') td.classList.add('numeric');
                if (row.styles[i]) td.style.cssText = row.styles[i];
                if (data.columns[i] === 'Review flags') {
                    for (const badge of row.reviewBadges || []) td.append(reviewButton(badge));
                } else if (data.columns[i] === 'Projected minutes') {
                    const button = make('button', label);
                    button.type = 'button'; button.className = 'minutes-source';
                    button.setAttribute('aria-label', row.labels[data.columns.indexOf('Player')] +
                        ' minutes comparison: ' + label + ' min');
                    const preview = () => show(button, row.minutesDetail || 'Minutes comparison unavailable for this game.');
                    button.onpointerenter = e => { if (e.pointerType !== 'touch') preview(); };
                    button.onfocus = button.onclick = preview;
                    button.onpointerleave = button.onblur = () => { if (active === button) hide(); };
                    td.append(button);
                } else if (data.columns[i] === 'Matchup rating') {
                    const button = make('button', label);
                    button.type = 'button';
                    button.setAttribute('aria-label', row.labels[data.columns.indexOf('Player')] + ' ' +
                        row.labels[data.columns.indexOf('Stat')] + ' matchup rating ' + label);
                    button.setAttribute('aria-haspopup', 'dialog');
                    button.setAttribute('aria-controls', tip.id);
                    button.setAttribute('aria-expanded', 'false');
                    const preview = () => show(button, row.detail, null, null, row.matchup);
                    button.onpointerenter = e => { if (e.pointerType !== 'touch') preview(); };
                    button.onfocus = preview;
                    button.onclick = () => {
                        show(button, row.detail, null, null, row.matchup, true, true);
                        (tip.querySelector('.matchup-more') || tip.querySelector('.matchup-close'))?.focus();
                    };
                    button.onpointerleave = leaveInteractive;
                    button.onblur = e => { if (!pinned && !tip.contains(e.relatedTarget)) hide(); };
                    td.append(button);
                } else if (data.columns[i] === 'Player') {
                    td.append(playerIdentity(label, row.playerId, row.playerRowSpan, row.projection, row.playerBadges));
                } else {
                    td.textContent = label;
                    if (data.columns[i] === 'Book line (Over)' && row.quoteDetail) td.title = row.quoteDetail;
                    if (data.columns[i] === 'EV %' && pick && row.values[i] != null) {
                        td.title = pick.side + ' at ' + (pick.odds > 0 ? '+' : '') + pick.odds;
                    }
                }
            }
        }
    }
    const saveHeader=make('th','Save');saveHeader.scope='col';saveHeader.title='Lo = 5¢, Med = 10¢, Hi = 15¢. ⇄ switches the side to save; then choose confidence. Model rankings and flags stay unchanged.';headers.append(saveHeader);
    data.columns.forEach((label, i) => {
        const th = make('th', data.headers?.[i] || label);
        th.scope = 'col';
        th.dataset.column = label;
        th.title = data.headerHelp?.[i] || label;
        headers.append(th);
    });
    const dismiss = e => {
        if (e.key !== 'Escape') return;
        const button = active, returnFocus = tip.contains(tip.getRootNode().activeElement);
        hide();
        if (button && returnFocus) {
            restoringFocus = true;
            button.focus();
            restoringFocus = false;
        }
    };
    const outside = e => { if (active && !e.composedPath().includes(active) && !e.composedPath().includes(tip)) hide(); };
    const claimPopover = e => {
        if (e.detail.owner === tip || !active) return;
        if (pinned && !e.detail.explicit) e.preventDefault();
        else hide();
    };
    window.addEventListener('nba-props:edge-popover-request', claimPopover);
    document.addEventListener('keydown', dismiss);
    document.addEventListener('pointerdown', outside, true);
    scroll.onscroll = hide;
    const pageScroll = e => { if (!tip.contains(e.target)) hide(); };
    window.addEventListener('scroll', pageScroll, true);
    window.addEventListener('resize', hide);
    render(); updateChecks();
    const hasIdleCallback = 'requestIdleCallback' in window;
    const portraitTask = hasIdleCallback ? window.requestIdleCallback(loadVisiblePortraits, {timeout:1500}) : setTimeout(loadVisiblePortraits, 0);
    const unwatch=watchPicks(updateChecks);
    return () => {
        if (hasIdleCallback) window.cancelIdleCallback(portraitTask); else clearTimeout(portraitTask);
        portraitObserver?.disconnect();
        unwatch();
        hide();
        document.removeEventListener('keydown', dismiss);
        document.removeEventListener('pointerdown', outside, true);
        window.removeEventListener('scroll', pageScroll, true);
        window.removeEventListener('resize', hide);
        window.removeEventListener('nba-props:edge-popover-request', claimPopover);
    };
}
