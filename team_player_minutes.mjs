export default function({data, parentElement, setTriggerValue}) {
    const root = parentElement.querySelector('section');
    const make = (tag, text = '') => {
        const el = document.createElement(tag);
        el.textContent = text;
        return el;
    };
    const scroll = make('div'), table = make('table'), tip = make('aside');
    scroll.className = 'scroll';
    table.setAttribute('aria-label', 'Player projections');
    scroll.append(table);
    tip.id = 'minute-comparison';
    tip.setAttribute('role', 'tooltip');
    tip.setAttribute('popover', 'manual');
    root.replaceChildren(scroll, tip);

    let active, pinned = false;
    function hide() {
        active?.removeAttribute('aria-describedby');
        active = null;
        pinned = false;
        if (tip.matches(':popover-open')) tip.hidePopover();
    }
    function show(button, name, detail, pin = false) {
        if (pinned && !pin) return;
        if (pinned && active === button) return hide();
        hide();
        active = button;
        pinned = pin;
        tip.replaceChildren(make('strong', name));
        for (const line of detail.split('\n')) {
            if (/^(Your projection|Season average|TabsNBA projection|You − TABS|Avg − TABS|Used by model): /.test(line)) {
                const [label, value] = line.split(': ');
                const pair = make('div', label);
                pair.append(make('b', value));
                tip.append(pair);
            } else {
                tip.append(make('p', line));
            }
        }
        button.setAttribute('aria-describedby', tip.id);
        tip.showPopover();
        const b = button.getBoundingClientRect(), t = tip.getBoundingClientRect();
        // Keep the whole minutes column clear while scanning down the table.
        const beside = b.right + t.width + 16 <= innerWidth || b.left >= t.width + 16;
        const left = beside ? (b.right + t.width + 16 <= innerWidth ? b.right + 8 : b.left - t.width - 8)
            : Math.max(8, Math.min(b.left + (b.width - t.width) / 2, innerWidth - t.width - 8));
        const top = beside ? Math.min(b.top, innerHeight - t.height - 8)
            : b.bottom + t.height + 14 <= innerHeight ? b.bottom + 6 : b.top - t.height - 6;
        tip.style.left = left + 'px';
        tip.style.top = Math.max(8, top) + 'px';
    }

    const {columns, rows} = data;
    const labels = {'Projected minutes': 'Min', Rank: '#', Opponent: 'Opp'};
    const player = columns.indexOf('Player'), team = columns.indexOf('Team');
    const header = table.createTHead().insertRow(), body = table.createTBody();
    // Carry the original source index along with each row through browser sorting.
    const entries = rows.map(({values, minutesLabel, minutesDetail}, index) => {
        const tr = body.insertRow();
        columns.forEach((name, col) => {
            const value = values[col], cell = tr.insertCell();
            cell.dataset.col = name;
            if (col === player) {
                const button = make('button', value);
                button.onclick = () => setTriggerValue('selection', {rows: [index]});
                cell.append(button);
            } else if (name === 'Projected minutes') {
                const button = make('button', minutesLabel);
                const title = values[player] + ' · ' + values[team];
                button.setAttribute('aria-label', title + ', compare minutes, model ' + button.textContent);
                button.onpointerenter = e => { if (e.pointerType !== 'touch') show(button, title, minutesDetail); };
                button.onpointerleave = () => { if (active === button && !pinned) hide(); };
                button.onfocus = () => show(button, title, minutesDetail);
                button.onblur = () => { if (active === button) hide(); };
                button.onclick = () => show(button, title, minutesDetail, true);
                cell.append(button);
            } else {
                cell.textContent = value == null ? '—'
                    : typeof value === 'number' && name !== 'Rank' ? value.toFixed(2) : value;
            }
        });
        return {values, tr};
    });
    columns.forEach((name, col) => {
        const th = make('th'), button = make('button', labels[name] ?? name);
        th.scope = 'col';
        th.dataset.col = name;
        button.onclick = () => {
            hide();
            const text = ['Player', 'Team', 'Opponent', 'Rank'].includes(name);
            const previous = th.getAttribute('aria-sort');
            const asc = previous ? previous === 'descending' : text;
            for (const h of header.cells) h.removeAttribute('aria-sort');
            th.setAttribute('aria-sort', asc ? 'ascending' : 'descending');
            const ordered = [...entries].sort((a, b) => {
                const x = a.values[col], y = b.values[col];
                if (x == null || y == null) return Number(x == null) - Number(y == null);
                const cmp = typeof x === 'string' ? x.localeCompare(y) : x - y;
                return asc ? cmp : -cmp;
            });
            body.replaceChildren(...ordered.map(item => item.tr));
            scroll.scrollTop = 0;
        };
        th.append(button);
        header.append(th);
    });

    const controller = new AbortController();
    const listen = (target, event, fn) => target.addEventListener(event, fn,
        {capture: true, signal: controller.signal});
    listen(document, 'pointerdown', e => {
        if (active && !e.composedPath().includes(active) && !e.composedPath().includes(tip)) hide();
    });
    listen(document, 'keydown', e => { if (e.key === 'Escape') hide(); });
    listen(document, 'scroll', hide);
    listen(scroll, 'scroll', hide);
    listen(window, 'resize', hide);
    return () => { controller.abort(); hide(); };
}
