"""Read-only, pregame NO asks. Never use a traded price or create another tracked bet."""
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
import math
import re
from zoneinfo import ZoneInfo

import requests
from sportsbook_lines import TEAM_NAMES, sportsbook_player_key

ET = ZoneInfo("America/New_York")
SERIES = {"PTS":"PTS", "AST":"AST", "REB":"REB", "3PM":"3PT", "STL":"STL", "BLK":"BLK", "PRA":"PRA"}
POLY = {"points":"PTS", "assists":"AST", "rebounds":"REB", "threes":"3PM", "steals":"STL",
        "blocks":"BLK", "points_rebounds_assists":"PRA"}
KALSHI = "https://external-api.kalshi.com/trade-api/v2/markets"
GAMMA = "https://gamma-api.polymarket.com/events/slug/"
BOOKS = "https://clob.polymarket.com/books"
_POOL = ThreadPoolExecutor(max_workers=10, thread_name_prefix="no-asks")


def _request(url, **kwargs):
    response = requests.request('POST' if 'json' in kwargs else 'GET', url, timeout=(1.5, 2.5),
                                allow_redirects=False, headers={"Cache-Control":"no-cache"}, **kwargs)
    response.raise_for_status()
    return response.json()


def _batch(jobs, seconds):
    pending = {_POOL.submit(fn, *args): key for key, (fn, *args) in jobs.items()}
    done, slow = wait(pending, timeout=seconds)
    for future in slow:
        future.cancel()
    return {pending[f]: f.result() for f in done if not f.exception()}


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else 0.
    except (TypeError, ValueError):
        return 0.


def _kalshi(ticker):
    page = _request(KALSHI, params={"event_ticker":ticker, "limit":1000, "status":"open"})
    if page.get("cursor"):
        return {}
    prices = {}
    for m in page["markets"]:
        if (m.get("event_ticker") != ticker or m.get("status") != "active" or m.get("result")
                or m.get("market_type") != "binary" or m.get("strike_type") != "greater"):
            continue
        label = re.fullmatch(r"(.+):\s*(\d+)\+", m.get("yes_sub_title") or "")
        if not label:
            continue
        n = int(label[2])
        cost = _num(m.get("no_ask_dollars"))
        if (not 0 < n <= 200 or _num(m.get("floor_strike")) != n-.5 or not 0 < cost < 1
                or _num(m.get("yes_bid_size_fp")) < 1):
            continue
        key = (sportsbook_player_key(label[1]), n)
        prices[key] = cost if key not in prices else None
    return prices


def _array(raw):
    return json.loads(raw) if isinstance(raw, str) else raw


def _poly(slug):
    event = _request(GAMMA+slug)
    if event.get("slug") != slug or event.get("closed") or event.get("live") or event.get("ended"):
        return {}
    tokens = {}
    for m in event.get("markets", []):
        stat = POLY.get(m.get("sportsMarketType"))
        if not stat or not m.get("active") or m.get("closed") or not m.get("acceptingOrders"):
            continue
        match = re.fullmatch(r"(.+): [^:]+ O/U (\d+\.5)", m.get("question") or "")
        if not match or float(match[2]) != _num(m.get("line")):
            continue
        try:
            outcomes, ids = _array(m["outcomes"]), _array(m["clobTokenIds"])
            if len(ids)!=2 or len(outcomes)!=2:
                continue
            if set(outcomes)=={"Yes","No"}:
                if not re.search(r'resolve to "Yes" if .*?more than '+re.escape(match[2])+r'\b',
                                 m.get("description") or "", flags=re.I):
                    continue
                token = ids[outcomes.index("No")]
            elif set(outcomes)=={"Over","Under"}:
                token = ids[outcomes.index("Under")]
            else:
                continue
            if not re.fullmatch(r"\d{1,90}", token):
                continue
        except (TypeError, ValueError, KeyError):
            continue
        key = (sportsbook_player_key(match[1]), stat, int(float(match[2])+.5))
        tokens[key] = token if key not in tokens else None
    return tokens


def _books(ids):
    result = {}
    for book in _request(BOOKS, json=[{"token_id":v} for v in ids]):
        token = book.get('asset_id')
        if token not in ids:
            continue
        ask = min((_num(level['price']) for level in book.get("asks", [])
                   if 0 < _num(level.get('price')) < 1 and _num(level.get("size")) >= 1), default=None)
        if ask:
            result[token] = ask
    return result


def _target(p):
    if p.get('side')!='Under' or p.get('stat') not in SERIES:
        return {}
    wanted = {p['stat']:p['line']}
    # Offer points alongside PRA, anchored to a real same-player Under points line.
    if p['stat']=='PRA':
        for r in p.get('shopping',{}).get('related',[]):
            if r.get('stat')=='PTS':
                wanted['PTS']=r['line']
    return wanted


def _event(p):
    start = datetime.fromisoformat(p['start'].replace('Z','+00:00'))
    away, home = p['game'].split(' @ ')
    if (start.tzinfo is None or start<=datetime.now(timezone.utc) or
            away not in TEAM_NAMES.values() or home not in TEAM_NAMES.values() or away==home):
        return None
    day=start.astimezone(ET)
    return day.strftime('%y%b%d').upper()+away+home, f"nba-{away.lower()}-{home.lower()}-{day.date()}"


def _american(price):
    return round(100*(1-price)/price if price<=.5 else -100*price/(1-price))


def quote_no(rows, *, sending=False):
    """Match thresholds before comparing asks. A selected threshold never silently changes."""
    targets, jobs, selected = {}, {}, {}
    for p in rows:
        wanted = _target(p)
        if not wanted:
            continue
        if sending:
            for ref in p.get('no_refs', []):
                stat = ref['stat']
                if stat == p['stat'] or (p['stat'] == 'PRA' and stat == 'PTS'):
                    selected.setdefault((p['id'], stat), set()).add(ref['n'])
            wanted = {s:p['line'] for s in (p['stat'], 'PTS') if (p['id'],s) in selected}
            if not wanted:
                continue
        event = _event(p)
        if not event:
            continue
        code, slug = event
        jobs[slug]=(_poly,slug)
        for stat in wanted:
            key='KXNBA'+SERIES[stat]+'-'+code
            jobs[key]=(_kalshi,key)
            targets[p['id'],stat]=(p, key, slug, wanted[stat])
    if not targets:
        return {}
    markets=_batch(jobs, 3)
    tokens=set()
    for (pid,stat),(p,_,slug,line) in targets.items():
        player=sportsbook_player_key(p['player'])
        tokens.update(token for (name,s,n),token in markets.get(slug,{}).items()
                      if s==stat and name==player and token and (not sending or n in selected[pid,stat]))
    ids=sorted(tokens)
    # A partial response can leave only the Polymarket line on screen.
    # Retry failed Kalshi lookups once alongside the books, within the existing
    # second deadline. Never override a successful empty market or retry sends.
    followup={i:(_books,ids[i:i+100]) for i in range(0,len(ids),100)}
    if not sending:
        followup.update({key:job for key,job in jobs.items()
                         if job[0] is _kalshi and key not in markets})
    asks={}
    for key, result in _batch(followup,2.5).items():
        if isinstance(key,int):
            asks.update(result)
        else:
            markets[key]=result
    out={}
    for (pid,stat),(p,key,slug,line) in targets.items():
        if not _event(p):
            continue
        player=sportsbook_player_key(p['player'])
        offers=[(n,cost,"Kalshi") for (name,n),cost in markets.get(key,{}).items() if name==player and cost]
        offers.extend((n,asks[token],"Polymarket") for (name,s,n),token in markets.get(slug,{}).items()
                      if s==stat and name==player and token in asks)
        related = stat!=p['stat']
        # Each milestone gets one best ask. Show the exact line and nearest
        # milestone on either side. For related points, include the nearest
        # five-point milestone even when another exchange lists a closer line.
        best = {}
        for n, cost, venue in offers:
            if sending and n not in selected[pid,stat]:
                continue
            if n not in best or cost < best[n][0]:
                best[n] = (cost,venue)
        seen = set()
        for n in sorted(best,key=lambda n:(abs(n-.5-line),best[n][0],n)):
            cost,venue = best[n]
            if not sending:
                if related:
                    if 'closest' in seen and (n%5 or 'milestone' in seen):
                        continue
                    if n%5==0:
                        seen.add('milestone')
                    seen.add('closest')
                else:
                    direction = 0 if n-.5==line else (1 if n-.5>line else -1)
                    if direction in seen:
                        continue
                    seen.add(direction)
            odds=_american(cost)
            if (related or n-.5!=p['line']) and odds<=-200:
                continue
            out.setdefault(pid,[]).append(dict(
                stat=stat,n=n,cents=round(cost*100,2),venue=venue,odds=odds,
                kind='Related' if related else 'Exact' if n-.5==p['line'] else 'Nearby',
                checked=datetime.now(timezone.utc).isoformat()))
    if not sending:
        for pid, group in out.items():
            if len(group)>4:
                # Preserve the exact line, nearest neighbor and both points choices.
                out[pid] = group[:2]+group[-2:]
    return out
