"""Freeze the selected side of a fresh sportsbook quote for Jae's card."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
import re
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

from live_projections import name_key
from play_identity import prop_id
from sportsbook_lines import BOOKS, MARKETS, TEAM_NAMES, OVER_ONLY_QUOTE_BASES, OddsFeedError, american_probability, game_quotes, read_feed, sportsbook_player_key

DENVER = ZoneInfo('America/Denver')
PB_BOOK = 'Propbuilder (BetOnline)'

def sending_book(pick):
    return PB_BOOK if pick.get('book') in (PB_BOOK, 'Propbuilder') else 'FanDuel'


CONFIDENCE_TIERS = {5: 'Low', 10: 'Medium', 15: 'High'}
PRICE_REVIEW_CENTS = 5
RELATED_UNDERS = {'PTS': 'Points', 'PR': 'P+R', 'PA': 'P+A', '3PM': 'Threes', 'PRA': 'P+R+A'}
RELATED_LABELS = {**RELATED_UNDERS, 'REB': 'Rebounds'}
CARD_MARKETS = {**MARKETS, 'player_points_rebounds': 'PR', 'player_points_assists': 'PA'}


def related_under_pick(pick):
    return pick['side'] in ('Over', 'Under') and pick['stat'] in ('PTS', 'REB', 'AST', '3PM', 'PRA')


class QuoteReviewRequired(ValueError):
    def __init__(self, changes, skipped):
        super().__init__('Sportsbook odds moved by at least 5¢ or a prop line changed. Review below before sending. Nothing was sent or updated.')
        self.changes = changes
        self.skipped = skipped


def price_ticks(odds):
    """American-price cents on one continuous scale through even money."""
    if type(odds) is not int or abs(odds) < 100:
        raise ValueError('Invalid American odds.')
    return odds - 100 if odds > 0 else odds + 100


def price_move_cents(previous, current):
    return abs(price_ticks(current) - price_ticks(previous))


def worst_price(odds, cents=5):
    """Move the selected number of price ticks against the bettor, counting even money once."""
    ticks = price_ticks(odds)
    if type(cents) is not int or cents not in CONFIDENCE_TIERS:
        raise ValueError('Choose Low, Medium or High confidence.')
    ticks -= cents
    return ticks + 100 if ticks >= 0 else ticks - 100


def current_event(event_id, stats, alternate_stats, *, book_keys=('fanduel',)):
    from FanduelScrape import get_odds_api_key
    base = [key for key, stat in CARD_MARKETS.items() if stat in stats]
    alts = [key + '_alternate' for key, stat in MARKETS.items() if stat in alternate_stats]
    if alternate_stats:
        alts.append('player_double_double')
    api_key = get_odds_api_key()

    def fetch(markets):
        source_links = {'includeLinks': 'true'} if any(market.endswith('_alternate') for market in markets) else {}
        return read_feed(f'/events/{event_id}/odds', api_key, bookmakers=','.join(book_keys),
                         markets=','.join(markets), oddsFormat='american', **source_links)

    if alts:
        try:
            return fetch(base + alts)
        except OddsFeedError:
            pass  # Keep the confirmed primary playable if the alternate feed fails.
    return fetch(base)


def _fanduel_ids(outcome):
    """Read the native market and selection IDs without visiting the betslip link."""
    try:
        url = urlsplit(outcome.get('link') or '')
        if url.scheme != 'https' or not (url.hostname or '').endswith('.fanduel.com'):
            return None, None
        params = parse_qs(url.query)
        return params.get('marketId', [None])[0], params.get('selectionId', [None])[0]
    except (TypeError, ValueError):
        return None, None


def _milestone_prices(markets, stat):
    # The feed combines two native sections. In Player Stat X+, a market is
    # one threshold and its selections are players. A player's ordinary ladder
    # is one market with a different selection for each threshold.
    fixed = [rows for rows in markets.values()
             if len({line for _, _, line, _, _ in rows}) == 1
             and all(side == 'Over' and line % 1 == 0.5 for _, side, line, _, _ in rows)]
    runner_lines = defaultdict(set)
    for rows in fixed:
        for player, _, line, _, runner in rows:
            if runner:
                runner_lines[player, runner].add(line)
    preferred = defaultdict(lambda: defaultdict(set))
    for rows in fixed:
        multiple_players = len({row[0] for row in rows}) > 1
        for player, side, line, odds, runner in rows:
            if multiple_players or (runner and len(runner_lines[player, runner]) > 1):
                preferred[player, stat, side][line].add(odds)
    return preferred


def alternate_prices(event, now):
    """Collect fresh FanDuel alternate quotes by player, stat, side, and exact line."""
    prices = defaultdict(lambda: defaultdict(set))
    milestone_markets = defaultdict(lambda: defaultdict(list))
    for book in event.get('bookmakers', []):
        if book.get('key') != 'fanduel':
            continue
        for market in book.get('markets', []):
            key = market.get('key', '')
            stat = 'DD' if key == 'player_double_double' else MARKETS.get(key.removesuffix('_alternate'))
            if not stat or (stat != 'DD' and not key.endswith('_alternate')):
                continue
            try:
                updated = market.get('last_update') or book.get('last_update')
                age = (now - datetime.fromisoformat(updated.replace('Z', '+00:00'))).total_seconds()
                if not -60 <= age <= 900:
                    continue
            except (AttributeError, TypeError, ValueError):
                continue
            for outcome in market.get('outcomes', []):
                side = outcome.get('name')
                if side not in (('Yes',) if stat == 'DD' else ('Over','Under')) or not outcome.get('description'):
                    continue
                try:
                    line = 0.0 if stat == 'DD' else float(outcome['point'])
                    odds = float(outcome['price'])
                    if not math.isfinite(line) or line < 0 or not odds.is_integer() or abs(odds) < 100:
                        continue
                except (TypeError, ValueError, KeyError):
                    continue
                player = sportsbook_player_key(outcome['description'])
                prices[player, stat, side][line].add(int(odds))
                if stat != 'DD':
                    market_id, runner = _fanduel_ids(outcome)
                    if market_id:
                        milestone_markets[stat][market_id].append((player, side, line, int(odds), runner))
    for stat, markets in milestone_markets.items():
        for key, milestones in _milestone_prices(markets, stat).items():
            prices[key].update(milestones)
    return prices


def next_over(pick, prices):
    if pick['side'] != 'Over':
        return None
    ladder = prices.get((sportsbook_player_key(pick['player']), pick['stat'], 'Over'), {})
    if pick['stat'] == '3PM':
        target = pick['line'] + 1
    else:
        available = sorted(line for line, odds in ladder.items() if line > pick['line'] and len(odds) == 1)
        step = {'PTS': 5, 'REB': 2}.get(pick['stat'])
        preferred = [line for line in available if step and (line + 0.5) % step == 0]
        target = next(iter(preferred or available), None)
    odds = ladder.get(target, set())
    return {'line': target, 'odds': next(iter(odds)) if len(odds) == 1 else None}


def related_under_prices(event, now, side='Under'):
    """Use exact, fresh main-market quotes for the requested side."""
    prices = defaultdict(lambda: defaultdict(set))
    for book in event.get('bookmakers', []):
        if book.get('key') != 'fanduel':
            continue
        for market in book.get('markets', []):
            stat = CARD_MARKETS.get(market.get('key'))
            if stat not in RELATED_UNDERS:
                continue
            try:
                updated = market.get('last_update') or book.get('last_update')
                age = (now - datetime.fromisoformat(updated.replace('Z', '+00:00'))).total_seconds()
                if not -60 <= age <= 900:
                    continue
            except (AttributeError, TypeError, ValueError):
                continue
            for outcome in market.get('outcomes', []):
                if outcome.get('name') != side or not outcome.get('description'):
                    continue
                try:
                    line, odds = float(outcome['point']), float(outcome['price'])
                    if not math.isfinite(line) or line < 0 or line * 2 % 1 or not odds.is_integer() or abs(odds) < 100:
                        continue
                except (TypeError, ValueError, KeyError):
                    continue
                prices[sportsbook_player_key(outcome['description']), stat][line].add(int(odds))
    return {key: {'stat': key[1], 'line': line, 'odds': next(iter(odds))}
            for key, lines in prices.items() if len(lines) == 1
            for line, odds in lines.items() if len(odds) == 1}


def card_quote_stats(picks):
    stats = {p['stat'] for p in picks}
    if any(related_under_pick(p) for p in picks):
        stats.update(RELATED_UNDERS)
    return stats


def card_alternate_stats(picks):
    stats = {p['stat'] for p in picks}
    if any(related_under_pick(p) and p['side'] == 'Over' for p in picks):
        stats.update({'PTS', '3PM', 'PRA'})
    return stats


def shopping_prices(pick, ladders, related=None):
    name, stat, side = sportsbook_player_key(pick['player']), pick['stat'], pick['side']
    ladder = ladders.get((name, stat, side), {})
    offers = [{'line':line, 'odds':next(iter(prices))} for line, prices in sorted(ladder.items())
              if len(prices) == 1 and (line > pick['line'] if side == 'Over' else line < pick['line'])]
    double = ladders.get((name, 'DD', 'Yes'), {}).get(0, set()) if side == 'Over' else set()
    result = {'offers': offers, 'double': next(iter(double)) if len(double) == 1 else None}
    if related_under_pick(pick) and related is not None:
        related = related.get(side, related)
        result['related'] = [related[name, s] for s in RELATED_UNDERS if s != stat and (name, s) in related]
        # Main-market-only lookups miss Player Stat X+ quotes. Offer the common,
        # lower-priced milestones as additional ways to get the same side down.
        seen = {(o['stat'], o['line']) for o in result['related']}
        if side == 'Over':
            for s, step in (('PTS', 5), ('3PM', 1), ('PRA', 5), ('REB', 2)):
                if s == 'REB' and stat != 'REB':
                    continue
                for line, prices in sorted(ladders.get((name, s, side), {}).items()):
                    if (line % 1 != .5 or (line + .5) % step or len(prices) != 1
                            or (s, line) in seen or (s == stat and line >= pick['line'])):
                        continue
                    odds = next(iter(prices))
                    if odds < 130:
                        result['related'].append(dict(stat=s, line=line, odds=odds, milestone=True))
    return result


def valid_alt_choice(pick):
    choice = pick.get('alt_choice', 'auto')
    if isinstance(choice, list):
        if not 1 <= len(choice) <= 20 or any(not isinstance(c, str) or c in ('auto', 'none') for c in choice):
            raise ValueError('Choose up to 20 explicit alternates, or Auto / No alt on its own.')
        choices = sorted({valid_alt_choice({**pick, 'alt_choice': c}) for c in choice})
        return choices[0] if len(choices) == 1 else choices
    if choice in ('auto', 'none'):
        return choice
    if choice == 'dd' and pick['side'] == 'Over':
        return choice
    if (isinstance(choice, str) and re.fullmatch(r'related:(PTS|PR|PA|3PM|PRA|REB):\d+(?:\.5)?', choice)
            and related_under_pick(pick)):
        stat, line = choice.split(':')[1], float(choice.split(':')[2])
        if ((stat != pick['stat'] and stat in RELATED_UNDERS) or
                (stat == pick['stat'] and (line < pick['line'] if pick['side'] == 'Over' else line > pick['line']))):
            return choice
    if isinstance(choice, str) and re.fullmatch(r'line:\d+(?:\.5)?', choice):
        line = float(choice[5:])
        if (line > pick['line'] if pick['side'] == 'Over' else line < pick['line']):
            return choice
    raise ValueError('Choose a valid alternate for this prop.')


def missing_alt_quote(choice, shopping):
    choices = choice if isinstance(choice, list) else [choice]
    return any((c == 'dd' and shopping['double'] is None) or
               (c.startswith('related:') and not any(o['stat'] == c.split(':')[1] and o['line'] == float(c.split(':')[2])
                                                     for o in shopping.get('related', []))) or
               (c.startswith('line:') and not any(o['line'] == float(c[5:]) for o in shopping['offers']))
               for c in choices)


def prepared_events(picks, fetch, *, preview=False):
    """Fetch independent games concurrently, once each, with only needed markets."""
    groups = defaultdict(list)
    for p in picks:
        groups[p['event']].append(p)

    def load(item):
        event_id, group = item
        try:
            if not re.fullmatch(r'[a-fA-F0-9]{32}', event_id):
                raise ValueError('Event unavailable.')
            choices = [p for p in group if preview or valid_alt_choice(p) != 'none']
            stats = {p['stat'] for p in group} | (card_quote_stats(choices) if choices else set())
            alts = card_alternate_stats(choices) if choices else set()
            alts.update(p['stat'] for p in group if p.get('quote_basis') in OVER_ONLY_QUOTE_BASES)
            kwargs = {}
            if fetch is current_event:
                books = {BOOKS[sending_book(p)] for p in group}
                if choices:
                    books.add('fanduel')  # Alt/related choices explicitly display FD.
                kwargs['book_keys'] = tuple(sorted(books))
            return event_id, fetch(event_id, stats, alts, **kwargs)
        except (OddsFeedError, ValueError, TypeError, KeyError, AttributeError) as exc:
            return event_id, exc

    with ThreadPoolExecutor(max_workers=min(4, len(groups) or 1)) as pool:
        return dict(pool.map(load, groups.items()))


def event_result(events, event_id):
    result = events[event_id]
    if isinstance(result, Exception):
        raise result
    return result


def alternate_quotes(picks, fetch=current_event, clock=lambda: datetime.now(timezone.utc), preview=False, *, events=None):
    """Quote alternate choices without requiring or changing the original main price."""
    rows, skipped = [], []
    events = prepared_events(picks, fetch, preview=preview) if events is None else events
    groups = defaultdict(list)
    for p in picks:
        groups[p['event']].append(p)
    for event_id, group in groups.items():
        try:
            if not re.fullmatch(r'[a-fA-F0-9]{32}', event_id):
                raise ValueError('Event unavailable.')
            event = event_result(events, event_id)
            now = clock()
            start = datetime.fromisoformat(event['commence_time'].replace('Z', '+00:00'))
            if event['id'] != event_id or start <= now:
                raise ValueError('Game has started or is unavailable.')
            game = f"{TEAM_NAMES[event['away_team']]} @ {TEAM_NAMES[event['home_team']]}"
            ladders = alternate_prices(event, now)
            related = {side: related_under_prices(event, now, side) for side in ('Over', 'Under')}
        except (ValueError, TypeError, KeyError, AttributeError, OddsFeedError):
            skipped.extend(f"{p['player']}: alternate prices unavailable; existing card unchanged." for p in group)
            continue
        for p in group:
            if game != p['game'] or start.astimezone(DENVER).date().isoformat() != p['day']:
                skipped.append(f"{p['player']}: alternate game/date mismatch.")
                continue
            shopping = shopping_prices(p, ladders, related)
            choice = valid_alt_choice(p)
            if not preview and missing_alt_quote(choice, shopping):
                skipped.append(f"{p['player']}: selected alternate has no fresh FanDuel quote; existing card unchanged.")
                continue
            rows.append({**p, 'start': start.isoformat(), 'quoted': now.isoformat(),
                         'shopping': shopping, 'alt_choice': choice})
    return rows, skipped


def _no_prices(rows, *, sending=False):
    # A slow or missing exchange must never prevent a sportsbook delivery.
    try:
        from prediction_no import quote_no
        return quote_no(rows, sending=sending)
    except Exception:
        return {}


def preview_alternates(picks, fetch=current_event):
    rows, skipped = alternate_quotes(picks, fetch, preview=True)
    no_prices = _no_prices(rows) if fetch is current_event else {}
    result = {}
    for p in rows:
        options = []
        step = {'PTS': 5, 'REB': 2}.get(p['stat'], 1)
        offers = sorted(p['shopping']['offers'], key=lambda o: (
            (o['line'] + .5) % step != 0, abs(o['line'] - p['line'])))
        for o in offers:
            line = o['line']
            label = f"{line + .5:g}+ {p['stat']}" if p['side'] == 'Over' and line % 1 == .5 else f"{p['side']} {line:g} {p['stat']}"
            options.append({'value': f'line:{line:g}', 'odds': o['odds'], 'group': 'related' if o['odds'] < 130 else 'alts',
                            'label': f"{label} · FD {o['odds']:+d}"})
        if p['shopping']['double'] is not None:
            options.append({'value': 'dd', 'odds': p['shopping']['double'], 'group': 'related' if p['shopping']['double'] < 130 else 'alts',
                            'label': f"Double-double · FD {p['shopping']['double']:+d}"})
        for o in p['shopping'].get('related', []):
            label = (f"{o['line'] + .5:g}+ {RELATED_LABELS[o['stat']]}" if o.get('milestone')
                     else f"{p['side']} {o['line']:g} {RELATED_LABELS[o['stat']]}")
            options.append({'value': f"related:{o['stat']}:{o['line']:g}", 'odds': o['odds'], 'group': 'related',
                            'label': f"{label} · FD {o['odds']:+d}"})
        unavailable = [label for stat, label in RELATED_UNDERS.items() if stat != p['stat']
                       and stat not in {o['stat'] for o in p['shopping'].get('related', [])}]
        result[p['id']] = {'options': options, 'quoted': p['quoted'],
                          'related_unavailable': unavailable if related_under_pick(p) else []}
        if p['id'] in no_prices:
            result[p['id']]['no_prices'] = [dict(q,start=p['start']) for q in no_prices[p['id']]]
    return result, skipped


def card_quotes(picks, fetch=current_event, clock=lambda: datetime.now(timezone.utc), *, review_changes=None, events=None):
    """Requote each selected source at its exact saved line."""
    events = prepared_events(picks, fetch) if events is None else events
    groups = defaultdict(list)
    for p in picks:
        if p['status'] == 'Confirmed':
            groups[p['event']].append(p)
    rows, skipped = [], []
    for event_id, group in groups.items():
        try:
            if not re.fullmatch(r'[a-fA-F0-9]{32}', event_id):
                raise ValueError('unrecognized event')
            event = event_result(events, event_id)
            now = clock()
            start = datetime.fromisoformat(event['commence_time'].replace('Z', '+00:00'))
            if event['id'] != event_id or start <= now:
                raise ValueError('event unavailable or already started')
            game = f"{TEAM_NAMES[event['away_team']]} @ {TEAM_NAMES[event['home_team']]}"
            # Each saved fallback may refer to a different rung for the same
            # player/stat. Requote those individually below at their exact line.
            quotes = {book: game_quotes(event, [p['player'] for p in group], BOOKS[book], now)
                      for book in {sending_book(p) for p in group}}
            ladders = alternate_prices(event, now)
            related = {side: related_under_prices(event, now, side) for side in ('Over', 'Under')}
        except (OddsFeedError, ValueError, TypeError, KeyError, AttributeError):
            skipped.extend(f"{p['player']} {p['side']} {p['line']:g} {p['stat']} ({sending_book(p)}) — game or quote unavailable." for p in group)
            continue
        for p in group:
            book = sending_book(p)
            label = f"{p['player']} {p['side']} {p['line']:g} {p['stat']} ({book})"
            if game != p['game'] or start.astimezone(DENVER).date().isoformat() != p['day']:
                skipped.append(f'{label} — game changed.')
                continue
            quote = quotes[book][name_key(p['player'])].set_index('Stat').loc[p['stat']]
            if p.get('quote_basis') in OVER_ONLY_QUOTE_BASES:
                quote = game_quotes(event, [p['player']], BOOKS[book], now,
                    alternate_lines={name_key(p['player']): {p['stat']: p['line']}})[name_key(p['player'])].set_index('Stat').loc[p['stat']]
            if quote['Market status'] != 'Current':
                skipped.append(f"{label} — no fresh price ({quote['Market status']}). Not sent.")
                continue
            raw_odds = quote[p['side'] + ' odds']
            if not float(raw_odds).is_integer():
                skipped.append(f'{label} — unsupported price.')
                continue
            price = int(raw_odds)
            worst = worst_price(price, p.get('confidence_cents', 5))
            previous = p.get('send_quote', {}).get('odds', p['odds'])
            moved_line = quote['Book line'] != p['line']
            # Allow small fluctuations from the original or explicitly reviewed
            # quote. Never reset that anchor merely because a price was checked.
            if review_changes is not None and (moved_line or price_move_cents(previous, price) >= PRICE_REVIEW_CENTS):
                review_changes.append(dict(
                    id=p.get('_source_id', p['id']), book=book, kind='line' if moved_line else 'price',
                    player=p['player'], side=p['side'], stat=p['stat'], line=p['line'],
                    current_line=float(quote['Book line']), saved_odds=p['odds'],
                    previous_odds=previous, odds=price, worst=worst,
                    saved_worst=worst_price(p['odds'], p.get('confidence_cents', 5)),
                    quoted=quote['Updated UTC']))
                continue
            if moved_line:
                skipped.append(f"{label} — line moved to {quote['Book line']:g}. Review it on Edges.")
                continue
            choice = valid_alt_choice(p)
            shopping = shopping_prices(p, ladders, related)
            if missing_alt_quote(choice, shopping):
                skipped.append(f"{p['player']}: selected alternate has no fresh FanDuel quote; play not sent.")
                continue
            rows.append(dict(id=p['id'], day=p['day'], start=start.isoformat(), game=game,
                             player=p['player'], stat=p['stat'], side=p['side'], line=p['line'],
                             book=book, alt=next_over(p, ladders), shopping=shopping, alt_choice=choice, odds=price, worst=worst, breakeven=american_probability(worst),
                             quoted=quote['Updated UTC'], sent=now.isoformat()))
    return rows, skipped


def sheet_request(connection, action, day, *, ids=(), rows=(), edits=(), alt_edits=(), no_quotes=()):
    """Use the private write key only for the owner's selected Google deployment."""
    import requests
    import time
    endpoint, separator, key = connection.partition('#')
    if (not separator or not re.fullmatch(r'https://script\.google\.com/macros/s/[\w-]{20,200}/exec', endpoint)
            or not re.fullmatch(r'[a-f0-9]{64}', key)):
        raise ValueError('Paste the connection from the Jae card menu in your Google Sheet.')
    body = dict(key=key, action=action, day=day, ids=list(ids), rows=list(rows), edits=list(edits), alt_edits=list(alt_edits))
    if no_quotes:
        body['no_quotes'] = list(no_quotes)
    for attempt in range(3):
        try:
            response = requests.post(endpoint, json=body, timeout=(4,25), allow_redirects=False)
            if response.status_code in (302, 303):
                location = response.headers.get('Location','')
                if not location.startswith('https://script.googleusercontent.com/'):
                    raise ValueError('Google needs the sheet owner to finish the connection setup.')
                response = requests.get(location, timeout=(4,20), allow_redirects=False)
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, requests.JSONDecodeError):
            # An ambiguous timeout may follow a committed write. Do not replay it.
            raise ValueError('Google did not confirm delivery. Retry to check the sheet for existing rows.') from None
        if isinstance(data, dict) and data.get('ok') is True:
            return data
        # This reply is issued only before the script acquires its write lock.
        if isinstance(data, dict) and data.get('code') == 'TRACKER_BUSY' and data.get('retryable') is True:
            if attempt < 2:
                time.sleep(attempt + 1)
                continue
            raise ValueError('Jae’s tracker is busy refreshing. Nothing was sent by this request. Wait a moment and click Send again; existing plays will not be duplicated.')
        messages = {
            'CARD_HEADERS': 'The daily card headers changed. Restore its header row before sending.',
            'ALT_IDENTITY': 'An alternate update does not match its saved player, game or main line. Existing card terms were preserved.',
            'ORIGINAL_PRICE': 'A saved original price is missing. Restore that quote before changing its play-to.',
            'ALT_QUOTE': 'A selected alternate has no valid FanDuel quote. Refresh alternate prices before sending.',
            'ALT_CHOICE': 'A selected alternate could not be read. Reselect it before sending.',
            'CARD_TIME': 'The card contains an unreadable game or quote time.',
        }
        code = data.get('code') if isinstance(data, dict) else None
        raise ValueError(messages.get(code, 'The sheet rejected the request. Check its connection and daily headers.'))


def card_aliases(picks):
    return {p['id']: {p['id']} | {prop_id(dict(p, book=b)) for b in BOOKS} for p in picks}


def send_card(day, picks, connection, request=sheet_request, fetch=current_event, *, no_receipts=None):
    # Preserve PB's source and identity; retired book selections still use FD.
    # Alias lookups recognize previously delivered copies without duplicating bets.
    unique = {}
    source_ids = defaultdict(list)
    # Prefer an explicit edit. If both are edits, use the tighter limit.
    def priority(item):
        return (not item.get('alt_edited', False), not item.get('confidence_edited', False), item.get('confidence_cents', 5))

    candidates = defaultdict(list)
    for source in picks:
        if source['status'] != 'Confirmed':
            continue
        p = dict(source, _source_id=source['id'], book=sending_book(source))
        if p['book'] != source['book']:
            p['id'] = prop_id(p)
        identity = prop_id(dict(p, book='FanDuel')) if p['book'] == PB_BOOK else p['id']
        candidates[identity].append(p)
    for group in candidates.values():
        p = min(group, key=priority)
        unique[p['id']] = p
        source_ids[p['id']] = [(item['_source_id'], item.get('confidence_cents',5)) for item in group]
    confirmed = list(unique.values())
    if not confirmed:
        raise ValueError('Confirm at least one play for this slate.')
    # Recognize immutable rows sent under another book before the FanDuel-only switch.
    aliases = card_aliases(confirmed)
    all_ids = sorted(set().union(*aliases.values()))
    check = request(connection, 'check', day, ids=all_ids)
    if any(any(c.startswith('related:') for c in (choice if isinstance(choice, list) else [choice]))
           for p in confirmed for choice in [valid_alt_choice(p)]) and not check.get('relatedUnders'):
        raise ValueError('The sheet needs the related-unders update before sending these choices.')
    if any(p['side']=='Over' and any(c.startswith('related:') for c in
           (valid_alt_choice(p) if isinstance(valid_alt_choice(p),list) else [valid_alt_choice(p)]))
           for p in confirmed) and not check.get('relatedOvers'):
        raise ValueError('The sheet needs the related-plays update before sending these choices.')
    if any(isinstance(valid_alt_choice(p), list) for p in confirmed) and not check.get('multipleAlternates'):
        raise ValueError('The sheet needs the multiple-alternate update before sending these choices.')
    if any(any(c.startswith('related:' + p['stat'] + ':') for c in
               (choice if isinstance(choice, list) else [choice]))
           for p in confirmed for choice in [valid_alt_choice(p)]) and not check.get('relatedSameStat'):
        raise ValueError('The sheet needs the related-milestone update before sending these choices.')
    if any(any(c.startswith('related:REB:') for c in (choice if isinstance(choice, list) else [choice]))
           for p in confirmed for choice in [valid_alt_choice(p)]) and not check.get('relatedRebounds'):
        raise ValueError('The sheet needs the related-rebound update before sending these choices.')
    if any(sending_book(p) == PB_BOOK for p in confirmed) and not check.get('sourceBooks'):
        raise ValueError('The sheet needs the Propbuilder sending update before sending PB plays.')
    sent = set(check['existing'])
    existing = {pid for pid, keys in aliases.items() if keys & sent}
    changes = []
    new_picks = [p for p in confirmed if p['id'] not in existing]
    to_quote = new_picks + [p for p in confirmed if p['id'] in existing and p.get('alt_edited')
        and check.get('altChoices', {}).get(next(iter(aliases[p['id']] & sent))) != valid_alt_choice(p)]
    events = prepared_events(to_quote, fetch)
    rows, skipped = card_quotes(new_picks, fetch, review_changes=changes, events=events)
    if changes:
        # Check the whole new batch before *any* append, confidence or alt edit.
        raise QuoteReviewRequired(changes, skipped)
    new_ids = {r['id'] for r in rows}
    delivered = existing | new_ids
    edits = []
    for p in confirmed:
        if not p.get('confidence_edited') or p['id'] not in delivered:
            continue
        matching = aliases[p['id']] & sent
        if len(matching)>1:
            raise ValueError('Multiple sent rows match this prop. Check the daily card before changing its limit.')
        edits.append(dict(id=next(iter(matching),p['id']), cents=p['confidence_cents']))
    if edits and not check.get('confidenceEdits'):
        raise ValueError('The connected sheet needs the confidence update before sending these changes.')
    alt_pending, alt_synced = [], {}
    for p in confirmed:
        if not p.get('alt_edited') or p['id'] not in existing:
            continue
        matching = aliases[p['id']] & sent
        if len(matching) != 1:
            raise ValueError('Multiple sent rows match this prop. Check the card before changing its alternate.')
        stored_id = next(iter(matching))
        if not check.get('alternateEdits'):
            raise ValueError('The sheet needs the alternate update before sending these changes.')
        if check.get('altChoices', {}).get(stored_id) == valid_alt_choice(p):
            alt_synced[p['id']] = valid_alt_choice(p)
        else:
            alt_pending.append(dict(p, id=stored_id))
    alt_edits, alt_skipped = alternate_quotes(alt_pending, fetch, events=events)
    skipped.extend(alt_skipped)
    added = updated = alt_updated = 0
    no_rows = []
    starts = {r['id']:r['start'] for r in rows}
    for p in confirmed:
        if p['id'] not in delivered or not p.get('no_refs') or p['side']!='Under':
            continue
        match = aliases[p['id']] & sent
        if len(match)>1 or not check.get('noQuotes'):
            skipped.append(f"{p['player']} — NO quote unavailable on this card.")
            continue
        no_rows.append(dict(p, id=next(iter(match),p['id']), start=starts.get(p['id'],p['no_refs'][0]['start'])))
    offers = _no_prices(no_rows, sending=True) if no_rows else {}
    no_quotes, sent_refs = [], []
    for p in no_rows:
        available = {(q['stat'],q['n']):q for q in offers.get(p['id'], [])}
        for ref in p['no_refs']:
            q = available.get((ref['stat'],ref['n']))
            if q:
                sent_refs.append(f"{p['_source_id']}:{q['stat']}:{q['n']}")
                no_quotes.append(dict(q, id=p['id'], game=p['game'], player=p['player'],
                                      prop=f"Under {p['line']:g} {p['stat']}"))
            else:
                skipped.append(f"{p['player']} — NO {ref['n']}+ {ref['stat']} unavailable. No substitute sent.")
    if rows or edits or alt_edits or no_quotes:
        reply = request(connection, 'append', day, rows=rows, **({'edits':edits} if edits else {}),
                        **({'no_quotes':no_quotes} if no_quotes else {}),
                        **({'alt_edits': alt_edits} if alt_edits else {}))
        if no_quotes and reply.get('noSaved') != len(no_quotes):
            skipped.append('Some NO quotes could not be confirmed. Check the daily card.')
        elif no_receipts is not None:
            no_receipts.extend(sent_refs)
        added = reply['added']
        if type(added) is not int or not 0 <= added <= len(rows):
            raise ValueError('Google did not confirm the row count. Retry to check the sheet.')
        updated = reply.get('updated',0) if not edits else reply.get('updated')
        if type(updated) is not int or not 0 <= updated <= len(edits):
            raise ValueError('Google did not confirm the confidence updates. Retry to check the sheet.')
        alt_updated = reply.get('altUpdated', 0)
        if type(alt_updated) is not int or not 0 <= alt_updated <= len(alt_edits):
            raise ValueError('Google did not confirm the alternate updates. Retry to check the sheet.')
        accepted = set(reply.get('altAccepted', []))
        for p in confirmed:
            if aliases[p['id']] & accepted:
                alt_synced[p['id']] = valid_alt_choice(p)
        skipped.extend(reply.get('altSkipped', []))
    for p in confirmed:
        if p['id'] in new_ids:
            alt_synced[p['id']] = valid_alt_choice(p)
    alt_synced = {source: alt_synced[pid] for pid in alt_synced for source, _ in source_ids[pid]
                  if valid_alt_choice(unique[pid]) == next(valid_alt_choice(p) for p in picks if p['id'] == source)}
    synced = {source:cents for pid in delivered for source,cents in source_ids[pid]}
    message = f'{added} added to {day} · {updated} updated · {len(existing)} already sent.'
    if alt_updated:
        message += f' {alt_updated} alternate(s) updated.'
    if no_quotes and reply.get('noSaved'):
        message += f" {reply['noSaved']} NO quote(s) on card."
    return message, skipped, synced, alt_synced
