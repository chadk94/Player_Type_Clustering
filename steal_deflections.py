"""Frozen, holdout-tested steals baseline; matchup and probability code stay separate.

NBA hustle totals provide deflections, not a direct steals conversion probability.
Coefficients were fitted on 2024-25 (ridge alpha .001 selected within that season)
and evaluated on the untouched 2025-26 holdout. They are not refitted in the app.
Current totals use the NBA's rounded season minutes (at most 0.5 minute rounding),
while the historical experiment summed exact tracked box-score minutes.
"""
from datetime import date, datetime, timedelta
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from background_feed import BackgroundFeed

POLICY_VERSION = 'learned-steals-2026-12-08-v1'
COEFFICIENTS = (-0.2397878502640979, 0.2685411834242081, 0.48322435115685625)
DATA = Path(__file__).parent / 'data'


def learned_rate(steals_rate, deflection_rate):
    """Per-minute mean, using exactly the frozen development-season coefficients."""
    intercept, steals, deflections = COEFFICIENTS
    return math.exp(intercept + steals * math.log(max(36 * steals_rate, .02))
                    + deflections * math.log(max(36 * deflection_rate, .02))) / 36


def valid_totals(row):
    try:
        gp, minutes, count = (float(row[k]) for k in ('games', 'minutes', 'deflections'))
        return (all(math.isfinite(v) for v in (gp, minutes, count))
                and 0 < gp <= 82 and gp.is_integer() and 0 < minutes <= gp * 65
                and count >= 0 and count.is_integer())
    except (KeyError, TypeError, ValueError):
        return False


def adjusted_rate(rate, sample, *, current_ok, appearances, current_minutes, prior_minutes):
    """Return (rate, applied), preserving the old baseline for insufficient data."""
    if not math.isfinite(rate) or rate < 0 or not sample:
        return rate, False
    prior = sample.get('prior')
    current = sample.get('current')
    prior = prior if valid_totals(prior) else None
    current = current if valid_totals(current) else None
    # A feed ahead of the box-score baseline must not mix mismatched exposures.
    # ESPN's per-game minutes are rounded, as are NBA aggregate hustle minutes.
    if current and (current['games'] > appearances or
                    current['minutes'] > current_minutes + max(1., .06 * appearances)):
        return rate, False
    hm, hg, hd = ((current[k] for k in ('minutes', 'games', 'deflections'))
                  if current else (0., 0., 0.))
    hw = prior_minutes if prior else 0.
    hr = prior['deflections'] / prior['minutes'] if prior else math.nan
    dr = ((hd + (hw * hr if hw else 0.)) / (hm + hw)
          if current_ok and hm > 0 else hr)
    coverage_ok = appearances < 20 or (current_minutes > 0 and hm / current_minutes >= .8)
    eligible = ((current_ok and hg >= 3 and hm >= 45)
                or (hw > 0 and prior['minutes'] >= 200))
    if not (coverage_ok and eligible and math.isfinite(dr)):
        return rate, False
    return learned_rate(rate, dr), True


def validate_snapshot(snapshot, season, *, today=None):
    today = today or datetime.now(ZoneInfo('America/New_York')).date()
    if snapshot.get('season') != season or not re.fullmatch(r'\d{4}-\d{2}', season):
        raise ValueError('Wrong deflections season')
    as_of = date.fromisoformat(snapshot['as_of'])
    if not date(int(season[:4]), 7, 1) <= as_of < today:
        raise ValueError('Deflections snapshot date is invalid')
    rows = snapshot['players']
    if not rows or any(not str(pid).isdigit() or not valid_totals(r) for pid, r in rows.items()):
        raise ValueError('Invalid deflections totals')
    return snapshot


def parse_hustle(payload, season, as_of):
    params = payload['parameters']
    if (params.get('SeasonYear') != season or params.get('PerMode') != 'Totals'
            or params.get('SeasonType') != 'Regular Season'
            or params.get('DateFrom') not in ('', None)
            or params.get('DateTo') != date.fromisoformat(as_of).strftime('%m/%d/%Y')):
        raise ValueError('Unexpected NBA hustle query')
    table = payload['resultSets'][0]
    players = {}
    for values in table['rowSet']:
        row = dict(zip(table['headers'], values))
        pid = str(int(row['PLAYER_ID']))
        # Nonparticipants are absent, never interpreted as a zero-deflection game.
        if float(row['MIN']) <= 0 or float(row['G']) <= 0:
            continue
        if pid in players:
            raise ValueError('Duplicate NBA hustle player')
        players[pid] = dict(games=float(row['G']), minutes=float(row['MIN']),
                            deflections=float(row['DEFLECTIONS']))
    return validate_snapshot(dict(season=season, as_of=as_of, players=players), season)


@lru_cache(maxsize=4)
def bundled_snapshot(season):
    path = DATA / f'steal_deflections_{season}.json'
    if not path.exists():
        return None
    return validate_snapshot(json.loads(path.read_text()), season)


class StealDeflectionFeed:
    """One background request per hour; bundled/disk totals make UI reads immediate."""
    def __init__(self, season, cache_dir, fetch=None, executor=None):
        if not re.fullmatch(r'\d{4}-\d{2}', season):
            raise ValueError('Invalid season')
        self.season, self.cache_dir = season, Path(cache_dir)
        self.feed = BackgroundFeed(executor=executor)
        self.fetch = fetch or self._fetch
        self.saved = bundled_snapshot(season)
        try:
            disk = validate_snapshot(json.loads(self.path.read_text()), season)
            if self.saved is None or disk['as_of'] >= self.saved['as_of']:
                self.saved = disk
        except (OSError, ValueError, KeyError, TypeError):
            pass

    @property
    def path(self):
        return self.cache_dir / f'{self.season}.json'

    def _fetch(self):
        from nba_api.stats.endpoints import leaguehustlestatsplayer
        day = datetime.now(ZoneInfo('America/New_York')).date() - timedelta(days=1)
        payload = leaguehustlestatsplayer.LeagueHustleStatsPlayer(
            season=self.season, date_to_nullable=day.strftime('%m/%d/%Y'), timeout=8).get_dict()
        return parse_hustle(payload, self.season, day.isoformat())

    def _refresh(self):
        snapshot = validate_snapshot(self.fetch(), self.season)
        if self.saved:
            if snapshot['as_of'] < self.saved['as_of']:
                raise ValueError('Deflections feed moved backwards')
            # A partial response must not replace complete saved exposure.
            for pid, old in self.saved['players'].items():
                new = snapshot['players'].get(pid)
                if not new or new['games'] < old['games'] or new['minutes'] < old['minutes'] - 1:
                    raise ValueError('Incomplete deflections refresh')
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode='w', dir=self.cache_dir, delete=False) as f:
            json.dump(snapshot, f)
            name = f.name
        Path(name).replace(self.path)
        return snapshot

    def read(self):
        snapshot = self.feed.read(self._refresh, refresh_after=3600)
        current = snapshot.value or self.saved
        if snapshot.value:
            self.saved = snapshot.value
        year = int(self.season[:4]) - 1
        prior = bundled_snapshot(f'{year}-{str(year + 1)[-2:]}')
        old = prior['players'] if prior else {}
        new = current['players'] if current else {}
        return {int(pid): dict(prior=old.get(pid), current=new.get(pid),
                               as_of=current['as_of'] if current else '')
                for pid in old.keys() | new.keys()}
