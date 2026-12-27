"""Optional review inputs; failures never modify or block core projections."""
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import monotonic
from functools import lru_cache
from pathlib import Path
from io import BytesIO
import hashlib
import json
import re

import numpy as np
import pandas as pd
import requests

from live_projections import name_key

MINUTES_URL = 'https://www.rotowire.com/basketball/projected-minutes.php'
REFERENCE_COLUMNS = ['PLAYER_ID','Team','Opponent','game_date','minutes','source','updated_at','independent']
PASSING_COLUMNS = ['PLAYER_ID','GAME_ID','POTENTIAL_AST','PASSES_MADE']
PASSING_ARCHIVE_COLUMNS = ['PLAYER_ID','GAME_ID','GAME_DATE','GP','MIN','AST','POTENTIAL_AST','PASSES_MADE']
PASSING_BACKUP_URL = 'https://raw.githubusercontent.com/chadk94/Player_Type_Clustering/nba-review-passing'


def decode_passing_archive(payload, meta, season):
    """Check the exact bytes that we parse, including during a two-file refresh."""
    if meta['season'] != season or hashlib.sha256(payload).hexdigest() != meta['sha256']:
        raise ValueError('Passing checkpoint scope or checksum mismatch')
    frame = pd.read_csv(BytesIO(payload), compression='gzip', dtype={'GAME_ID':str})
    if list(frame) != PASSING_ARCHIVE_COLUMNS or frame.empty:
        raise ValueError('Invalid passing columns or empty checkpoint')
    numeric = frame[['PLAYER_ID','GP','MIN','AST','POTENTIAL_AST','PASSES_MADE']]
    counts = frame[['PLAYER_ID','GP','AST','POTENTIAL_AST','PASSES_MADE']]
    if (len(frame) != meta['rows'] or frame.duplicated(['PLAYER_ID','GAME_ID']).any()
            or frame.duplicated(['PLAYER_ID','GAME_DATE']).any()
            or frame.GAME_DATE.isna().any() or frame.GAME_ID.isna().any()
            or not np.isfinite(numeric).all().all() or numeric.lt(0).any().any()
            or counts.mod(1).ne(0).any().any() or not frame.GP.eq(1).all()
            or frame.PLAYER_ID.le(0).any() or meta.get('through',frame.GAME_DATE.max()) != frame.GAME_DATE.max()):
        raise ValueError('Invalid game-level passing checkpoint')
    return frame


def fetch_review_backup(season):
    """Only public season files are requested. No player or slate data leaves the app."""
    if not re.fullmatch(r'\d{4}-\d{2}', season):
        raise ValueError('Invalid passing season')
    url = f'{PASSING_BACKUP_URL}/review_passing_{season}.csv'
    info = requests.get(url + '.source.json', timeout=(3, 6))
    info.raise_for_status()
    blob = requests.get(url + '.gz', timeout=(3, 8))
    blob.raise_for_status()
    return decode_passing_archive(blob.content, info.json(), season)


def review_backup_status(season, backup, missing_days):
    """Flag multi-slate gaps in both sources, accounting for off-days."""
    sources = (backup, archived_review_passing(season))
    covered = {day for source in sources if source is not None for day in source.GAME_DATE.unique()}
    if not covered:
        return 'Passing reviews · No verified backup available. Retrying in the background.'
    latest = max(covered)
    pending = sum(day.isoformat() > latest for day in set(missing_days))
    note = f'Passing reviews · Backup through {latest}.'
    if pending >= 2:
        note += f' Waiting for NBA tracking on {pending} newer game dates. Missing games stay unverified.'
    return note


def archived_review_passing(season):
    """Public, game-level checkpoint for diagnostics only; rechecked against live boxes."""
    path = Path(__file__).parent / 'data' / f'review_passing_{season}.csv.gz'
    try:
        # A deployed checkpoint refresh must invalidate an already warm reader.
        stamp = (path.stat().st_mtime_ns, path.with_suffix('.source.json').stat().st_mtime_ns)
    except OSError:
        return pd.DataFrame(columns=PASSING_ARCHIVE_COLUMNS)
    return _archived_review_passing(path, season, stamp)


@lru_cache(maxsize=2)
def _archived_review_passing(path, season, stamp):
    try:
        meta = json.loads(path.with_suffix('.source.json').read_text())
        return decode_passing_archive(path.read_bytes(), meta, season)
    except (OSError, EOFError, KeyError, TypeError, ValueError):
        return pd.DataFrame(columns=PASSING_ARCHIVE_COLUMNS)


class Node:
    def __init__(self, tag='', attrs=()):
        self.tag, self.attrs, self.children, self.text = tag, dict(attrs), [], ''

    def find(self, tag=None, cls=None):
        found=[]
        for child in self.children:
            if (tag is None or child.tag==tag) and (cls is None or cls in child.attrs.get('class','').split()):
                found.append(child)
            found.extend(child.find(tag,cls))
        return found

    def content(self):
        return self.text+''.join(c.content() for c in self.children)


class MinutesHTML(HTMLParser):
    def __init__(self):
        super().__init__(); self.root=Node(); self.stack=[self.root]

    def handle_starttag(self, tag, attrs):
        node=Node(tag,attrs); self.stack[-1].children.append(node)
        if tag not in {'img','br','hr','input','meta','link','source','area','base','embed','param','wbr'}:
            self.stack.append(node)

    def handle_endtag(self, tag):
        for i in range(len(self.stack)-1,0,-1):
            if self.stack[i].tag==tag:
                del self.stack[i:]; break

    def handle_data(self, data):
        self.stack[-1].text+=data


def parse_minutes(html, roster, games, retrieved_at):
    """Read visible public Today cards only, never subscriber placeholders.

    The page has no publisher update timestamp. updated_at records our retrieval,
    not a claim that the publisher revised its projection then.
    """
    stamp=pd.Timestamp(retrieved_at)
    if stamp.tzinfo is None:raise ValueError('Minutes retrieval must include a timezone.')
    day=stamp.tz_convert('America/New_York').date()
    opponents={}
    for game in games:
        tip=pd.Timestamp(game['GameTimeUTC'])
        if tip.tz_convert('America/New_York').date()==day:
            for team,opp in [(game['Away'],game['Home']),(game['Home'],game['Away'])]:
                if team in opponents:raise ValueError('Ambiguous minutes game.')
                opponents[team]=opp
    names={}
    for row in roster.itertuples():
        for alias in (row.PLAYER_NAME,getattr(row,'WorkbookPlayerName',None)):
            if pd.notna(alias):names.setdefault((row.TEAM_ABBREVIATION,name_key(alias)),set()).add(int(row.PLAYER_ID))
    parser=MinutesHTML();parser.feed(html);output=[]
    for card in parser.root.find(cls='proj-min'):
        if card.find(cls='lineups-viz-wall'):continue
        logos=card.find('img','lineup__logo')
        if len(logos)!=1:continue
        team=logos[0].attrs.get('alt')
        if team not in opponents:continue
        for entry in card.find('li','lineups-viz__player'):
            labels=entry.find(cls='lineups-viz__player-name'); meters=entry.find(cls='minutes-meter__range')
            if len(labels)!=1 or len(meters)!=1:continue
            ids=names.get((team,name_key(labels[0].content().strip())),set())
            if len(ids)!=1:continue
            try:minutes=float(meters[0].attrs['data-proj'])
            except (KeyError,ValueError):continue
            if not np.isfinite(minutes) or not 0<=minutes<=48:continue
            output.append(dict(PLAYER_ID=next(iter(ids)),Team=team,Opponent=opponents[team],game_date=day.isoformat(),
                minutes=minutes,source='RotoWire public game minutes',updated_at=stamp.isoformat(),independent=True))
    return pd.DataFrame(output,columns=REFERENCE_COLUMNS)


def fetch_minutes_page():
    response=requests.get(MINUTES_URL,timeout=(2,4))
    response.raise_for_status()
    return response.text,pd.Timestamp.now(tz='UTC').isoformat()


class MinutesReferenceFeed:
    """A slow optional source must not block changing games or minutes."""
    def __init__(self, fetch=fetch_minutes_page):
        self.fetch=fetch; self.pool=ThreadPoolExecutor(max_workers=1)
        self.lock=Lock(); self.pending=None; self.value=None; self.refresh_at=0

    def read(self):
        with self.lock:
            if self.pending is not None and self.pending.done():
                try:self.value=self.pending.result()
                except (requests.RequestException,ValueError,OSError):pass
                self.pending=None;self.refresh_at=monotonic()+300
            if self.pending is None and monotonic()>=self.refresh_at:
                self.pending=self.pool.submit(self.fetch)
            return self.value


def matched_review_boxes(logs, matches):
    """One positive-minute appearance per unambiguous player and Eastern date."""
    ids=pd.Series({pid:str(p.ESPN_PLAYER_ID) for pid,p in matches.items()},dtype=str)
    ids=ids[~ids.duplicated(keep=False)]
    rows=logs[['ESPN_PLAYER_ID','GAME_ID','GAME_DATE','MIN','AST']].copy()
    rows['PLAYER_ID']=rows.ESPN_PLAYER_ID.astype(str).map(dict(zip(ids,ids.index)))
    rows=rows[rows.PLAYER_ID.notna() & rows.MIN.gt(0)].copy()
    rows['GAME_ID']=rows.GAME_ID.astype(str)
    rows['day']=pd.to_datetime(rows.GAME_DATE,utc=True,format='mixed').dt.tz_convert('America/New_York').dt.date
    return rows[~rows.duplicated(['PLAYER_ID','day'],keep=False)].copy()


def checked_passing_day(boxes, table):
    """Keep NBA values only for players whose final box confirms this appearance."""
    pair=boxes.set_index('PLAYER_ID').join(table,how='inner',rsuffix='_nba',validate='one_to_one')
    good=pair.GP.eq(1)&pair.AST.eq(pair.AST_nba)&(pair.MIN-pair.MIN_nba).abs().le(.5+1/60)
    checked=pair.loc[good].reset_index()
    return checked.assign(GAME_DATE=checked.day.astype(str), AST=checked.AST_nba,
                          MIN=checked.MIN_nba)[PASSING_ARCHIVE_COLUMNS]


def review_passing(season, logs, matches, read_days, *, backup=None):
    """Verified daily opportunities, including games before the production seed.

    read_days can return immediately while its existing shared feed works in the
    background. Missing tracking leaves a review unchecked, never a zero count.
    """
    columns=PASSING_COLUMNS
    if logs.empty or not matches:return pd.DataFrame(columns=columns)
    rows=matched_review_boxes(logs,matches)
    if rows.empty:return pd.DataFrame(columns=columns)
    output=[]
    # A partial remote snapshot cannot hide a bundled record. Check each
    # candidate against today's boxes before choosing between the two.
    for archive in (backup, archived_review_passing(season)):
        if archive is None or archive.empty:continue
        archive=archive[archive.PLAYER_ID.isin(rows.PLAYER_ID.unique())]
        pair=rows.merge(archive,on=['PLAYER_ID','GAME_ID'],how='inner',suffixes=('','_nba'),validate='one_to_one')
        good=(pair.day.astype(str).eq(pair.GAME_DATE_nba)&pair.GP.eq(1)&pair.AST.eq(pair.AST_nba)
              &(pair.MIN-pair.MIN_nba).abs().le(.5+1/60))
        verified=pair.loc[good,columns]
        output.append(verified)
        if len(verified)==len(rows):
            return pd.concat(output,ignore_index=True)
        covered=set(zip(verified.PLAYER_ID,verified.GAME_ID))
        rows=rows.loc[[(pid,gid) not in covered for pid,gid in zip(rows.PLAYER_ID,rows.GAME_ID)]]
    days=set(rows.day)
    # Never refetch the entire season on a cold app start just to review one game.
    # New or corrected boxes still require a fresh daily NBA match.
    tables=read_days(season,days) if days else {}
    for day, table in tables.items():
        if day in days:
            output.append(checked_passing_day(rows.loc[rows.day.eq(day)],table)[columns])
    return (pd.concat(output,ignore_index=True).drop_duplicates(['PLAYER_ID','GAME_ID'],keep='last')
            if output else pd.DataFrame(columns=columns))
