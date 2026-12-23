"""Refresh only the public passing checkpoint, after the final boxes have been verified."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from public_opportunities import CACHE, ROOT, passing_matches, reconcile_passing
from assist_opportunities import fetch_passing_day
from edge_review_sources import (PASSING_ARCHIVE_COLUMNS, checked_passing_day,
                                 decode_passing_archive, matched_review_boxes)

KEY = ['PLAYER_ID', 'GAME_ID']


def retry_days(missing, through):
    """Try recent gaps first, then rotate through old gaps even on partial days."""
    days = sorted(set(missing))
    older = days[:-3]
    if not older:
        return days
    start = through.toordinal() % len(older)
    return days[-3:] + (older[start:] + older[:start])[:3]


def refresh(season, through, boxes, prior, cached, fetch=fetch_passing_day):
    """Keep history on failure. Revalidate every candidate against the current box."""
    def checked(frame):
        return reconcile_passing(frame, boxes)[PASSING_ARCHIVE_COLUMNS]

    # Prior snapshots and the opportunity cache may contain different partial days.
    # Prefer entries already verified for this exact box over an older cached copy.
    verified = pd.concat([checked(prior), checked(cached)], ignore_index=True).drop_duplicates(KEY)
    missing = boxes.loc[~pd.MultiIndex.from_frame(boxes[KEY]).isin(pd.MultiIndex.from_frame(verified[KEY]))]

    def retry(day):
        try:
            table = fetch(season, date.fromisoformat(day))
            return checked_passing_day(missing.loc[missing.day.eq(day)], table)
        except Exception as exc:
            print(f'{day}: retry unavailable ({type(exc).__name__}), keeping verified history')
            return None

    with ThreadPoolExecutor(max_workers=3) as pool:
        recovered = [part for part in pool.map(retry, retry_days(missing.day, through))
                     if part is not None and not part.empty]
    # Existing records survive partial season inputs. The dashboard independently
    # rejects even a previously published row if its current box no longer agrees.
    merged = pd.concat([prior, verified, *recovered], ignore_index=True).drop_duplicates(KEY, keep='last')
    merged = merged[PASSING_ARCHIVE_COLUMNS].sort_values(['GAME_DATE','PLAYER_ID']).reset_index(drop=True)
    merged['PLAYER_ID'] = merged.PLAYER_ID.astype(int)
    total = boxes.groupby('day').size()
    coverage = checked(merged).groupby('GAME_DATE').size().reindex(total.index, fill_value=0)
    recent = total.tail(3)
    for day, count in recent.items():
        print(f'{day}: {coverage[day]}/{count} passing rows verified')
    return merged, [day for day, count in recent.items() if coverage[day] < .9 * count]


def publish(directory, through, cache=CACHE, fetch=fetch_passing_day):
    year = through.year + (through.month >= 9)
    season = f'{year-1}-{year%100:02d}'
    path = directory / f'review_passing_{season}.csv.gz'
    info = path.with_suffix('.source.json')
    if path.is_symlink() or info.is_symlink():
        raise ValueError('Invalid passing destination')
    seed = path if path.exists() or info.exists() else ROOT / 'data' / path.name
    meta = json.loads(seed.with_suffix('.source.json').read_text())
    prior = decode_passing_archive(seed.read_bytes(), meta, season)
    logs = pd.read_csv(cache / f'boxes-{year}.csv.gz', dtype={'GAME_ID':str, 'ESPN_PLAYER_ID':str})
    boxes = matched_review_boxes(logs, passing_matches(logs))
    boxes['day'] = boxes.day.astype(str)
    boxes = boxes[boxes.day.between(f'{year-1}-09-01', through.isoformat())]
    if boxes.empty or boxes.day.max() < prior.GAME_DATE.max():
        raise ValueError('Completed game data is empty or older than the published checkpoint')
    cached = pd.read_csv(cache / f'passing-{year}.csv.gz', dtype={'GAME_ID':str},
                         usecols=PASSING_ARCHIVE_COLUMNS)
    merged, weak = refresh(season, through, boxes, prior, cached, fetch)
    if not path.exists() or not merged.equals(prior):
        payload = gzip.compress(merged.to_csv(index=False).encode(), mtime=0)
        meta.update(rows=len(merged), through=merged.GAME_DATE.max(),
                    retrieved_at=datetime.now(timezone.utc).isoformat(),
                    sha256=hashlib.sha256(payload).hexdigest())
        decode_passing_archive(payload, meta, season)
        path.write_bytes(payload)
        info.write_text(json.dumps(meta, indent=2)+'\n')
    print(f'{season}: {len(merged)} rows through {merged.GAME_DATE.max()}')
    if weak:
        print('::warning::Passing below 90% on ' + ', '.join(weak) + '. Retrying on the next run.')
    return path, weak


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--end', type=date.fromisoformat, required=True)
    args = parser.parse_args()
    publish(args.directory, args.end)
