"""Refresh only the public passing checkpoint, after the final boxes have been verified."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from functools import partial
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


def refresh(season, through, boxes, prior, cached, fetch=fetch_passing_day, *, slow_fetch=None):
    """Keep history on failure. Revalidate every candidate against the current box."""
    def checked(frame):
        return reconcile_passing(frame, boxes)[PASSING_ARCHIVE_COLUMNS]

    # Prior snapshots and the opportunity cache may contain different partial days.
    # Prefer entries already verified for this exact box over an older cached copy.
    verified = pd.concat([checked(prior), checked(cached)], ignore_index=True).drop_duplicates(KEY)
    missing = boxes.loc[~pd.MultiIndex.from_frame(boxes[KEY]).isin(pd.MultiIndex.from_frame(verified[KEY]))]

    def retry(day, loader=fetch):
        try:
            table = loader(season, date.fromisoformat(day))
            return checked_passing_day(missing.loc[missing.day.eq(day)], table)
        except Exception as exc:
            print(f'{day}: retry unavailable ({type(exc).__name__}), keeping verified history')
            return None

    # A prolonged outage can leave several consecutive slates completely absent.
    # Cover the last two weeks first, even when old partial dates consume the rotation.
    dates = retry_days(missing.day, through)
    recent_cutoff = (through - timedelta(days=13)).isoformat()
    dates += sorted(set(missing.loc[missing.day.ge(recent_cutoff), 'day']) - set(dates), reverse=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        recovered = [part for part in pool.map(retry, dates)
                     if part is not None and not part.empty]
    # The dashboard uses a short request timeout. The background publisher can
    # afford a separate, serialized pass after timeouts and partial responses.
    if slow_fetch is not None and dates:
        received = pd.concat([verified, *recovered], ignore_index=True)
        checked_keys = pd.MultiIndex.from_frame(received[KEY])
        remaining = missing.loc[~pd.MultiIndex.from_frame(missing[KEY]).isin(checked_keys)]
        for day in sorted(set(remaining.day) & set(dates), reverse=True)[:5]:
            if day < recent_cutoff:
                break
            part = retry(day, slow_fetch)
            if part is None or part.empty:
                print(f'::warning::{day} missing passing records after both attempts')
                continue
            # A partial retry must never replace a previously verified row.
            recovered.append(part.loc[~pd.MultiIndex.from_frame(part[KEY]).isin(checked_keys)])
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


def check_live_source(season, boxes, fetch):
    """A current archive can mask an unreachable source. Probe it on deployment."""
    day = boxes.day.max()
    group = boxes[boxes.day.eq(day)]
    try:
        matched = checked_passing_day(group, fetch(season, date.fromisoformat(day)))
    except Exception as exc:
        print(f'::warning::NBA live passing check for {day} unavailable ({type(exc).__name__})')
        return False
    level = 'notice' if len(matched) else 'warning'
    print(f'::{level}::NBA live passing check for {day} verified {len(matched)}/{len(group)} rows')
    return not matched.empty


def publish(directory, through, cache=CACHE, fetch=fetch_passing_day, *, independent=False, check_source=False):
    year = through.year + (through.month >= 9)
    season = f'{year-1}-{year%100:02d}'
    path = directory / f'review_passing_{season}.csv.gz'
    info = path.with_suffix('.source.json')
    if path.is_symlink() or info.is_symlink():
        raise ValueError('Invalid passing destination')
    seed = path if path.exists() or info.exists() else ROOT / 'data' / path.name
    meta = json.loads(seed.with_suffix('.source.json').read_text())
    prior = decode_passing_archive(seed.read_bytes(), meta, season)
    source = cache / (f'review-boxes-{year}.csv.gz' if independent else f'boxes-{year}.csv.gz')
    logs = (pd.read_csv(source, dtype={'GAME_ID':str, 'ESPN_PLAYER_ID':str})
            if source.exists() else pd.DataFrame())
    if independent:
        from review_boxes import recent_boxes
        logs = recent_boxes(through, logs, verified=prior)
        if logs.empty:
            raise ValueError('No completed regular-season games')
        cache.mkdir(parents=True, exist_ok=True)
        logs.to_csv(source, index=False)
    boxes = matched_review_boxes(logs, passing_matches(logs))
    boxes['day'] = boxes.day.astype(str)
    boxes = boxes[boxes.day.between(f'{year-1}-09-01', through.isoformat())]
    if boxes.empty or boxes.day.max() < prior.GAME_DATE.max():
        raise ValueError('Completed game data is empty or older than the published checkpoint')
    cached = (prior.iloc[:0] if independent else
              pd.read_csv(cache / f'passing-{year}.csv.gz', dtype={'GAME_ID':str},
                          usecols=PASSING_ARCHIVE_COLUMNS))
    slow = partial(fetch_passing_day, timeout=20) if independent and fetch is fetch_passing_day else None
    merged, weak = refresh(season, through, boxes, prior, cached, fetch, slow_fetch=slow)
    if check_source:
        check_live_source(season, boxes, slow or fetch)
    if not path.exists() or not merged.equals(prior):
        payload = gzip.compress(merged.to_csv(index=False).encode(), mtime=0)
        meta.update(rows=len(merged), through=merged.GAME_DATE.max(),
                    retrieved_at=datetime.now(timezone.utc).isoformat(),
                    sha256=hashlib.sha256(payload).hexdigest())
        decode_passing_archive(payload, meta, season)
        path.write_bytes(payload)
        info.write_text(json.dumps(meta, indent=2)+'\n')
    print(f'{season}: {len(merged)} rows through {merged.GAME_DATE.max()}')
    missing_dates = [d for d in logs.attrs.get('incomplete_days', [])
                     if d >= (through - timedelta(days=2)).isoformat()]
    weak = sorted(set(weak).union(missing_dates))
    if weak:
        print('::warning::Incomplete passing coverage or missing finals on ' + ', '.join(weak) + '. Retrying on the next run.')
    return path, weak


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--end', type=date.fromisoformat, required=True)
    parser.add_argument('--independent', action='store_true')
    parser.add_argument('--check-source', action='store_true')
    args = parser.parse_args()
    path, weak = publish(args.directory, args.end, independent=args.independent, check_source=args.check_source)
    if args.independent:
        info = json.loads(path.with_suffix('.source.json').read_text())
        print(f"Most recent verified tracking: {info['through']}")
        # A missing game at the provider must not block other verified games.
        # Signal a full outage *after* allowing a partial recovery to publish.
        missing = len(weak) >= 3
        if missing:
            print('::warning::Three recent slates still have incomplete passing coverage')
        import os
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"],"a") as output:
                print("retry="+str(bool(weak)).lower(), file=output)
                print("outage="+str(missing).lower(), file=output)
