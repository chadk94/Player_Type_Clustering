"""Public rebound tracking, reconciled to final boxes before use in the grader."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import numpy as np
import pandas as pd
from nba_api.stats.endpoints import leaguedashptstats


def fetch_rebound_day(season, day):
    nba_date = day.strftime('%m/%d/%Y')
    payload = leaguedashptstats.LeagueDashPtStats(
        pt_measure_type='Rebounding', player_or_team='Player', per_mode_simple='Totals',
        season=season, season_type_all_star='Regular Season', date_from_nullable=nba_date,
        date_to_nullable=nba_date, timeout=10).get_dict()
    expected = dict(Season=season, SeasonType='Regular Season', PtMeasureType='Rebounding',
                    PlayerOrTeam='Player', PerMode='Totals', DateFrom=nba_date, DateTo=nba_date)
    if any(payload['parameters'].get(k) != v for k, v in expected.items()):
        raise ValueError('Rebounding feed returned a different scope')
    table = payload['resultSets'][0]
    rows = pd.DataFrame(table['rowSet'], columns=table['headers'])
    rows = rows.set_index('PLAYER_ID', verify_integrity=True)[['GP', 'MIN', 'REB', 'REB_CHANCES']].apply(pd.to_numeric)
    if not np.isfinite(rows).all().all() or rows.lt(0).any().any() or (rows[['GP','REB','REB_CHANCES']] % 1).ne(0).any().any():
        raise ValueError('Invalid NBA rebounding counts')
    return rows


def reconcile(rows, boxes):
    if rows.empty:
        return rows
    # Unmatched NBA IDs are unavailable, not a shared player identity.
    keys = ['PLAYER_ID', 'GAME_ID']
    known = boxes.dropna(subset=keys)
    joined = rows.dropna(subset=keys).merge(known[['PLAYER_ID','GAME_ID','day','REB','MIN']],
                        on=['PLAYER_ID','GAME_ID'], suffixes=('','_box'), validate='one_to_one')
    return joined[joined.GP.eq(1) & joined.GAME_DATE.eq(joined.day)
                  & joined.REB.eq(joined.REB_box) & (joined.MIN-joined.MIN_box).abs().le(.5+1/60)
                  & joined.REB_CHANCES.ge(joined.REB)]


def enrich_boxes(boxes, year, cache):
    path = cache / f'rebounding-{year}.csv.gz'
    columns = ['PLAYER_ID','GAME_ID','GAME_DATE','GP','MIN','REB','REB_CHANCES']
    prior = pd.read_csv(path, dtype={'GAME_ID': str}) if path.exists() else pd.DataFrame(columns=columns)
    prior = reconcile(prior, boxes)[columns]
    days = sorted(set(boxes.day))
    # Recent dates refresh; missing player records also receive rotating retries.
    matched = set(zip(prior.PLAYER_ID, prior.GAME_ID))
    missing_days = sorted({b.day for b in boxes[boxes.PLAYER_ID.notna()].itertuples()
                           if (b.PLAYER_ID, b.GAME_ID) not in matched})
    absent_days = set(days) - set(prior.GAME_DATE)
    cursor_path = cache / f'rebounding-retry-{year}.txt'
    cursor = cursor_path.read_text().strip() if cursor_path.exists() else ''
    rotate = [d for d in missing_days if d > cursor] + [d for d in missing_days if d <= cursor]
    refresh = sorted(absent_days | set(days[-3:]) | set(rotate[:3]))
    season = f'{year-1}-{year%100:02d}'
    def fetch(day):
        try:
            frame = fetch_rebound_day(season, date.fromisoformat(day))
            result = []
            for b in boxes[boxes.day.eq(day) & boxes.PLAYER_ID.notna()].itertuples():
                if b.PLAYER_ID not in frame.index:
                    continue
                p = frame.loc[b.PLAYER_ID]
                if p.GP != 1 or p.REB != b.REB or abs(p.MIN-b.MIN) > .5+1/60 or p.REB > p.REB_CHANCES:
                    continue
                result.append(dict(PLAYER_ID=int(b.PLAYER_ID),GAME_ID=b.GAME_ID,GAME_DATE=day,
                                   GP=1,MIN=p.MIN,REB=int(p.REB),REB_CHANCES=int(p.REB_CHANCES)))
            return result
        except Exception as exc:
            print(f'{day}: rebound chances unavailable ({type(exc).__name__}); retaining verified rows', flush=True)
            return []
    with ThreadPoolExecutor(max_workers=4) as pool:
        fresh = [r for result in pool.map(fetch, refresh) for r in result]
    updates = pd.DataFrame(fresh, columns=columns)
    tracked = updates if prior.empty else pd.concat([prior, updates], ignore_index=True) if fresh else prior
    tracked = tracked.drop_duplicates(['PLAYER_ID','GAME_ID'], keep='last')
    verified = reconcile(tracked,boxes)[columns]
    verified.to_csv(path,index=False)
    if rotate[:3]: cursor_path.write_text(rotate[:3][-1])
    print(f'Rebounding history: {len(verified)} verified player games',flush=True)
    chances = dict(zip(zip(verified.PLAYER_ID,verified.GAME_ID),verified.REB_CHANCES))
    result = boxes.copy()
    result['REB_CHANCES'] = [chances.get((b.PLAYER_ID,b.GAME_ID),float('nan')) for b in boxes.itertuples()]
    return result
