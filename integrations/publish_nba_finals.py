"""Publish completed public NBA slates. Score collection uses only the standard library."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import json
import re
import time
from urllib.error import URLError
from pathlib import Path
from urllib.request import urlopen
from zoneinfo import ZoneInfo

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/"
STATS = ("PTS", "REB", "AST", "3PT", "STL", "BLK", "FG", "FT", "MIN")

def fetch(path):
    for attempt in range(3):
        try:
            with urlopen(BASE + path, timeout=18) as response:
                return json.load(response)
        except (URLError, TimeoutError, json.JSONDecodeError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)

def competition(raw):
    return {
        "competitors": [{"homeAway": c["homeAway"], "team": {"abbreviation": c["team"]["abbreviation"]}}
                        for c in raw["competitors"]],
        "status": {"type": {k: raw["status"]["type"][k] for k in ("name", "completed")}},
    }

def box(event):
    raw = fetch("summary?event=" + event["id"])
    header = raw["header"]
    comp = competition(header["competitions"][0])
    if str(header["id"]) != event["id"] or comp != event["competitions"][0]:
        raise ValueError("Box score disagrees with the final scoreboard")
    players = []
    for group in raw["boxscore"]["players"]:
        categories = []
        for category in group["statistics"]:
            labels = category["labels"]
            athletes = []
            for athlete in category["athletes"]:
                values = dict(zip(labels, athlete.get("stats") or []))
                athletes.append({"athlete": {"id": str(athlete["athlete"]["id"]), "displayName": athlete["athlete"]["displayName"]},
                                 "didNotPlay": athlete.get("didNotPlay") is True,
                                 "stats": [values.get(k) for k in STATS]})
            categories.append({"labels": STATS, "athletes": athletes})
        players.append({"team": {"abbreviation": group["team"]["abbreviation"]}, "statistics": categories})
    expected = {c["team"]["abbreviation"]: int(c["score"]) for c in header["competitions"][0]["competitors"]}
    if len(players) != 2 or len(expected) != 2 or {g["team"]["abbreviation"] for g in players} != set(expected):
        raise ValueError("Incomplete team coverage")
    for group in players:
        active = [a for c in group["statistics"] for a in c["athletes"] if not a["didNotPlay"]]
        if len(active) < 5 or len({a["athlete"]["id"] for a in active}) != len(active):
            raise ValueError("Incomplete or duplicate player list")
        for a in active:
            for stat, val in zip(STATS, a["stats"]):
                pattern = r"[0-9]+-[0-9]+" if stat in ("3PT", "FG", "FT") else r"[0-9]+(?::[0-9]+)?" if stat == "MIN" else r"[0-9]+"
                if not re.fullmatch(pattern, str(val)):
                    raise ValueError(f"Invalid {stat} for a participant")
        if sum(int(a["stats"][0]) for a in active) != expected[group["team"]["abbreviation"]]:
            raise ValueError("Player points do not reconcile to the final score")
    return event["id"], {"header": {"id": event["id"], "competitions": [comp]}, "boxscore": {"players": players}}


INACTIVE = {"STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_CANCELLED"}

def entries(data):
    for game_id, summary in data['boxes'].items():
        for group in summary['boxscore']['players']:
            for category in group['statistics']:
                for entry in category['athletes']:
                    if not entry['didNotPlay']:
                        yield (game_id, entry['athlete']['id']), entry


def save(target, data):
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    if not target.exists() or target.read_text() != text:
        temp = target.with_suffix(".tmp")
        temp.write_text(text)
        temp.replace(target)


def publish(day, out, require_final=False):
    board = fetch("scoreboard?dates=" + day.strftime("%Y%m%d") + "&limit=100")
    events = []
    finals = []
    for e in board["events"]:
        game_id = str(e["id"])
        comp = competition(e["competitions"][0])
        if not game_id.isdecimal() or any(ev['id'] == game_id for ev in events):
            raise ValueError("Invalid or duplicate game ID")
        if {c["homeAway"] for c in comp["competitors"]} != {"home", "away"}:
            raise ValueError("Missing home or away team")
        event = {"id": game_id, "competitions": [comp]}
        events.append(event)
        status = comp["status"]["type"]
        if status["name"] in INACTIVE:
            continue
        if status["completed"] is True and status["name"].startswith("STATUS_FINAL"):
            finals.append(event)
    target = out / (day.isoformat() + ".json")
    old = json.loads(target.read_text()) if target.is_file() else {}
    if old and (old['date'] != day.isoformat() or not set(old['boxes']).issubset(e['id'] for e in finals)):
        raise ValueError("Scoreboard regressed from a known final slate")
    if not events:
        print(f"{day}: no games returned, nothing to publish")
        return
    if any(e not in finals and e["competitions"][0]["status"]["type"]["name"] not in INACTIVE for e in events):
        if require_final:
            raise ValueError("Slate still incomplete, retaining prior data")
        print(f"{day}: waiting for all games to finish")
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        boxes = dict(pool.map(box, finals))
    data = {"date": day.isoformat(), "events": events, "boxes": boxes}
    previous = dict(entries(old)) if old else {}
    current = dict(entries(data))
    if not previous.keys() <= current.keys():
        raise ValueError("Refusing to drop a previously verified participant")
    for pair, row in current.items():
        prior = previous.get(pair, {})
        if prior.get('opportunity') and prior.get('stats') == row['stats']:
            row['opportunity'] = prior['opportunity']
    save(target, data)
    print(f"{day}: {len(events)} games, {len(boxes)} final boxes, {len(current)} players verified")


def enrich(day, out, context):
    from public_opportunities import for_day
    target = out / (day.isoformat() + ".json")
    if not target.is_file():
        return
    data = json.loads(target.read_text())
    if not data['boxes']:
        return
    profiles = for_day(day.isoformat(), context)
    count = 0
    for key, row in entries(data):
        profile = profiles.get(key)
        if not profile:
            continue
        stats = dict(zip(STATS, row["stats"]))
        threes, shots, free_throws = (int(stats[k].split("-")[1]) for k in ("3PT", "FG", "FT"))
        if (profile["fg2_attempts"], profile["fg3_attempts"], profile["ft_attempts"]) != (
                shots - threes, threes, free_throws):
            continue
        prior = row.get("opportunity", {})
        if prior.get("prior_games", 0) > profile["prior_games"]:
            continue
        # A late or incomplete tracking feed cannot remove verified history.
        for n, fields in [
            ("prior_rebounding_games", ("prior_rebounds", "prior_rebound_chances")),
            ("prior_passing_games", ("prior_assists", "prior_potential_assists")),
        ]:
            if prior.get(n, 0) > profile[n]:
                for k in (n, *fields):
                    profile[k] = prior[k]
        for k in ("potential_assists", "rebound_chances"):
            if profile.get(k) is None and prior.get(k) is not None:
                profile[k] = prior[k]
        row['opportunity'] = profile
        count += 1
    if count:
        save(target, data)
    print(f"{day}: {count} public opportunity records matched")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--end", type=date.fromisoformat)
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--mode", choices=("scores", "opportunities", "both"), default="both")
    args = ap.parse_args()
    now = datetime.now(ZoneInfo("America/New_York"))
    end = args.end or (now.date() - timedelta(days=1))
    days = [end - timedelta(days=i) for i in range(args.days)]
    args.directory.mkdir(parents=True, exist_ok=True)
    failed = False
    if args.mode != "opportunities":
        for day in days:
            try:
                publish(day, args.directory, require_final=day < end or (day < now.date() and now.hour >= 5))
            except Exception as err:
                print(f"{day}: score refresh failed: {type(err).__name__}: {str(err)[:150]}")
                failed = True
    if args.mode != "scores":
        from public_opportunities import prepare
        for year in sorted({d.year + (d.month >= 9) for d in days}):
            relevant = [d for d in days if d.year + (d.month >= 9) == year and
                        (args.directory / (d.isoformat() + ".json")).is_file()]
            if not relevant:
                continue
            context = prepare(year, refresh_days={day.isoformat() for day in relevant})
            for day in relevant:
                enrich(day, args.directory, context)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
