"""Bounded, private-session reuse of unchanged game calculations.

Inputs are fingerprinted by value (including DataFrame attributes). Clock
boundaries retain the exact existing freshness rules, including equality at
expiration; this is not a grace period for stale prices or injury reports.
"""
from bisect import bisect_left, bisect_right
from copy import deepcopy
import hashlib
import pickle

import pandas as pd

from edge_review import CONFIG


def fingerprint(value):
    """Include dtypes, ordering, missing values and DataFrame metadata."""
    return hashlib.sha256(pickle.dumps(value, protocol=5)).digest()


def game_references(references, game):
    """Isolate this matchup without resolving duplicate rows or missing coverage."""
    if references is None or references.empty:
        return references
    teams = (game['Home'], game['Away'])
    day = pd.Timestamp(game['GameTimeUTC']).tz_convert('America/New_York').date().isoformat()
    subset = references.loc[references.Team.isin(teams) & references.Opponent.isin(teams)
                            & references.game_date.eq(day)].reset_index(drop=True)
    if 'incomplete_teams' in subset.attrs:
        subset.attrs['incomplete_teams'] = [t for t in references.attrs['incomplete_teams'] if t in teams]
    if 'unmatched_players' in subset.attrs:
        subset.attrs['unmatched_players'] = [p for p in references.attrs['unmatched_players'] if p['Team'] in teams]
    return subset


class GameCalculationCache:
    def __init__(self, limit=48):
        self.limit = limit
        self.entries = {}

    def clear(self):
        self.entries.clear()

    def adopt(self, prepared):
        """Transfer a finished worker's entries. Normal get still verifies inputs and clock."""
        for key, value in prepared.entries.items():
            if key not in self.entries:
                if len(self.entries) >= self.limit:
                    del self.entries[next(iter(self.entries))]
                self.entries[key] = value

    def get(self, inputs, now, calculate, deadlines=lambda: ()):
        key = fingerprint(inputs)
        stamp = pd.Timestamp(now).value
        entry = self.entries.get(key)
        boundaries = entry[0] if entry else tuple(sorted(set(deadlines())))
        period = (bisect_left(boundaries, stamp), bisect_right(boundaries, stamp))
        if entry is None or entry[1] != period:
            result = calculate()
            self.entries.pop(key, None)
            if len(self.entries) >= self.limit:
                del self.entries[next(iter(self.entries))]
            self.entries[key] = (boundaries, period, deepcopy(result))
        else:
            # Keep frequently revisited games when a whole slate is inspected.
            self.entries[key] = self.entries.pop(key)
        return deepcopy(self.entries[key][2])


def source_deadlines(references=None, injury_stamp=None):
    """All instants at which existing reference/report validity can change."""
    values = []
    def add(raw, hours):
        try:
            stamp = pd.Timestamp(raw)
            if pd.notna(stamp) and stamp.tzinfo is not None:
                values.extend((stamp.value, (stamp + pd.Timedelta(hours=hours)).value))
        except (TypeError, ValueError, OverflowError):
            pass
    if references is not None:
        for row in references.to_dict('records'):
            add(row.get('updated_at'), CONFIG['minutes_source_max_hours'])
            if row.get('requires_source_timestamp', False):
                add(row.get('source_updated_at'), row.get('source_max_age_hours', CONFIG['minutes_source_max_hours']))
    if injury_stamp is not None:
        add(injury_stamp, CONFIG['injury_max_age_minutes'] / 60)
    return values
