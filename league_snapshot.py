"""Keep a same-season set of public inputs across short ESPN outages."""
from threading import Lock

import pandas as pd
import requests

FEED_ERRORS = (requests.RequestException, ValueError, KeyError, TypeError)


def _records(teams):
    return tuple(sorted(zip(teams.ESPN_TEAM_ID.astype(str), teams.GAMES_PLAYED)))


class LeagueSnapshot:
    """Only public team records, player summaries and boxes. Never user inputs."""

    max_age = pd.Timedelta(hours=6)

    def __init__(self):
        self._lock = Lock()
        self._saved = None

    def _remember(self, season, state, logs, details):
        checked = pd.to_datetime(state['as_of'], utc=True, errors='coerce')
        if (pd.isna(checked) or state['errors'] or state['players'].empty
                or logs.empty or len(state['teams']) != 30):
            return
        with self._lock:
            if self._saved:
                prior_season, prior_time, _, prior_logs, _ = self._saved
                if prior_season == season and (prior_time > checked or
                        (prior_time == checked and len(logs) <= len(prior_logs))):
                    return
            # Keep one independent copy. The dashboard may recompute roles, filters
            # and minutes on every use, including when it recovers these inputs.
            saved = {k: state[k].copy(deep=True) for k in ('teams', 'players')}
            saved.update(as_of=state['as_of'], errors=[])
            self._saved = (season, checked, saved, logs.copy(deep=True), bool(details['errors']))

    def _recover(self, season, now, teams=None):
        with self._lock:
            if self._saved is None:
                return None
            prior_season, checked, state, logs, partial = self._saved
            if (prior_season != season or not pd.Timedelta(0) <= now - checked <= self.max_age
                    or checked.tz_convert('America/New_York').date() != now.tz_convert('America/New_York').date()
                    or (teams is not None and _records(teams) != _records(state['teams']))):
                return None
            return (dict(state, teams=state['teams'].copy(deep=True),
                         players=state['players'].copy(deep=True), errors=[]),
                    logs.copy(deep=True), partial, True)

    def load(self, season, load_state, load_boxes, *, now=None):
        """Return state, logs, partial coverage and whether a backup was used.

        Recovery runs outside the feed caches. Never renew a backup's timestamp
        or let a failed manual refresh clear the last good inputs.
        """
        now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
        try:
            state = load_state(season)
        except FEED_ERRORS as exc:
            saved = self._recover(season, now)
            if saved is not None:
                return saved
            # Cold start. Give a transient failure of the public standings request
            # one retry. Invalid data, rate limits and permanent errors propagate.
            if isinstance(exc, requests.HTTPError):
                if exc.response is None or exc.response.status_code not in (403, 500, 502, 503, 504):
                    raise
            elif not isinstance(exc, (requests.ConnectionError, requests.Timeout)):
                raise
            state = load_state(season)

        teams = state['teams']
        if not teams.GAMES_PLAYED.gt(0).any():
            return state, pd.DataFrame(), False, False
        try:
            logs, details = load_boxes(int(season[:4]) + 1, _records(teams))
        except FEED_ERRORS:
            saved = self._recover(season, now, teams)
            if saved is not None:
                return saved
            raise
        if logs.empty or state['players'].empty or state['errors'] or details['errors']:
            saved = self._recover(season, now, teams)
            if saved is not None and (logs.empty or state['errors'] or state['players'].empty
                                      or len(saved[1]) > len(logs)):
                return saved
            if logs.empty or state['players'].empty:
                raise ValueError('Missing current-season player summaries or game logs')
        self._remember(season, state, logs, details)
        return state, logs, bool(details['errors']), False
