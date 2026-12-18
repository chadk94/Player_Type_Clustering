"""One optional CPU job at a time, using already downloaded game prices."""
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from time import sleep

from saved_sportsbook_lines import cached_feed
from sportsbook_lines import projection_markets


_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='saved-edges')
_SLOT = BoundedSemaphore(1)


def yield_to_dashboard():
    """Give interactive work a turn between players in a background game."""
    sleep(0.010)


def saved_game_inputs(game, book, api_key, max_age):
    """Never invoke read_saved_feed, even for an empty or expired disk cache."""
    path = f"/events/{game['id']}/odds"
    params = dict(bookmakers=book, oddsFormat='american', max_age_seconds=max_age)
    props = cached_feed(path, api_key, markets=projection_markets(book), **params)
    if not props or not props.get('bookmakers'):
        return None
    lines = cached_feed(path, api_key, markets='spreads,totals', **params)
    if lines is None:
        slate = cached_feed('/odds', api_key, markets='spreads,totals', **params) or []
        lines = next((e for e in slate if e['id'] == game['id']), None)
    return (props, lines) if lines else None


class IdleEdges:
    """Owned by one dashboard snapshot. The worker never touches UI state."""
    def __init__(self):
        self.jobs = {}

    def submit(self, key, fn, *args):
        if key in self.jobs or not _SLOT.acquire(blocking=False):
            return False
        try:
            future = _WORKER.submit(fn, *args)
        except RuntimeError:
            _SLOT.release()
            return False
        future.add_done_callback(lambda _: _SLOT.release())
        if len(self.jobs) >= 16:
            self.jobs.pop(next(iter(self.jobs)))
        self.jobs[key] = future
        return True

    def take(self, key):
        # A click always takes priority. Never wait for speculative work.
        future = self.jobs.pop(key, None)
        if future is None or not future.done() or future.cancelled() or future.exception():
            return None
        return future.result()
