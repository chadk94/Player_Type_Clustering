"""Tests for publishing only complete NBA slates, without network access."""
from datetime import date
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrations"))
import publish_nba_finals as scores


def fixture():
    teams = [("AAA", "away"), ("BBB", "home")]
    comp = {"status": {"type": {"completed": True, "name": "STATUS_FINAL"}},
            "competitors": [{"team": {"abbreviation": name}, "homeAway": side, "score": "10"}
                            for name, side in teams]}
    game = {"id": "123", "competitions": [comp]}
    groups = []
    for team, _ in teams:
        players = [{"athlete": {"id": str(i + len(groups) * 10), "displayName": f"Player {i}"},
                    "stats": ["2", "1", "0", "0-0", "0", "0", "1-1", "0-0", "48"]}
                   for i in range(5)]
        groups.append({"team": {"abbreviation": team},
                       "statistics": [{"labels": scores.STATS, "athletes": players}]})
    return {"events": [game]}, {"header": game, "boxscore": {"players": groups}}


class FinalTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.day = date(2026, 12, 12)
        self.target = self.root / "2026-12-12.json"
        self.board, self.summary = fixture()

    def publish(self, strict=False):
        with patch.object(scores, "fetch", side_effect=[self.board, self.summary]):
            scores.publish(self.day, self.root, require_final=strict)

    def test_waits_for_every_game(self):
        self.board["events"].append({"id": "456", "competitions": [{
            "competitors": self.board["events"][0]["competitions"][0]["competitors"],
            "status": {"type": {"name": "STATUS_IN_PROGRESS", "completed": False}}}]})
        self.publish()
        self.assertFalse(self.target.exists())
        with self.assertRaises(ValueError):
            self.publish(strict=True)

    def test_incomplete_box_never_published(self):
        players = self.summary["boxscore"]["players"][0]["statistics"][0]["athletes"]
        players[0]["stats"][0] = "1"
        with self.assertRaisesRegex(ValueError, "reconcile"):
            self.publish()
        players[0]["stats"][0] = "2"
        players[0]["stats"][2] = None
        with self.assertRaisesRegex(ValueError, "AST"):
            self.publish()
        players.pop(0)
        with self.assertRaisesRegex(ValueError, "player list"):
            self.publish()
        self.assertFalse(self.target.exists())

    def test_protects_previously_completed_slate(self):
        self.publish()
        before = self.target.read_bytes()
        self.board["events"].clear()
        with self.assertRaises(ValueError):
            self.publish()
        self.assertEqual(self.target.read_bytes(), before)

    def test_repeat_is_idempotent_and_corrections_invalidate_stale_stats(self):
        self.publish()
        data = json.loads(self.target.read_text())
        players = list(scores.entries(data))
        self.assertEqual(len(players), 10)
        for _, row in players:
            row["opportunity"] = {"prior_games": 5}
        scores.save(self.target, data)
        before = self.target.read_bytes()
        self.publish()
        self.assertEqual(self.target.read_bytes(), before)
        self.summary["boxscore"]["players"][0]["statistics"][0]["athletes"][0]["stats"][2] = "3"
        self.publish()
        updated = dict(scores.entries(json.loads(self.target.read_text())))
        self.assertNotIn("opportunity", updated[("123", "0")])
        self.assertEqual(updated[("123", "1")]["opportunity"], {"prior_games": 5})
