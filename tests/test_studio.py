import tempfile
import unittest
from pathlib import Path
from threading import Event

from chessalpha.app.studio import Studio


class SessionTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.db = Path(folder) / "对弈.sqlite3"
        self.events = []
        self.done = Event()

        def receive(data):
            self.events.append(data)
            if not data["running"]:
                self.done.set()

        self.session = Studio(self.db, receive)
        self.addCleanup(self.session.close)

    def command(self, action, **params):
        return self.session.dispatch(action, {"version": self.session.version, **params})

    def test_tree_and_analysis_roundtrip(self):
        self.command("new", variant="chess")
        self.command("play", move="e2e4")
        self.command("play", move="e7e5")
        self.command("undo")
        leaf = self.command("play", move="c7c5")
        config = {"time_ms": 3000, "depth": 2, "threads": 2, "lmr": False}
        self.command("search", apply=False, config=config)
        self.assertTrue(self.done.wait(5))
        data = self.command("save", title="两种应手")
        self.assertEqual(data["fen"], leaf["fen"])
        self.assertEqual(data["analysis"]["depth"], 2)
        self.assertEqual(data["analysis"]["config"], config)
        self.session.close()
        self.session = Studio(self.db)
        self.addCleanup(self.session.close)
        restored = self.command("load", id=data["record_id"])
        for key in (
            "fen",
            "hash",
            "title",
            "tree",
            "line",
            "cursor",
            "analysis",
            "config",
            "rules",
        ):
            self.assertEqual(restored[key], data[key])
        main = self.command("goto", cursor=2)
        self.assertEqual(main["last_move"], "e7e5")
        self.command("save", title="主线")
        self.assertEqual(len(self.command("list")), 1)
        self.assertEqual(self.command("goto", cursor=3)["analysis"], data["analysis"])

    def test_cancel_undo_switch_and_version(self):
        config = {"time_ms": 30000, "depth": 32, "threads": 2, "lmr": True}
        first = self.command("play", move="b2e2")
        searching = self.command("search", apply=True, config=config)
        self.assertTrue(searching["running"])
        with self.assertRaises(ValueError):
            self.command("play", version=first["version"], move="b9c7")
        after = self.command("undo")
        self.assertEqual(after["ply"], 0)
        self.command("search", apply=True, config=config)
        latest = self.command("new", variant="chess")
        with self.session.lock:
            watchers = list(self.session.watchers)
        for worker in watchers:
            worker.join(5)
            self.assertFalse(worker.is_alive())
        current = self.command("snapshot")
        self.assertEqual(current["fen"], latest["fen"])
        self.assertFalse(current["running"])
        self.assertEqual(current["ply"], 0)
        self.assertGreater(current["seq"], latest["seq"])
        self.assertTrue(all(e["version"] < latest["version"] for e in self.events))

    def test_background_move_closes_once(self):
        self.command(
            "search", apply=True, config={"time_ms": 2000, "depth": 2, "threads": 2, "lmr": True}
        )
        self.assertTrue(self.done.wait(5))
        self.assertEqual(self.events[-1]["ply"], 1)
        sequence = [e["seq"] for e in self.events]
        self.assertEqual(sequence, sorted(set(sequence)))
        self.session.close()
        self.assertFalse(self.session.watchers)
        with self.assertRaises(RuntimeError):
            self.command("snapshot")

    def test_invalid_operations_are_atomic(self):
        before = self.command("snapshot")
        for action, options in [
            ("new", {"variant": "chess", "start": "bad"}),
            ("play", {"move": "e0e9"}),
            ("goto", {"cursor": -1}),
            ("save", {"title": ""}),
            ("load", {"id": -1}),
        ]:
            with self.assertRaises(ValueError):
                self.command(action, **options)
            after = self.command("snapshot")
            self.assertEqual(before["version"], after["version"])
            self.assertEqual(before["fen"], after["fen"])

    def test_branch_import_validates_off_cursor_moves(self):
        before = self.command("snapshot")
        record = {
            "schema": 1,
            "start": before["fen"],
            "variant": "xiangqi",
            "rules": before["rules"],
            "moves": [[0, "b2e2"], [1, "b9c7"], [0, "a0a9"]],
            "cursor": 2,
        }
        with self.assertRaises(ValueError):
            self.command("import", record=record)
        self.assertEqual(before["version"], self.command("snapshot")["version"])
        record["moves"][-1][1] = "b0c2"
        imported = self.command("import", record=record)
        self.assertEqual(imported["last_move"], "b9c7")
        self.assertEqual(self.command("goto", cursor=3)["last_move"], "b0c2")
