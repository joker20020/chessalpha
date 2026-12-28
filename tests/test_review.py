import importlib.util
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from chessalpha.app.review import evaluate, grade_move
from chessalpha.app.studio import Studio
from chessalpha.bindings import Runtime


class MoveReviewTests(unittest.TestCase):
    def test_optional_scores_match_completed_search(self):
        with Runtime(threads=2) as runtime:
            for variant in ("chess", "xiangqi"):
                with runtime.game(variant) as game:
                    with game.search(depth=2) as job:
                        job.wait()
                        self.assertNotIn("root_scores", job.poll())
                    with game.search(depth=2, root_scores=True) as job:
                        job.wait()
                        report = job.poll()
                    scores = report["root_scores"]
                    self.assertEqual(set(scores), set(game.snapshot()["legal_moves"]))
                    self.assertEqual(max(scores.values()), report["score"])
                    self.assertEqual(scores[report["bestmove"]], report["score"])

    def test_interrupted_iteration_never_publishes_partial_scores(self):
        with Runtime() as runtime, runtime.game("chess") as game:
            with game.search(depth=4, nodes=1, root_scores=True) as job:
                job.wait()
                self.assertNotIn("root_scores", job.poll())
            with game.search(depth=4, nodes=150, root_scores=True) as job:
                job.wait()
                limited = job.poll()
            self.assertEqual(limited["depth"], 1)
            with game.search(depth=1, root_scores=True) as job:
                job.wait()
                self.assertEqual(limited["root_scores"], job.poll()["root_scores"])

    def test_rating_is_relative_to_mover_but_graph_is_not(self):
        for score, grade in [(0, "best"), (-10, "good"), (-40, "normal"),
                             (-90, "mistake"), (-200, "blunder")]:
            report = dict(score=0, bestmove="a", root_scores={"a": 0, "b": score}, depth=3)
            white, black = [grade_move(report, "b", "chess", side) for side in (False, True)]
            self.assertEqual(white["grade"], grade)
            self.assertEqual(white["grade"], black["grade"])
            self.assertEqual(white["loss"], black["loss"])
            self.assertAlmostEqual(white["win"] + black["win"], 100)

    def command(self, action, **params):
        return self.studio.dispatch(action, {"version": self.studio.version, **params})

    def review(self, state):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            rows = self.command("review", review_id=state["review_id"], leaf=state["cursor"])
            if len(rows) == len(state["line"]):
                return rows
            time.sleep(0.01)
        self.fail("review timed out")

    def session(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.studio = Studio(Path(directory) / "game.db")
        self.addCleanup(self.studio.close)

    def test_review_depth_regrades_without_changing_play(self):
        self.session()
        fen = "1rbakab2/9/n1c1c1n2/p1p1p3p/6r2/P1P6/4P3P/NC2B1NC1/9/1RBAKA1R1 w - - 0 10"
        self.command("new", variant="xiangqi", start=fen)
        state = self.command("play", move="h2h4")
        self.assertEqual(self.review(state)[0]["depth"], 3)
        changed = self.command("review.configure", depth=4, nnue="classical")
        for key in ("fen", "model_id", "version", "config", "tree", "analysis", "versions"):
            self.assertEqual(changed[key], state[key])
        self.assertNotEqual(changed["review_id"], state["review_id"])
        with self.assertRaises(ValueError):
            self.command("review", review_id=state["review_id"], leaf=1)
        row = self.review(changed)[0]
        self.assertEqual((row["depth"], row["grade"]), (4, "best"))
        self.assertEqual(self.command("new", variant="chess")["review_config"]["depth"], 3)
        self.assertEqual(self.command("new", variant="xiangqi")["review_config"]["depth"], 4)

    def test_review_rejects_bad_settings_and_interrupts_deep_search(self):
        self.session()
        state = self.command("play", move="b2e2")
        for depth, key in [(True, "classical"), (33, "classical"), (0, "classical"),
                           (2, "../model"), (1, "external"), (1, None)]:
            with self.assertRaises(ValueError):
                self.command("review.configure", depth=depth, nnue=key)
        self.assertEqual(self.command("snapshot")["review_id"], state["review_id"])
        deep = self.command("review.configure", depth=32, nnue="classical")
        self.command("review", review_id=deep["review_id"], leaf=1)
        time.sleep(.06)
        shallow = self.command("review.configure", depth=1, nnue="classical")
        self.assertEqual(self.review(shallow)[0]["depth"], 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "training group required")
    def test_review_uses_independent_registered_network_and_remembers_it(self):
        from chessalpha.training import nnue, registry

        self.session()
        home = self.studio.trainer.root / "chess"
        file = home.parent.parent / "review.nnue"
        identity = nnue.export(nnue.NNUE("chess", nnue_width=12), file)["model_id"]
        key = registry.import_model(home, file)
        self.command("new", variant="chess")
        state = self.command("review.configure", depth=2, nnue=key, nnue_int8=False)
        self.assertEqual(state["model_id"], "classical-v1")
        self.assertIsNone(registry.current(home)["selected"]["nnue"])
        moved = self.command("play", move="e2e4")
        self.assertEqual(self.review(moved)[0]["model_id"], identity)
        self.assertEqual(self.review(moved)[0]["nnue_backend"], "fp32")
        self.command("new", variant="xiangqi")
        with self.assertRaises(ValueError):
            self.command("review.configure", depth=2, nnue=key)
        reload = Studio(self.studio.trainer.db)
        self.addCleanup(reload.close)
        state = reload.dispatch("new", {"version": reload.version, "variant": "chess"})
        self.assertEqual(state["review_config"]["nnue"], key)
        self.assertEqual(state["review_config"]["depth"], 2)
        self.assertFalse(state["review_config"]["nnue_int8"])
        (registry.version_dir(home, key) / "model.nnue").rename(file.parent / "removed.nnue")
        fallback = self.command("new", variant="chess")["review_config"]
        self.assertEqual(fallback["nnue"], "classical")
        self.assertIn("warning", fallback)

    def test_appending_moves_keeps_in_progress_review(self):
        self.session()
        entered, release = Event(), Event()

        def slow(game, *args):
            entered.set()
            release.wait(2)
            return evaluate(game, *args)

        with patch("chessalpha.app.review.evaluate", side_effect=slow) as mocked:
            first = self.command("play", move="b2e2")
            self.command("review", review_id=first["review_id"], leaf=1)
            self.assertTrue(entered.wait(2))
            second = self.command("play", move="b7e7")
            self.command("review", review_id=second["review_id"], leaf=2)
            release.set()
            self.assertEqual(len(self.review(second)), 2)
            self.assertEqual(mocked.call_count, 2)

    def test_blunder_mate_branches_and_reload(self):
        self.session()
        self.command("new", variant="chess")
        for move in ["f2f3", "e7e5", "g2g4", "d8h4"]:
            end = self.command("play", move=move)
        rows = self.review(end)
        self.assertEqual(rows[2]["grade"], "blunder")
        self.assertEqual(rows[3]["grade"], "best")
        self.assertEqual(rows[3]["win"], 0)
        self.assertEqual(rows[3]["best"], "d8h4")
        self.assertEqual(end, {**self.command("snapshot"), "seq": end["seq"]})
        self.command("goto", cursor=2)
        branch = self.command("play", move="e2e4")
        other = self.review(branch)
        self.assertEqual(other[:2], rows[:2])
        self.assertGreater(other[2]["win"], rows[2]["win"])
        saved = self.command("save", title="复盘")
        restored = self.command("load", id=saved["record_id"])
        self.assertEqual(self.review(restored), other)
        with self.assertRaises(ValueError):
            self.command("review", review_id=end["review_id"], leaf=4)

    def test_red_wins_and_black_to_move_draw(self):
        self.session()
        self.command("new", variant="xiangqi", start="4k4/9/3R1R3/R8/9/9/9/9/9/3K5 w - - 0 1")
        red = self.review(self.command("play", move="a6a8"))[0]
        self.assertEqual(red["win"], 100)
        self.assertEqual(red["grade"], "best")
        self.command("new", variant="chess", start="4k3/3R4/8/8/8/8/8/K7 b - - 0 1")
        draw = self.review(self.command("play", move="e8d7"))[0]
        self.assertEqual(draw["win"], 50)
        self.assertEqual(draw["grade"], "best")

    def test_replacing_tree_during_review_does_not_reuse_old_node_ids(self):
        self.session()
        entered, release = Event(), Event()

        def slow(game, *args):
            entered.set()
            release.wait(3)
            return evaluate(game, *args)

        with patch("chessalpha.app.review.evaluate", side_effect=slow):
            state = self.command("play", move="b2e2")
            self.command("review", review_id=state["review_id"], leaf=1)
            self.assertTrue(entered.wait(2))
            self.command("new", variant="chess")
            current = self.command("play", move="e2e4")
            self.assertEqual(self.command("review", review_id=current["review_id"], leaf=1), [])
            release.set()
            rows = self.review(current)
            self.assertIn(rows[0]["best"], self.command("undo")["legal_moves"])
