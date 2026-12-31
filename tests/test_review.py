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

    def test_review_follows_search_route_and_discards_previous_scores(self):
        self.session()
        state = self.command("play", move="b2e2")
        original = state["review_id"]
        config = dict(state["config"], threads=1, depth=2, simulations=8, bootstrap=True)
        with patch("chessalpha.app.review.evaluate", side_effect=AssertionError("unexpected AB")):
            for route in ("puct", "gumbel", "athenan", "athenan_plus", "rcas", "hybrid"):
                config.update(mode="hybrid" if route == "hybrid" else "puct",
                              algorithm="puct" if route == "hybrid" else route)
                state = self.command("configure", config=config)
                self.assertNotEqual(original, state["review_id"])
                self.assertEqual(state["review_config"]["algorithm"], route)
                with self.assertRaises(ValueError):
                    self.command("review", review_id=original, leaf=1)
                original = state["review_id"]
                row, = self.review(state)
                self.assertEqual((row["algorithm"], row["policy_id"]), (route, "bootstrap"))
                self.assertLessEqual(0, row["win"])
                self.assertLessEqual(row["win"], 100)
                self.assertEqual(self.command("configure", config=config)["review_id"], original)
        self.assertNotEqual(self.command("configure", config=dict(config, simulations=9))["review_id"], original)

    def test_unvisited_move_uses_opponents_search_instead_of_zero_or_prior(self):
        from chessalpha.app.review import _assess

        with Runtime() as rt, rt.game("chess") as game:
            opts = dict(mode="puct", simulations=1, bootstrap=True)
            cancelled = Event()
            root = dict(bestmove="e2e4", visits=[
                dict(move="e2e4", n=2, w=.8), dict(move="a2a3", n=0, w=0, prior=.95)])
            with patch("chessalpha.app.review._search", return_value=dict(root_q=.6)) as search:
                row, child = _assess(game, "chess", "a2a3", False, dict(algorithm="gumbel"),
                                     opts, cancelled, root)
                self.assertEqual(child, dict(root_q=.6))
                search.assert_called_once_with(game, opts, cancelled)
                self.assertEqual(game.snapshot()["last_move"], "a2a3")
                self.assertEqual((row["before"], row["win"], row["loss"]), (70, 20, 50))
                self.assertEqual((row["grade"], row["source"]), ("blunder", "child"))

    def test_tree_q_and_common_hybrid_verification_follow_mover(self):
        from chessalpha.app.review import _assess

        with Runtime() as rt, rt.game("chess", moves=["e2e4"]) as game:
            report = dict(bestmove="e7e5", visits=[
                dict(move="e7e5", n=1, q=.5), dict(move="d7d5", n=10, q=-.25)])
            for scores, source, expected in [({"e7e5": 0}, "tree", (25, 62.5)),
                                             ({"e7e5": 0, "d7d5": -400}, "verify", (50, 88.1))]:
                report.update(reviews=[dict(scores=scores)])
                row, _ = _assess(game, "chess", "d7d5", True, dict(algorithm="hybrid"), {}, Event(), report)
                self.assertEqual((row["before"], row["win"]), expected)
                self.assertEqual(row["source"], source)
                self.assertEqual(row["grade"], "blunder")
                game.undo()

    def test_ai_move_uses_same_completed_gumbel_search(self):
        self.session()
        config = dict(self.studio.config, mode="puct", algorithm="gumbel", bootstrap=True,
                      simulations=16, threads=1)
        self.command("search", apply=True, config=config)
        for worker in list(self.studio.watchers):
            worker.join(5)
        state = self.command("snapshot")
        report = self.studio.tree[0]["analysis"]
        with patch("chessalpha.app.review._search", side_effect=AssertionError("duplicate search")):
            row, = self.review(state)
        self.assertEqual(row["best"], state["last_move"])
        self.assertEqual(row["grade"], "best")
        self.assertEqual(row["win"], round(50 * (1 + report["value"]), 1))

    def test_pattern_and_terminal_use_black_first(self):
        self.session()
        self.command("new", variant="go")
        self.command("play", move="pass")
        rows = self.review(self.command("play", move="pass"))
        self.assertEqual(rows[0]["algorithm"], "pattern")
        self.assertEqual((rows[1]["source"], rows[1]["win"]), ("terminal", 0))
        self.command("new", variant="gomoku")
        for m in "a1 a2 b1 b2 c1 c2 d1 d2 e1".split():
            state = self.command("play", move=m)
        row = self.review(state)[-1]
        self.assertEqual((row["source"], row["grade"], row["win"]), ("terminal", "best", 100))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "training group required")
    def test_follow_live_nnue_and_precision(self):
        from chessalpha.training import nnue, registry

        self.session()
        home = self.studio.trainer.root / "xiangqi"
        file = home.parent.parent / "active.nnue"
        identity = nnue.export(nnue.NNUE("xiangqi", nnue_width=12), file)["model_id"]
        key = registry.import_model(home, file)
        state = self.command("play", move="b2e2")
        config = dict(state["config"], nnue_int8=False)
        selected = self.command("configure", config=config, nnue=key)
        self.assertNotEqual(selected["review_id"], state["review_id"])
        self.assertEqual(selected["review_config"]["nnue"], "follow")
        row, = self.review(selected)
        self.assertEqual((row["model_id"], row["nnue_backend"]), (identity, "fp32"))
        classical = self.command("configure", config=config, nnue="classical")
        self.assertEqual(self.review(classical)[0]["model_id"], "classical-v1")

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "onnx", "onnxruntime")),
                         "training group required")
    def test_follow_actual_policy_auto_and_placement_with_and_without_action_head(self):
        from chessalpha.training import policy, registry

        self.session()
        for variant, move, heads in [("chess", "e2e4", True), ("go", "j10", False), ("gomoku", "h8", True)]:
            self.command("new", variant=variant)
            home = self.studio.trainer.root / variant
            file = home.parent.parent / (variant + ".onnx")
            net = policy.PolicyValue(variant, model_channels=8, model_blocks=1, full_heads=heads)
            policy.export(net, file)
            key = registry.import_model(home, file)
            config = dict(self.studio.config, mode="auto", simulations=8, threads=1)
            self.command("configure", config=config, policy=key)
            prediction = self.studio.game.policy()
            state = self.command("play", move=move)
            row, = self.review(state)
            self.assertEqual(row["policy_id"], prediction["policy_id"])
            if variant == "chess":
                self.assertEqual(row["algorithm"], "hybrid")
                continue
            self.assertEqual(row["algorithm"], "direct")
            self.assertEqual(row["best"], max(prediction["priors"], key=prediction["priors"].get))
            if heads:
                w, _, l = prediction["action_wdl"][move]
                self.assertEqual(row["win"], round(50*(1+w-l), 1))
                self.assertEqual(row["source"], "action_wdl")
            else:
                self.assertEqual(row["win"], round(50*(1-self.studio.game.policy()["value"]), 1))
                self.assertEqual(row["source"], "child")
            pattern = self.command("configure", config=config, policy="pattern")
            self.assertNotEqual(state["review_id"], pattern["review_id"])
            self.assertEqual(self.review(pattern)[0]["algorithm"], "pattern")
