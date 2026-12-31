import tempfile
import unittest
from pathlib import Path

from chessalpha.app import matches
from chessalpha.app.studio import Studio
from chessalpha.bindings import Runtime
from chessalpha.training import registry
from tests.test_selfplay import HAS_TRAIN


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.rt = self.enterContext(Runtime())
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_five_directions_and_undo(self):
        for line in ("a1 b1 c1 d1 e1", "o11 o12 o13 o14 o15",
                     "e5 d4 c3 b2 a1", "a15 b14 c13 d12 e11"):
            moves = line.split()
            with self.rt.game("gomoku") as game:
                for i, move in enumerate(moves[:-1]):
                    game.play(move)
                    game.play(f"h{i+1}")
                before = game.snapshot()
                game.play(moves[-1])
                self.assertEqual(game.snapshot()["result"], "1-0")
                self.assertFalse(game.snapshot()["legal_moves"])
                game.undo()
                self.assertEqual(game.snapshot(), before)
        with self.rt.game("gomoku", moves="a1 a2 b1 b2 c1 c2 d1".split()) as game:
            self.assertEqual(game.search().poll()["bestmove"], "e1")
            with self.assertRaises(ValueError):
                game.play("pass")
        with self.rt.game("gomoku", moves="a1 a2 b1 b2 c1 c2 d1 d2".split()) as game:
            self.assertEqual(game.search().poll()["bestmove"], "e1")

    def test_go_ko_and_suicide(self):
        # White c3 is surrounded except at c2. Capturing leaves a single
        # black stone with exactly one liberty at c3.
        moves = "b3 b2 d3 d2 c4 c1 s19 c3".split()
        with self.rt.game("go", moves=moves) as game:
            start = game.snapshot()
            game.play("c2")
            self.assertNotIn("c3", game.snapshot()["legal_moves"])
            with self.assertRaises(ValueError):
                game.play("c3")
            game.undo()
            self.assertEqual(game.snapshot(), start)
            game.play("c2")
            game.play("a19")
            game.play("s18")
            game.play("c3")
        with self.rt.game("go", moves=["b1", "s19", "a2"]) as game:
            self.assertNotIn("a1", game.snapshot()["legal_moves"])
            with self.assertRaises(ValueError):
                game.play("a1")

    def test_go_capture_pass_score_and_restore(self):
        with self.rt.game("go", moves=["b1", "a1", "a2", "pass"]) as game:
            snap = game.snapshot()
            self.assertTrue(snap["fen"].endswith("X18/1X17 w - - 1 3"))
            game.play("pass")
            self.assertEqual(game.snapshot()["points"], [361, 7.5])
            self.assertEqual(game.snapshot()["result"], "1-0")
            game.undo()
            self.assertEqual(game.snapshot(), snap)
            with self.rt.game("go", start=snap["fen"], moves=["pass"]) as restored:
                self.assertEqual(restored.snapshot()["reason"], "area")
        with self.rt.game("go", moves=["a1", "s19", "pass", "pass"]) as game:
            self.assertEqual(game.snapshot()["points"], [1, 8.5])
            self.assertEqual(game.snapshot()["result"], "0-1")

    def test_validation_and_replay(self):
        with self.assertRaises(ValueError):
            self.rt.game("go", rules="gomoku-15-freestyle-v1")
        for variant in ("go", "gomoku"):
            with self.rt.game(variant) as game:
                fen = game.snapshot()["fen"]
                for bad in (fen.replace(" w ", " z "), fen[1:], "1"*400 + fen):
                    with self.assertRaises(ValueError):
                        self.rt.game(variant, start=bad)
                game.play("a1")
                before = game.snapshot()
                for bad in ("a1", "a0", "z5", "a1a2", None):
                    with self.assertRaises(ValueError):
                        game.play(bad)
                    self.assertEqual(game.snapshot(), before)
                with self.rt.game(variant, start=before["fen"]) as copy:
                    self.assertEqual(copy.snapshot()["legal_moves"], before["legal_moves"])

    def test_studio_branch_and_match(self):
        studio = Studio(self.root / "stones.sqlite3")
        self.addCleanup(studio.close)
        def call(action, **kw):
            return studio.dispatch(action, dict(version=studio.version, **kw))
        for v in ("go", "gomoku"):
            call("new", variant=v)
            call("play", move="j10")
            call("undo")
            call("play", move="a1")
            saved = call("save", title=v)
            call("new", variant="chess")
            self.assertEqual(call("load", id=saved["record_id"])["tree"], saved["tree"])
            call("match.start", variant=v, games=2, plies=6,
                 players=[dict(mode="pattern"), dict(mode="random", seed=1)])
            studio.match.worker.join(5)
            self.assertEqual(call("match.status")["state"], "done")
            record = call("match.record", index=1)
            self.assertEqual(call("import", record=record)["ply"], 6)

    @unittest.skipUnless(HAS_TRAIN, "requires training dependencies")
    def test_train_deploy_and_reuse(self):
        import torch
        from chessalpha.training import league, trajectory
        for variant in ("gomoku", "go"):
            home = self.root / variant
            uid = league.create(home, "trajectory", device="cpu", games=2, rounds=1, plies=1024,
                                batch=32, train_threads=1, model_channels=8, model_blocks=1)
            status = league.execute(home, uid)
            self.assertEqual(status["state"], "done", status.get("error"))
            self.assertGreater(status["steps"], 0)
            key = status["candidate"]
            meta = registry.verify(home, key, "policy")
            self.assertLess(meta["validation"]["max_error"], 1e-4)
            folder = registry.version_dir(home, key)
            inherited = trajectory.network(variant, initial=folder/"weights.pt")
            expected = torch.load(folder/"weights.pt", map_location="cpu", weights_only=True)
            for name, tensor in inherited.state_dict().items():
                torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
            resumed = league.create(home, "trajectory", device="cpu", games=2, rounds=1,
                                    candidate=key, plies=1024, batch=32, train_threads=1)
            next_status = league.execute(home, resumed)
            self.assertEqual(next_status["state"], "done", next_status.get("error"))
            new = registry.verify(home, next_status["candidate"], "policy")
            self.assertEqual(new["parent"]["policy"], key)
            with Runtime(policies={variant: folder/"model.onnx"}) as rt, rt.game(variant) as game:
                data = game.policy()
                self.assertAlmostEqual(sum(data["priors"].values()), 1.)
                self.assertEqual(set(data["action_wdl"]), set(data["actions"]))
                self.assertIn(game.search().poll()["bestmove"], data["actions"])
            params = dict(variant=variant, games=1, plies=4,
                          players=[dict(mode="direct", policy=key), dict(mode="pattern")])
            match = matches.Match(self.root, params)
            match.start()
            match.worker.join(10)
            match.close()
            self.assertEqual(match.data["state"], "done", match.data.get("error"))
            self.assertEqual(match.data["stats"][0]["policy_id"], meta["id"])

    def test_automatic_dead_removal_benson_and_replay(self):
        start = "x1X16/XX17/" + "/".join(["19"]*17) + " w - - 0 1"
        with self.rt.game("go", start=start, moves=["pass"]) as game:
            before = game.snapshot()
            game.play("pass")
            end = game.snapshot()
            self.assertEqual(end["life"]["dead"], ["a19"])
            self.assertEqual(end["points"], [361, 7.5])
            self.assertTrue(end["fen"].startswith("x1X16"))
            game.undo()
            self.assertEqual(game.snapshot(), before)
            game.play("pass")
            self.assertEqual(game.snapshot(), end)
        eyes = "XXXXX14/X1X1X14/XXXXX14/" + "/".join(["19"]*16) + " b - - 2 1"
        with self.rt.game("go", start=eyes) as game:
            self.assertEqual(len(game.life["alive"]), 13)
            self.assertFalse(game.life["dead"])

    def test_ko_and_shared_liberties_are_not_auto_removed(self):
        moves = "b3 b2 d3 d2 c4 c1 s19 c3 c2 pass pass".split()
        with self.rt.game("go", moves=moves) as game:
            self.assertIn("c2", game.life["unsettled"])
            self.assertFalse(game.life["dead"])
        # Both colours have precisely two shared liberties. Neither can safely
        # play first, and neither block has two independent eyes.
        start = "/".join(["X"*9+"1"+"x"*9]*2 + ["X"*10 + "x"*9]*17) + " w - - 2 1"
        with self.rt.game("go", start=start) as game:
            self.assertFalse(game.life["dead"])
            self.assertEqual(len(game.life["unsettled"]), 359)

    def test_stone_tree_budgets_targets_and_isolation(self):
        for variant in ("go", "gomoku"):
            with self.rt.game(variant, moves=["a1", "b2"]) as game:
                before = game.snapshot()
                for route in ("puct", "gumbel"):
                    with game.search(mode="puct", algorithm=route, simulations=16,
                                     gumbel_candidates=4, bootstrap=True) as job:
                        self.assertTrue(job.wait(5000))
                        report = job.poll()
                    self.assertEqual(report["state"], "done", report)
                    self.assertEqual(report["simulations"], 16)
                    edges = report["visits"]
                    self.assertEqual(sum(e["n"] for e in edges), 16)
                    self.assertAlmostEqual(sum(e["pi"] for e in edges), 1)
                    self.assertEqual(set(e["move"] for e in edges), set(before["legal_moves"]))
                    self.assertIn(report["bestmove"], before["legal_moves"])
                    self.assertAlmostEqual(report["root_q"], sum(e["w"] for e in edges)/16)
                    if route == "gumbel":
                        self.assertEqual(report["halving"], [4, 2, 1])
                    else:
                        for edge in edges:
                            self.assertEqual(edge["pi"], edge["n"]/16)
                with game.search(mode="puct", simulations=100000) as job:
                    job.cancel()
                    self.assertTrue(job.wait(3000))
                    self.assertEqual(job.poll()["state"], "cancelled")
                self.assertEqual(before, game.snapshot())

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_desktop_gpu_leaf_batches(self):
        import sys
        import torch
        from chessalpha.app.gpu import Engine
        from chessalpha.training import policy, trajectory

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        for variant in ("go", "gomoku"):
            model = trajectory.network(variant, model_channels=8, model_blocks=1,
                                       compact_policy=True, rgsc_heads=True)
            path = self.root / (variant + ".onnx")
            policy.export(model.eval(), path)
            with Engine(sys.executable, self.root / variant, {"policy": path}, 1, 0, 8) as engine:
                with engine.game(variant, moves=["a1", "b2"]) as game:
                    position = game.snapshot()
                    for algo in ("puct", "gumbel"):
                        for count, ms in ((32, 0), (0, 150)):
                            with game.search(algorithm=algo, simulations=count, time_ms=ms) as job:
                                self.assertTrue(job.wait(5000))
                                result = job.poll()
                            self.assertEqual(result["state"], "done", result.get("error"))
                            self.assertEqual(result["inference_gpu"], 0)
                            self.assertEqual(result["stop_reason"], "time" if ms else "simulations")
                            self.assertIn(result["bestmove"], position["legal_moves"])
                            self.assertGreater(result["effective_batch"], 1.)
                            self.assertLessEqual(result["effective_batch"], 8.)
                            if count:
                                self.assertEqual(result["simulations"], count)
                    self.assertEqual(game.snapshot(), position)

    def test_batched_search_and_clock(self):
        from chessalpha.bindings.stones import StoneGame

        for variant in ("go", "gomoku"):
            waves = []

            def predict(kind, x):
                return dict(policy_id="test", logits=[0.] * (len(x)//6 + int(kind == "go")), value=0.)

            def batch(boards):
                self.assertEqual(len({tuple(b.history) for b in boards}), len(boards))
                waves.append(len(boards))
                return [dict(b.policy(), batch=len(boards)) for b in boards]

            with StoneGame(variant, predict=predict, predict_batch=batch, leaf_batch=4) as game:
                before = game.snapshot()
                for algo in ("puct", "gumbel"):
                    for count, ms in ((13, 0), (0, 70)):
                        with game.search(algorithm=algo, simulations=count, time_ms=ms) as job:
                            self.assertTrue(job.wait(5000))
                            result = job.poll()
                        self.assertEqual(result["state"], "done", result.get("error"))
                        self.assertEqual(result["stop_reason"], "time" if ms else "simulations")
                        self.assertEqual(result["simulations"], sum(e["n"] for e in result["visits"]))
                        if count:
                            self.assertEqual(result["simulations"], count)
                            self.assertGreater(result["effective_batch"], 1)
                        self.assertEqual(game.snapshot(), before)
                self.assertEqual(max(waves), 4)

    def test_cancel_during_external_prediction(self):
        from threading import Event
        from chessalpha.bindings.stones import StoneGame

        started, release = Event(), Event()

        def predict(variant, planes):
            started.set()
            release.wait(3)
            return dict(policy_id="test", logits=[0.] * 225, value=0.)

        with StoneGame("gomoku", predict=predict) as game, game.search(algorithm="puct") as job:
            self.assertTrue(started.wait(2))
            job.cancel()
            release.set()
            self.assertTrue(job.wait(2000))
            self.assertEqual(job.poll()["state"], "cancelled")

    def test_native_search_snapshot_preserves_superko(self):
        moves = "b3 b2 d3 d2 c4 c1 s19 c3 c2".split()
        with self.rt.game("go", moves=moves) as game:
            legal = game.snapshot()["legal_moves"]
            with game.search(algorithm="puct", simulations=73) as job:
                game.play("a19")
                self.assertTrue(job.wait(3000))
                result = job.poll()
            self.assertEqual(result["backend"], "native")
            self.assertEqual([e["move"] for e in result["visits"]], legal)
            self.assertNotIn("c3", legal)
            game.undo()
            self.assertEqual(legal, game.snapshot()["legal_moves"])

    def test_native_compact_targets_match_full_report(self):
        from random import Random
        from chessalpha.bindings.stone_search import tree

        def run(game, route, compact):
            cfg = dict(algorithm=route, simulations=27, gumbel_candidates=7, noise=.25, alpha=.3)
            it = tree(game, cfg, rng=Random(117), compact=compact)
            board = next(it)
            try:
                while True:
                    logits = [i % 7 / 10 for i in range(len(game.board) + game.go)]
                    board = it.send(dict(logits=logits, value=.15, policy_id="test"))
            except StopIteration as end:
                return end.value

        for variant in ("go", "gomoku"):
            with self.rt.game(variant, moves=["a1", "b2"]) as game:
                for route in ("puct", "gumbel"):
                    report, compact = (run(game, route, mode) for mode in (False, True))
                    self.assertEqual(compact["target"], [e["pi"] for e in report["visits"]])
                    for field in ("bestmove", "simulations", "value"):
                        self.assertEqual(report[field], compact[field])

    def test_forced_win_and_block(self):
        for moves, expected in [("a1 a2 b1 b2 c1 c2 d1 d2", "e1"),
                                ("a1 a2 b1 b2 c1 c2 d1", "e1")]:
            with self.rt.game("gomoku", moves=moves.split()) as game:
                for route in ("gumbel", "puct"):
                    with game.search(algorithm=route, simulations=3) as job:
                        job.wait()
                        self.assertEqual(job.poll()["bestmove"], expected)
                        if game.turn == "w":
                            self.assertEqual(job.poll()["value"], 1)

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_puct_to_rgsc_to_matches(self):
        from chessalpha.training import league, stone_play
        self.assertEqual(stone_play.regret_targets([0., 1.], [1., -1.]), [2.5, 4.])
        for variant in ("go", "gomoku"):
            home = self.root / variant
            config = dict(games=2, rounds=1, simulations=2, model_channels=8, model_blocks=1,
                          device="cpu", train_threads=1, batch=32)
            previous = league.create(home, "rounds", algorithm="puct", **config)
            first = league.execute(home, previous)
            self.assertEqual(first["state"], "done", first.get("error"))
            self.assertGreater(first["requests"], first["moves"])
            uid = league.create(home, "rounds", algorithm="gumbel", rgsc=True, rgsc_probability=1.,
                                candidate=first["candidate"], skip_eval=False, eval_budget="simulations",
                                eval_plies=2, eval_simulations=5, **config)
            final = league.execute(home, uid)
            self.assertEqual(final["state"], "done", final.get("error"))
            self.assertEqual(final["arena"]["truncated"], 2)
            self.assertFalse(final["promoted"])
            log = registry.read(league.job_dir(home, uid) / "1" / "arena.json")
            self.assertEqual(log["spec"]["ms"], 0)
            for duel in log["pairs"][0]["games"]:
                self.assertEqual([s["simulations"] for s in duel["stats"]], [5, 5])
            self.assertEqual(final["rgsc_stats"]["replay"], 1)
            self.assertGreater(final["rgsc_updates"], 0)
            key = final["candidate"]
            meta = registry.verify(home, key, "policy")
            self.assertEqual(meta["parent"]["policy"], first["candidate"])
            self.assertEqual(meta["training_method"], "rgsc")
            self.assertIn("rgsc", meta["validation"]["outputs"])
            config = dict(variant=variant, games=1, plies=4, time_ms=1000,
                          players=[dict(mode="puct", algorithm=route, simulations=4, policy=key)
                                   for route in ("puct", "gumbel")])
            match = matches.Match(self.root, config)
            match.start()
            match.worker.join(10)
            match.close()
            self.assertEqual(match.data["state"], "done", match.data.get("error"))
            for player in match.data["stats"]:
                self.assertEqual(player["policy_id"], meta["id"])
                self.assertEqual(len(player["rgsc"]), 2)
                self.assertEqual(player["simulations"], 8)
