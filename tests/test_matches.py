"""Head-to-head games use isolated engines and never change the main game."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from chessalpha.app.studio import Studio
from chessalpha.training import arena, league, registry
from tests.test_selfplay import HAS_TRAIN


class Matches(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.studio = Studio(self.root / "games.sqlite3")
        self.addCleanup(self.studio.close)
        self.config = dict(
            variant="chess", start="startpos", games=2, plies=4, time_ms=300, threads=1,
            players=[dict(mode="ab", depth=2), dict(mode="ab", depth=3)],
        )

    def call(self, action, **params):
        return self.studio.dispatch("match." + action, params)

    def start(self, **options):
        return self.call("start", **{**self.config, **options})

    def finish(self, expected="done"):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            result = self.call("status")
            if result["state"] not in ("preparing", "running", "stopping"):
                self.assertEqual(result["state"], expected, result.get("error"))
                return result
            time.sleep(0.01)
        self.fail("match did not finish")

    def test_independent_budgets_override_per_side_caps(self):
        players = [dict(mode="puct", algorithm=a, simulations=1) for a in ("puct", "gumbel")]
        self.start(players=players, budget="simulations", simulations=17, time_ms=0, plies=2)
        fixed = self.finish()
        self.assertEqual(fixed["config"]["time_ms"], 0)
        for stats in fixed["stats"]:
            self.assertEqual(stats["simulations"], 17 * stats["moves"])
        self.start(players=players, budget="time", time_ms=40, plies=2)
        timed = self.finish()
        for p, stats in zip(timed["config"]["players"], timed["stats"]):
            self.assertEqual(p["simulations"], 0)
            self.assertGreater(stats["simulations"], stats["moves"])
        for invalid in (dict(budget="time"), dict(players=players, budget="simulations", simulations=0),
                        dict(players=players, inference_gpu=0), dict(players=players, budget="unknown")):
            with self.assertRaises(ValueError):
                self.start(**invalid)

    def test_mate_reversed_colours_and_replay_leave_board_intact(self):
        original = self.studio.dispatch("snapshot", {})
        for variant, fen in arena.TACTICS.items():
            self.start(variant=variant, start=fen, plies=1)
            result = self.finish()
            self.assertEqual(result["wins"], [1, 1])
            self.assertEqual([g["winner"] for g in result["results"]], [0, 1])
            self.assertEqual([g["reason"] for g in result["results"]], ["checkmate"] * 2)
            record = self.call("record", index=1)
            self.assertEqual(record["start"], fen)
            self.assertEqual(self.studio.dispatch("snapshot", {})["fen"], original["fen"])
            with self.studio.runtime.game(variant, start=fen, moves=[record["moves"][0][1]]) as game:
                self.assertEqual(game.snapshot()["result"], "1-0")

    def test_swapped_pair_uses_same_opening_and_limits_are_not_draws(self):
        self.start(games=4, plies=2, players=[
            dict(mode="ab", depth=1), dict(mode="hybrid", depth=2, simulations=8),
        ])
        result = self.finish()
        self.assertEqual(result["truncated"], 4)
        self.assertEqual(result["draws"], 0)
        self.assertEqual(result["wins"], [0, 0])
        self.assertEqual([s["moves"] for s in result["stats"]], [4, 4])
        self.assertEqual(result["stats"][1]["policy_id"], "bootstrap")
        records = [self.call("record", index=i) for i in range(4)]
        self.assertEqual(records[2]["moves"][:2], records[3]["moves"][:2])
        self.assertEqual([r["cursor"] for r in records], [2, 2, 4, 4])
        snap = self.studio.dispatch("import", {"record": records[-1], "version": self.studio.version})
        self.assertEqual(snap["fen"], result["board"]["fen"])

    def test_checkpoint_choices_are_scoped_and_stale_choices_fail(self):
        home = self.root / "training/chess"
        uid = league.create(home, "rounds", bootstrap=True)
        folder = home / "jobs" / uid / "1"
        folder.mkdir()
        path = folder / "train.pt"
        (folder / "train.pt.tmp").touch()
        (folder / "train.pt.step-000000000007").write_bytes(b"previous")
        path.write_bytes(b"first")
        choices = self.call("models", variant="chess", checkpoints=True)
        self.assertEqual(len(choices), 2)
        self.assertEqual(self.call("models", variant="chess"), [])
        self.assertEqual(self.call("models", variant="xiangqi", checkpoints=True), [])
        self.assertEqual(choices[0]["job"], uid)
        replacement = folder / "replacement"
        replacement.write_bytes(b"newer")
        replacement.replace(path)
        with self.assertRaisesRegex(ValueError, "检查点"):
            latest = next(m for m in choices if "本轮最新" in m["name"])
            self.start(players=[dict(mode="puct", simulations=4, policy=latest["key"])] * 2)
        registry.write(home / "library.json", {"job." + uid: {"trash": True}})
        self.assertFalse(self.call("models", variant="chess", checkpoints=True))

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_cancel_during_conversion_preserves_checkpoint(self):
        home = self.root / "training/chess"
        job = home / "jobs" / league.create(home, "rounds", bootstrap=True)
        (job / "1").mkdir()
        path = job / "1/train.pt"
        path.write_bytes(b"test")
        key = self.call("models", variant="chess", checkpoints=True)[0]["key"]
        params = dict(players=[dict(mode="puct", simulations=4, policy=key)] * 2)
        self.assertEqual(self.start(**params)["state"], "preparing")
        self.call("stop")
        self.finish("stopped")
        self.assertFalse(list(home.glob(".match-*")))
        self.assertEqual(path.read_bytes(), b"test")
        self.start(**params)
        self.assertIn("转换失败", self.finish("failed")["error"])
        self.assertFalse(list(home.glob(".match-*")))

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_running_checkpoints_are_frozen_and_exported_only_for_match(self):
        import torch
        from chessalpha.training.nnue import NNUE
        from chessalpha.training.policy import PolicyValue

        home = self.root / "training/chess"
        files = []
        for kind in ("rounds", "nnue"):
            uid = league.create(home, kind, bootstrap=True)
            job = home / "jobs" / uid
            registry.write(job / "status.json", dict(state="running", kind=kind))
            folder = job / "1"
            folder.mkdir()
            path = folder / "train.pt"
            files.append(path)
            if kind == "rounds":
                net = PolicyValue("chess", model_channels=4, model_blocks=1, policy_channels=1,
                                  wdl=True, moves_left=True)
                torch.save(dict(model=net.state_dict()), path)
            else:
                net = NNUE("chess")
                torch.save(dict(schema=1, encoding=1, model=net.state_dict(),
                                config=dict(variant="chess", architecture=net.architecture)), path)
        keys = {m["kind"]: m["key"] for m in self.call("models", variant="chess", checkpoints=True)}
        self.start(players=[dict(mode="puct", simulations=8, policy=keys["policy"]),
                            dict(mode="ab", depth=1, nnue=keys["nnue"], nnue_int8=False)])
        for file in files:
            file.unlink()  # The trainer has rolled both files off disk.
        result = self.finish()
        self.assertNotEqual(result["stats"][0]["policy_id"], "bootstrap")
        self.assertGreater(result["stats"][0]["moves_left"], 0)
        self.assertAlmostEqual(sum(result["stats"][0]["wdl"]), 1.)
        self.assertEqual(result["stats"][1]["nnue_backend"], "fp32")
        self.assertNotEqual(result["stats"][1]["model_id"], "classical-v1")
        self.assertFalse(registry.catalog(home)["versions"])
        self.assertEqual(registry.current(home)["selected"], registry.EMPTY)
        self.assertFalse(list(home.glob(".match-*")))

    def test_black_to_move_and_draw(self):
        self.start(start="7k/8/6K1/8/8/8/8/7R b - - 99 1", games=1)
        result = self.finish()
        self.assertEqual(result["draws"], 1)
        self.assertEqual([s["moves"] for s in result["stats"]], [0, 1])

    def test_random_baseline_is_legal_reproducible_and_never_searches(self):
        original = self.studio.dispatch("snapshot", {})
        for variant in arena.TACTICS:
            with self.subTest(variant=variant), patch("chessalpha.bindings.Game.search", side_effect=AssertionError):
                self.start(variant=variant, players=[dict(mode="random"), dict(mode="random", seed=0)],
                           games=4, plies=8)
                result = self.finish()
                players = result["config"]["players"]
                self.assertIsInstance(players[0]["seed"], int)
                self.assertEqual(players[1]["seed"], 0)
                self.assertEqual([g["first"] for g in result["results"]], [0, 1, 0, 1])
                records = [self.call("record", index=i) for i in range(4)]
                self.assertEqual(records[2]["moves"][:2], records[3]["moves"][:2])
                for record in records:
                    with self.studio.runtime.game(variant, start=record["start"]) as game:
                        for _, move in record["moves"]:
                            self.assertIn(move, game.snapshot()["legal_moves"])
                            game.play(move)
                self.start(**result["config"])
                self.finish()
                self.assertEqual(records, [self.call("record", index=i) for i in range(4)])
        self.assertEqual(self.studio.dispatch("snapshot", {})["fen"], original["fen"])

    def test_random_vs_search_with_colour_swap(self):
        for variant in arena.TACTICS:
            for side in (0, 1):
                players = [dict(mode="ab", depth=1)]
                players.insert(side, dict(mode="random", seed=42))
                self.start(variant=variant, players=players, plies=2)
                result = self.finish()
                self.assertEqual([s["moves"] for s in result["stats"]], [2, 2])
                self.assertEqual(result["stats"][side]["model_id"], "random")
                self.assertNotIn("simulations", result["stats"][side])
                self.assertEqual(result["stats"][1-side]["model_id"], "classical-v1")
                self.assertIsNone(result["config"]["players"][side]["policy"])
                self.assertIsNone(result["config"]["players"][side]["nnue"])

    def test_random_rejects_model_and_invalid_seed(self):
        for params in (dict(nnue="x"), dict(policy="pt:old"), dict(seed=-1),
                       dict(seed=True), dict(seed=2**31)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.start(players=[dict(mode="random", **params), dict(mode="ab", depth=1)])

    def test_fast_mcts_is_weight_free_and_uses_match_time_and_threads(self):
        from chessalpha.bindings import Game
        original = Game.search
        plans = []

        def observe(game, **options):
            plans.append(options)
            return original(game, **options)

        for variant in arena.TACTICS:
            for side in (0, 1):
                players = [dict(mode="random", seed=42)]
                players.insert(side, dict(mode="fast_mcts"))
                with patch.object(Game, "search", observe):
                    self.start(variant=variant, players=players, games=4, plies=4, threads=3, time_ms=20)
                    result = self.finish()
                stats = result["stats"][side]
                self.assertEqual(stats["moves"], 8)
                self.assertGreater(stats["simulations"], 0)
                self.assertNotIn("simulations", result["config"]["players"][side])
                self.assertEqual(stats["requests"], 0)
                self.assertEqual(stats["model_id"], "classical-v1")
                self.assertEqual(stats["policy_id"], "bootstrap")
                self.assertEqual([g["first"] for g in result["results"]], [0, 1, 0, 1])
        self.assertEqual(len(plans), 32)
        for options in plans:
            self.assertEqual(options["mode"], "puct")
            self.assertTrue(options["bootstrap"])
            self.assertEqual((options["threads"], options["time_ms"], options["simulations"]), (3, 20, 0))
            self.assertEqual(options["ab_nodes"], 0)

    def test_fast_mcts_accepts_independent_optional_budgets(self):
        players = [dict(mode="fast_mcts", simulations=n) for n in (64, "2048")]
        self.start(players=players, threads=4, time_ms=500)
        result = self.finish()
        for n, stats, config in zip((64, 2048), result["stats"], result["config"]["players"]):
            self.assertEqual(config["simulations"], n)
            self.assertEqual(stats["simulations"], n * stats["moves"])
        for n in (10_000_001, 2**32, "9007199254740993", "1" + "0"*40):
            self.start(plies=1, games=1, time_ms=20, threads=2,
                       players=[dict(mode="fast_mcts", simulations=n), dict(mode="random")])
            result = self.finish()
            self.assertEqual(str(result["config"]["players"][0]["simulations"]), str(n))
            self.assertGreater(result["stats"][0]["simulations"], 0)
            self.assertLess(result["stats"][0]["simulations"], int(n))

    def test_fast_mcts_exceeds_previous_cap_and_shares_limits_with_opponent(self):
        for variant, fen in arena.TACTICS.items():
            self.start(variant=variant, start=fen, plies=1, threads=2, time_ms=100,
                       players=[dict(mode="fast_mcts"), dict(mode="ab", depth=2)])
            result = self.finish()
            self.assertEqual(result["wins"], [1, 1])
            self.assertGreater(result["stats"][0]["simulations"], 512)
            self.assertEqual(result["config"]["threads"], 2)
            self.assertEqual(result["config"]["time_ms"], 100)
            self.assertEqual(self.call("record", index=0)["cursor"], 1)

    def test_fast_mcts_rejects_weights_and_invalid_shared_limits(self):
        for options in (dict(nnue="x"), dict(policy="pt:old"), dict(simulations=-1),
                        dict(simulations=True), dict(simulations=1.2), dict(simulations="1.5")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.start(players=[dict(mode="fast_mcts", **options), dict(mode="random")])
        for options in (dict(time_ms=0), dict(threads=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.start(players=[dict(mode="fast_mcts"), dict(mode="random")], **options)

    def test_stop_pause_concurrent_start_and_close(self):
        self.start(plies=512, time_ms=4000, players=[dict(mode="ab", depth=24)] * 2)
        self.assertEqual(self.call("pause")["state"], "paused")
        with self.assertRaises(ValueError):
            self.start()
        self.call("resume")
        self.call("stop")
        self.assertFalse(self.finish("stopped")["results"])
        self.start(plies=512)
        self.studio.close()
        self.assertFalse(self.studio.match.worker.is_alive())

    def test_reject_invalid_setup(self):
        for options in (dict(games=3), dict(threads=True), dict(plies=0), dict(start="bad"),
                        dict(players=[dict(mode="unknown")] * 2),
                        dict(players=[dict(mode="puct", policy="../model", simulations=8)] * 2)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.start(**options)
        self.assertEqual(self.call("status")["state"], "idle")

    def test_hidden_or_unused_models_cannot_skew_comparison(self):
        home = self.root / "training/chess"
        for index, kind in enumerate(("nnue", "policy", "policy"), 1):
            key = "a" * 32 + "-" + str(index)
            registry.write(registry.version_dir(home, key) / "version.json", {
                "kind": kind, "key": key, "id": kind, "created": index,
            })
        registry.write(home / "library.json", {"model." + key: {"trash": True}})
        models = self.call("models", variant="chess")
        self.assertEqual(len(models), 2)
        with self.assertRaisesRegex(ValueError, "NNUE"):
            self.start(players=[dict(mode="puct", policy=models[0]["key"],
                                     nnue=models[1]["key"], simulations=8)] * 2)

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_gpu_match_with_cpu_baseline(self):
        import torch
        from chessalpha.training.policy import PolicyValue, export
        from tests.test_px0 import SHAPE

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        file = self.root / "chess.onnx"
        model_id = export(PolicyValue("chess", **SHAPE), file)["policy_id"]
        key = registry.import_model(self.root / "training/chess", file)
        players = [dict(mode="puct", policy=key, algorithm="gumbel"), dict(mode="fast_mcts")]
        self.start(players=players, threads=4, inference_gpu=0, inference_batch=8,
                   budget="simulations", simulations=32, plies=2)
        neural, baseline = self.finish()["stats"]
        self.assertEqual(neural["policy_id"], model_id)
        self.assertEqual(neural["inference_gpu"], 0)
        self.assertEqual(neural["inference_batch"], 4)
        self.assertGreater(neural["effective_batch"], 1)
        self.assertEqual(baseline["inference_gpu"], -1)
        self.assertEqual(neural["simulations"], baseline["simulations"])

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_two_external_policies_are_used_by_their_own_side(self):
        import torch
        from chessalpha.training.policy import PolicyValue, export

        home = self.root / "training/chess"
        players, ids = [], []
        torch.set_num_threads(2)
        for i in range(2):
            file = self.root / f"net{i}.onnx"
            model = PolicyValue("chess", model_channels=4, model_blocks=1, policy_channels=1,
                                wdl=True, moves_left=True)
            ids.append(export(model, file)["policy_id"])
            key = registry.import_model(home, file)
            players.append(dict(mode="puct", policy=key, simulations=8, draw_bias=.1*i, moves_left_bonus=.04*i))
        self.start(players=players)
        result = self.finish()
        self.assertEqual([s["policy_id"] for s in result["stats"]], ids)
        self.assertEqual([p["draw_bias"] for p in result["config"]["players"]], [0, .1])
        for stat in result["stats"]:
            self.assertIn("moves_left", stat["searched"])
            self.assertAlmostEqual(sum(stat["searched"]["wdl"]), 1.)
        self.assertNotEqual(*ids)
        self.assertEqual(registry.current(home)["selected"], registry.EMPTY)
