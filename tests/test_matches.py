"""Head-to-head games use isolated engines and never change the main game."""

import tempfile
import time
import unittest
from pathlib import Path

from chessalpha.app.studio import Studio
from chessalpha.training import arena, registry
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
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = self.call("status")
            if result["state"] not in ("running", "stopping"):
                self.assertEqual(result["state"], expected, result.get("error"))
                return result
            time.sleep(0.01)
        self.fail("match did not finish")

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

    def test_black_to_move_and_draw(self):
        self.start(start="7k/8/6K1/8/8/8/8/7R b - - 99 1", games=1)
        result = self.finish()
        self.assertEqual(result["draws"], 1)
        self.assertEqual([s["moves"] for s in result["stats"]], [0, 1])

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
    def test_two_external_policies_are_used_by_their_own_side(self):
        import torch
        from chessalpha.training.policy import PolicyValue, export

        home = self.root / "training/chess"
        players, ids = [], []
        torch.set_num_threads(2)
        for i in range(2):
            file = self.root / f"net{i}.onnx"
            model = PolicyValue("chess", model_channels=4, model_blocks=1, policy_channels=1)
            ids.append(export(model, file)["policy_id"])
            key = registry.import_model(home, file)
            players.append(dict(mode="puct", policy=key, simulations=8))
        self.start(players=players)
        result = self.finish()
        self.assertEqual([s["policy_id"] for s in result["stats"]], ids)
        self.assertNotEqual(*ids)
        self.assertEqual(registry.current(home)["selected"], registry.EMPTY)
