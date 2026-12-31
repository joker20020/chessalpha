"""RCAS routing, evidence, replay and optimization on Xiangqi."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from chessalpha.app import matches, search
from chessalpha.bindings import Runtime
from chessalpha.training import arena, league, registry, settings
from tests.test_mcts import run
from tests.test_px0 import SHAPE
from tests.test_selfplay import HAS_TRAIN, games


class RCAS(unittest.TestCase):
    def test_proven_mate_overrides_gate(self):
        with Runtime() as rt, rt.game("xiangqi", start=arena.TACTICS["xiangqi"]) as g:
            r = run(g, mode="puct", bootstrap=True, simulations=8,
                    fusion={"tree": dict(strategy="rcas", rcas_gap=1000)})
            self.assertEqual((r["solved"], r["proof_distance"], r["root_q"]), (1, 1, 1))
            g.play(r["bestmove"])
            self.assertEqual(g.snapshot()["result"], "1-0")

    def test_budget_feedback_freezes_each_round(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        cfg = dict(algorithm="rcas", rcas_gap=100, rcas_target=.25)
        self.assertEqual(league.round_search(folder, 1, cfg)["rcas_gap"], 100)
        game = dict(rows=300, internal=100, rcas=dict(deep=120, audits=10, audited_changes=0, incomplete=0))
        previous = folder / "1/replay/manifest.json"
        registry.write(previous, dict(complete=True, games=[game]))
        adjusted = league.round_search(folder, 2, cfg)
        self.assertGreater(adjusted["rcas_gap"], 100)
        self.assertEqual(cfg["rcas_gap"], 100)
        game["rcas"]["deep"] = 10
        registry.write(previous, dict(complete=True, games=[game]))
        self.assertEqual(league.round_search(folder, 2, cfg), adjusted)
        registry.write(folder / "2/replay/manifest.json", dict(complete=True, games=[game]))
        self.assertLess(league.round_search(folder, 3, cfg)["rcas_gap"], adjusted["rcas_gap"])
        self.assertEqual(league.round_search(folder, 4, dict(cfg, rcas_gap=0))["rcas_gap"], 0)
        self.assertEqual(league.round_search(folder, 4, dict(cfg, rcas_target=0)), dict(cfg, rcas_target=0))

    def test_incomplete_screen_uses_regular_tree(self):
        with Runtime() as rt, rt.game("xiangqi") as g:
            r = run(g, mode="puct", bootstrap=True, simulations=5,
                    fusion={"tree": dict(strategy="rcas", rcas_nodes=1)})
            self.assertFalse(r["rcas"]["complete"])
            self.assertTrue(r["rcas"]["deep"])
            self.assertNotIn("counterexample", r["rcas"])
            self.assertEqual(r["simulations"], 5)
            self.assertIn(r["bestmove"], g.snapshot()["legal_moves"])

    def test_configuration_reaches_engine(self):
        p = matches.player(dict(mode="puct", algorithm="rcas", simulations=5, rcas_gap=0), {})
        opts = search.options(dict(p, threads=1, time_ms=0, depth=4, bootstrap=True), False)
        with Runtime() as rt, rt.game("xiangqi") as g:
            r = run(g, **opts)
            self.assertTrue(r["rcas"]["deep"])
            self.assertEqual(r["simulations"], 5)
            self.assertIn(r["bestmove"], g.snapshot()["legal_moves"])
        with self.assertRaises(ValueError):
            settings.normalize("rounds", dict(algorithm="rcas", rcas_audit=1.1))

    @unittest.skipUnless(HAS_TRAIN, "training dependencies required")
    def test_cheap_path_and_audit_only_in_training(self):
        from chessalpha.training import policy
        import torch

        torch.manual_seed(42)
        path = Path(self.enterContext(TemporaryDirectory())) / "net.onnx"
        policy.export(policy.PolicyValue("xiangqi", **SHAPE), path)
        with Runtime(threads=2, policies={"xiangqi": path}, batch_size=32) as rt, rt.game("xiangqi") as g:
            opts = dict(mode="puct", simulations=6, threads=2,
                        fusion={"tree": dict(strategy="rcas", rcas_audit=1., rcas_gap=1000)})
            cheap = run(g, profile="eval", **opts)
            self.assertFalse(cheap["rcas"]["deep"])
            self.assertEqual(cheap["requests"], 1)
            # An unchecked proposal must not receive a majority bonus.
            self.assertLess(max(m["pi"] for m in cheap["visits"]), .5)
            self.assertEqual(cheap["simulations"], 1)
            self.assertEqual(cheap["pv"][0], cheap["bestmove"])
            self.assertAlmostEqual(sum(m["pi"] for m in cheap["visits"]), 1)
            deep = run(g, profile="selfplay", seed=123, **opts)
            self.assertTrue(deep["rcas"]["audit"])
            self.assertTrue(deep["sample_valid"])
            self.assertEqual(deep["simulations"], 6)
            self.assertGreater(deep["requests"], 1)
            self.assertIn(deep["bestmove"], g.snapshot()["legal_moves"])
            self.assertEqual(deep["pv"][0], deep["bestmove"])
            self.assertEqual(deep["bestmove"], run(g, profile="selfplay", seed=123, **opts)["bestmove"])

    @unittest.skipUnless(HAS_TRAIN, "training dependencies required")
    def test_replay_training_and_resume(self):
        home = Path(self.enterContext(TemporaryDirectory())) / "xiangqi"
        uid = league.create(home, "rounds", **SHAPE, candidate="scratch", algorithm="rcas",
                            rcas_gap=0, rcas_margin=0, simulations=5, rounds=1, games=1, plies=6,
                            threads=2, batch=4, epochs=1, skip_eval=True, warmup_steps=0, device="cpu")
        result = league.execute(home, uid)
        self.assertEqual(result["state"], "done", result)
        path = league.job_dir(home, uid) / "1/replay"
        game = next(games(path))
        self.assertTrue(all(s["rcas"]["deep"] for s in game["steps"]))
        self.assertEqual(result["rcas"]["deep"], 6)
        self.assertGreater(result["rcas"]["counterexamples"], 0)
        self.assertEqual(result["seen"], registry.read(path / "manifest.json")["rows"])
        self.assertEqual(league.execute(home, uid)["candidate"], result["candidate"])
