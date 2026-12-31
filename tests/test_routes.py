"""Check the actual search, replay and learning contracts of each route."""

import tempfile
import unittest
from pathlib import Path

from chessalpha.app import matches, presets, search
from chessalpha.bindings import Runtime
from chessalpha.training import arena, league, registry, settings
from tests.test_mcts import run
from tests.test_px0 import SHAPE
from tests.test_selfplay import HAS_TRAIN, games


class Routes(unittest.TestCase):
    def test_independent_presets_and_matches(self):
        routes = [presets.px0_stages()[0], *presets.algorithm_presets()]
        self.assertEqual([p["fields"]["algorithm"] for p in routes],
                         ["puct", "gumbel", "athenan", "athenan_plus", "rcas"])
        for preset in routes:
            cfg = settings.normalize("rounds", {**preset["fields"], "selfplay_eval": "pure"})
            algorithm = cfg["algorithm"]
            player = matches.player(dict(mode="puct", algorithm=algorithm, simulations=17), {})
            self.assertEqual(player["algorithm"], algorithm)
            tree = settings.search(cfg, evaluation=True)["fusion"]["tree"]
            self.assertEqual(tree.get("strategy", "puct"), algorithm)
        with self.assertRaises(ValueError):
            settings.normalize("rounds", {"algorithm": "unknown"})

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_same_network_across_play_and_arena(self):
        from chessalpha.training import policy

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network.onnx"
            policy.export(policy.PolicyValue("chess", **SHAPE), path)
            with Runtime(threads=2, policies={"chess": path}, batch_size=16, queue_size=3) as rt:
                with rt.game("chess") as game:
                    ids = set()
                    for algorithm in settings.ALGORITHMS:
                        cfg = dict(mode="puct", depth=2, threads=2, time_ms=3000, simulations=8,
                                   lmr=True, algorithm=algorithm)
                        search.validate(cfg)
                        result = run(game, **search.options(cfg, True))
                        ids.add(result["policy_id"])
                        self.assertEqual(result["plan"]["fusion"]["tree"]["strategy"], algorithm)
                        if algorithm == "rcas":
                            self.assertIn(result["simulations"], (1, 8))
                        else:
                            self.assertEqual(result["simulations"], 8)
                        if algorithm.startswith("athenan"):
                            self.assertGreater(result["requests"], 20)
                        eval_cfg = settings.normalize("rounds", dict(algorithm=algorithm,
                            selfplay_eval="pure", eval_threads=2, eval_simulations=8))
                        identity = {"policy": result["policy_id"], "nnue": "classical-v1"}
                        move = arena.choose(game, identity, 3000, lambda: False, eval_cfg)
                        self.assertIn(move, game.snapshot()["legal_moves"])
                    self.assertEqual(len(ids), 1)

    def test_promotion_budgets_are_independent_of_tactics(self):
        for route in ("gumbel", "puct"):
            cfg = settings.normalize("rounds", dict(algorithm=route, selfplay_eval="pure",
                                     eval_simulations=11, tactical_simulations=3))
            identity = {"policy": "bootstrap", "nnue": "classical-v1"}
            with Runtime() as runtime, runtime.game("xiangqi") as game:
                for mode, clock, count in (("simulations", 1, 11), ("time", 40, None), ("time", 0, 3)):
                    stats = dict(moves=0, simulations=0, elapsed_ms=0)
                    arena.choose(game, identity, clock, lambda: False, dict(cfg, eval_budget=mode), stats)
                    if count is None:
                        self.assertGreater(stats["simulations"], 11)
                    else:
                        self.assertEqual(stats["simulations"], count)
        with self.assertRaisesRegex(RuntimeError, "固定模拟未完成"):
            arena.check_budget(dict(simulations=10, stop_reason="memory"), "simulations", 11)

    def test_gumbel_halving_and_drain(self):
        with Runtime(threads=4) as rt, rt.game("chess") as game:
            for n in (1, 3, 16, 65):
                result = run(game, mode="puct", bootstrap=True, simulations=n, threads=4,
                             fusion={"tree": dict(strategy="gumbel", gumbel_candidates=8)})
                self.assertEqual(sum(e["n"] for e in result["visits"]), n)
                self.assertEqual(sum(e["i"] for e in result["visits"]), 0)
                self.assertAlmostEqual(sum(e["pi"] for e in result["visits"]), 1)
                self.assertEqual(result["halving"][-1], 1)
                self.assertIn(result["bestmove"], game.snapshot()["legal_moves"])
                if n == 65:
                    self.assertEqual(result["halving"], [8, 4, 2, 1])

    def test_completion_and_safe_decision(self):
        with Runtime(threads=2) as rt:
            for variant, fen in arena.TACTICS.items():
                for algorithm in ("athenan", "athenan_plus"):
                    with rt.game(variant, start=fen) as game:
                        r = run(game, mode="puct", bootstrap=True, threads=2, simulations=20,
                                fusion={"tree": dict(strategy=algorithm)})
                        self.assertEqual((r["solved"], r["proof_distance"], r["root_q"]), (1, 1, 1))
                        game.play(r["bestmove"])
                        self.assertEqual(game.snapshot()["result"], "1-0")

    def test_parallel_serial_and_single_worker(self):
        with Runtime(threads=2) as rt, rt.game("xiangqi") as game:
            for mode, threads in (("parallel", 2), ("parallel", 1), ("serial", 2),
                                  ("ubfm", 1), ("descent", 1), ("adaptive", 2)):
                r = run(game, mode="puct", bootstrap=True, threads=threads, simulations=9,
                        fusion={"tree": dict(strategy="athenan_plus", dual_mode=mode)})
                self.assertEqual(r["simulations"], 9)
                self.assertEqual(r["parallel_trees"], mode == "parallel" and threads == 2)
                self.assertIsNone(r["solved"])
                self.assertEqual(r["descent_expansions"] + r["ubfm_expansions"], 9)
                self.assertEqual(r["root_q"], max(e["q"] for e in r["visits"]))
                if mode in ("parallel", "serial"):
                    self.assertGreater(r["shared_expansions"], 0)
                self.assertGreater(r["proof_cost"], 0)

    def test_all_children_prove_draw_and_cancel(self):
        with Runtime(threads=2) as rt:
            for route in ("athenan", "athenan_plus"):
                with rt.game("chess", start="7k/8/6K1/8/8/8/8/7R b - - 99 1") as game:
                    result = run(game, mode="puct", threads=2, simulations=16, bootstrap=True,
                                 fusion={"tree": dict(strategy=route)})
                    self.assertEqual(result["solved"], 0)
                    self.assertEqual(result["root_draw"], 1)
                    self.assertEqual(result["stop_reason"], "completion")
            for route in ("athenan", "athenan_plus", "gumbel"):
                with rt.game("xiangqi") as game, game.search(
                    mode="puct", threads=2, simulations=1000000, bootstrap=True,
                    fusion={"tree": dict(strategy=route)}
                ) as job:
                    job.wait(3)
                    job.cancel()
                    self.assertTrue(job.wait(3000))
                    self.assertEqual(job.poll()["state"], "cancelled")

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_internal_loss_has_no_policy_or_duration_gradient(self):
        import torch
        from chessalpha.training.policy import loss

        logits = torch.zeros(2, 3, requires_grad=True)
        value = torch.zeros(2, requires_grad=True)
        duration = torch.ones(2, requires_grad=True)
        result = loss((logits, value, duration), torch.ones_like(logits),
                      torch.tensor([[0., 1., 0.], [0., 0., 0.]]),
                      torch.tensor([1., 0.]), torch.tensor([1, 0]),
                      extra=torch.tensor([[.5, 0., 10.], [-.8, -1., -1.]]), moves_weight=.5)
        result.backward()
        self.assertEqual(logits.grad[1].abs().sum().item(), 0.)
        self.assertEqual(duration.grad[1].item(), 0.)
        self.assertAlmostEqual(value.grad[1].item(), .4, places=5)

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_real_selfplay_and_training(self):
        with tempfile.TemporaryDirectory() as folder:
            for variant in ("chess", "xiangqi"):
                home = Path(folder) / variant
                for route in ("gumbel", "athenan", "athenan_plus"):
                    uid = league.create(home, "rounds", **SHAPE, candidate="scratch",
                                        algorithm=route, rounds=1, games=1, threads=2, plies=3,
                                        simulations=8, epochs=1, batch=3, skip_eval=True,
                                        warmup_steps=0, device="cpu", inference_batch=8, mirror=True)
                    result = league.execute(home, uid)
                    self.assertEqual(result["state"], "done")
                    path = league.job_dir(home, uid) / "1/replay"
                    self.assertEqual(league.execute(home, uid)["candidate"], result["candidate"])
                    saved = registry.verify(home, result["candidate"], "policy")
                    self.assertEqual(saved["algorithm"], route)
                    game = next(games(path))
                    manifest = registry.read(path / "manifest.json")
                    self.assertEqual(game["meta"]["plan"]["fusion"]["tree"]["strategy"], route)
                    self.assertEqual(manifest["rows"], result["q_rows"])
                    if route == "gumbel":
                        policy = game["steps"][0]["policy"]
                        self.assertAlmostEqual(sum(p for _, p in policy), 1)
                        self.assertGreater(len(policy), 8)
                    else:
                        self.assertGreater(manifest["rows"], 3)
                        self.assertTrue(game["steps"][0]["tree_samples"])
