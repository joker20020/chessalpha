"""M4 search contracts. Tests with real weights use the optional uv training group."""

import importlib.util
import math
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

from chessalpha.bindings import ModelError, Runtime

VARIANTS = ("chess", "xiangqi")


def run(game, **kwargs):
    with game.search(**kwargs) as job:
        if not job.wait(60000):
            raise TimeoutError("search did not finish")
        result = job.poll()
        if result["state"] != "done":
            raise AssertionError(result["stop_reason"])
        return result


def serial(game, count):
    """Independent unbatched PUCT reference on the classical bootstrap evaluator."""

    # The static score is obtained from a one-node AB job on the exact leaf.
    def expand():
        snap = game.snapshot()
        moves = snap["legal_moves"]
        if moves:
            with game.search(mode="ab", depth=1, nodes=1, threads=1) as job:
                job.wait()
                cp = job.poll()["score"]
            value = math.tanh(cp / (600 if snap["variant"] == "xiangqi" else 400))
        elif snap["result"] == "1/2-1/2":
            value = 0.0
        else:
            value = 1.0 if (snap["turn"] == "b") == (snap["result"] == "0-1") else -1.0
        return value, [[m, 0, 0.0, None] for m in moves]

    def visit(node):
        value, edges = node
        if not edges:
            return value
        u = 1.5 * math.sqrt(1 + sum(e[1] for e in edges)) / len(edges)
        edge = max(edges, key=lambda e: (e[2] / e[1] if e[1] else 0) + u / (1 + e[1]))
        game.play(edge[0])
        if edge[3] is None:
            edge[3] = expand()
            backed = -edge[3][0]
        else:
            backed = -visit(edge[3])
        game.undo()
        edge[1] += 1
        edge[2] += backed
        return backed

    root = expand()
    for _ in range(count):
        visit(root)
    return root[1]


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.r = self.enterContext(Runtime(threads=8))

    def check_result(self, result, count):
        edges = result["visits"]
        self.assertEqual(sum(e["n"] for e in edges), count)
        self.assertEqual(result["simulations"], count)
        self.assertTrue(all(e["i"] == 0 and abs(e["w"]) <= e["n"] for e in edges))
        self.assertAlmostEqual(sum(e["pi"] for e in edges), 1)
        self.assertEqual((result["in_flight"], result["tokens"], result["committing"]), (0, 0, 0))
        self.assertEqual(result["bestmove"], result["pv"][0])

    def test_time_only_bootstrap_puct(self):
        options = dict(mode="puct", profile="eval", bootstrap=True, simulations=0, time_ms=40, threads=4)
        for variant in VARIANTS:
            with self.r.game(variant) as game:
                result = run(game, **options, tree_mb=1)
                self.assertEqual(result["stop_reason"], "time")
                self.assertLessEqual(result["tree_bytes"], 1024 * 1024)
                self.assertGreater(result["tree_recycles"], 0)
                self.assertEqual(result["plan"]["threads"], 4)
                self.assertEqual(result["plan"]["simulations"], 0)
                self.assertGreater(result["simulations"], 0)
                self.check_result(result, result["simulations"])
                for extra in (dict(mode="hybrid"), dict(fusion={"tree": {"strategy": "gumbel", "gumbel_candidates": 8}})):
                    result = run(game, **(options | extra))
                    self.assertEqual(result["stop_reason"], "time")
                    self.assertGreater(result["simulations"], 0)
                    if "fusion" in extra:
                        self.assertEqual(result["halving"], [8, 4, 2, 1])
                for bad in (dict(time_ms=0), dict(profile="selfplay"),
                            dict(fusion={"tree": {"strategy": "athenan"}})):
                    with self.subTest(bad=bad), self.assertRaises(ValueError):
                        game.search(**(options | bad))
                with game.search(**(options | dict(time_ms=5000))) as job:
                    job.cancel()
                    self.assertTrue(job.wait(3000))
                    self.assertEqual(job.poll()["state"], "cancelled")

    def test_timed_bootstrap_budget_survives_tree_recycling(self):
        options = dict(mode="puct", profile="eval", bootstrap=True, time_ms=2000, threads=4, tree_mb=1)
        for variant in VARIANTS:
            with self.r.game(variant) as game:
                result = run(game, **options, simulations=4096)
                self.assertEqual(result["stop_reason"], "simulations")
                self.assertGreater(result["tree_recycles"], 0)
                self.check_result(result, 4096)
                large = run(game, **(options | dict(time_ms=30, simulations=2**32)))
                self.assertEqual(large["plan"]["simulations"], 2**32)
                self.assertEqual(large["stop_reason"], "time")
                with self.assertRaises(ValueError):
                    game.search(**(options | dict(profile="play", simulations=10_000_001)))

    def test_budget_matrix(self):
        for v in VARIANTS:
            with self.r.game(v) as game:
                for threads in (1, 2, 4, 8):
                    for count in (1, 3, 257):
                        a = run(
                            game,
                            mode="hybrid",
                            bootstrap=True,
                            threads=threads,
                            simulations=count,
                            ab_nodes=100,
                        )
                        self.check_result(a, count)
                        self.assertLessEqual(a["nodes"], 100)
                        self.assertEqual(a["nodes"], a["b_nodes"] + a["d_nodes"])
                        self.assertLessEqual(a["b_nodes"], 75)
                        self.assertLessEqual(a["qnodes"], a["nodes"])
                        self.assertIn(a["bestmove"], game.snapshot()["legal_moves"])
                        with self.r.game(v, moves=a["pv"]):
                            pass

    def test_serial_reference(self):
        for v in VARIANTS:
            with self.r.game(v) as game:
                reference = serial(game, 80)
                opts = {"mode": "puct", "threads": 1, "bootstrap": True, "simulations": 80}
                a = run(game, **opts)
                self.assertEqual(a["visits"], run(game, virtual_loss=0, **opts)["visits"])
                for edge, (move, n, w, _) in zip(a["visits"], reference, strict=True):
                    self.assertEqual((edge["move"], edge["n"]), (move, n))
                    self.assertAlmostEqual(edge["w"], w, places=10)
                best = max(reference, key=lambda item: item[1])
                self.assertEqual(a["bestmove"], best[0])
                self.assertAlmostEqual(a["value"], best[2] / best[1])

    def test_terminal_and_sign(self):
        for v, start in (
            ("chess", "7k/8/5KQ1/8/8/8/8/8 w - - 0 1"),
            ("xiangqi", "4k4/9/3R1R3/R8/9/9/9/9/9/3K5 w - - 0 1"),
        ):
            with self.r.game(v, start=start) as game:
                # Explore every root move to check all terminal edge signs, independently
                # of whether the visit champion itself is a one-ply win.
                a = run(game, mode="puct", threads=1, bootstrap=True, simulations=512, cpuct=10)
                winners = []
                for edge in a["visits"]:
                    game.play(edge["move"])
                    if game.snapshot()["result"] == "1-0":
                        winners.append(edge["move"])
                        self.assertGreater(edge["n"], 0)
                        self.assertEqual(edge["w"], edge["n"])
                    game.undo()
                self.assertEqual(
                    a["bestmove"], max(a["visits"], key=lambda edge: edge["n"])["move"]
                )
                self.assertTrue(winners)
                game.play(winners[0])
                self.assertEqual(sum(game.policy()["mask"]), 0)
                b = run(game, mode="hybrid", profile="selfplay", bootstrap=True)
                self.assertEqual((b["score"], b["simulations"], b["bestmove"]), (-32000, 0, ""))
                self.assertFalse(b["sample_valid"])

    def test_profiles_and_frozen_root(self):
        for v in VARIANTS:
            with self.r.game(v) as game:
                options = {
                    "mode": "hybrid",
                    "threads": 1,
                    "simulations": 72,
                    "bootstrap": True,
                    "seed": 4,
                    "ab_nodes": 100000,
                    "fusion": {"leaf": {"depth": 2, "nodes": 80, "mix": 0.35}},
                }
                play = run(game, **options, depth=2)
                baseline = run(game, **options, profile="eval")
                self.assertEqual(play["visits"], baseline["visits"])
                self.assertEqual(play["d_depth"], 2)
                self.assertEqual(len(play["reviews"]), 2)
                self.assertEqual(play["score"], play["reviews"][-1]["scores"][play["bestmove"]])
                self.assertLessEqual(play["b_nodes"], play["b_calls"] * 80)
                self.assertGreater(play["qnodes"], 0)
                sample = run(game, **options, profile="selfplay")
                self.assertEqual(sample["d_nodes"], 0)
                self.assertTrue(sample["sample_valid"])
                self.assertEqual(
                    sample["visits"], run(game, **options, profile="selfplay")["visits"]
                )
                self.assertNotEqual(sample["visits"][0]["prior"], play["visits"][0]["prior"])
                self.check_result(sample, 72)
                limited = run(game, mode="hybrid", simulations=1000000, bootstrap=True, time_ms=8)
                self.assertLess(limited["simulations"], 1000000)
                self.assertEqual(limited["in_flight"], 0)
                self.assertIn(limited["bestmove"], game.snapshot()["legal_moves"])

    def test_faults_and_extensions(self):
        for v in VARIANTS:
            with self.r.game(v) as game:
                with self.assertRaises(ValueError):
                    game.search(mode="hybrid")
                for key, strategy in (
                    ("leaf", "leaf_mix"),
                    ("prior", "root_prior"),
                    ("tree", "implicit_minimax"),
                    ("coordinator", "parallel_root"),
                    ("final", "unknown"),
                ):
                    with self.assertRaisesRegex(ValueError, "fusion." + key):
                        game.search(
                            mode="hybrid", bootstrap=True, fusion={key: {"strategy": strategy}}
                        )
                for bad in [
                    {"mode": "puct"},
                    {"fusion": {"final": {"strategy": "root_verify"}}},
                    {"exploration": False},
                    {"virtual_loss": -1},
                    {"simulations": 0},
                    {"profile": "other"},
                ]:
                    with self.assertRaises(ValueError):
                        game.search(
                            **({"mode": "hybrid", "profile": "selfplay", "bootstrap": True} | bad)
                        )
                with game.search(mode="hybrid", bootstrap=True, simulations=1000000) as j:
                    j.cancel()
                    self.assertTrue(j.wait(3000))
                    stopped = j.poll()
                    self.assertEqual(
                        (stopped["state"], stopped["bestmove"], stopped["tokens"]),
                        ("cancelled", "", 0),
                    )
                a = run(game, mode="puct", bootstrap=True, tree_mb=1, simulations=10000)
                self.assertEqual(a["stop_reason"], "memory")
                self.assertLessEqual(a["tree_bytes"], 1024 * 1024)
                self.assertEqual(a["in_flight"], 0)

    def test_encoding_history(self):
        with self.r.game("xiangqi", start="4k4/9/3R5/9/9/9/9/9/9/5K3 w - - 0 1") as g:
            g.play("d7e7")
            self.assertEqual(g.policy()["planes"][65 * 90], 0)
            g.play("e9d9")
            g.play("e7d7")
            self.assertEqual(g.policy()["planes"][65 * 90], 1)
            g.play("d9e9")
            self.assertAlmostEqual(g.policy()["planes"][61 * 90], 2 / 3)
        for v, shape, offset in [("chess", 60 * 64, 13 * 64), ("xiangqi", 66 * 90, 15 * 90)]:
            with self.r.game(v) as game:
                initial = game.policy()
                self.assertEqual(len(initial["planes"]), shape)
                self.assertEqual(sum(initial["planes"][offset : offset * 4]), 0)
                self.assertEqual(sum(initial["mask"]), len(initial["actions"]))
                game.play(game.snapshot()["legal_moves"][0])
                hist = game.policy()
                self.assertEqual(
                    sum(hist["planes"][offset : offset * 2]),
                    32 + shape // (60 if v == "chess" else 66),
                )
                game.undo()
                self.assertEqual(initial, game.policy())
        for fen in ["1r5k/P7/8/8/8/8/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/p7/1R5K b - - 0 1"]:
            with self.r.game("chess", start=fen) as game:
                actions = game.policy()["actions"]
                self.assertEqual(
                    sorted(i for i in actions.values() if i >= 4096), list(range(4096, 4104))
                )
        with self.r.game(moves=["e2e4", "a7a6", "e4e5", "d7d5"]) as game:
            self.assertEqual(game.policy()["actions"]["e5d6"], 36 * 64 + 43)
            self.assertEqual(game.policy()["planes"][56 * 64 + 43], 1)
        with self.r.game(start="r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1") as game:
            self.assertEqual(game.policy()["actions"]["e1c1"], 4 * 64 + 2)


@unittest.skipUnless(
    all(importlib.util.find_spec(p) for p in ("torch", "onnx", "onnxruntime")),
    "requires train or cuda",
)
class NetworkTests(unittest.TestCase):
    def test_training_and_native_inference(self):
        import torch

        from chessalpha.training.policy import SHAPES, PolicyValue, export, loss

        torch.set_num_threads(2)
        torch.manual_seed(42)
        for v in VARIANTS:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "网络.onnx"
                model = PolicyValue(v)
                for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
                    model.to(device).train()
                    with Runtime() as r, r.game(v) as game:
                        row = game.policy()
                    x = torch.tensor(row["planes"], device=device).reshape(1, *SHAPES[v][:3])
                    mask = torch.tensor([row["mask"]], device=device)
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
                    optimizer.zero_grad()
                    preds = model(x)
                    error = loss(
                        preds,
                        mask,
                        mask / mask.sum(),
                        torch.tensor([1.0], device=device),
                        torch.tensor([1], device=device),
                    )
                    error.backward()
                    optimizer.step()
                    self.assertTrue(torch.isfinite(error))
                    self.assertIsNotNone(model.policy[-1].weight.grad)
                    self.assertIsNotNone(model.value[-2].weight.grad)
                self.assertLess(export(model, path)["max_error"], 1e-4)
                with self.assertRaises(ModelError):
                    Runtime(policies={VARIANTS[1 - VARIANTS.index(v)]: path})
                with (
                    Runtime(threads=4, policies={v: path}, batch_size=4, batch_us=5000) as r,
                    r.game(v) as game,
                ):
                    opts = {"mode": "puct", "threads": 1, "simulations": 15}
                    one = run(game, **opts)
                    with ExitStack() as stack:
                        jobs = [stack.enter_context(game.search(**opts)) for _ in range(4)]
                        for j in jobs:
                            self.assertTrue(j.wait(30000))
                            data = j.poll()
                            self.assertGreater(data["cross_game"], 0)
                            for x, y in zip(one["visits"], data["visits"], strict=True):
                                self.assertEqual(x["n"], y["n"])
                                self.assertAlmostEqual(x["w"], y["w"], places=4)
                                self.assertAlmostEqual(x["prior"], y["prior"], places=4)
                    a = run(game, simulations=16, depth=2)
                    self.assertEqual(a["mode"], "hybrid")
                    self.assertGreater(a["effective_batch"], 1)
                    self.assertEqual(a["d_depth"], 2)
                    # Replacing a file cannot change a running session or its batch queue.
                    with torch.no_grad():
                        model.value[-2].bias.add_(0.25)
                    second = export(model, path)["policy_id"]
                    self.assertNotEqual(second, a["policy_id"])
                    with Runtime(policies={v: path}) as other, other.game(v) as replacement:
                        self.assertEqual(replacement.policy()["policy_id"], second)
                        self.assertEqual(game.policy()["policy_id"], a["policy_id"])
