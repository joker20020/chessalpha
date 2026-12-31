import importlib.util
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from chessalpha.bindings import Runtime
from chessalpha.training import paired
from research.xiangqi_arena import choose, pick


class RootChoice(unittest.TestCase):
    def test_independent_mode_rejects_leaf_and_root_ab(self):
        game = MagicMock()
        job = game.search.return_value.__enter__.return_value
        result = dict(state="done", model_id="classical-v1", policy_id="net", bestmove="b0c2",
                      depth=0, stop_reason="simulations", nodes=0, requests=9, simulations=8,
                      b_nodes=0, d_nodes=0, b_triggers=0,
                      plan={"fusion": {"leaf": {"strategy": "network"}, "final": {"strategy": "visits"}}})
        job.poll.return_value = result
        args = SimpleNamespace(threads=1, ms=250, visits=8)
        self.assertEqual(choose(game, "puct", args)["move"], "b0c2")
        self.assertEqual(game.search.call_args.kwargs["ab_nodes"], 0)
        for key in ("b_nodes", "d_nodes", "b_triggers"):
            job.poll.return_value = dict(result, **{key: 1})
            with self.assertRaises(RuntimeError):
                choose(game, "puct", args)

    def test_bounds_and_mates(self):
        priors = dict(a=.00001, b=.99999)
        self.assertEqual(pick(dict(a=20, b=10), "a", priors), "b")
        self.assertEqual(pick(dict(a=120, b=29), "a", priors), "a")
        self.assertEqual(pick(dict(a=31999, b=31997), "a", priors), "a")
        self.assertEqual(pick(dict(a=-31990, b=-31998), "a", priors), "a")
        with self.assertRaises(ValueError):
            pick(dict(a=1, b=0), "a", dict(a=1.))


@unittest.skipUnless(all(importlib.util.find_spec(d) for d in ("torch", "onnx", "onnxruntime")),
                     "training dependencies required")
class Trajectory(unittest.TestCase):
    def test_upgrade_preserves_network_and_all_outputs(self):
        import torch
        from chessalpha.training import policy, trajectory

        tmp = Path(self.enterContext(TemporaryDirectory()))
        for variant in ("xiangqi", "chess"):
            xq = variant == "xiangqi"
            old = policy.PolicyValue(variant, model_channels=8, model_blocks=1, wdl=xq,
                                     moves_left=True, rcas_heads=xq, action_wdl=True).eval()
            x = torch.randn(2, *policy.SHAPES[variant][:3])
            torch.save(old.state_dict(), tmp/"old.pt")
            net = trajectory.network(variant, initial=tmp/"old.pt").eval()
            before, after = old(x), net(x)
            torch.testing.assert_close(before[0], after[0])
            torch.testing.assert_close(before[2], after[2])
            torch.testing.assert_close(before[3], after[3])
            if xq:
                torch.testing.assert_close(before[1], after[1])
                torch.testing.assert_close(before[4], after[4])
            else:
                w, l = after[1][:, [0, 2]].softmax(1).unbind(1)
                torch.testing.assert_close(w-l, before[1].flatten())
            self.assertEqual(after[3].shape, (2, policy.SHAPES[variant][3], 3))
            torch.save(net.state_dict(), tmp/"full.pt")
            restored = policy.load_weights(variant, tmp/"full.pt").eval()
            torch.testing.assert_close(after, restored(x))
            outputs = policy.export(restored, tmp/"full.onnx")["outputs"]
            self.assertEqual(set(outputs), {"logits", "value", "draw", "moves_left", "action_wdl"}
                             | ({"rcas"} if xq else set()))

    def test_complete_heads_learn_from_real_moves_without_review_labels(self):
        import torch
        from chessalpha.training import trajectory

        rng = torch.Generator().manual_seed(11)
        torch.manual_seed(25)
        net = trajectory.network("xiangqi", model_channels=8, model_blocks=1, compact_policy=True)
        rows, games, _ = trajectory.collect(net, 3, 768, rng, check_wins=True)
        self.assertGreater(len(rows), 1)
        snapshot = {k: w.clone() for k, w in net.named_parameters()}
        stats = trajectory.update(net, trajectory.training_optimizer(net, .001), rows,
                                  SimpleNamespace(batch=64, step=1.), rng)
        self.assertEqual(stats["rcas_reply_rows"], len(rows)-sum(g["result"] != "*" for g in games))
        self.assertEqual(stats["rcas_reviewed_rows"], 0)
        self.assertGreater(stats["action_ce"], 0)
        for name in ("body.0.0.weight", "policy.qk.weight", "value.5.weight", "remaining.4.weight",
                     "rcas.weight", *(f"outcomes.classes.{i}.qk.weight" for i in range(3))):
            self.assertFalse(torch.equal(net.state_dict()[name], snapshot[name]), name)
        torch.testing.assert_close(net.rcas.weight[:4], snapshot["rcas.weight"][:4], atol=0, rtol=0)
        self.assertEqual(net.rcas_reviewed.item(), 0)

    def test_desktop_job_recovery_registry_direct_and_puct(self):
        from chessalpha.app import library, matches
        from chessalpha.bindings import Game
        from chessalpha.training import league, registry, trajectory

        home = Path(self.enterContext(TemporaryDirectory()))/"xiangqi"
        uid = league.create(home, "trajectory", device="cpu", games=2, rounds=2,
                            model_channels=8, model_blocks=1)
        collect = trajectory.collect
        folder = league.job_dir(home, uid)
        def cancel_after_round(*args, **kwargs):
            if (folder/"trajectory.pt").exists():
                raise InterruptedError
            return collect(*args, **kwargs)
        with patch.object(trajectory, "collect", side_effect=cancel_after_round):
            self.assertEqual(league.execute(home, uid)["state"], "cancelled")
        self.assertFalse(matches.catalog(home))
        with patch.object(trajectory, "collect", wraps=collect) as resumed:
            done = league.execute(home, uid)
            self.assertEqual(resumed.call_count, 1)
        self.assertEqual(done["state"], "done")
        key = done["candidate"]
        self.assertIn("单轨迹", matches.catalog(home)[0]["name"])
        self.assertEqual(library.round_page(folder)["rounds"][0]["candidate"], key)
        for mode, opponent in (("direct", dict(mode="random")), ("puct", dict(mode="ab", depth=1))):
            player = dict(mode=mode, policy=key, simulations=4)
            params = dict(variant=home.name, games=2, plies=4, time_ms=250, threads=1,
                          players=[player, opponent])
            match = matches.Match(home.parent, params)
            no_search = patch.object(Game, "search", side_effect=AssertionError("unexpected search"))
            with no_search if mode == "direct" else nullcontext():
                match.start()
                match.worker.join(10)
                match.close()
            self.assertEqual(match.data["state"], "done", match.data.get("error"))
            stats = match.data["stats"][0]
            self.assertEqual(stats["policy_id"], done["candidate_id"])
            self.assertEqual([r["first"] for r in match.data["results"]], [0, 1])
            if mode == "direct":
                self.assertEqual(stats["requests"], stats["moves"])
                self.assertEqual(stats["simulations"], 0)
                self.assertAlmostEqual(sum(stats["action_wdl"]), 1., places=5)
        second = league.create(home, "trajectory", candidate=key, games=2, rounds=1, device="cpu")
        updated = registry.verify(home, league.execute(home, second)["candidate"], "policy")
        self.assertEqual(updated["parent"]["policy"], key)
        self.assertEqual(updated["architecture"]["model_channels"], 8)
        self.assertIsNone(registry.current(home)["selected"]["policy"])

    def test_integrated_pair_law(self):
        import torch
        import itertools

        p = torch.tensor([[.61, .08, .31, 0.]], dtype=torch.float64, requires_grad=True)
        q = torch.tensor([.35, .6, .1, .5], dtype=torch.float64)
        expected = variance = 0.
        for i, z in itertools.product(range(3), (-1., 1.)):
            y = paired.trajectory_target(p, [i], [z])
            self.assertFalse(y.requires_grad)
            self.assertTrue((y >= 0).all())
            self.assertAlmostEqual(y.sum().item(), 1.)
            self.assertEqual(y[0, 3], 0.)
            average = torch.zeros_like(y)
            for j in range(3):
                if j == i:
                    t = p.detach()
                else:
                    t = paired.target(p, [[i, j]], [z])
                average += p[0, j].item()*t
                variance += p[0, j].item() * (t-y).square().sum().item()
            torch.testing.assert_close(average, y)
            weight = p[0, i].item()*(q[i] if z > 0 else 1-q[i]).item()
            expected += weight * ((y-p.detach()) @ q).item()
        self.assertGreater(variance, 0.)
        gain = sum(p[0, i]*p[0, j]*min(p[0, i],p[0, j])*(q[i]-q[j])**2
                   for i,j in itertools.product(range(3), repeat=2))
        self.assertAlmostEqual(expected, gain.item(), places=12)
        torch.testing.assert_close(paired.trajectory_target(p, [1], [0.]), p)
        for i, z in ((3, 1.), (2, 2.), (5, .5), (0, float("nan"))):
            with self.assertRaises(ValueError):
                paired.trajectory_target(p, [i], [z])

    def test_native_encoding_and_history(self):
        import torch
        from chessalpha.training import policy

        with Runtime() as rt:
            for variant, shape in policy.SHAPES.items():
                obs = torch.empty(shape[:3])
                with rt.game(variant) as g:
                    for _ in range(8):
                        info = g.policy()
                        self.assertEqual(g.encode_into(obs), info["actions"])
                        torch.testing.assert_close(obs.flatten(), torch.tensor(info["planes"]))
                        g.play(next(iter(info["actions"])))
                    with self.assertRaises(ValueError):
                        g.encode_into(obs[:-1])
                    with self.assertRaises(ValueError):
                        g.encode_into(obs.int())
            with rt.game("chess", start="7k/6Q1/5K2/8/8/8/8/8 b - - 0 1") as g:
                self.assertEqual(g.encode_into(torch.empty(60,8,8)), {})

    def test_proven_wins_for_either_mover_preserve_history(self):
        import torch
        from chessalpha.training import policy
        cases = (("chess", "7k/8/5KQ1/8/8/8/8/8 w - - 0 1", []),
                 ("xiangqi", "2bak4/2r1a4/4b4/2N1n1R2/9/4r1P2/8P/3Rn4/4A4/3CKA3 w - - 9 37",
                  ["c6d8"]))
        with Runtime() as rt:
            for variant, start, prefix in cases:
                with rt.game(variant, start=start, moves=prefix) as g:
                    before = g.snapshot()
                    x = torch.empty(policy.SHAPES[variant][:3])
                    legal, wins = g.encode_into(x, check_wins=True)
                    self.assertEqual(g.snapshot(), before)
                    self.assertEqual(legal, g.policy()["actions"])
                    winner = "1-0" if before["turn"] == "w" else "0-1"
                    proven = set()
                    for move in legal:
                        g.play(move)
                        if g.snapshot()["result"] == winner:
                            proven.add(move)
                        g.undo()
                    self.assertTrue(proven)
                    self.assertEqual(set(wins), proven)

    def test_truncation_is_not_draw(self):
        import torch
        from chessalpha.training import policy
        from research.trajectory import collect

        net = policy.PolicyValue("xiangqi", model_channels=8, model_blocks=0, compact_policy=True)
        rows, records, stats = collect(net, 4, 2, torch.Generator().manual_seed(7))
        self.assertFalse(rows)
        self.assertEqual(stats["requests"], 8)
        self.assertEqual(stats["batches"], 2)
        self.assertEqual([r["result"] for r in records], ["*"]*4)

    def test_colour_pairs_and_missing_games(self):
        from research.xiangqi_report import summarize
        def game(i, red, score):
            turns = [dict(move="m", candidate=c, ms=5., depth=1) for c in (True, False)]
            return dict(index=i, red=red, score=score, moves=turns)
        sample = [game(i, red, 1.) for i in range(6) for red in (True, False)]
        self.assertEqual(summarize(sample, 6)["p_two_sided"], 2/64)
        with self.assertRaises(ValueError):
            summarize(sample[:-1], 6)
        sample[0]["score"] = None
        self.assertNotIn("score_ci", summarize(sample, 6))
