"""Regret-guided starts on the real Gumbel search, replay reader and learner."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from chessalpha.app import matches
from chessalpha.bindings import Runtime
from chessalpha.training import league, registry, settings
from tests.test_mcts import run
from tests.test_px0 import SHAPE
from tests.test_selfplay import HAS_TRAIN, games, submit

FEN = {"chess": "7k/8/8/8/8/8/R7/4K3 w - - 96 1",
       "xiangqi": "4k4/9/9/9/9/9/R8/9/9/3K5 w - - 116 1"}
SEARCH = dict(mode="puct", bootstrap=False, fusion={"tree": {"strategy": "gumbel"}})


def suffix(steps):
    errors = [(s["selected_q"] - s["z"]) ** 2 for s in steps]
    return [sum(errors[i:]) / (len(errors) - i) for i in range(len(errors))]


class Controls(unittest.TestCase):
    def test_settings_are_opt_in_and_do_not_change_eval(self):
        base = settings.normalize("rounds", dict(algorithm="gumbel"))
        cfg = settings.normalize("rounds", dict(algorithm="gumbel", rgsc=True))
        self.assertNotIn("rgsc_heads", settings.architecture(base))
        self.assertTrue(settings.architecture(cfg)["rgsc_heads"])
        self.assertEqual(settings.search(base, evaluation=True), settings.search(cfg, evaluation=True))
        for bad in (dict(algorithm="puct"), dict(rgsc_capacity=0), dict(rgsc_temperature=0),
                    dict(rgsc_probability=1.1), dict(rgsc_alpha=-1)):
            with self.assertRaises(ValueError):
                settings.normalize("rounds", dict({"algorithm": "gumbel", "rgsc": True}, **bad))


@unittest.skipUnless(HAS_TRAIN, "training dependencies required")
class Regret(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(677)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.home = self.root / "xiangqi"

    def test_grouped_ranking_matches_reference_and_masks_missing_labels(self):
        import torch
        from chessalpha.training.policy import rgsc_loss

        pred = torch.randn(105, 2, requires_grad=True)
        r = torch.rand(105) * 4
        r[101:] = -1
        mse, rank = rgsc_loss(pred, r)
        order = r[:101].argsort(descending=True)
        groups = []
        for j in range(32):
            i = order[j::32]
            target = r[i]
            w = (target - target.min()) / (target.max() - target.min() + 1e-8)
            groups.append(-torch.logsumexp(pred[i, 1].log_softmax(0) + target*w.square(), 0))
        torch.testing.assert_close(rank, torch.stack(groups).mean())
        torch.testing.assert_close(mse, (pred[:101, 0]-r[:101]).square().mean())
        (mse + rank).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(pred.grad[101:].abs().sum(), 0)
        self.assertGreater(pred.grad[order[-1], 1], 0)
        self.assertLess(pred.grad[order[0], 1], 0)
        for labels in ([-1., -1.], [1., -1.], [1., 1.]):
            scores = torch.zeros(2, 2, requires_grad=True)
            _, ranking = rgsc_loss(scores, torch.tensor(labels))
            ranking.backward()
            self.assertEqual(scores.grad.abs().sum(), 0)

    def test_full_network_preserved_detached_and_checked_on_export(self):
        import torch
        from chessalpha.training import policy
        net = policy.PolicyValue("xiangqi", **SHAPE, full_heads=True, rcas_heads=True,
                                 action_wdl=True, rgsc_heads=True)
        x = torch.randn(4, 66, 10, 9)
        outputs = net(x)
        self.assertEqual([tuple(t.shape[1:]) for t in outputs],
                         [(8100,), (3,), (1,), (8100, 3), (20, 90), (2,)])
        sum(policy.rgsc_loss(outputs[-1], torch.arange(4.))).backward()
        self.assertTrue(all(p.grad is None for p in net.body.parameters()))
        for head in (net.rgsc.value, net.rgsc.rank):
            self.assertGreater(sum(p.grad.abs().sum() for p in head.parameters()), 0)
        torch.save(net.state_dict(), self.root / "full.pt")
        restored = policy.load_weights("xiangqi", self.root / "full.pt").eval()
        torch.testing.assert_close(restored(x), net.eval()(x))
        path = self.root / "net.onnx"
        check = policy.export(restored, path)
        self.assertEqual(check["outputs"], ["logits", "value", "draw", "moves_left", "rcas", "action_wdl", "rgsc"])
        with Runtime(policies={"xiangqi": path}) as rt, rt.game("xiangqi") as game:
            self.assertFalse(game.policy()["rgsc_ready"])
            self.assertNotIn("rgsc", run(game, **SEARCH, simulations=4, threads=1))

    def test_tree_candidates_top_k_exact_targets_and_no_extra_search(self):
        from chessalpha.training import policy, fit_policy
        import torch
        net = policy.PolicyValue("xiangqi", **SHAPE, rgsc_heads=True)
        net.rgsc.updates.add_(1)
        path = self.root / "trained.onnx"
        policy.export(net, path)
        opts = dict(SEARCH, games=4, starts=[FEN["xiangqi"]], simulations=10)
        folder = self.root / "guided"
        with Runtime(threads=1, policies={"xiangqi": path}) as rt:
            plain = submit(rt, self.root / "plain", "xiangqi", **opts)
            opts["rgsc"] = dict(probability=0., capacity=2)
            actual = submit(rt, folder, "xiangqi", **opts)
            self.assertEqual(actual["state"], "done")
            self.assertEqual(actual["inference_rows"], plain["inference_rows"])
            labels, priorities = [], {}
            tree = 0
            different = False
            for game, baseline in zip(games(folder), games(self.root / "plain"), strict=True):
                steps, event = game["steps"], game["rgsc"]
                for s, b in zip(steps, baseline["steps"], strict=True):
                    self.assertEqual((s["move"], s["policy"]), (b["move"], b["policy"]))
                    different |= abs(s["selected_q"] - s["q"]) > 1e-5
                r = suffix(steps)
                labels.extend(r)
                line = event["moves"]
                if event["source"] == "tree":
                    tree += 1
                    self.assertNotEqual(line, [s["move"] for s in steps[:len(line)]])
                    with rt.game("xiangqi", start=game["start"], moves=line) as branch:
                        g, rank = branch.policy()["rgsc"]
                        self.assertAlmostEqual(g, event["regret"], places=5)
                        self.assertAlmostEqual(rank, event["rank"], places=5)
                else:
                    self.assertEqual(event["source"], "trajectory")
                    self.assertAlmostEqual(event["regret"], r[len(line)])
                priorities[tuple(line)] = event["regret"]
            self.assertTrue(different)
            self.assertGreater(tree, 0)
            buf = fit_policy.buffers("xiangqi", 32, extra=True, rgsc=True)
            with rt.policy_dataset([folder], "xiangqi") as source:
                self.assertEqual(source.read_into(*buf), len(labels))
            torch.testing.assert_close(buf[5][:len(labels), 3].sort().values, torch.tensor(sorted(labels)))
            manifest = registry.read(folder / "manifest.json")
            self.assertEqual(sorted(x["regret"] for x in manifest["rgsc_buffer"]),
                             sorted(priorities.values())[-2:])
            recovered = submit(rt, folder, "xiangqi", **opts)
            self.assertEqual(recovered["reused"], 4)
            self.assertEqual(registry.read(folder / "manifest.json"), manifest)

    def test_restart_restores_feature_history_ema_and_truncation_mask(self):
        from chessalpha.training import policy, fit_policy
        import torch
        v = "chess"
        path = self.root / "legacy.onnx"
        policy.export(policy.PolicyValue(v, **SHAPE), path)
        fen = FEN[v]
        entry = dict(start=fen, moves=["a2b2", "h8g7"], regret=3.)
        opts = dict(SEARCH, starts=[fen], games=1, rgsc=dict(buffer=[entry], probability=1., alpha=.25))
        with Runtime(threads=1, policies={v: path}) as rt:
            for limit in (1, 2):
                folder = self.root / str(limit)
                result = submit(rt, folder, v, **opts, max_plies=limit)
                self.assertEqual(result["state"], "done")
                game = next(games(folder))
                self.assertEqual(game["rgsc"]["source"], "replay")
                buf = fit_policy.buffers(v, 4, extra=True, rgsc=True)
                with rt.policy_dataset([folder], v) as source:
                    self.assertEqual(source.read_into(*buf), limit)
                with rt.game(v, start=fen, moves=entry["moves"]) as board:
                    first = torch.tensor(board.policy()["planes"])
                    self.assertTrue(any(torch.equal(t.flatten(), first) for t in buf[0][:limit]))
                final = registry.read(folder / "manifest.json")["rgsc_buffer"][0]
                if limit == 1:
                    self.assertEqual(final, entry)
                    self.assertEqual(buf[5][0, 3], -1)
                    self.assertFalse(buf[4][0])
                else:
                    expected = .75 * 3 + .25 * suffix(game["steps"])[0]
                    self.assertAlmostEqual(final["regret"], expected)
                    self.assertTrue(buf[4][:2].all())
            # The retained two-ply history must not consume the one-ply
            # exploration budget of a newly started continuation.
            for warm in (0, 1):
                folder = self.root / f"temperature-{warm}"
                result = submit(rt, folder, v, **dict(opts, games=8, max_plies=1,
                                temperature_plies=warm, simulations=1))
                self.assertEqual(result["state"], "done")
                choices = {game["steps"][0]["move"] for game in games(folder)}
                self.assertEqual(len(choices) > 1, bool(warm))

    def test_scratch_pretrained_resume_and_play(self):
        from chessalpha.training import policy
        common = dict(algorithm="gumbel", rounds=1, games=3, threads=1, active=1, starts=[FEN["xiangqi"]],
                      plies=6, simulations=5, epochs=1, batch=16, skip_eval=True, warmup_steps=0,
                      device="cpu", mirror=True, ema_decay=.9)
        base = league.create(self.home, "rounds", **SHAPE, **common, candidate="scratch")
        parent = league.execute(self.home, base)["candidate"]
        for candidate in (parent, "scratch"):
            opts = dict(common, candidate=candidate, rounds=2, rgsc=True, rgsc_probability=1.)
            uid = league.create(self.home, "rounds", **SHAPE, **opts)
            result = league.execute(self.home, uid)
            self.assertEqual(result["state"], "done")
            self.assertGreater(result["rgsc_updates"], 0)
            self.assertEqual(result["rgsc_stats"]["replay"], 3)
            key = result["candidate"]
            info = registry.verify(self.home, key, "policy")
            self.assertEqual(info["training_method"], "rgsc")
            self.assertIn("rgsc", info["validation"]["outputs"])
            self.assertEqual(league.execute(self.home, uid)["candidate"], key)
            row = next(m for m in matches.catalog(self.home) if m["key"] == key)
            self.assertIn("Gumbel + RGSC", row["name"])
            folder = registry.version_dir(self.home, key)
            net = policy.load_weights("xiangqi", folder / "weights.pt")
            self.assertGreater(int(net.rgsc.updates), 0)
            with Runtime(policies={"xiangqi": folder / "model.onnx"}) as rt, rt.game("xiangqi") as game:
                report = run(game, **SEARCH, profile="eval", simulations=8, threads=1)
                self.assertEqual(report["rgsc"], game.policy()["rgsc"])
                self.assertEqual(report["simulations"], 8)
                self.assertEqual(report["b_nodes"] + report["d_nodes"], 0)

    def test_separate_generation_training_and_concurrent_actor(self):
        opts = dict(**SHAPE, candidate="scratch", algorithm="gumbel", rgsc=True, active=2, games=6,
                    threads=4, workers_per_tree=2, starts=[FEN["xiangqi"]], plies=6, simulations=6,
                    batch=32, epochs=1, warmup_steps=0, device="cpu", skip_eval=True)
        uid = league.create(self.home, "generate", rounds=1, **opts)
        generated = league.execute(self.home, uid)
        self.assertGreater(generated["rgsc_stats"]["labeled"], 0)
        learn = league.create(self.home, "policy", replay=uid+"-1", **SHAPE, skip_eval=True,
                              device="cpu", batch=32, epochs=1)
        result = league.execute(self.home, learn)
        self.assertEqual(result["rgsc_rows"], generated["rgsc_stats"]["labeled"])
        key = result["candidate"]
        self.assertEqual(registry.verify(self.home, key, "policy")["algorithm"], "gumbel")
        opts.update(candidate=key, actor_learner=True, rgsc_capacity=3)
        uid = league.create(self.home, "rounds", rounds=2, **opts)
        completed = league.execute(self.home, uid)
        self.assertEqual(completed["state"], "done")
        self.assertTrue(0 < completed["rgsc_stats"]["buffer"] <= 3)
        actor = registry.read(league.job_dir(self.home, uid)/"2/actor.json")
        self.assertEqual(actor["result"]["rgsc_stats"], completed["rgsc_stats"])
