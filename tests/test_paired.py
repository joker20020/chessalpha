import importlib.util
import itertools
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from chessalpha.training import paired


class PairedPlay(unittest.TestCase):
    def test_roles_common_randomness_and_cost(self):
        calls = []
        def play(action, swapped, seed):
            calls.append((action, swapped, seed))
            score = {("A", False): 1., ("B", False): 0.,
                     ("A", True): 0., ("B", True): .5}[action, swapped]
            return score, 3
        result = paired.compare("A", "B", play, repeats=3, seed=5)
        self.assertEqual(result.differences, (.25,) * 3)
        self.assertEqual(result.cost, 36)
        self.assertEqual(result.gain_factor, .0625)
        self.assertEqual(len(set(s for _, _, s in calls)), 6)
        self.assertEqual([x[1:] for x in calls[::2]], [x[1:] for x in calls[1::2]])
        self.assertEqual([x[1] for x in calls[::2]], [False, True] * 3)

    def test_no_credit_for_noise_or_truncation(self):
        self.assertEqual(paired.Comparison((1., -1.), 0).gain_factor, -1.)
        for score in (None, -1., 1.1, float("nan")):
            with self.assertRaises(ValueError):
                paired.compare(0, 1, lambda *args: (score, 1), repeats=2, seed=1)
        for a, b, r in ((0, 0, 2), (0, 1, 1)):
            with self.assertRaises(ValueError):
                paired.compare(a, b, lambda *args: (.5, 1), repeats=r, seed=1)

    def test_unknown_does_not_award_draw(self):
        def play(action, swapped, seed):
            return (1. if action == 0 else None if swapped else 0.), 1
        result = paired.compare(0, 1, play, repeats=2, seed=7, allow_unknown=True)
        self.assertEqual(result.intervals, ((.5, 1.), (.5, 1.)))
        self.assertEqual(result.gap, .5)
        self.assertEqual(result.gain_factor, .25)
        reverse = paired.compare(1, 0, play, repeats=2, seed=7, allow_unknown=True)
        self.assertEqual(reverse.gap, -.5)
        self.assertEqual(reverse.gain_factor, result.gain_factor)
        uncertain = paired.compare(0, 1, lambda *args: (None, 2), repeats=2, seed=0, allow_unknown=True)
        self.assertEqual(uncertain.gap, 0.)
        self.assertEqual(uncertain.intervals[0], (-1., 1.))
        self.assertEqual(uncertain.cost, 16)

    def test_explores_all_legal_alternatives(self):
        rng = random.Random(59)
        moves = ["demo", "other", "new", "unseen"]
        seen = {paired.challenger(moves, "demo", "other", rng, .125) for _ in range(512)}
        self.assertEqual(seen, set(moves[1:]))
        self.assertEqual(paired.challenger(["only"], "only", "only", rng, 1), "only")


@unittest.skipUnless(importlib.util.find_spec("torch"), "training dependencies required")
class PairTargets(unittest.TestCase):
    def test_orientation_legality_and_reference_detachment(self):
        import torch
        p = torch.tensor([[.6, .3, 0., .1]], requires_grad=True)
        y = paired.target(p, [[0, 1]], [-.5])
        torch.testing.assert_close(y, torch.tensor([[.45, .45, 0., .1]]))
        torch.testing.assert_close(y, paired.target(p, [[1, 0]], [.5]))
        torch.testing.assert_close(paired.target(p, [[0, 1]], [-1.], step=.5), y)
        for step in (float("nan"), 0., 1.01):
            with self.assertRaises(ValueError):
                paired.target(p, [[0, 1]], [-1.], step=step)
        self.assertFalse(y.requires_grad)
        for pair, gap in (([1, 1], 0), ([0, 4], .1), ([0, 2], 1), ([0, 1], 2)):
            with self.assertRaises(ValueError):
                paired.target(p, [pair], [gap])

    def test_expected_gain_and_independent_replication(self):
        import torch
        # Enumerate the two independent paired samples, allowing within-pair correlation.
        for prob in (0, .2, .5, .7, 1.):
            prior = torch.tensor([[.15, .5, .35]], dtype=torch.float64)
            actual = estimate = 0.
            for d1, d2 in itertools.product((-1., 1.), repeat=2):
                weight = (prob if d1 == 1 else 1-prob) * (prob if d2 == 1 else 1-prob)
                trial = paired.Comparison((d1, d2), 0)
                y = paired.target(prior, [[0, 1]], [trial.gap])
                self.assertTrue((y >= 0).all())
                self.assertAlmostEqual(y.sum().item(), 1.)
                actual += weight * (y[0, 0].item() - .15) * (2*prob-1)
                estimate += weight * .15 * trial.gain_factor
            self.assertAlmostEqual(actual, .15 * (2*prob-1)**2)
            self.assertAlmostEqual(estimate, actual)


@unittest.skipUnless(all(importlib.util.find_spec(dep) for dep in
                         ("torch", "onnx", "onnxruntime")), "ONNX training dependencies required")
class PretrainedHeads(unittest.TestCase):
    def test_calibration_has_no_gradient_into_pretrained_outputs(self):
        import torch
        from chessalpha.training import policy

        head = policy.ActionWDL()
        logits = torch.tensor([[1., 2., -1.]], requires_grad=True)
        state = torch.tensor([[.3, .4, -.1]], requires_grad=True)
        baseline = head(logits, state)
        torch.testing.assert_close(baseline, state[:, None].expand_as(baseline))
        self.assertEqual(head.adjustment.numel(), 5)
        baseline[0, 0, 0].backward()
        self.assertIsNone(logits.grad)
        self.assertIsNone(state.grad)
        self.assertNotEqual(float(head.adjustment.grad[1]), 0.)
        extra = torch.tensor([[0., 0., 10.]])
        def loss(*tail):
            return policy.loss((logits, state, *tail), torch.ones_like(logits),
                               logits.softmax(1), torch.tensor([0.]), torch.tensor([True]),
                               extra=extra, moves_weight=1.)
        steps = torch.tensor([[.5]])
        torch.testing.assert_close(loss(baseline), loss())
        torch.testing.assert_close(loss(steps, baseline), loss(steps))
        self.assertGreater(loss(steps, baseline).item(), loss().item())

    def test_frozen_continuations_do_not_cache_random_choices(self):
        from chessalpha.bindings import Runtime
        from chessalpha.training import policy
        from research.paired_native import rollouts

        net = policy.PolicyValue("chess", model_channels=16, model_blocks=1).eval()
        path = Path(self.enterContext(TemporaryDirectory()))/"frozen.onnx"
        policy.export(net, path)
        with Runtime(threads=1, batch_size=1, policies={"chess": path}) as rt:
            for controller in ("policy", "ab"):
                cached, plain = [dict(moves=["e2e4", "d2d4"]) for _ in range(2)]
                a, b = [rollouts(rt, "chess", dict(start="startpos"), "w", row, 5, 3,
                                 controller=controller, use_cache=use_cache)
                        for row, use_cache in ((cached, True), (plain, False))]
                self.assertEqual(a.intervals, b.intervals)
                self.assertEqual(cached["outcomes"], plain["outcomes"])
                self.assertGreater(cached["hits"], 0)
                self.assertEqual(cached["nodes"] + cached["cached_nodes"], plain["nodes"])
                if controller == "policy":
                    self.assertEqual(cached["policy_calls"] + cached["hits"], plain["policy_calls"])

    def test_guard_preserves_visits_and_proves_terminal_reply(self):
        import torch
        from chessalpha.bindings import Runtime
        from chessalpha.training import policy

        fen = "2bak4/2r1a4/4b4/2N1n1R2/9/4r1P2/8P/3Rn4/4A4/3CKA3 w - - 9 37"
        with Runtime() as rt, rt.game("xiangqi", start=fen) as g:
            ids = g.policy()["actions"]
        net = policy.PolicyValue("xiangqi", model_channels=16, model_blocks=1)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            bias = net.policy[-1].bias
            bias.fill_(-20.)
            bias[ids["c6d8"]] = 1.
            bias[ids["d0c0"]] = 0.
        path = Path(self.enterContext(TemporaryDirectory()))/"forced.onnx"
        policy.export(net, path)
        options = dict(mode="puct", threads=1, simulations=8, profile="eval")
        guard = dict(final=dict(avoid_immediate_loss=True))
        with Runtime(policies={"xiangqi": path}) as rt, rt.game("xiangqi", start=fen) as g:
            def run(fusion):
                with g.search(**options, fusion=fusion) as job:
                    self.assertTrue(job.wait(10000))
                    return job.poll()
            before, after = run({}), run(guard)
            self.assertEqual(before["bestmove"], "c6d8")
            self.assertEqual(before["visits"], after["visits"])
            self.assertEqual(after["champion"], before["bestmove"])
            self.assertEqual(after["bestmove"], "d0c0")
            self.assertEqual(after["immediate_losses"], [dict(move="c6d8", reply="e2g1")])
            self.assertEqual(after["pv"][0], after["bestmove"])
            with self.assertRaises(ValueError):
                g.search(**dict(options, profile="selfplay"), fusion=guard)
            g.play("c6d8")
            g.play("e2g1")
            self.assertEqual(g.snapshot()["reason"], "checkmate")

    def test_legacy_upgrade_save_reload_native(self):
        import torch
        from chessalpha.bindings import Runtime
        from chessalpha.training import policy

        tmp = Path(self.enterContext(TemporaryDirectory()))
        for variant in ("chess", "xiangqi"):
            xq = variant == "xiangqi"
            net = policy.PolicyValue(variant, model_channels=16, model_blocks=1, wdl=xq,
                                     moves_left=xq, rcas_heads=xq).eval()
            torch.save(net.state_dict(), tmp/"old.pt")
            x = torch.randn(2, *policy.SHAPES[variant][:3])
            old = policy.Deployment(net)(x)
            upgraded = policy.load_weights(variant, tmp/"old.pt").eval()
            upgraded.enable_action_wdl()
            new = policy.Deployment(upgraded)(x)
            for a, b in zip(old, new[:-1], strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertEqual(new[-1].shape, (2, policy.SHAPES[variant][3], 3))
            torch.testing.assert_close(new[-1].sum(-1), torch.ones_like(new[-1][:, :, 0]))
            # Check nonuniform WDL and underpromotion encodings through exported inference.
            with torch.no_grad():
                upgraded.action_wdl.adjustment[1].fill_(.3)
                if not xq:
                    upgraded.policy[-1].weight.zero_()
                    upgraded.policy[-1].bias.zero_()
                    upgraded.policy[-1].bias[4096:].fill_(1.)
            torch.save(upgraded.state_dict(), tmp/"paired.pt")
            net = policy.load_weights(variant, tmp/"paired.pt").eval()
            path = tmp/f"{variant}.onnx"
            self.assertIn("action_wdl", policy.export(net, path)["outputs"])
            start = "startpos" if xq else "7k/P7/8/8/8/8/8/K7 w - - 0 1"
            with Runtime(policies={variant: path}) as rt, rt.game(variant, start=start) as g:
                info = g.policy()
                self.assertEqual(info["action_wdl"].keys(), info["actions"].keys())
                if not xq:
                    self.assertIn("a7a8n", info["action_wdl"])
                    self.assertGreater(info["action_wdl"]["a7a8n"][0], info["action_wdl"]["a1b1"][0])
                with g.search(mode="puct", profile="eval", threads=1, simulations=4) as job:
                    self.assertTrue(job.wait(10000))
                    self.assertIn(job.poll()["bestmove"], info["actions"])
