"""Learned RCAS evidence, off-policy checks and deployment on Xiangqi."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from chessalpha.bindings import Runtime
from chessalpha.training import league, registry, settings
from tests.test_selfplay import HAS_TRAIN, games
from tests.test_px0 import SHAPE
from tests.test_mcts import run


class Correction(unittest.TestCase):
    def test_audit_correction_uses_logged_probability(self):
        self.assertTrue(hasattr(league, "audit_estimates"))
        stats = league.audit_estimates([
            dict(eligible=10, residual=3., prior_sum=1., weight=5., weight2=17., unsupported=1),
            dict(eligible=10, residual=-1., prior_sum=2., weight=1., weight2=1., unsupported=0),
        ])
        self.assertAlmostEqual(stats["estimated_gain"], .25)
        self.assertAlmostEqual(stats["effective_samples"], 2.)
        self.assertEqual(stats["unsupported"], 1)
        self.assertIsNone(league.audit_estimates([])["estimated_gain"])

    def test_guidance_bounds(self):
        self.assertIn("rcas_guidance", settings.ROUTE_KEYS["rcas"])
        with self.assertRaises(ValueError):
            settings.normalize("rounds", dict(algorithm="rcas", rcas_guidance=1.1))


@unittest.skipUnless(HAS_TRAIN, "training dependencies required")
class LearnedRCAS(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())) / "xiangqi"
        self.home.mkdir()

    def test_supervision_mirror_gradients_and_no_fake_negatives(self):
        from chessalpha.training import policy, fit_policy
        import torch
        self.assertTrue(hasattr(policy, "rcas_loss"))
        # proposal, preferred, opponent reply, signed gain, inclusion probability, refuted
        labels = torch.tensor([[1, 3, 94, .3, .05, 1], [2, 2, 94, 0, 0, 0], [-1,-1,-1,0,0,0]])
        mask = torch.zeros(3, 8100, dtype=torch.bool)
        mask[:2, [94, 100]] = True
        selected = torch.tensor([True, False, True])
        mirror, legal = fit_policy.mirror_rcas(labels, mask, selected)
        self.assertEqual(mirror[0, 0], 8 * 90 + 7)
        self.assertTrue(legal[0, int(mirror[0, 2])])
        restored, original = fit_policy.mirror_rcas(mirror, legal, selected)
        self.assertTrue(torch.equal(labels, restored) and torch.equal(mask, original))
        encoded = torch.randn(3, 20, 90, requires_grad=True)
        logits = torch.zeros(3, 8100, requires_grad=True)
        error = policy.rcas_loss(encoded, logits, labels, mask)
        self.assertTrue(torch.isfinite(error))
        error.backward()
        self.assertLess(logits.grad[0, 3], 0)
        self.assertGreater(logits.grad[0, 1], 0)
        self.assertGreater(encoded.grad[0, :4].abs().sum(), 0)
        self.assertGreater(encoded.grad[1, 4:].abs().sum(), 0)
        self.assertEqual(encoded.grad[1, :4].abs().sum(), 0)
        self.assertEqual(encoded.grad[2].abs().sum(), 0)
        self.assertEqual(logits.grad[1:].abs().sum(), 0)

    def test_untrained_gain_is_neutral_and_risk_is_conservative(self):
        import torch
        from chessalpha.training import policy
        net = policy.PolicyValue("xiangqi", **SHAPE, rcas_heads=True).eval()
        factors = net(torch.randn(2, 66, 10, 9))[-1]
        self.assertEqual(factors[:, 2:4].abs().sum().item(), 0)
        self.assertAlmostEqual(torch.sigmoid(factors[0, 0, 0] + factors[0, 1, 1]).item(), .1, places=5)

    def test_learned_gate_and_legal_reply(self):
        import torch
        from chessalpha.training import policy
        self.assertIn("rcas_guidance", settings.FIELDS)
        path = self.home / "model.onnx"
        net = policy.PolicyValue("xiangqi", **SHAPE, rcas_heads=True)
        with torch.no_grad():
            net.rcas_updates.fill_(100)
            net.rcas_reviewed.fill_(4096)
            net.rcas.weight.zero_()
            net.rcas.bias.zero_()
            net.rcas.bias[:4].fill_(4.)
        self.assertIn("rcas", policy.export(net, path)["outputs"])
        key = registry.import_model(self.home, path)
        self.assertIn("rcas", registry.verify(self.home, key, "policy")["outputs"])
        with Runtime(policies={"xiangqi": path}, batch_size=16) as rt, rt.game("xiangqi") as g:
            for _ in range(2):
                def search(weight):
                    return run(g, mode="puct", simulations=4, profile="eval", fusion={"tree": dict(
                        strategy="rcas", rcas_gap=1000, rcas_guidance=weight)})
                classic, learned = search(0.), search(1.)
                self.assertFalse(classic["rcas"]["deep"])
                d = learned["rcas"]
                self.assertTrue(d["deep"])
                self.assertGreater(d["risk"], .95)
                self.assertGreater(d["predicted_gain"], .95)
                self.assertGreater(d["gain_per_request"], 0)
                self.assertEqual(learned["simulations"], 4)
                g.play(d["proposal"])
                self.assertIn(d["predicted_reply"], g.snapshot()["legal_moves"])

    def test_upgrade_old_weights_train_and_reload(self):
        from chessalpha.training import policy
        self.assertIn("rcas_aux_weight", settings.FIELDS)
        opts = dict(rounds=1, games=1, plies=8, simulations=4, batch=4, warmup_steps=0,
                    mirror=True, skip_eval=True, device="cpu", ema_decay=.95, epochs=1)
        old = league.create(self.home, "rounds", **SHAPE, **opts, candidate="scratch", algorithm="athenan_plus")
        base = league.execute(self.home, old)["candidate"]
        uid = league.create(self.home, "rounds", **dict(opts, rounds=2), candidate=base, algorithm="rcas",
                            rcas_gap=1000, rcas_audit=1., rcas_aux_weight=.5)
        result = league.execute(self.home, uid)
        self.assertEqual(result["state"], "done", result)
        self.assertIn("estimated_gain", result["rcas"])
        self.assertGreater(result["rcas"]["effective_samples"], 0)
        replay = league.job_dir(self.home, uid) / "2/replay"
        step = next(games(replay))["steps"][0]["rcas"]
        self.assertIn("predicted_reply", step)
        self.assertIn("deep_gain", step)
        net = policy.load_weights("xiangqi", registry.version_dir(self.home, result["candidate"]) / "weights.pt")
        self.assertGreater(net.rcas_updates.item(), 0)
        self.assertGreater(net.rcas_reviewed.item(), 0)
        self.assertLessEqual(step["guidance"], 8 / 4096)
        self.assertEqual(league.execute(self.home, uid)["candidate"], result["candidate"])

    def test_pretrain_from_records_only_learns_observed_replies(self):
        import torch
        from chessalpha.training import corpus, fit_policy, policy
        from tests.test_corpus import XQ
        self.assertIn("rcas_heads", settings.FIELDS)
        data = self.home / "train.pgn"
        data.write_text(XQ, encoding="utf8")
        key = corpus.ingest(self.home, data)["id"]
        buf = fit_policy.buffers("xiangqi", 4, extra=True, rcas=True)
        with Runtime() as rt, rt.policy_dataset([corpus.locate(self.home, key)], "xiangqi") as dataset:
            self.assertEqual(dataset.read_into(*buf), 4)
        labels, mask = buf[-2:]
        self.assertEqual((labels[:, 2] >= 0).sum(), 3)
        self.assertEqual(labels[:, 4].sum(), 0)
        self.assertTrue(torch.all(mask[labels[:,2] >= 0].sum(1) > 0))
        uid = league.create(self.home, "policy", dataset=key, rcas_heads=True, **SHAPE, epochs=1,
                            warmup_steps=0, batch=4, mirror=True, skip_eval=True, device="cpu")
        job = league.execute(self.home, uid)
        self.assertEqual(job["state"], "done", job)
        folder = registry.version_dir(self.home, job["candidate"])
        net = policy.load_weights("xiangqi", folder / "weights.pt")
        self.assertEqual(net.rcas_updates.item(), 0)
        self.assertEqual(job["rcas_reply_rows"], 3)
        with Runtime(policies={"xiangqi": folder / "model.onnx"}) as rt, rt.game("xiangqi") as g:
            info = run(g, mode="puct", simulations=4, fusion={"tree":{"strategy":"rcas"}})["rcas"]
            self.assertIn("predicted_reply", info)
            self.assertEqual(info["guidance"], 0)

    def test_resume_preserves_mirrored_targets_ema_and_readiness(self):
        import torch
        from chessalpha.training import fit_policy
        uid = league.create(self.home, "generate", algorithm="rcas", candidate="scratch",
                            rcas_gap=0, games=1, plies=8, simulations=3, threads=1,
                            device="cpu", **SHAPE)
        self.assertEqual(league.execute(self.home, uid)["state"], "done")
        replay = league.job_dir(self.home, uid) / "1/replay"
        opts = dict(architecture=dict(SHAPE, rcas_heads=True), device="cpu", threads=1,
                    mirror=True, batch=4, ema_decay=.95, updates_per_round=4)
        def train(name, **kwargs):
            return fit_policy.train([replay], "xiangqi", self.home / name, **opts, **kwargs)
        full, expected = train("full.pt")
        steps = []
        with self.assertRaises(InterruptedError):
            train("part.pt", progress=lambda **m: steps.append(m["steps"]), stop=lambda: len(steps)==2)
        resumed, actual = train("part.pt")
        self.assertEqual(expected, actual)
        self.assertGreater(actual["rcas_updates"], 0)
        for key, value in full.state_dict().items():
            self.assertTrue(torch.equal(value, resumed.state_dict()[key]), key)

    def test_cuda_mixed_root_and_leaf_batches(self):
        import torch
        from importlib.util import find_spec
        capi = Path(find_spec("onnxruntime").origin).parent / "capi"
        if not torch.cuda.is_available() or not list(capi.glob("*providers_cuda.*")):
            self.skipTest("CUDA and onnxruntime-gpu required")
        uid = league.create(self.home, "rounds", **SHAPE, algorithm="rcas", candidate="scratch",
                            rcas_gap=0, games=2, rounds=2, threads=4, active=2, workers_per_tree=2,
                            simulations=4, plies=6, inference_batch=32, inference_gpu=0,
                            batch=8, epochs=1, warmup_steps=0, skip_eval=True, device="cuda", mirror=True)
        result = league.execute(self.home, uid)
        self.assertEqual(result["state"], "done", result)
        self.assertGreater(result["rcas_reviewed_rows"], 0)
        replay = league.job_dir(self.home, uid) / "2/replay"
        for game in games(replay):
            first = game["steps"][0]["rcas"]
            self.assertGreater(first["guidance"], 0)
            self.assertIn("predicted_reply", first)
            self.assertTrue(first["deep"])
