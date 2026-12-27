"""Model files cross the same upload, registry and engine boundaries as the desktop."""

import base64
import tempfile
import unittest
from pathlib import Path

from chessalpha.app.studio import Studio
from chessalpha.bindings import ModelError
from chessalpha.training import league, registry, settings
from tests.test_selfplay import HAS_TRAIN


class CustomModels(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.studio = Studio(self.root / "games.sqlite3")
        self.addCleanup(self.studio.close)
        self.home = self.root / "training/xiangqi"

    def call(self, action, **params):
        return self.studio.dispatch("training." + action, {"variant": "xiangqi", **params})

    def upload(self, name, payload):
        token = self.call("begin", name=name, size=len(payload))["token"]
        for offset in range(0, len(payload), 131072):
            chunk = base64.b64encode(payload[offset : offset + 131072]).decode()
            self.call("chunk", token=token, offset=offset, data=chunk)
        return self.call("finish", token=token)["key"]

    def test_bad_import_leaves_catalog_and_selection_untouched(self):
        for name in ("broken.onnx", "broken.nnue"):
            with self.subTest(name=name), self.assertRaises(ModelError):
                self.upload(name, b"invalid")
            self.assertIsNone(self.studio.trainer.upload)
        for name in ("../model.onnx", "weights.pt", "network.py"):
            with self.assertRaises(ValueError):
                self.call("begin", name=name, size=20)
        self.assertFalse(self.call("status")["versions"])
        self.assertEqual(self.call("status")["selected"], registry.EMPTY)

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_external_network_can_play_and_generate_but_has_no_optimizer_weights(self):
        import torch
        from chessalpha.training.policy import export

        class Custom(torch.nn.Module):
            variant = "xiangqi"

            def forward(self, planes):
                v = planes.mean(dim=(1, 2, 3)).unsqueeze(1)
                return v.expand(-1, 8100), v.tanh()

        path = self.root / "example.onnx"
        expected = export(Custom(), path)["policy_id"]
        key = self.upload("自定义.ONNX", path.read_bytes())
        path.unlink()
        self.call("select", key=key)
        self.assertNotEqual(self.studio.game.policy().get("policy_id"), expected)
        self.studio.dispatch("new", {"version": self.studio.version, "variant": "xiangqi"})
        self.assertEqual(self.studio.game.policy()["policy_id"], expected)
        uid = league.create(self.home, "generate", games=1, plies=2, simulations=3)
        self.assertEqual(league.execute(self.home, uid)["policy_id"], expected)
        with self.assertRaisesRegex(ValueError, "ONNX"):
            league.create(self.home, "rounds")
        fresh = league.create(
            self.home, "rounds", fresh_policy=True, model_channels=8, model_blocks=1,
            policy_channels=1, rounds=1, games=1, plies=3, simulations=2,
            eval_plies=2, eval_simulations=2, updates_per_round=1, device="cpu",
        )
        student = league.execute(self.home, fresh)["candidate"]
        self.assertIsNone(registry.verify(self.home, student, "policy")["parent"]["policy"])
        # Without candidate following, round two would try to resume the external baseline.
        with self.assertRaisesRegex(ValueError, "ONNX"):
            league.create(self.home, "rounds", candidate=student, follow_candidate=False)
        self.assertEqual(self.call("rollback")["selected"], registry.EMPTY)
        (registry.version_dir(self.home, key) / "model.onnx").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.call("select", key=key)

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_nnue_import_checks_variant(self):
        from chessalpha.training.nnue import NNUE, export

        path = self.root / "model.nnue"
        export(NNUE("chess"), path)
        with self.assertRaises(ModelError):
            self.upload(path.name, path.read_bytes())
        expected = export(NNUE("xiangqi"), path)["model_id"]
        key = self.upload(path.name, path.read_bytes())
        self.call("select", key=key)
        self.studio.dispatch("new", {"version": self.studio.version, "variant": "xiangqi"})
        self.assertEqual(self.studio.game.evaluate()["model_id"], expected)

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_custom_shape_survives_rounds_and_weight_reload(self):
        import torch
        from chessalpha.training import policy

        shape = dict(model_channels=16, model_blocks=2, policy_channels=2,
                     value_channels=4, value_hidden=32)
        uid = league.create(
            self.home, "rounds", **shape, bootstrap=True, rounds=2, games=2, plies=4,
            simulations=3, eval_plies=2, eval_simulations=3, updates_per_round=2,
            batch=4, device="cpu", fresh_policy=True,
        )
        result = league.execute(self.home, uid)
        self.assertEqual(result["state"], "done")
        key = result["candidate"]
        info = registry.verify(self.home, key, "policy")
        self.assertEqual(info["architecture"], shape)
        self.assertEqual(info["parent"]["policy"], uid + "-1")
        path = registry.version_dir(self.home, key) / "weights.pt"
        net = policy.load_weights("xiangqi", path)
        self.assertEqual(net.body[0][0].out_channels, 16)
        self.assertEqual(len(net.body), 4)
        self.assertEqual(net.policy[-1].in_features, 180)
        self.assertEqual(tuple(net.value[3].weight.shape), (32, 360))
        self.assertLess(policy.export(net, self.root / "again.onnx")["max_error"], 1e-4)
        ckpt = league.job_dir(self.home, uid) / "2/train.pt"
        resumed = policy.load_weights("xiangqi", ckpt)
        torch.testing.assert_close(net.policy[-1].weight, resumed.policy[-1].weight)
        with self.assertRaises(ValueError):
            league.create(self.home, "rounds", candidate=key, model_channels=32)
        next_uid = league.create(self.home, "rounds", candidate=key)
        cfg = registry.read(league.job_dir(self.home, next_uid) / "config.json")
        self.assertEqual(cfg["model_channels"], 16)

    def test_shape_validation(self):
        self.assertEqual(settings.normalize("policy", {})["model_channels"], 64)
        for options in ({"model_channels": 0}, {"model_blocks": 100},
                        {"policy_channels": 0}, {"value_hidden": True}):
            with self.assertRaises(ValueError):
                settings.normalize("policy", options)
