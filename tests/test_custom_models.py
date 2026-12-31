"""Model files cross the same upload, registry and engine boundaries as the desktop."""

import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_without_trainer_only_inference_files_can_be_uploaded(self):
        self.studio.trainer.installed = True
        with patch.object(league, "ROOT", self.root):
            self.assertEqual(self.call("status")["component"], "missing")
            for name in ("games.pgn", "data.cashard", "fake.onnx.json"):
                with self.assertRaisesRegex(ValueError, "训练组件"):
                    self.call("begin", name=name, size=7)
            with self.assertRaises(ModelError):
                self.upload("broken.onnx", b"invalid")
            self.assertIsNone(self.studio.trainer.upload)
            self.assertEqual(self.call("status")["versions"], [])

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_inference_export_and_reimport_without_trainer(self):
        from chessalpha.training import nnue

        model = self.root / "original.nnue"
        shape = dict(nnue_width=96, nnue_hidden=24, nnue_hidden2=12)
        identity = nnue.export(nnue.NNUE("xiangqi", **shape), model)["model_id"]
        key = self.upload(model.name, model.read_bytes())
        self.studio.trainer.installed = True
        with patch.object(league, "ROOT", self.root):
            result = self.call("export", key=key, path=str(self.root / "ignored"))
            output = Path(result["path"])
            self.assertEqual(output.parent, self.root / "exports/xiangqi")
            self.assertEqual(output.suffix, ".nnue")
            self.assertEqual(registry.digest(output), registry.digest(model))
            self.assertEqual(self.call("export", key=key), result)
            self.assertFalse((self.root / "ignored").exists())
            new = self.upload(output.name, output.read_bytes())
            self.assertEqual(registry.verify(self.home, new, "nnue")["architecture"], shape)
            self.assertEqual(self.call("status")["selected"], registry.EMPTY)
            self.call("select", key=new)
            self.studio.dispatch("new", {"version": self.studio.version, "variant": "xiangqi"})
            self.assertEqual(self.studio.game.evaluate()["model_id"], identity)
            self.call("manage", category="model", key=key, op="trash")
            with self.assertRaisesRegex(ValueError, "恢复"):
                self.call("export", key=key)
            with self.assertRaises(ValueError):
                self.call("export", key="../../")
            (registry.version_dir(self.home, new) / "model.nnue").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "校验"):
                self.call("export", key=new)
            self.assertEqual(list(output.parent.iterdir()), [output])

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
        self.assertEqual(self.call("unselect", key=key)["selected"], registry.EMPTY)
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
    def test_upgrade_legacy_onnx_and_switch_locally(self):
        import torch
        from chessalpha.training import policy

        key = "a" * 32 + "-1"
        folder = registry.version_dir(self.home, key)
        folder.mkdir(parents=True)
        net = policy.PolicyValue("xiangqi", model_channels=8, model_blocks=1, wdl=True, moves_left=True)
        torch.save(net.state_dict(), folder / "weights.pt")
        old = policy.export(net, folder / "model.onnx", include_moves_left=False)
        registry.write(folder / "version.json", dict(
            key=key, variant="xiangqi", kind="policy", architecture=net.architecture,
            created=1, metrics={}, id=old["policy_id"], validation={"max_error": 0},
            sha256={name: registry.digest(folder / name) for name in registry.FILES["policy"]},
        ))
        original = Path(self.call("export", key=key)["path"])
        upgraded = Path(self.call("export", key=key, include_moves_left=True)["path"])
        self.assertNotEqual(original, upgraded)
        self.assertEqual(registry.digest(original), registry.verify(self.home, key, "policy")["sha256"]["model.onnx"])
        new = self.upload(upgraded.name, upgraded.read_bytes())
        def act(action, **params):
            return self.studio.dispatch(action, {"version": self.studio.version, **params})
        before = act("play", move="h2e2")
        config = dict(before["config"], mode="puct", simulations=12, threads=1,
                      moves_left_bonus=0., draw_bias=-.1)
        switched = act("configure", config=config, policy=new)
        self.assertEqual(switched["fen"], before["fen"])
        self.assertEqual(switched["versions"]["xiangqi"]["policy"], new)
        act("search", config=config, apply=False)
        for thread in list(self.studio.watchers):
            thread.join(6)
        report = act("snapshot")["analysis"]
        self.assertIn("moves_left", report["searched"])
        self.assertEqual(report["plan"]["fusion"]["tree"]["moves_left_bonus"], 0)
        self.assertEqual(report["plan"]["fusion"]["tree"]["draw_bias"], -.1)
        with self.assertRaises(ValueError):
            act("configure", config=config, nnue="invalid", policy=key)
        self.assertIn("moves_left", self.studio.game.policy())
        self.assertIsNone(act("configure", config=config, policy=key)["analysis"])
        self.assertNotIn("moves_left", self.studio.game.policy())
        self.assertEqual(registry.current(self.home)["selected"], registry.EMPTY)

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_live_nnue_switch_preserves_history_and_uses_optimized_ab(self):
        from chessalpha.training import nnue

        def act(action, **params):
            return self.studio.dispatch(action, {"version": self.studio.version, **params})

        for variant, move in (("xiangqi", "h2e2"), ("chess", "e2e4")):
            model = self.root / (variant + ".nnue")
            identity = nnue.export(nnue.NNUE(variant), model)["model_id"]
            home = self.home.parent / variant
            key = registry.import_model(home, model)
            act("new", variant=variant)
            before = act("play", move=move)
            cfg = {**before["config"], "mode": "ab", "depth": 3, "time_ms": 3000}
            after = act("configure", config=cfg, nnue=key)
            self.assertEqual(after["model_id"], identity)
            for field in ("fen", "tree", "cursor", "hash", "last_move"):
                self.assertEqual(before[field], after[field])
            self.assertEqual(registry.current(home)["selected"], registry.EMPTY)
            with self.assertRaises(ValueError):
                act("configure", config={**cfg, "depth": 5}, nnue="../bad")
            self.assertEqual(act("snapshot")["config"], cfg)
            act("search", config=cfg, apply=True)
            for thread in list(self.studio.watchers):
                thread.join(6)
            self.assertEqual(act("snapshot")["ply"], 2)
            restored = act("undo")
            self.assertEqual(restored["analysis"]["model_id"], identity)
            self.assertGreater(restored["analysis"]["qnodes"], 0)
            self.assertTrue(restored["analysis"]["config"]["lmr"])
            self.assertEqual(act("configure", config=cfg, nnue="classical")["model_id"], "classical-v1")
            self.assertEqual(act("snapshot")["fen"], before["fen"])

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_purging_loaded_model_keeps_game_until_next_start(self):
        from chessalpha.training.nnue import NNUE, export

        path = self.root / "model.nnue"
        expected = export(NNUE("xiangqi"), path)["model_id"]
        key = self.upload(path.name, path.read_bytes())
        self.call("select", key=key)
        self.studio.dispatch("new", {"version": self.studio.version, "variant": "xiangqi"})
        self.call("manage", category="model", key=key, op="trash", confirm=True, release=True)
        self.call("manage", category="model", key=key, op="purge", confirm=True)
        self.assertEqual(self.studio.game.evaluate()["model_id"], expected)
        self.studio.dispatch("new", {"version": self.studio.version, "variant": "chess"})
        self.assertIsNone(self.studio.versions["xiangqi"]["nnue"])
        self.studio.dispatch("new", {"version": self.studio.version, "variant": "xiangqi"})
        self.assertNotEqual(self.studio.game.evaluate()["model_id"], expected)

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
        output = Path(self.call("export", key=key)["path"])
        self.assertEqual(output.suffix, ".onnx")
        self.assertEqual(list(output.parent.iterdir()), [output])
        self.assertEqual(registry.digest(output), info["sha256"]["model.onnx"])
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
        self.assertEqual(settings.normalize("policy", {"model_blocks": 100})["model_blocks"], 100)
        for options in ({"model_channels": 0}, {"model_blocks": -1},
                        {"policy_channels": 0}, {"value_hidden": True}):
            with self.assertRaises(ValueError):
                settings.normalize("policy", options)
