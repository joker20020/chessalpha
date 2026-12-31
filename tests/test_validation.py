"""Dataset scoring must use the same unseen positions and real searches."""

import tempfile
import time
import unittest
from pathlib import Path

from chessalpha.app.studio import Studio
from chessalpha.training import corpus, data, registry, settings, validation
from tests.test_corpus import MATE, XQ, TRAIN


class Validation(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.studio = Studio(self.root / "board.db")
        self.addCleanup(self.studio.close)
        self.home = self.studio.trainer.root / "chess"
        self.path = self.root / "test.pgn"
        self.path.write_text(MATE, encoding="utf8")
        self.key = corpus.ingest(self.home, self.path)["id"]

    def config(self, **overrides):
        return dict(dict(variant="chess", dataset=self.key, limit=20, seed=42,
                         threads=2, time_ms=0, scope="sample",
                         players=[dict(algorithm=a, budget=5) for a in settings.ALGORITHMS]), **overrides)

    def call(self, verb, **kwargs):
        return self.studio.dispatch("validation." + verb, {"variant": "chess", **kwargs})

    def finish(self, **params):
        self.call("start", **self.config(**params))
        for _ in range(1000):
            status = self.call("status", variant=params.get("variant", "chess"))
            if status["state"] not in ("running", "stopping"):
                return status
            time.sleep(.02)
        self.fail("validation did not finish")

    def test_all_routes_history_same_samples_and_no_side_effects(self):
        original = self.studio.dispatch("snapshot", {})["fen"]
        a = self.finish()
        self.assertEqual(a["state"], "done", a)
        self.assertEqual(a["completed"], 4)
        self.assertEqual([r["algorithm"] for r in a["results"]], list(settings.ALGORITHMS))
        for row in a["results"]:
            self.assertEqual((row["positions"], row["moves"], row["known"]), (4, 4, 4))
            self.assertIsNone(row["teacher_mae"])
            self.assertTrue(0 <= row["agreement"] <= 1)
            self.assertTrue(0 <= row["result_rmse"] <= 2)
        b = self.finish(players=[dict(algorithm="ab", budget=2)])
        self.assertEqual(a["sample_id"], b["sample_id"])
        self.assertEqual(self.call("history")[0]["sample_id"], a["sample_id"])
        self.assertEqual(self.call("history", variant="xiangqi"), [])
        self.assertEqual(self.studio.dispatch("snapshot", {})["fen"], original)
        self.assertFalse((self.home / "current.json").exists())

    def test_shard_never_includes_train_or_filtered_rows(self):
        self.path.write_text(MATE + '\n[Result "1-0"]\n1.e4 e5 2.Nf3 Nc6 1-0\n', encoding="utf8")
        src = corpus.locate(self.home, corpus.ingest(self.home, self.path)["id"])
        key = "a" * 32
        output = self.home / "datasets" / key / "samples.cashard"
        header = data.prepare(src / "games.jsonl", output, "chess", depth=1, valid=.5)
        corpus.publish_shard(self.home, key, "test", header)
        self.assertLess(header["rows"]["valid"], 4)
        result = self.finish(dataset=key, scope="valid", players=[dict(algorithm="ab", budget=1)])
        self.assertEqual(result["state"], "done", result)
        row = result["results"][0]
        self.assertEqual(row["positions"], header["rows"]["valid"])
        self.assertAlmostEqual(row["teacher_mae"], 0., places=6)
        self.assertEqual(result["teacher_depth"], 1)

    def test_history_removal_is_confirmed_scoped_and_clears_cached_report(self):
        other = self.home.parent / "xiangqi" / "validations.json"
        registry.write(other, [{"created": 3}])
        legacy = {"created": 2, "state": "done"}
        registry.write(self.home / "validations.json", [legacy])
        old = self.call("history")[0]["id"]
        self.finish()
        latest, previous = self.call("history")
        self.assertEqual(previous["id"], old)
        ids = [latest["id"], old]
        for verb, args in [
            ("delete", dict(id=old)), ("clear", dict(ids=ids)),
            ("delete", dict(id="missing", confirm=True)),
            ("clear", dict(ids=[old], confirm=True)),
        ]:
            with self.assertRaises(ValueError):
                self.call(verb, **args)
        self.assertEqual(self.call("history"), [latest, previous])
        self.call("delete", id=old, confirm=True)
        self.assertEqual(self.call("history"), [latest])
        self.assertEqual(self.call("status")["state"], "done")
        self.call("delete", id=latest["id"], confirm=True)
        self.assertEqual(self.call("history"), [])
        self.assertEqual(self.call("status"), {"state": "idle"})
        self.finish()
        self.finish()
        self.call("clear", ids=[r["id"] for r in self.call("history")], confirm=True)
        self.assertEqual(self.call("history"), [])
        self.assertEqual(self.call("status"), {"state": "idle"})
        self.assertEqual(registry.read(other), [{"created": 3}])
        self.assertTrue((corpus.locate(self.home, self.key) / "summary.json").exists())

    def test_missing_labels_unknown_outcome_and_bad_options(self):
        for args in ({"inference_gpu": -2}, {"limit": -1}, {"players": []}, {"dataset": "../bad"},
                     {"players": [dict(algorithm="other", budget=4)]},
                     {"players": [dict(algorithm="ab", budget=2, model="missing")]}):
            with self.assertRaises(ValueError):
                self.call("start", **self.config(**args))
        self.path.write_text(XQ.replace("1/2-1/2", "*"), encoding="utf8")
        key = corpus.ingest(self.home.parent / "xiangqi", self.path)["id"]
        result = self.finish(variant="xiangqi", dataset=key, limit=2)
        self.assertEqual(result["state"], "done", result)
        rcas = next(r for r in result["results"] if r["algorithm"] == "rcas")
        self.assertEqual(rcas["rcas"]["deep"], 0)
        self.assertEqual(rcas["rcas"]["incomplete"], 0)
        for row in result["results"]:
            self.assertEqual(row["moves"], 2)
            self.assertIsNone(row["result_rmse"])

    def test_side_to_move_and_final_value_only_position(self):
        metrics = validation.Metrics(dict(algorithm="puct"), "chess")
        report = dict(model_id="test", wall_ms=2, root_q=1., bestmove="e7e5")
        metrics.add(validation.Position(dict(moves=[], result="0-1"), 0, "id"), report, True)
        metrics.add(validation.Position(dict(moves=["e7e5"], result="*"), 0, "id"), report, True)
        row = metrics.summary()
        self.assertEqual(row["result_rmse"], 0)
        self.assertEqual((row["moves"], row["hits"], row["known"]), (1, 1, 1))

    def test_invalid_split_does_not_fall_back_to_training(self):
        key = "b" * 32
        output = self.home / "datasets" / key / "samples.cashard"
        src = corpus.locate(self.home, self.key)
        header = data.prepare(src / "games.jsonl", output, "chess", depth=0, valid=0)
        corpus.publish_shard(self.home, key, "no split", header)
        result = self.finish(dataset=key, scope="valid")
        self.assertEqual(result["state"], "failed")
        self.assertIn("没有可用的验证局面", result["error"])
        self.assertFalse(self.call("history"))
        self.assertEqual(self.finish(dataset=key, scope="sample")["state"], "done")

    def test_incomplete_search_excludes_position_for_every_route(self):
        from unittest.mock import patch
        original = validation.search
        first = True

        def miss_once(*args):
            nonlocal first
            if first:
                first = False
                return None
            return original(*args)

        with patch.object(validation, "search", miss_once):
            result = self.finish()
        self.assertEqual(result["excluded"], 1)
        self.assertEqual([r["positions"] for r in result["results"]], [3]*len(settings.ALGORITHMS))

    def test_stop_and_no_overlapping_jobs(self):
        cfg = self.config(players=[dict(algorithm="puct", budget=1000000)])
        self.call("start", **cfg)
        with self.assertRaisesRegex(ValueError, "正在验证"):
            self.call("clear", ids=[], confirm=True)
        with self.assertRaises(ValueError):
            self.call("start", **cfg)
        self.call("stop")
        for _ in range(200):
            if self.call("status")["state"] == "stopped":
                break
            time.sleep(.01)
        self.assertEqual(self.call("status")["state"], "stopped")
        self.assertFalse(self.call("history"))

    @unittest.skipUnless(TRAIN, "training dependencies required")
    def test_gpu_worker(self):
        import torch
        from chessalpha.training import policy
        from tests.test_px0 import SHAPE

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        path = self.root / "tiny.onnx"
        policy.export(policy.PolicyValue("chess", **SHAPE), path)
        key = registry.import_model(self.home, path)
        result = self.finish(limit=2, inference_gpu=0,
                             players=[dict(algorithm="athenan_plus", budget=6, model=key)])
        self.assertEqual(result["state"], "done", result)
        self.assertEqual(result["config"]["inference_gpu"], 0)
        self.assertGreater(result["results"][0]["mean_requests"], 0)
        self.assertEqual(len(self.call("history")), 1)

    @unittest.skipUnless(TRAIN, "training dependencies required")
    def test_frozen_network_real_onnx(self):
        from chessalpha.training import policy
        from tests.test_px0 import SHAPE

        path = self.root / "small.onnx"
        policy.export(policy.PolicyValue("chess", **SHAPE), path)
        key = registry.import_model(self.home, path)
        with self.assertRaisesRegex(ValueError, "策略直出"):
            self.call("start", **self.config(players=[dict(algorithm="direct")]))
        result = self.finish(limit=2, players=[
            dict(algorithm=a, budget=4, model=key) for a in settings.ALGORITHMS
        ] + [dict(algorithm="direct", model=key)])
        self.assertEqual(result["state"], "done", result)
        self.assertEqual(result["results"][-1]["mean_requests"], 1)
        self.assertEqual(result["results"][-1]["positions"], 2)
        self.assertEqual(len({r["model_id"] for r in result["results"]}), 1)
        for r in result["results"]:
            self.assertGreater(r["mean_requests"], 0)
