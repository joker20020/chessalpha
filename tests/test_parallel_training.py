"""Bounded actor-learner pipeline, replay warmup and device placement."""

import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from chessalpha.training import league, registry, settings
from tests.test_selfplay import HAS_TRAIN

SMALL = dict(rounds=3, bootstrap=True, threads=2, active=2, games=2, plies=3,
             simulations=3, skip_eval=True, batch=4, epochs=1, model_channels=8,
             model_blocks=1, policy_channels=2, value_channels=2, value_hidden=8,
             compact_policy=True, wdl=True, moves_left=True, q_ratio=.25,
             updates_per_round=2, train_threads=1, warmup_steps=0, device="cpu",
             actor_learner=True, keep_models=1, keep_model_every=0)


class Devices(unittest.TestCase):
    def test_defaults_and_single_visible_gpu(self):
        from chessalpha.devices import gpu_ids

        cfg = settings.defaults("rounds")
        self.assertFalse(cfg["actor_learner"])
        self.assertEqual((cfg["train_gpus"], cfg["inference_gpus"]), (1, 1))
        self.assertEqual(gpu_ids(0, 2, 1), [0])
        self.assertEqual(gpu_ids(0, 0, 1), [0])
        self.assertEqual(gpu_ids(0, 0, 2), [0, 1])
        self.assertEqual(gpu_ids(1, 1, 2), [1])
        for spec in ((0, 1, 0), (1, 1, 1), (-1, 2, 2), (0, -1, 1)):
            with self.assertRaises(ValueError):
                gpu_ids(*spec)

    def test_adaptive_warmup_keeps_minimum_not_entire_history(self):
        window = league.ReplayWindow(dict(replay_rounds=2, replay_capacity=200000,
                                          warmup_samples=65536, adaptive_warmup=True))
        for i in range(205):
            pool = window.append(str(i), 7500)
        self.assertEqual(pool, 67500)
        self.assertEqual(len(window.paths()), 9)
        window.append("a", 40000)
        self.assertEqual(window.append("b", 40000), 80000)
        self.assertEqual(window.paths(), ["a", "b"])


@unittest.skipUnless(HAS_TRAIN, "training group required")
class Pipeline(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())) / "xiangqi"

    def create(self, **params):
        uid = league.create(self.home, "rounds", **{**SMALL, **params})
        return uid, league.job_dir(self.home, uid)

    def test_overlap_frozen_actor_and_learner_lineage(self):
        uid, job = self.create()
        generating = Event()
        learning = Event()
        generate, fit = league.generate, league.fit

        def actor(home, folder, *args, **kwargs):
            if folder.parent.name == "2":
                generating.set()
                self.assertTrue(learning.wait(10))
            return generate(home, folder, *args, **kwargs)

        def learner(home, folder, *args, **kwargs):
            if folder.name == "1":
                learning.set()
                self.assertTrue(generating.wait(10))
            return fit(home, folder, *args, **kwargs)

        with patch.object(league, "generate", actor), patch.object(league, "fit", learner):
            state = league.execute(self.home, uid)
        self.assertEqual(state["state"], "done")
        for n in (2, 3):
            record = registry.read(job / str(n) / "result.json")
            self.assertEqual(record["selection"]["policy"], f"{uid}-{n-1}")
            self.assertEqual(record["actor_selection"]["policy"], None if n == 2 else uid + "-1")
            manifest = registry.read(job / str(n) / "replay/manifest.json")
            self.assertEqual(record["policy_id"], manifest["meta"]["policy_id"])
        self.assertFalse((job / "4").exists())
        self.assertEqual(league.execute(self.home, uid)["candidate"], uid + "-3")

    def test_resume_reuses_finished_prefetch_and_pinned_model(self):
        uid, job = self.create()
        fit = league.fit
        def interrupt(home, folder, *args, **kwargs):
            if folder.name == "2":
                import time
                for _ in range(200):
                    if (job / "3/replay/manifest.json").exists():
                        break
                    time.sleep(.02)
                self.assertTrue((job / "3/replay/manifest.json").exists())
                raise InterruptedError
            return fit(home, folder, *args, **kwargs)
        with patch.object(league, "fit", interrupt):
            self.assertEqual(league.execute(self.home, uid)["state"], "cancelled")
        before = registry.digest(job / "3/replay/manifest.json")
        self.assertEqual(league.execute(self.home, uid)["state"], "done")
        self.assertEqual(before, registry.digest(job / "3/replay/manifest.json"))
        self.assertEqual(registry.read(job / "3/result.json")["actor_selection"]["policy"], uid + "-1")

    def test_chess_actor_failure_resumes_with_original_policy(self):
        self.home = self.home.with_name("chess")
        uid, job = self.create(selfplay_eval="pure", candidate="scratch")
        generate = league.generate

        def fail(home, folder, *args, **kwargs):
            if folder.parent.name == "3":
                raise RuntimeError("actor failed")
            return generate(home, folder, *args, **kwargs)

        with patch.object(league, "generate", fail), self.assertRaisesRegex(RuntimeError, "actor failed"):
            league.execute(self.home, uid)
        status = registry.read(job / "status.json")
        self.assertEqual(status["state"], "failed")
        self.assertIsNone(status["actor_round"])
        # A cold PUCT start must not race torch initialization on the learner.
        self.assertFalse((job / "2/actor.json").exists())
        self.assertEqual(registry.read(job / "3/actor.json")["selection"]["policy"], uid + "-1")
        self.assertTrue((job / "2/result.json").is_file())
        self.assertEqual(league.execute(self.home, uid)["state"], "done")
        record = registry.read(job / "3/result.json")
        self.assertEqual(record["selection"]["policy"], uid + "-2")
        self.assertEqual(record["actor_selection"]["policy"], uid + "-1")

    def test_single_device_bypasses_data_parallel(self):
        import torch
        from chessalpha.training import optimizer

        model = torch.nn.Linear(2, 1)
        self.assertIs(optimizer.parallel(model, [0]), model)
        self.assertIs(optimizer.parallel(model, []), model)
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(optimizer.placement("auto", 0, 0), (torch.device("cpu"), []))

    def test_timed_arena_has_exclusive_access_to_devices(self):
        uid, job = self.create(skip_eval=False, rounds=2)

        def evaluate(*args):
            self.assertIsNone(registry.read(job / "status.json")["actor_round"])
            return {"eligible": False}

        with patch.object(league.arena, "evaluate", evaluate):
            self.assertEqual(league.execute(self.home, uid)["state"], "done")

    def test_cuda_parallel_and_one_card_fallback(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        uid, job = self.create(device="cuda", inference_gpu=0, train_gpus=2,
                               inference_gpus=2, amp=True, threads=4, active=4,
                               games=4, simulations=8, plies=4, inference_batch=2)
        state = league.execute(self.home, uid)
        ids = list(range(min(2, torch.cuda.device_count())))
        self.assertEqual(state["train_devices"], ids)
        self.assertEqual(state["inference_devices"], ids)
        self.assertEqual(len(state["inference_rows"]), len(ids))
        self.assertTrue(all(state["inference_rows"]))
        self.assertEqual(sum(state["inference_rows"]), 4 * 4 * 9)
        from chessalpha.training.policy import load_weights
        model = load_weights(self.home.name, job / "3/train.pt")
        self.assertTrue(model.wdl)
        self.assertEqual(league.execute(self.home, uid)["candidate"], state["candidate"])
