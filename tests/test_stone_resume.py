import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chessalpha.app import checkpoints
from chessalpha.training import jgdb, league, registry
from tests import test_jgdb
from tests.test_selfplay import HAS_TRAIN


@unittest.skipUnless(HAS_TRAIN, "requires training dependencies")
class StoneResumeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = dict(device="cpu", train_threads=1, model_channels=8, model_blocks=1,
                           batch=8, save_every=3, keep_checkpoints=2)

    def execute(self, home, uid, pause=None):
        folder = league.job_dir(home, uid)
        (folder/"stop").unlink(missing_ok=True)
        events = []

        def publish(path, data):
            registry.write(path, data)
            if path == folder/"status.json" and data["state"] == "running":
                events.append(data.copy())
                if pause and pause(data):
                    (folder/"stop").touch()

        with patch.object(league, "write", publish):
            status = league.execute(home, uid)
        self.assertEqual(status["state"], "cancelled" if pause else "done")
        return events

    def compare(self, home, uid, uninterrupted):
        import torch

        def latest(key):
            return torch.load(league.job_dir(home, key)/"1/train.pt", weights_only=True,
                              map_location="cpu")

        resumed, expected = latest(uid), latest(uninterrupted)
        for key in ("model", "optimizer", "rng", "regret_pool", "steps", "seen"):
            torch.testing.assert_close(resumed[key], expected[key], atol=0, rtol=0)
        self.assertEqual(resumed["metrics"]["results"], expected["metrics"]["results"])
        self.assertEqual(resumed["metrics"]["loss"], expected["metrics"]["loss"])
        self.assertEqual(registry.verify(home, uid+"-1", "policy")["id"],
                         registry.verify(home, uninterrupted+"-1", "policy")["id"])

    def test_go_pretrain_resume_inside_shuffled_group(self):
        from chessalpha.training import policy

        home = test_jgdb.GoCorpusTests.build(self)
        cfg = dict(self.config, dataset=jgdb.KEY, epochs=1)
        uid = league.create(home, "policy", **cfg)
        events = self.execute(home, uid, lambda s: s.get("steps", 0) >= 4)
        self.assertEqual(events[-1]["seen"], 32)
        path = league.job_dir(home, uid)/"1/train.pt"
        self.assertTrue(path.is_file())
        policy.load_weights("go", path)
        self.assertEqual(len(checkpoints.catalog(home)), 2)
        resumed = self.execute(home, uid)
        self.assertEqual(next(s["seen"] for s in resumed if s["phase"] == "train"), 32)
        self.assertEqual(len(checkpoints.catalog(home)), 2)
        baseline = league.create(home, "policy", **cfg)
        league.execute(home, baseline)
        self.compare(home, uid, baseline)

    def test_resume_generation_and_training_without_reset(self):
        for variant, kind, options in [
            ("gomoku", "trajectory", {}),
            ("go", "rounds", dict(algorithm="puct", simulations=2)),
            ("gomoku", "rounds", dict(algorithm="gumbel", simulations=3, rgsc=True,
                                      rgsc_probability=1.)),
        ]:
            with self.subTest(variant=variant, kind=kind):
                home = self.root/variant
                cfg = dict(self.config, games=2, rounds=1, plies=1024, **options)
                uid = league.create(home, kind, **cfg)
                generated = self.execute(home, uid, lambda s: s.get("requests", 0) >= 16)
                requests = generated[-1]["requests"]
                self.assertTrue(checkpoints.catalog(home))
                trained = self.execute(home, uid, lambda s: s.get("steps", 0) >= 1)
                self.assertGreaterEqual(next(s["requests"] for s in trained if s["phase"] != "init"),
                                        requests)
                self.assertEqual(trained[-1]["steps"], 1)
                resumed = self.execute(home, uid)
                self.assertFalse(any(s["phase"] == "generate" for s in resumed))
                self.assertEqual(next(s["seen"] for s in resumed if s["phase"] == "train"), 8)
                baseline = league.create(home, kind, **cfg)
                league.execute(home, baseline)
                self.compare(home, uid, baseline)

    def test_desktop_reuses_checkpoint_options_and_can_pause_export(self):
        from chessalpha.app import library, training

        trainer = training.Trainer(self.root/"game.db")
        for variant in ("go", "gomoku"):
            params = trainer.dispatch("parameters", dict(variant=variant))
            for key in ("save_every", "save_epochs", "keep_checkpoints"):
                self.assertIn(key, params["trajectory_fields"])
        home = trainer.root/"gomoku"
        uid = league.create(home, "trajectory", **dict(self.config, rounds=1, games=2,
                            save_every=0, save_epochs=0, keep_checkpoints=1))
        self.execute(home, uid, lambda s: s["phase"] == "export")
        options = library.detail(home, "job", uid)["options"]
        self.assertEqual([options[k] for k in ("save_every", "save_epochs", "keep_checkpoints")], [0, 0, 1])
        self.assertEqual(len(checkpoints.catalog(home)), 1)
        events = self.execute(home, uid)
        self.assertFalse(any(s["phase"] in ("train", "generate") for s in events))

    def test_legacy_round_then_new_checkpoint(self):
        import torch

        home = self.root/"gomoku"
        cfg = dict(self.config, rounds=2, games=2, simulations=2, algorithm="gumbel",
                   rgsc=True, save_every=0, keep_checkpoints=1)
        uid = league.create(home, "rounds", **cfg)
        folder = league.job_dir(home, uid)
        self.execute(home, uid, lambda s: s.get("round") == 1 and s.get("games") == 2
                     and s.get("seen") == s.get("rows") and s.get("steps", 0) > 0)
        state = torch.load(folder/"1/train.pt", weights_only=True)
        self.assertTrue(state["finished"])
        legacy = {k: state[k] for k in ("round", "model", "optimizer", "rng", "metrics", "regret_pool")}
        torch.save(legacy, folder/"trajectory.pt")
        (folder/"1/train.pt").unlink()
        events = self.execute(home, uid, lambda s: s.get("round") == 2 and s.get("steps") == 1)
        self.assertFalse(any(s.get("round") == 1 and s["phase"] != "init" for s in events))
        self.assertTrue((folder/"2/train.pt").is_file())
        self.execute(home, uid)
        baseline = league.create(home, "rounds", **cfg)
        result = league.execute(home, baseline)
        self.assertEqual(registry.verify(home, uid+"-2", "policy")["id"], result["candidate_id"])

    def test_cli_interrupt_during_optimizer_step_saves_completed_batch(self):
        import io
        import signal
        import sys
        from contextlib import redirect_stdout
        from torch.optim.optimizer import register_optimizer_step_post_hook

        home = test_jgdb.GoCorpusTests.build(self)
        cfg = dict(self.config, dataset=jgdb.KEY, epochs=1, save_every=0, save_epochs=0)
        uid = league.create(home, "policy", **cfg)
        folder = league.job_dir(home, uid)

        def interrupt(*args):
            # AdamW has already changed the weights, but the caller has
            # not advanced the batch cursor yet.
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)

        argv = ["league", "--root", str(home.parent), "--variant", "go", "--resume", uid]
        handler = signal.getsignal(signal.SIGINT)
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                register_optimizer_step_post_hook(interrupt):
            league.main()
        self.assertIs(signal.getsignal(signal.SIGINT), handler)
        stopped = registry.read(folder/"status.json")
        self.assertEqual((stopped["state"], stopped["steps"], stopped["seen"]), ("cancelled", 1, 8))
        self.execute(home, uid)
        baseline = league.create(home, "policy", **cfg)
        league.execute(home, baseline)
        self.compare(home, uid, baseline)
