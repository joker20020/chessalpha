"""Retention is scoped to published strategy models, never checkpoints or replays."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chessalpha.app import library, storage, presets
from chessalpha.training import league, registry, settings
from tests.test_selfplay import HAS_TRAIN


class Retention(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())) / "xiangqi"

    def job(self, **options):
        uid = league.create(self.home, "rounds", bootstrap=True, **options)
        return league.job_dir(self.home, uid)

    def publish(self, job, n, score=None, *, promoted=False, truncated=0, **other):
        key = f"{job.name}-{n}"
        folder = registry.version_dir(self.home, key)
        folder.mkdir(parents=True)
        hashes = {}
        for file in registry.FILES["policy"]:
            path = folder / file
            path.write_bytes(key.encode())
            hashes[file] = registry.digest(path)
        registry.write(folder / "version.json", dict(
            key=key, id=key, variant="xiangqi", kind="policy", created=n, sha256=hashes, metrics={},
        ))
        arena = None if score is None else dict(score=score, truncated=truncated)
        registry.write(job / str(n) / "result.json", dict(
            round=n, candidate=key, candidate_id=key, arena=arena, promoted=promoted, **other,
        ))
        return key

    def done(self, job):
        registry.write(job / "status.json", dict(state="done", kind="rounds"))

    def versions(self, job):
        return {int(v["key"].split("-")[1]) for v in registry.catalog(self.home)["versions"]
                if v["key"].startswith(job.name + "-")}

    def test_defaults_and_validation(self):
        for stage in presets.px0_stages():
            f = stage["fields"]
            self.assertEqual((f["keep_models"], f["keep_model_every"], f["keep_checkpoints"]), (2, 10, 2))
            self.assertTrue(f["auto_prune_models"] and f["keep_best_model"])
        for key, value in (("keep_models", 0), ("keep_model_every", -1),
                           ("keep_best_model", 1), ("auto_prune_models", "true")):
            with self.assertRaises(ValueError):
                settings.normalize("rounds", {key: value})

    def test_manual_cleanup_protects_dependencies_and_rechecks_preview(self):
        job = self.job(rounds=14)
        keys = {i: self.publish(job, i, 0.95 if i == 2 else 0.55) for i in range(1, 15)}
        self.assertEqual(storage.Plan(self.home).preview()["groups"]["models"]["count"], 0)
        self.done(job)
        self.job(candidate=keys[3])
        library.change(self.home, "model", keys[4], "edit", {"name": "保留"})
        registry.write(self.home / "presets/rounds.json", {"items": [{"candidate": keys[5]}]})
        (registry.version_dir(self.home, keys[6]) / "extra").touch()
        other = self.job()
        self.publish(other, 1)

        def preview():
            return storage.Plan(self.home).preview()

        def cleanup(view):
            return storage.cleanup(self.home, dict(confirm=True, groups=["models"], tokens=view["tokens"]))

        old = preview()
        registry.select(self.home, keys[1])
        with self.assertRaises(ValueError):
            cleanup(old)
        current = preview()
        self.assertEqual(current["groups"]["models"]["count"], 5)
        self.assertEqual(cleanup(current), {"failed": 0, "removed": current["groups"]["models"]["bytes"]})
        self.assertEqual(self.versions(job), {1, 2, 3, 4, 5, 6, 10, 13, 14})
        self.assertEqual(self.versions(other), {1})
        self.assertTrue(registry.read(job / "7/result.json")["model_pruned"])

    def test_interrupted_file_removal_can_be_retried(self):
        job = self.job(rounds=3)
        for i in range(1, 4):
            self.publish(job, i)
        self.done(job)
        view = storage.Plan(self.home).preview()
        unlink = Path.unlink

        def busy(path, *args, **kwargs):
            if path.name == "weights.pt":
                raise PermissionError
            return unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", busy):
            result = storage.cleanup(self.home, dict(confirm=True, groups=["models"], tokens=view["tokens"]))
        self.assertEqual(result["failed"], 1)
        self.assertEqual(self.versions(job), {2, 3})
        pending = job / "1/.retired-policy"
        self.assertTrue((pending / "weights.pt").exists())
        extra = pending / "other.txt"
        extra.touch()
        self.assertEqual(storage.Plan(self.home).preview()["groups"]["temporary"]["count"], 0)
        extra.unlink()
        retry = storage.Plan(self.home).preview()
        self.assertEqual(retry["groups"]["temporary"]["count"], 2)
        storage.cleanup(self.home, dict(confirm=True, groups=["temporary"], tokens=retry["tokens"]))
        self.assertFalse((pending / "weights.pt").exists())

    def test_optional_rules_and_latest_promotion(self):
        job = self.job(rounds=12, keep_models=1, keep_model_every=0, keep_best_model=False)
        for i in range(1, 13):
            self.publish(job, i, 1 / i, promoted=i in (2, 3))
        self.done(job)
        view = storage.Plan(self.home).preview()
        storage.cleanup(self.home, dict(confirm=True, groups=["models"], tokens=view["tokens"]))
        self.assertEqual(self.versions(job), {3, 12})

    def test_latest_visible_and_best_complete_evaluation(self):
        job = self.job(rounds=6)
        for i, score in enumerate((0.7, 0.7, 0.9, 0.3, 0.5, 0.4), 1):
            key = self.publish(job, i, score, truncated=int(i == 3))
        self.done(job)
        library.change(self.home, "model", key, "trash", {})
        view = storage.Plan(self.home).preview()
        storage.cleanup(self.home, dict(confirm=True, groups=["models"], tokens=view["tokens"]))
        self.assertEqual(self.versions(job), {2, 4, 5, 6})

    @unittest.skipUnless(HAS_TRAIN, "requires training packages")
    def test_real_prune_then_resume_after_interruption(self):
        job = self.job(rounds=5, games=1, threads=1, simulations=2, plies=3,
                       epochs=1, batch=2, device="cpu", skip_eval=True,
                       keep_checkpoints=2, keep_models=1, keep_model_every=2,
                       model_channels=4, model_blocks=1, policy_channels=1)
        real = league.generate

        def stop_after_four(home, folder, *args):
            if folder.parent.name == "5":
                raise InterruptedError
            return real(home, folder, *args)

        with patch.object(league, "generate", side_effect=stop_after_four):
            self.assertEqual(league.execute(self.home, job.name)["state"], "cancelled")
        self.assertEqual(self.versions(job), {2, 4})
        status = league.execute(self.home, job.name)
        self.assertEqual(status["state"], "done")
        self.assertEqual(status["pruned_models"], 2)
        self.assertEqual(self.versions(job), {2, 4, 5})
        self.assertEqual(len(list(job.glob("*/train.pt*"))), 2)
        self.assertTrue((job / "1/replay/manifest.json").exists())
        self.assertEqual(league.execute(self.home, job.name)["candidate"], job.name + "-5")
        (registry.version_dir(self.home, job.name + "-2") / "model.onnx").unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            league.execute(self.home, job.name)

    def test_disabled_and_legacy_jobs_keep_all_versions(self):
        for legacy in (True, False):
            job = self.job(rounds=4, auto_prune_models=False)
            if legacy:
                cfg = registry.read(job / "config.json")
                del cfg["auto_prune_models"]
                registry.write(job / "config.json", cfg)
            for i in range(1, 5):
                self.publish(job, i, rows=1)
            league.execute(self.home, job.name)
            self.assertEqual(self.versions(job), {1, 2, 3, 4})
