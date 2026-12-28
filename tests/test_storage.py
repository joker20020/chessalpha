import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chessalpha.app.training import Trainer
from chessalpha.training import league, registry


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.trainer = Trainer(self.root / "games.sqlite3")
        self.home = self.trainer.root / "xiangqi"
        self.addCleanup(self.trainer.close)

    def call(self, action="storage", **params):
        return self.trainer.dispatch(action, {"variant": "xiangqi", **params})

    def job(self, kind="nnue", state="done", **opts):
        key = league.create(self.home, kind, **opts)
        job = league.job_dir(self.home, key)
        status = registry.read(job / "status.json")
        registry.write(job / "status.json", dict(status, state=state))
        return job

    def file(self, path, content=b"12345678"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def clean(self, view, *keys, **kwargs):
        return self.call("cleanup", groups=list(keys), tokens=view["tokens"],
                         confirm=kwargs.get("confirm", True))

    def test_select_only_previewed_files(self):
        self.assertEqual(self.call()["total"], 0)
        job = self.job()
        snapshot = self.file(job / "1/train.pt.step-000000000100")
        final = self.file(job / "1/train.pt")
        samples = self.file(job / "1/samples.bin")
        log = self.file(job / "worker.log")
        keep = [self.file(job / "1/train.pt.custom"), self.file(self.home / "versions/model.nnue"),
                self.file(self.home / "datasets/samples.cashard"), self.file(self.root / "games.sqlite3"),
                self.file(self.trainer.root / "chess/jobs" / job.name / "1/train.pt")]
        view = self.call()
        self.assertEqual(view["groups"]["snapshots"]["bytes"], 8)
        self.assertEqual(view["groups"]["temporary"]["bytes"], 16)
        self.assertEqual(view["groups"]["checkpoints"]["bytes"], 8)
        for keys in [[], ["../versions"], ["snapshots", "snapshots"]]:
            with self.assertRaises(ValueError):
                self.clean(view, *keys)
        with self.assertRaises(ValueError):
            self.clean(view, "snapshots", confirm=False)
        snapshot.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.clean(view, "snapshots", "temporary")
        self.assertTrue(samples.exists())
        result = self.clean(self.call(), "snapshots", "temporary")
        self.assertEqual(result["removed"], 23)
        self.assertFalse(any(p.exists() for p in [snapshot, samples, log]))
        self.assertTrue(all(p.exists() for p in keep + [final, job / "status.json"]))
        self.clean(self.call(), "checkpoints")
        self.assertFalse(final.exists())

    def test_protect_unfinished_jobs_active_upload_and_caches(self):
        finished = self.job()
        log = self.file(finished / "worker.log")
        cache = self.file(self.home / "labels" / (finished.name + ".sqlite3"))
        protected = []
        for state in ["queued", "running", "cancelled", "failed"]:
            job = self.job(state=state)
            protected.append(self.file(job / "1/train.pt"))
            protected.append(self.file(self.home / "labels" / (job.name + ".sqlite3")))
        view = self.call()
        self.assertEqual(view["groups"]["labels"]["bytes"], 8)
        self.assertEqual(view["groups"]["checkpoints"]["bytes"], 0)
        with patch.object(self.trainer, "upload", {"active": True}), self.assertRaises(ValueError):
            self.clean(view, "temporary")
        self.assertTrue(log.exists())
        self.clean(view, "labels")
        self.assertFalse(cache.exists())
        self.assertTrue(all(p.exists() for p in protected))

    def test_preserve_latest_and_referenced_replays(self):
        job = self.job("generate", bootstrap=True)
        manifests = []
        for i in range(1, 4):
            folder = job / str(i) / "replay"
            manifests.append(folder / "manifest.json")
            registry.write(manifests[-1], {"complete": True})
            self.file(folder / "game-0.capv")
        registry.write(self.home / "latest-replay.json", job.name + "-3")
        self.job("policy", "cancelled", replay=job.name + "-2")
        self.clean(self.call(), "replays")
        self.assertEqual([p.exists() for p in manifests], [False, True, True])
        self.assertFalse((manifests[0].parent / "game-0.capv").exists())

    def test_trash_rechecks_selection_and_removes_metadata(self):
        key = "a" * 32 + "-1"
        model = self.home / "versions" / key
        registry.write(model / "version.json", {"key": key, "created": 1})
        self.file(model / "model.nnue")
        self.call("manage", category="model", key=key, op="trash")
        view = self.call()
        self.assertEqual(view["groups"]["trash"]["count"], 1)
        registry.write(self.home / "current.json", {"selected": {"nnue": key, "policy": None}})
        with self.assertRaises(ValueError):
            self.clean(view, "trash")
        self.assertTrue(model.exists())
        registry.write(self.home / "current.json", {"selected": {"nnue": None, "policy": None}})
        self.clean(self.call(), "trash")
        self.assertFalse(model.exists())
        self.assertNotIn("model." + key, registry.read(self.home / "library.json"))

    def test_skip_locked_task_and_replay_with_locked_manifest(self):
        job = self.job("generate", bootstrap=True)
        folder = job / "1/replay"
        registry.write(folder / "manifest.json", {"complete": True})
        replay = self.file(folder / "game-0.capv")
        view = self.call()
        with registry.exclusive(job):
            self.assertEqual(self.clean(view, "replays"), {"removed": 0, "failed": 2})
        unlink = Path.unlink

        def refuse_manifest(path):
            if path.name == "manifest.json":
                raise PermissionError
            unlink(path)

        with patch.object(Path, "unlink", refuse_manifest):
            self.assertEqual(self.clean(view, "replays"), {"removed": 0, "failed": 2})
        self.assertTrue(replay.exists())

    def test_only_completed_jobs_in_trash_can_be_purged_in_bulk(self):
        for state in ("cancelled", "done"):
            job = self.job(state=state)
            self.file(job / "1/train.pt")
            self.call("manage", category="job", key=job.name, op="trash")
            if state == "cancelled":
                interrupted = job
        view = self.call()
        self.assertEqual(view["groups"]["trash"]["count"], 1)
        self.assertEqual(view["groups"]["checkpoints"]["count"], 0)
        self.clean(view, "trash")
        self.assertTrue((interrupted / "1/train.pt").exists())
        self.assertFalse(job.exists())

    def test_skip_links_and_unknown_files(self):
        job = self.job()
        outside = self.file(self.root / "external/train.pt")
        try:
            (job / "1").symlink_to(outside.parent, target_is_directory=True)
            (job / "worker.log").symlink_to(outside)
        except OSError:
            self.skipTest("symlinks unavailable")
        self.file(self.home / "labels/unrelated.sqlite3")
        self.assertFalse(any(g["count"] for g in self.call()["groups"].values()))
        self.assertTrue(outside.exists())
