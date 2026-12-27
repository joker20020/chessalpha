"""Desktop management contracts use real SQLite records and temporary training roots."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chessalpha.app.studio import Studio
from chessalpha.app.training import Trainer
from chessalpha.training import corpus, data, league, registry, settings


class Management(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "games.sqlite3"
        self.studio = Studio(self.path)
        self.addCleanup(self.studio.close)
        self.home = self.root / "training/chess"

    def call(self, action, **p):
        return self.studio.dispatch(
            action, {"version": self.studio.version, "variant": "chess", **p}
        )

    def test_installed_training_component(self):
        with patch.object(league, "ROOT", self.root), patch(
            "chessalpha.app.training.subprocess.Popen"
        ) as launch:
            (self.root / "manifest.json").write_text("{}")
            (self.root / "runtime").mkdir()
            (self.root / "runtime/python.exe").touch()
            trainer = Trainer(self.path)
            params = {"variant": "chess"}
            self.assertEqual(trainer.component, "missing")
            with self.assertRaisesRegex(ValueError, "安装训练组件"):
                trainer.dispatch("start", {**params, "kind": "nnue"})
            launch.return_value.poll.return_value = None
            self.assertTrue(trainer.dispatch("install", params)["installing"])
            launch.assert_called_once_with(
                [str(self.root / "Maintenance.exe"), "--components"], cwd=self.root
            )
            with self.assertRaises(ValueError):
                trainer.dispatch("install", params)
            launch.return_value.poll.return_value = 0
            folder = self.root / "trainer"
            folder.mkdir()
            (folder / "flavor.txt").write_text("cpu")
            self.assertEqual(trainer.component, "missing")
            (folder / "python.exe").touch()
            self.assertEqual(trainer.component, "cpu")
            with self.assertRaisesRegex(ValueError, "CUDA"):
                trainer.dispatch("start", {**params, "kind": "nnue", "options": {"device": "cuda"}})
            (folder / "flavor.txt").write_text("cuda")
            self.assertEqual(trainer.component, "cuda")
            self.assertFalse((self.home / "jobs").exists() and list((self.home / "jobs").iterdir()))

    def test_recycle_saved_game_excludes_training(self):
        self.call("new")
        self.call("play", move="e2e4")
        a = self.call("save", title="原棋谱")["record_id"]
        b = self.call("save", title="新副本", copy=True)["record_id"]
        self.call("records.manage", ids=[a, b], op="star")
        self.call("records.manage", ids=[a], op="edit", title="开局", note="试验")
        with self.assertRaises(ValueError):
            self.call("records.manage", ids=[a, 999], op="trash")
        self.assertEqual(len(self.call("list")), 2)
        self.assertIsNone(self.call("records.manage", ids=[b], op="trash")["record_id"])
        with self.assertRaises(ValueError):
            self.call("load", id=b)
        self.assertEqual([r["title"] for r in data.records(self.path, "chess")], ["开局"])
        self.assertEqual(self.call("list", trash=True)[0]["id"], b)
        self.call("records.manage", ids=[b], op="restore")
        self.assertEqual(self.call("load", id=b)["last_move"], "e2e4")
        self.call("records.manage", ids=[b], op="trash")
        with self.assertRaises(ValueError):
            self.call("records.manage", ids=[b], op="purge")
        self.call("records.manage", ids=[b], op="purge", confirm=True)
        self.assertFalse(self.call("list", trash=True))
        row = self.call("list")[0]
        self.assertEqual((row["note"], row["favorite"], row["nodes"]), ("试验", 1, 1))
        self.assertEqual(
            self.studio.records.db.execute(
                "SELECT count(*) FROM moves WHERE game=?", (b,)
            ).fetchone()[0],
            0,
        )

    def test_presets_multiple_migration_overwrite_and_scope(self):
        def manage(op="list", kind="rounds", **p):
            return self.call("training.presets", op=op, kind=kind, **p)

        raw = {"fields": {"simulations": 128, "batch": 64}, "device": "cpu", "starts": "startpos"}
        one = manage("migrate", data=raw)[0]
        self.assertEqual(manage("migrate", data=raw), [one])
        two = manage("add", name="练习", data=raw)[1]
        self.assertEqual(len(manage()), 2)
        self.assertFalse(manage(kind="policy"))
        self.assertFalse(manage(variant="xiangqi"))
        with self.assertRaises(ValueError):
            manage("add", name="练习", data=raw)
        with self.assertRaises(ValueError):
            manage("replace", id=two["id"], data=raw)
        new = manage("replace", id=two["id"], confirm=True, data={"fields": {"batch": 256}})
        self.assertEqual(new[1]["fields"]["batch"], 256)
        self.assertEqual(new[0], one)
        self.assertEqual(manage("rename", id=two["id"], name="长训")[1]["name"], "长训")
        manage("remove", id=one["id"], confirm=True)
        self.assertEqual(len(manage("migrate", data=raw)), 1)
        self.assertEqual(manage()[0]["name"], "长训")

    def test_dataset_preview_alias_trash_and_dependency(self):
        source = self.root / "data.jsonl"
        source.write_text('{"variant":"chess","moves":["e2e4","e7e5"],"result":"1-0"}')
        info = corpus.ingest(self.home, source)
        key = info["id"]

        def change(op, **params):
            return self.call("training.manage", op=op, key=key, category="dataset", **params)

        change("edit", name="改名", note="比赛")
        self.assertTrue(any(d["name"] == "改名" for d in self.call("training.status")["datasets"]))
        self.assertEqual(corpus.verify(corpus.locate(self.home, key))["name"], source.name)
        game = self.call("training.preview", key=key, index=1)
        self.assertEqual(self.call("import", record=game)["last_move"], "e7e5")
        with self.assertRaises(ValueError):
            self.call("training.preview", key=key, index=2)
        change("trash")
        self.assertFalse(any(d["id"] == key for d in self.call("training.status")["datasets"]))
        with self.assertRaises(ValueError):
            self.call("training.start", kind="policy", options={"dataset": key})
        with self.assertRaises(ValueError):
            change("purge")
        change("restore")
        job = league.create(self.home, "policy", dataset=key)
        with self.assertRaises(ValueError):
            change("trash")
        for op in ("trash", "purge"):
            self.call("training.manage", category="job", op=op, key=job, confirm=True)
        change("trash")
        change("purge", confirm=True)
        self.assertTrue(source.is_file())
        self.assertFalse((self.home / "datasets" / key).exists())

    def test_history_and_model_guards(self):
        uid = league.create(self.home, "generate", games=1, plies=3, simulations=3, bootstrap=True)
        league.execute(self.home, uid)
        detail = self.call("training.detail", category="job", key=uid)
        self.assertEqual(detail["options"]["simulations"], 3)
        self.assertTrue(detail["rounds"][0]["replay"])
        self.assertNotIn("source", detail["options"])
        self.assertGreater(detail["bytes"], 0)
        replay = uid + "-1"
        league.create(self.home, "policy", replay=replay)
        with self.assertRaises(ValueError):
            self.call("training.manage", category="job", key=uid, op="trash")
        for i, name in enumerate(("selected", "previous")):
            key = "a" * 32 + "-" + str(i + 1)
            registry.write(
                registry.version_dir(self.home, key) / "version.json",
                {"key": key, "id": key, "created": 1, "kind": "nnue", "metrics": {}},
            )
            current = registry.current(self.home)
            current[name] = {"policy": None, "nnue": key}
            registry.write(self.home / "current.json", current)
            with self.assertRaises(ValueError):
                self.call("training.manage", category="model", key=key, op="trash")
        self.assertTrue(any(t["key"] == uid for t in self.call("training.inventory")))
        for category in ("dataset", "job", "model"):
            with self.assertRaises(ValueError):
                self.call(
                    "training.manage", category=category, op="purge", key="../../", confirm=True
                )

    def test_defaults(self):
        for kind in settings.ALL:
            standard = settings.normalize(kind, {})
            quick = settings.normalize(kind, settings.quick(kind))
            self.assertLess(quick["simulations"], standard["simulations"])
            self.assertGreaterEqual(standard["plies"], 512)
        self.assertTrue(settings.defaults("rounds")["follow_candidate"])
        self.assertEqual(settings.normalize("rounds", {"games": 1})["active"], 1)
