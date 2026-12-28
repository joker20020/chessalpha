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

    def test_source_desktop_shares_project_runs_with_cli(self):
        project = self.root / "source"
        with patch.object(league, "ROOT", project):
            studio = Studio(self.root / "default.sqlite3", project_runs=True)
            self.addCleanup(studio.close)
            for variant in ("chess", "xiangqi"):
                params = {"variant": variant, "kind": "rounds"}
                studio.dispatch("training.presets", {
                    **params, "op": "add", "name": "local", "data": {"fields": {}}
                })
                home = project / "runs/league" / variant
                self.assertEqual(registry.read(home / "presets/rounds.json")["items"][0]["name"], "local")
                uid = league.create(home, "generate", bootstrap=True)
                jobs = studio.dispatch("training.inventory", params)
                self.assertIn(uid, [item["key"] for item in jobs])
            self.assertTrue((self.root / "default.sqlite3").is_file())
            self.assertEqual(self.studio.trainer.root, self.root / "training")

    def test_installed_training_component(self):
        with patch.object(league, "ROOT", self.root), patch(
            "chessalpha.app.training.subprocess.Popen"
        ) as launch:
            (self.root / "manifest.json").write_text("{}")
            (self.root / "runtime").mkdir()
            (self.root / "runtime/python.exe").touch()
            db = self.root / "AppData/chessalpha/games.sqlite3"
            trainer = Trainer(db, project_runs=True)
            runs = self.root / "runs/league"
            self.assertEqual(trainer.root, runs)
            self.assertEqual(Trainer(db).root, db.parent / "training")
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
            self.assertFalse((runs / "chess/jobs").exists())
            uid = league.create(runs / "chess", "generate", bootstrap=True)
            trainer.dispatch("resume", {**params, "uid": uid})
            command = launch.call_args.args[0]
            self.assertEqual(command[0], str(folder / "python.exe"))
            self.assertEqual(command[command.index("--root") + 1], str(runs))
            self.assertEqual(trainer.folder, runs / "chess/jobs" / uid)
            self.assertFalse((db.parent / "training").exists())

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

    def test_px0_stage_presets_and_play_selections(self):
        for variant in ("chess", "xiangqi"):
            schema = self.call("training.parameters", variant=variant)
            stages = schema["px0_stages"]
            self.assertEqual([p["fields"]["simulations"] for p in stages], [128, 192, 256])
            for i, stage in enumerate(stages):
                fields = stage["fields"]
                cfg = settings.normalize("rounds", fields)
                self.assertEqual(settings.architecture(cfg), settings.architecture(schema["px0"]))
                self.assertEqual(stage["selfplay_eval"], "pure")
                self.assertEqual(stage["candidate"], "scratch" if i == 0 else "")
                self.assertEqual(cfg["fresh_policy"], i == 0)
                self.assertTrue(cfg["skip_eval"] and cfg["follow_candidate"])
                self.assertEqual(cfg["active"] * cfg["workers_per_tree"], 32)
                if i:
                    prev = stages[i - 1]["fields"]
                    self.assertAlmostEqual(prev["lr"] * prev["final_lr_ratio"], cfg["lr"])

        def save(data, kind="rounds", **options):
            return self.call("training.presets", kind=kind, name="自博弈",
                             op="replace" if options else "add", data=data, **options)

        first = save(stages[0])[0]
        self.assertEqual((first["candidate"], first["selfplay_eval"]), ("scratch", "pure"))
        key = "1" * 32 + "-3"
        other = save({"fields": {}, "selfplay_eval": key, "candidate": ""},
                     id=first["id"], confirm=True)[0]
        self.assertEqual(other["selfplay_eval"], key)
        self.assertEqual(other["candidate"], "")
        for key in ("candidate", "selfplay_eval"):
            with self.assertRaises(ValueError):
                save({"fields": {}, key: "../model"}, kind="generate")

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
        self.assertTrue(any(t["key"] == uid for t in self.call("training.inventory")))
        for category in ("dataset", "job", "model"):
            with self.assertRaises(ValueError):
                self.call(
                    "training.manage", category=category, op="purge", key="../../", confirm=True
                )

    def test_unselect_is_version_specific_and_ignores_legacy_rollback(self):
        nnue, policy, old = (letter * 32 + "-1" for letter in "abc")
        selected = {"policy": policy, "nnue": nnue}
        registry.write(self.home / "current.json", {
            "selected": selected, "previous": {"policy": None, "nnue": old},
        })
        folder = registry.version_dir(self.home, old)
        registry.write(folder / "version.json", {
            "key": old, "id": old, "created": 1, "kind": "nnue", "metrics": {},
        })
        with self.assertRaises(ValueError):
            self.call("training.unselect", key=old)
        self.assertEqual(registry.current(self.home)["selected"], selected)
        self.call("training.manage", category="model", key=old, op="trash")
        status = self.call("training.unselect", key=nnue)
        self.assertEqual(status["selected"], {"policy": policy, "nnue": None})
        self.assertNotIn("previous", status)
        self.assertEqual(registry.read(self.home / "current.json"), {"selected": status["selected"]})
        self.assertEqual(self.call("training.unselect", key=policy)["selected"], registry.EMPTY)
        self.assertEqual(registry.EMPTY, {"policy": None, "nnue": None})

    def test_model_trash_releases_only_confirmed_references(self):
        key, policy = "a" * 32 + "-1", "b" * 32 + "-1"
        folder = registry.version_dir(self.home, key)
        registry.write(folder / "version.json", {
            "key": key, "id": key, "created": 1, "kind": "nnue", "metrics": {},
        })
        selected = {"policy": policy, "nnue": key}
        current = {"selected": selected}
        registry.write(self.home / "current.json", current)
        params = dict(category="model", key=key, op="trash", confirm=True)
        for release in (None, False):
            with self.assertRaises(ValueError):
                self.call("training.manage", **params, release=release)
        self.assertEqual(registry.current(self.home), current)
        uid = league.create(self.home, "nnue")
        params["release"] = True
        detail = self.call("training.detail", category="model", key=key)
        self.assertIn(uid[:8], detail["blocked"])
        with self.assertRaisesRegex(ValueError, uid[:8]):
            self.call("training.manage", **params)
        self.assertEqual(registry.current(self.home), current)
        registry.write(league.job_dir(self.home, uid) / "status.json", {"state": "done", "kind": "nnue"})
        self.call("training.manage", **params)
        self.assertEqual(registry.current(self.home), {
            "selected": {"policy": policy, "nnue": None},
        })
        self.assertTrue(folder.is_dir())
        self.assertTrue(next(i for i in self.call("training.inventory") if i["key"] == key)["trash"])
        self.call("training.manage", category="model", key=key, op="restore")
        self.assertIsNone(registry.current(self.home)["selected"]["nnue"])

    def test_defaults(self):
        for kind in settings.ALL:
            standard = settings.normalize(kind, {})
            quick = settings.normalize(kind, settings.quick(kind))
            self.assertLess(quick["simulations"], standard["simulations"])
            self.assertGreaterEqual(standard["plies"], 512)
        self.assertTrue(settings.defaults("rounds")["follow_candidate"])
        self.assertEqual(settings.normalize("rounds", {"games": 1})["active"], 1)
