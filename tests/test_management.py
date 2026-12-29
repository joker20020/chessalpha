"""Desktop management contracts use real SQLite records and temporary training roots."""

import json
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

    def test_model_inventory_identifies_imports_and_original_ids(self):
        for number, imported in enumerate((False, True), 1):
            key = "a" * 32 + f"-{number}"
            registry.write(registry.version_dir(self.home, key) / "version.json", dict(
                key=key, id=f"policy-{number}", name="named", kind="policy",
                variant="chess", created=number, metrics={}, imported=imported,
            ))
        rows = self.call("training.inventory")
        self.assertEqual([(r["id"], r["imported"]) for r in rows],
                         [("policy-2", True), ("policy-1", False)])
        self.assertIn("外部导入", rows[0]["group"])
        self.assertIn("named", rows[0]["display"])

    def test_model_labels_distinguish_rounds_jobs_and_renames(self):
        first, second = "a" * 32, "a" * 6 + "b" * 26
        registry.write(self.home / "jobs" / first / "config.json", dict(kind="rounds"))
        registry.write(self.home / "library.json", {
            "job." + first: {"name": "长训"},
            "model." + first + "-9": {"name": "候选"},
            "model." + second + "-9": {"name": "候选"},
        })
        registry.write(self.home / "current.json", dict(selected=dict(policy=first + "-9", nnue=None)))
        for uid, number in [(first, 9), (first, 10), (second, 9)]:
            key = f"{uid}-{number}"
            registry.write(registry.version_dir(self.home, key) / "version.json", dict(
                key=key, id="ca-pv-v1-old", kind="policy", variant="chess", created=number, metrics={},
                architecture=dict(model_channels=128, model_blocks=10, se_ratio=8),
            ))
        options = self.call("match.models")
        names = {m["key"]: m["name"] for m in options}
        self.assertEqual(len(set(names.values())), 3)
        self.assertTrue(next(m for m in options if m["selected"])["group"].startswith("长训"))
        for fragment in ("候选", "第9轮", "PUCT", "128×10"):
            self.assertIn(fragment, names[first + "-9"])
        self.assertNotIn("PUCT", names[second + "-9"])
        self.assertEqual(names, {m["key"]: m["display"] for m in self.call("training.inventory")})
        self.assertEqual(names, {m["key"]: m["display"] for m in self.call("training.status")["versions"]})
        self.assertNotIn("display", registry.catalog(self.home)["versions"][0])
        self.call("training.manage", category="model", key=first + "-9", op="edit", name="", note="留作对比")
        row = next(m for m in self.call("training.inventory") if m["key"] == first + "-9")
        self.assertEqual(row["alias"], "")
        self.assertEqual(row["note"], "留作对比")
        self.assertNotIn("候选", row["display"])
        self.assertIn("第9轮", row["display"])
        self.assertTrue(row["selected"])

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
                self.assertEqual(stage["device"], "cuda")
                self.assertTrue(cfg["actor_learner"] and cfg["adaptive_warmup"])
                self.assertEqual((cfg["inference_gpu"], cfg["inference_gpus"]), (0, 0))
                self.assertEqual((cfg["train_gpu"], cfg["train_gpus"]), (0, 1))
                self.assertEqual((cfg["inference_batch"], cfg["batch"]), (16, 256))
                self.assertEqual(cfg["active"] * cfg["workers_per_tree"], 32)
                if i:
                    prev = stages[i - 1]["fields"]
                    self.assertAlmostEqual(prev["lr"] * prev["final_lr_ratio"], cfg["lr"])

        def save(data, kind="rounds", **options):
            return self.call("training.presets", kind=kind, name="自博弈",
                             op="replace" if options else "add", data=data, **options)

        first = save(stages[0])[0]
        self.assertEqual((first["candidate"], first["selfplay_eval"]), ("scratch", "pure"))
        self.assertTrue(first["fields"]["actor_learner"])
        self.assertEqual(first["fields"]["inference_gpus"], 0)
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

    def test_long_training_history_is_paged_and_stable_while_training(self):
        uid = league.create(self.home, "rounds", rounds=1024, bootstrap=True)
        folder = league.job_dir(self.home, uid)
        for n in range(1, 207):
            registry.write(folder / str(n) / "result.json", {
                "round": n, "games": 8, "rows": 512, "candidate": f"{uid}-{n}",
                "loss": .5, "replay_sources": [str(i) for i in range(1, n + 1)],
            })
        registry.write(folder / "206/replay/manifest.json", {})
        (folder / "206/train.pt").touch()
        first = self.call("training.detail", category="job", key=uid)
        self.assertLess(len(json.dumps(first)), 60 * 1024)
        self.assertEqual(first["round_count"], 206)
        self.assertEqual(first["rounds"][0]["round"], 206)
        self.assertEqual(first["rounds"][0]["checkpoints"], 1)
        self.assertTrue(first["rounds"][0]["replay"])
        self.assertEqual(first["options"]["rounds"], 1024)
        seen = [r["round"] for r in first["rounds"]]
        (folder / "207").mkdir()
        for page in range(2, first["round_pages"] + 1):
            result = self.call("training.rounds", key=uid, page=page, through=206)
            self.assertLess(len(json.dumps(result)), 60 * 1024)
            self.assertEqual(result["round_page"], page)
            seen.extend(r["round"] for r in result["rounds"])
        self.assertEqual(seen, list(range(206, 0, -1)))
        latest = self.call("training.rounds", key=uid, page=1)
        self.assertEqual(latest["rounds"][0]["round"], 207)
        for invalid in (0, -1, 1.2, True, "1", 99999):
            with self.assertRaises(ValueError):
                self.call("training.rounds", key=uid, page=invalid)
        with self.assertRaises(ValueError):
            self.call("training.rounds", key="../bad", page=1)

    def batch(self, op, *entries, **params):
        return self.call("training.batch", op=op,
                         items=[dict(category=c, key=k) for c, k in entries], **params)

    def test_batch_trash_restore_purge_and_validation(self):
        jobs = [("job", league.create(self.home, "nnue")) for _ in range(2)]
        first = league.job_dir(self.home, jobs[0][1])
        registry.write(self.home / "desktop-job.json", jobs[0][1])
        for op, entries, confirm in (
            ("trash", jobs, False), ("purge", jobs, 1), ("trash", jobs * 2, True),
            ("trash", [*jobs, ("job", "../")], True), ("unknown", jobs, True),
            ("trash", [], True),
        ):
            with self.subTest(op=op), self.assertRaises(ValueError):
                self.batch(op, *entries, confirm=confirm)
        self.assertFalse((self.home / "library.json").exists())
        with patch.object(Trainer, "running", True), self.assertRaises(ValueError):
            self.batch("trash", *jobs, confirm=True)
        with registry.exclusive(first):
            result = self.batch("trash", *jobs, confirm=True)
        self.assertEqual(result["succeeded"], 1)
        self.assertEqual(result["failures"][0]["key"], jobs[0][1])
        self.assertTrue(first.is_dir())
        self.assertEqual(self.batch("restore", *jobs)["succeeded"], 1)
        self.assertEqual(self.batch("trash", *jobs, confirm=True)["succeeded"], 2)
        self.assertFalse((self.home / "desktop-job.json").exists())
        self.batch("restore", jobs[0])
        result = self.batch("purge", *jobs, confirm=True)
        self.assertEqual(result["succeeded"], 1)
        self.assertTrue(first.is_dir())
        self.assertFalse(league.job_dir(self.home, jobs[1][1]).exists())

    def test_batch_handles_matching_keys_notes_and_dependencies(self):
        uid = league.create(self.home, "nnue")
        job, dataset = ("job", uid), ("dataset", uid)
        registry.write(self.home / "datasets" / uid / "summary.json", {"variant": "chess", "id": uid})
        registry.write(self.home / "library.json", {"job." + uid: {"name": "训练", "note": "原备注"}})
        result = self.batch("note", job, dataset, note="验证")
        self.assertEqual(result["succeeded"], 2)
        tags = registry.read(self.home / "library.json")
        self.assertEqual(tags["job." + uid], {"name": "训练", "note": "原备注\n验证"})
        self.assertEqual(tags["dataset." + uid]["note"], "验证")
        self.assertEqual(self.batch("note", job, note="a" * 500)["succeeded"], 0)
        cfg = league.job_dir(self.home, uid) / "config.json"
        registry.write(cfg, {**registry.read(cfg), "dataset": uid})
        result = self.batch("trash", job, dataset, confirm=True)
        self.assertEqual(result["succeeded"], 1)
        self.assertIn(uid[:8], result["failures"][0]["error"])

    def test_batch_exports_and_never_unselects_models(self):
        keys = [letter * 32 + "-1" for letter in "ab"]
        entries = [("model", key) for key in keys]
        for key in keys:
            folder = registry.version_dir(self.home, key)
            file = folder / registry.FILES["nnue"][0]
            file.parent.mkdir(parents=True)
            file.write_bytes(key.encode())
            registry.write(folder / "version.json", {
                "variant": "chess", "kind": "nnue", "key": key, "sha256": {file.name: registry.digest(file)},
            })
        registry.write(self.home / "current.json", {"selected": {"nnue": keys[0], "policy": None}})
        exported = self.batch("export", *entries)
        self.assertEqual(exported["succeeded"], 2)
        self.assertEqual(len(list(Path(exported["directory"]).glob("*.nnue"))), 2)
        result = self.batch("trash", *entries, confirm=True, release=True)
        self.assertEqual(result["succeeded"], 1)
        self.assertEqual(result["failures"][0]["key"], keys[0])
        self.assertEqual(registry.current(self.home)["selected"]["nnue"], keys[0])
        self.assertEqual(self.batch("export", *entries)["succeeded"], 1)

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
