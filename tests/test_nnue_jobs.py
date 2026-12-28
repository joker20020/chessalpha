import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chessalpha.app import library
from chessalpha.bindings import Runtime
from chessalpha.training import corpus, data, league, registry
from tests.test_nnue import batch


class DatasetJobs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = registry.namespace(self.root, "chess")

    def output(self, home, uid):
        state = league.execute(home, uid)
        self.assertEqual(state["state"], "done")
        self.assertEqual(state["dataset"], uid)
        folder = corpus.locate(home, uid)
        info = corpus.verify(folder)
        self.assertTrue(info["shard"])
        self.assertEqual(info["rows"], state["rows"])
        with Runtime() as rt, rt.dataset(folder / "samples.cashard", home.name) as reader:
            self.assertTrue(batch(reader))
        return folder / "samples.cashard"

    def test_both_variants_play_preview_and_rescore(self):
        for variant in ("chess", "xiangqi"):
            home = registry.namespace(self.root, variant)
            uid = league.create(home, "nnue_play", games=4, plies=5, depth=1, threads=2, seed=42)
            shard = self.output(home, uid)
            original = registry.digest(shard)
            header = data.shard_header(shard)
            self.assertGreater(len(header["games"]), 1)
            self.assertGreater(header["rows"]["valid"], 0)
            for game in data.shard_records(shard, variant, 0):
                self.assertEqual(len(game["scores"]), 6)
                self.assertEqual(game["result"], "*")
            self.assertEqual(library.preview(home, uid, 1)["cursor"], 5)
            label = league.create(home, "label", dataset=uid, depth=2, threads=2)
            output = self.output(home, label)
            new = data.shard_header(output)
            self.assertEqual(new["depth"], 2)
            self.assertEqual([(g["split"], g["id"]) for g in header["games"]],
                             [(g["split"], g["id"]) for g in new["games"]])
            self.assertEqual(registry.digest(shard), original)
            self.assertFalse(registry.catalog(home)["versions"])
            self.assertTrue(any(i["key"] == label for i in library.inventory(home, None)))

    def test_label_raw_games_limit_and_validate(self):
        source = self.root / "games.jsonl"
        source.write_text('{"variant":"chess","moves":["e2e4"]}\n{"variant":"chess","moves":["d2d4"]}\n')
        key = corpus.ingest(self.home, source)["id"]
        uid = league.create(self.home, "label", dataset=key, depth=1, label_games=1)
        header = data.shard_header(self.output(self.home, uid))
        self.assertEqual(len(header["games"]), 1)
        self.assertEqual(header["teacher"], "classical-v1")
        for kind, opts in [("label", {}), ("label", dict(dataset=key, depth=0)),
                           ("nnue_play", dict(depth=0)), ("nnue_play", dict(dataset=key)),
                           ("nnue_play", dict(use_teacher=True)), ("nnue_play", dict(starts=[]))]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                league.create(self.home, kind, **opts)

    def test_parallel_reproducibility_and_opening_diversity(self):
        def generate(threads, opening):
            uid = league.create(self.home, "nnue_play", threads=threads, depth=1, games=6,
                                plies=4, opening_plies=opening, score_margin=200, seed=152)
            output = self.output(self.home, uid)
            return list(data.shard_records(output, "chess", 0))

        first = generate(1, 3)
        self.assertGreater(len(first), 1)
        self.assertEqual(first, generate(3, 3))
        self.assertEqual(len(generate(3, 0)), 1)

    def test_resume_and_terminal(self):
        uid = league.create(self.home, "nnue_play", games=3, plies=4, depth=1, threads=1,
                            starts=["7k/8/6K1/8/8/8/8/7R b - - 99 1"])
        job = league.job_dir(self.home, uid)
        write = league.write

        def interrupt(path, obj):
            write(path, obj)
            if path.name == "status.json" and obj.get("games") == 1:
                (job / "stop").touch()

        with patch.object(league, "write", side_effect=interrupt):
            self.assertEqual(league.execute(self.home, uid)["state"], "cancelled")
        self.assertFalse((self.home / "datasets" / uid / "summary.json").exists())
        (job / "stop").unlink()
        output = self.output(self.home, uid)
        self.assertGreaterEqual(registry.read(job / "status.json")["resumed_games"], 1)
        for record in data.shard_records(output, "chess", 0):
            self.assertEqual(len(record["scores"]), len(record["moves"]))
            self.assertEqual(record["result"], "1/2-1/2")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_explicit_nnue_used_for_scores_and_training(self):
        from chessalpha.training.nnue import NNUE, export
        file = self.root / "net.nnue"
        export(NNUE("chess", nnue_pikafish=True, nnue_width=8, nnue_hidden=4, nnue_qat=True), file)
        key = registry.import_model(self.home, file)
        uid = league.create(self.home, "nnue_play", games=3, depth=1, plies=4, teacher_key=key)
        self.assertTrue(library.job_dependency(self.home, "model", key))
        output = self.output(self.home, uid)
        teacher = registry.verify(self.home, key, "nnue")["id"]
        self.assertEqual(data.shard_header(output)["teacher"], teacher)
        with Runtime(models={"chess": file}) as rt, rt.game("chess") as game:
            with game.search(depth=1, nnue_int8=False) as job:
                job.wait()
                score = job.poll()["score"]
        self.assertEqual(next(data.shard_records(output, "chess", 0))["scores"][0], score)
        label = league.create(self.home, "label", dataset=uid, teacher_key=key, depth=2)
        self.assertEqual(data.shard_header(self.output(self.home, label))["teacher"], teacher)
        for kind in ("nnue_play", "label"):
            params = dict(games=1, plies=3) if kind == "nnue_play" else dict(dataset=uid)
            fast = league.create(self.home, kind, teacher_key=key, depth=1, nnue_int8=True, **params)
            shard = self.output(self.home, fast)
            self.assertTrue(data.shard_header(shard)["search"]["nnue_int8"])
            with Runtime(models={"chess": file}) as rt, rt.game("chess") as game:
                with game.search(depth=1, nnue_int8=True) as job:
                    job.wait()
                    self.assertEqual(next(data.shard_records(shard, "chess", 0))["scores"][0],
                                     job.poll()["score"])
        basic = league.create(self.home, "label", dataset=uid, depth=2)
        self.assertEqual(data.shard_header(self.output(self.home, basic))["teacher"], "classical-v1")
        self.assertEqual(registry.read(league.job_dir(self.home, basic) / "status.json")["cached"], 0)
        self.assertIsNone(registry.current(self.home)["selected"]["nnue"])
        fit = league.create(self.home, "nnue", dataset=label, epochs=1, device="cpu",
                            nnue_width=8, nnue_hidden=4)
        self.assertEqual(league.execute(self.home, fit)["state"], "done")
        relabel = league.create(self.home, "nnue", dataset=uid, relabel=True, teacher_key=key,
                                depth=2, epochs=1, device="cpu", nnue_width=8, nnue_hidden=4)
        self.assertEqual(league.execute(self.home, relabel)["state"], "done")
        header = data.shard_header(league.job_dir(self.home, relabel) / "1/samples.bin")
        self.assertEqual(header["teacher"], teacher)
