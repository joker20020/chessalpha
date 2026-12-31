import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chessalpha.training import corpus, jgdb, league, registry
from tests.test_selfplay import HAS_TRAIN


def sgf(first="aa"):
    # Widely spaced points alternate to avoid any captures during this fixture.
    points = [x+y for y in "acegikmoqs" for x in "acegikmoqs"][:80]
    points[0] = first
    moves = "".join(f";{'BW'[i % 2]}[{p}]" for i, p in enumerate(points))
    return f"(;BR[9p]WR[1p]KM[7.50]RE[W+0.5]{moves};B[tt];W[])".encode()


class GoCorpusTests(unittest.TestCase):
    def test_sgf_and_legality(self):
        raw = sgf()
        record = jgdb.parse(raw)
        self.assertEqual(record["moves"][:2], ["a19", "c19"])
        self.assertEqual(len(record["moves"]), 80)
        self.assertEqual(record["result"], "0-1")
        self.assertEqual(jgdb.parse(raw.replace(b"W+0.5", b"B+R"))["result"], "1-0")
        for bad in (b"HA[2]", b"SZ[9]", b"AB[qq]"):
            self.assertIsNone(jgdb.parse(raw.replace(b"BR", bad+b"BR")))
        for old, new in ((b"9p", b"9d"), (b"7.50", b"6.50"), (b"0.5", b"T"), (b";W[ca]", b";B[ca]")):
            self.assertIsNone(jgdb.parse(raw.replace(old, new)))
        self.assertIs(jgdb.replay(("jgdb/sgf/train/1/1.sgf", sgf("ca"))), False)
        self.assertEqual(jgdb.fingerprint(["a19", "pass", "c4"]),
                         jgdb.fingerprint(["s19", "pass", "q4"]))

    def build(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        home, path = base/"go", base/"test.tar.gz"
        with tarfile.open(path, "w:gz") as out:
            for i, (split, first) in enumerate([("train", "aa"), ("test", "aa"),
                                                 ("val", "ba"), ("train", "da")]):
                raw = sgf(first)
                item = tarfile.TarInfo(f"jgdb/sgf/{split}/1/{i}.sgf")
                item.size = len(raw)
                out.addfile(item, io.BytesIO(raw))
        with patch.object(jgdb, "SHA256", registry.digest(path)):
            summary = jgdb.prepare(path, home, workers=1)
        self.assertEqual(summary["duplicates"], 1)
        self.assertEqual(summary["games"], 3)
        self.assertEqual(corpus.verify(corpus.locate(home, jgdb.KEY))["rows"], 240)
        return home

    @unittest.skipUnless(HAS_TRAIN, "requires training dependencies")
    def test_pretrain_held_out_split_and_labels(self):
        from chessalpha.training import trajectory

        home = self.build()
        record = dict(jgdb.parse(sgf()), split="train")
        first, second, *_ = trajectory.go_examples(record, lambda: False)
        self.assertEqual(first[1][first[3]].item(), 0)
        self.assertEqual(first[2][first[3]].item(), 1.)
        self.assertEqual(first[-2:], (-1., 80))
        self.assertEqual(second[-2:], (1., 79))
        with self.assertRaises(ValueError):
            next(trajectory.go_examples(dict(record, split="test"), lambda: False))
        with self.assertRaises(ValueError):
            league.create(home, "policy")
        uid = league.create(home, "policy", device="cpu", train_threads=1, model_channels=8,
                            model_blocks=1, dataset=jgdb.KEY, batch=32)
        status = league.execute(home, uid)
        self.assertEqual((status["seen"], status["games"]), (80, 1))
        self.assertEqual(registry.verify(home, status["candidate"], "policy")["training_method"], "supervised")
