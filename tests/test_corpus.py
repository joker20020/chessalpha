"""PGN import, user datasets and supervised-vs-selfplay label boundaries."""

import base64
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from chessalpha.app.training import Trainer
from chessalpha.bindings import Runtime
from chessalpha.training import corpus, data, league, registry

TRAIN = all(importlib.util.find_spec(name) for name in ("torch", "onnx", "onnxruntime"))
MATE = '[Result "0-1"]\n\n1. f3 {comment} e5 (1... c5 (1... d5)) 2.g4 $1 Qh4# 0-1\n'
XQ = '[Game "Chinese Chess"]\n[Red "Name\n"]\n[Format "ICCS"]\n1. H2-E2 B9-C7 2. H0-G2 H9-G7 1/2-1/2\n'


class Corpus(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = self.root / "chess"
        self.path = self.root / "实战.pgn"
        self.path.write_text(MATE, encoding="utf8")

    def test_normalize_san_and_reject_ambiguity(self):
        with Runtime() as rt:

            def parse(text, start="startpos"):
                return rt.parse_record("chess", text.split(), pgn=True, start=start)

            self.assertEqual(parse("e4 e5 Nf3 Nc6 Bc4 Nf6 O-O")["moves"][-1], "e1g1")
            self.assertEqual(parse("e4 a6 e5 d5 exd6")["moves"][-1], "e5d6")
            self.assertEqual(parse("a8=N", "7k/P7/8/8/8/8/8/K7 w - - 0 1")["moves"], ["a7a8n"])
            fen = "7k/8/8/8/8/8/8/1N2KN2 w - - 0 1"
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                parse("Nd2", fen)
            self.assertEqual(parse("Nbd2", fen)["moves"], ["b1d2"])
            with self.assertRaisesRegex(ValueError, "ply 1"):
                parse("e5")
            with self.assertRaises(ValueError):
                rt.parse_record("chess", ["f3", "e5", "g4", "Qh4#"], result="1-0", pgn=True)

    def test_multiline_iccs_malformed_and_duplicate(self):
        self.path.write_text(XQ + XQ + XQ.replace("H2-E2", "H2-I8"), encoding="utf8")
        home = self.root / "xiangqi"
        summary = corpus.ingest(home, self.path)
        self.assertEqual(
            [summary[k] for k in ("games", "duplicates", "invalid", "rows")], [1, 1, 1, 4]
        )
        folder = corpus.locate(home, summary["id"])
        self.assertEqual(corpus.verify(folder), summary)
        game = next(data.records(folder / "games.jsonl", "xiangqi"))
        self.assertEqual(game["moves"], ["h2e2", "b9c7", "h0g2", "h9g7"])
        with self.assertRaises(ValueError):
            corpus.locate(self.home, summary["id"])
        (folder / "games.jsonl").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "校验"):
            corpus.verify(folder)

    def test_endgame_and_wrong_variant(self):
        self.path.write_text(
            '[FEN "7k/8/5KQ1/8/8/8/8/8 w - - 0 1"]\n1. Qg7# 1-0\n', encoding="utf8"
        )
        summary = corpus.ingest(self.home, self.path)
        self.assertEqual(summary["endings"], 1)
        end = registry.read(corpus.locate(self.home, summary["id"]) / "endings.json")[0]
        self.assertEqual((end["pieces"], end["ply"]), (3, 0))
        with self.assertRaises(ValueError):
            corpus.ingest(self.root / "xiangqi", self.path)

    def test_chunked_upload_cannot_choose_paths(self):
        worker = Trainer(self.root / "games.sqlite3")
        self.addCleanup(worker.close)

        def call(cmd, **args):
            return worker.dispatch(cmd, {"variant": "chess", **args})

        raw = MATE.encode()
        with self.assertRaises(ValueError):
            call("begin", name="../bad.pgn", size=len(raw))
        token = call("begin", name="对局.pgn", size=len(raw))["token"]
        with self.assertRaises(ValueError):
            call("chunk", token=token, offset=10, data="AAAA")
        with self.assertRaises(ValueError):
            call("finish", token=token)
        for i in range(0, len(raw), 12):
            call("chunk", token=token, offset=i, data=base64.b64encode(raw[i : i + 12]).decode())
        uid = call("finish", token=token)["uid"]
        worker.process.wait(30)
        result = call("status")
        self.assertEqual(result["job"]["state"], "done", result["job"])
        item = next(s for s in result["datasets"] if s["id"] == uid)
        self.assertEqual(item["rows"], 4)
        self.assertFalse(list(worker.root.rglob("对局.pgn")))
        with self.assertRaises(ValueError):
            call("start", kind="nnue", options={"dataset": "../bad"})

    @unittest.skipUnless(TRAIN, "root training environment")
    def test_human_action_and_unknown_values(self):
        import torch

        from chessalpha.training.fit_policy import buffers

        self.path.write_text(MATE + '[Result "*"]\n1. e4 *\n')
        summary = corpus.ingest(self.home, self.path)
        folder = corpus.locate(self.home, summary["id"])
        with Runtime() as rt, rt.policy_dataset([folder], "chess") as dataset:
            batch = buffers("chess", 5)
            self.assertEqual(dataset.read_into(*batch), 5)
            _, legal, pi, z, valid = batch
            self.assertTrue(torch.equal(pi.sum(1), torch.ones(5)))
            self.assertEqual(pi.count_nonzero(), 5)
            self.assertFalse(pi[~legal.bool()].any())
            self.assertEqual(sorted(z.tolist()), [-1, -1, 0, 1, 1])
            self.assertEqual(valid.sum().item(), 4)
        self.assertEqual(summary["known"], 4)
        uid = league.create(self.home, "policy", dataset=summary["id"], device="cpu", eval_plies=2)
        out = league.execute(self.home, uid)
        self.assertEqual(out["value_rows"], 4)
        self.assertFalse(out["promoted"])

    @unittest.skipUnless(TRAIN, "root training environment")
    def test_reuse_nnue_shard_and_train(self):
        shard = self.root / "existing.cashard"
        source = self.root / "games.jsonl"
        source.write_text(
            json.dumps({"variant": "chess", "moves": ["e2e4", "e7e5"], "result": "0-1"})
        )
        data.prepare(source, shard, "chess", depth=0)
        info = corpus.ingest(self.home, shard)
        with self.assertRaises(ValueError):
            league.create(self.home, "policy", dataset=info["id"])
        uid = league.create(self.home, "nnue", dataset=info["id"], device="cpu")
        direct = league.execute(self.home, uid)
        self.assertEqual(direct["state"], "done")
        self.assertEqual(direct["teacher_depth"], 0)
        self.assertEqual(info["teacher_depth"], 0)
        before = shard.read_bytes()
        for cached in (0, 1):
            uid = league.create(self.home, "nnue", dataset=info["id"], device="cpu",
                                relabel=True, depth=4, epochs=1, beta=.85)
            status = league.execute(self.home, uid)
            self.assertEqual(status["cached"], cached)
            self.assertEqual(status["teacher_depth"], 4)
            header = data.shard_header(league.job_dir(self.home, uid) / "1/samples.bin")
            self.assertEqual((header["depth"], header["teacher"]), (4, "classical-v1"))
        self.assertEqual((corpus.locate(self.home, info["id"]) / "samples.cashard").read_bytes(), before)
