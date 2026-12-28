"""End-to-end M3 gates. Only tensor and optimizer tests require the training group."""

import ctypes as C
import importlib.util
import json
import math
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from chessalpha.app.records import Records
from chessalpha.bindings import ModelError, Runtime, StateError, Tensor
from chessalpha.training.data import prepare

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from chessalpha.training.nnue import NNUE, export, export_checkpoint, train, verify

ROOT = Path(__file__).resolve().parents[1]


def batch(data, n=32):
    x = (C.c_int32 * (64 * n))()
    y = (C.c_float * n)()
    buffers = (Tensor * 2)(
        Tensor(C.addressof(x), C.sizeof(x), 2, 3, (n, 2, 32, 1)),
        Tensor(C.addressof(y), C.sizeof(y), 3, 1, (n, 1, 1, 1)),
    )
    rows = C.c_uint32()
    status = data._dll.ca_dataset_next(data._open(), buffers, 2, C.byref(rows))
    if status not in (0, 2):
        raise ValueError(data._dll.ca_last_error().decode())
    return [(tuple(x[i * 64 : i * 64 + 64]), y[i]) for i in range(rows.value)]


class Files(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.shard = self.root / "样本.cashard"
        self.weights = self.root / "模型.nnue"
        self.ckpt = self.root / "train.pt"

    def make(self, games, **options):
        source = self.root / "games.json"
        source.write_text(json.dumps([dict(variant="chess", **g) for g in games]))
        return prepare(source, self.shard, "chess", **options)


class TestDataset(Files):
    def test_sparse_layout(self):
        with Runtime() as r:
            for variant, king, rook, count in (
                ("chess", 1540, 1664, 12288),
                ("xiangqi", 1264, 1620, 11340),
            ):
                with r.game(variant) as g:
                    us, them = g.evaluate()["indices"]
                    self.assertEqual(len(us), 32)
                    self.assertEqual((us[4], us[0]), (king, rook))
                    self.assertEqual(sorted(us), sorted(them))
                    self.assertTrue(all(0 <= i < count for i in us))
                    g.play(g.snapshot()["legal_moves"][0])
                    self.assertIn(king, g.evaluate()["indices"][0])

    def test_split_dedup_replay_and_cursor(self):
        games = [{"moves": ["e2e4", m]} for m in ("e7e5", "c7c5", "d7d5")]
        header = self.make(games + games[:1], valid=0.33, depth=1, threads=2)
        self.assertEqual(header["rows"], {"train": 6, "valid": 1})
        self.assertEqual(len(header["games"]), 3)
        with Runtime() as r, r.dataset(self.shard, "chess") as d:
            a = batch(d, 2)
            cursor = d.cursor()
            b = batch(d)
            self.assertEqual(len(b), 4)
            self.assertEqual(batch(d), [])
            with r.dataset(self.shard, "chess", cursor=cursor) as other:
                self.assertEqual(batch(other), b)
            with r.dataset(self.shard, "chess", split="valid") as valid:
                test = batch(valid)
                self.assertEqual(len(test), 1)
                self.assertNotIn(test[0][0], [x for x, y in a + b])
            with self.assertRaises(ValueError):
                r.dataset(self.shard, "chess", cursor=cursor, seed=1)
            with self.assertRaises(ValueError):
                r.dataset(self.shard, "xiangqi")
            with self.assertRaises(StateError):
                r.close()

    def test_result_sign_terminal_and_mix(self):
        mate = ["f2f3", "e7e5", "g2g4", "d8h4"]
        summary = self.make([{"moves": mate}, {"moves": ["e2e4"]}], depth=0, valid=0.5)
        self.assertEqual(summary["rows"], {"train": 4, "valid": 0})
        with Runtime() as r, r.dataset(self.shard, "chess") as d:
            self.assertEqual(sorted(y for x, y in batch(d)), [-1, -1, 1, 1])
        self.make([{"moves": ["e2e4"], "result": "1-0"}], depth=1)
        with Runtime() as r, r.dataset(self.shard, "chess", beta=0.25) as d, r.game() as g:
            pairs = dict(batch(d))
            for move, z in [(None, 1), ("e2e4", -1)]:
                if move:
                    g.play(move)
                with g.search(depth=1) as j:
                    j.wait()
                    score = j.poll()["score"]
                key = tuple(i for row in g.evaluate()["indices"] for i in row)
                self.assertAlmostEqual(
                    pairs[key], 0.75 * z + 0.25 * math.tanh(score / 400), places=6
                )
        original = self.shard.read_bytes()
        for game in [
            {"moves": mate, "result": "1-0"},
            {"moves": mate + ["a2a3"]},
            {"moves": ["e2e5"]},
            {"moves": []},
        ]:
            with self.assertRaises(ValueError):
                self.make([game], depth=0)
        self.assertEqual(self.shard.read_bytes(), original)

    def test_exchange_and_sqlite(self):
        data = {
            "schema": 1,
            "start": "startpos",
            "rules": "chess-casual-v1",
            "cursor": 3,
            "moves": [[0, "e2e4"], [0, "a2a3"], [1, "e7e5"]],
        }
        a = self.make([data], depth=1)
        db = self.root / "games.sqlite3"
        store = Records(db)
        tree = [{"parent": None, "move": ""}] + [{"parent": i, "move": m} for i, m in data["moves"]]
        store.save(
            None,
            dict(
                data, tree=tree, variant="chess", reason="ongoing", result="*", title="", config={}
            ),
        )
        store.close()
        b = prepare(db, self.shard, "chess", depth=1)
        self.assertEqual(a, b)
        self.assertEqual(a, self.make([{"moves": ["e2e4", "e7e5"]}], depth=1))

    def test_checksum_and_batch_abi(self):
        self.make([{"moves": []}], depth=1)
        payload = self.shard.read_bytes()
        with Runtime() as r:
            with r.dataset(self.shard, "chess") as d:
                buf = (C.c_int32 * 64)(123)
                target = C.c_float(111)
                desc = (Tensor * 2)(
                    Tensor(C.addressof(buf), 256, 2, 3, (1, 2, 32, 1)),
                    Tensor(C.addressof(target), 3, 3, 1, (1, 1, 1, 1)),
                )
                n = C.c_uint32(9)
                for field, value in [
                    ("byte_capacity", 3),
                    ("dtype", 2),
                    ("rank", 2),
                    ("shape", (1, 2, 1, 1)),
                ]:
                    desc[1] = Tensor(C.addressof(target), 4, 3, 1, (1, 1, 1, 1))
                    setattr(desc[1], field, value)
                    self.assertEqual(d._dll.ca_dataset_next(d._open(), desc, 2, C.byref(n)), -1)
                    self.assertEqual((buf[0], target.value, n.value), (123, 111, 0))
                self.assertEqual(d.cursor()["rows"], 0)
            for i in (0, 20, len(payload) - 1):
                bad = bytearray(payload)
                bad[i] ^= 1
                self.shard.write_bytes(bad)
                with self.assertRaises(ValueError), r.dataset(self.shard, "chess") as d:
                    batch(d)


@unittest.skipUnless(HAS_TORCH, "requires uv group train or cuda")
class TestNNUE(Files):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_custom_architecture_roundtrip(self):
        for variant, width, hidden, second in (("chess", 73, 21, 0), ("xiangqi", 384, 48, 16)):
            shape = dict(nnue_width=width, nnue_hidden=hidden, nnue_hidden2=second)
            prepare(ROOT / "examples" / (variant + ".jsonl"), self.shard, variant, depth=1)
            model, _ = train(self.shard, variant, self.ckpt, architecture=shape, epochs=1, device="cpu")
            self.assertEqual(model.hidden.in_features, 2 * width)
            self.assertEqual(model.hidden.out_features, hidden)
            self.assertEqual(model.output.in_features, second or hidden)
            with self.assertRaisesRegex(ValueError, "architecture"):
                train(self.shard, variant, self.ckpt, epochs=2, resume=True,
                      architecture={"nnue_width": 32}, device="cpu")
            resumed, _ = train(self.shard, variant, self.ckpt, epochs=2, resume=True, device="cpu")
            self.assertEqual(resumed.architecture, shape)
            check = export_checkpoint(self.ckpt, self.weights)
            self.assertIn("-v2-", check["model_id"])
            self.assertLess(verify(resumed, self.weights)["max_error"], 0.1)
            with Runtime(threads=2, models={variant: self.weights}) as r, r.game(variant) as g:
                self.assertEqual(g.evaluate()["architecture"], shape)
                with g.search(depth=1, threads=2, quiescence=False) as job:
                    job.wait()
                    self.assertIn(job.poll()["bestmove"], g.snapshot()["legal_moves"])
            for offset, value in ((28, 0), (28, 1025), (32, 257), (52, 0xffffffff)):
                bad = bytearray(self.weights.read_bytes())
                struct.pack_into("<I", bad, offset, value)
                struct.pack_into("<I", bad, 56, zlib.crc32(bad[60:], zlib.crc32(bad[8:56])))
                other = self.root / "bad.nnue"
                other.write_bytes(bad)
                with self.assertRaises(ModelError):
                    Runtime(models={variant: other})

    def test_legacy_checkpoint_and_architecture_limits(self):
        for bad in ({"nnue_width": 0}, {"nnue_hidden": True}, {"nnue_hidden2": 257}, {"lr": 1}):
            with self.assertRaises(ValueError):
                NNUE("chess", **bad)
        self.make([{"moves": []}], depth=1)
        train(self.shard, "chess", self.ckpt, epochs=1, device="cpu")
        state = torch.load(self.ckpt, weights_only=True)
        del state["config"]["architecture"]
        torch.save(state, self.ckpt)
        self.assertIn("-v1-", export_checkpoint(self.ckpt, self.weights)["model_id"])
        train(self.shard, "chess", self.ckpt, epochs=2, resume=True, device="cpu")

    def test_overfit_and_incremental(self):
        for variant in ("chess", "xiangqi"):
            with self.subTest(variant=variant):
                prepare(
                    ROOT / "examples" / (variant + ".jsonl"),
                    self.shard,
                    variant,
                    depth=2,
                    valid=0,
                    threads=2,
                )
                history = []
                model, m = train(
                    self.shard,
                    variant,
                    self.ckpt,
                    epochs=80,
                    save_epochs=80,
                    progress=history.append,
                    device="cpu",
                )
                self.assertLess(m["train_loss"], history[0]["train_loss"] * 0.05)
                export_checkpoint(self.ckpt, self.weights)
                check = verify(model, self.weights, 512)
                self.assertGreater(check["positions"], 200)
                self.assertLess(check["max_error"], 0.1)
                self.assertLess(check["accumulator_error"], 1e-4)

    def test_resume_mid_epoch(self):
        for variant in ("chess", "xiangqi"):
            prepare(
                ROOT / "examples" / (variant + ".jsonl"), self.shard, variant, depth=1, valid=0.2
            )

            def fit(variant=variant, **kwargs):
                return train(self.shard, variant, self.ckpt, batch=2, device="cpu", **kwargs)

            expected, metrics = fit(epochs=2)
            original = torch.optim.AdamW.step

            def interrupt(opt, original=original):
                if opt.state:
                    raise InterruptedError
                return original(opt)

            with (
                patch.object(torch.optim.AdamW, "step", interrupt),
                self.assertRaises(InterruptedError),
            ):
                fit(epochs=2, save_every=1)
            resumed, m = fit(epochs=2, resume=True)
            self.assertEqual(metrics, m)
            self.assertIsNotNone(m["valid_loss"])
            for a, b in zip(expected.parameters(), resumed.parameters()):
                self.assertTrue(torch.equal(a, b))
            with self.assertRaises(ValueError):
                fit(epochs=3, resume=True, beta=0.2)
            fit(epochs=3, resume=True)
            with self.shard.open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "dataset"):
                fit(epochs=4, resume=True)

    def test_reject_invalid_weights(self):
        export(NNUE("chess"), self.weights)
        with self.assertRaises(ModelError):
            Runtime(models={"xiangqi": self.weights})
        original = self.weights.read_bytes()
        for offset in [0, 8, 20, 24, 28, 36, 40, 44, 48, 52, 56]:
            bad = bytearray(original)
            bad[offset] ^= 1
            self.weights.write_bytes(bad)
            with self.assertRaises(ModelError):
                Runtime(models={"chess": self.weights})
        for payload in (original[:-1], original + b"x"):
            self.weights.write_bytes(payload)
            with self.assertRaises(ModelError):
                Runtime(models={"chess": self.weights})
        bad = bytearray(original)
        struct.pack_into("<f", bad, 56, float("nan"))
        struct.pack_into("<I", bad, 52, zlib.crc32(bad[56:], zlib.crc32(bad[8:52])))
        self.weights.write_bytes(bad)
        with self.assertRaises(ModelError):
            Runtime(models={"chess": self.weights})

    def test_export_gate_keeps_previous_file(self):
        model = NNUE("chess")
        export(model, self.weights)
        original = self.weights.read_bytes()
        forward = model.forward
        with (
            patch.object(model, "forward", lambda x: forward(x) + 1),
            self.assertRaises(ValueError),
        ):
            export(model, self.weights)
        self.assertEqual(self.weights.read_bytes(), original)

    def test_detect_replaced_shard(self):
        source = ROOT / "examples/chess.jsonl"
        prepare(source, self.shard, "chess", depth=1)

        def replace(_):
            prepare(source, self.shard, "chess", depth=2)

        with self.assertRaisesRegex(ValueError, "shard changed"):
            train(self.shard, "chess", self.ckpt, device="cpu", epochs=2, progress=replace)

    def test_frozen_teacher_and_search(self):
        for variant in ("chess", "xiangqi"):
            model = NNUE(variant)
            with torch.no_grad():
                model.output.weight.zero_()
                model.output.bias.fill_(0.25)
            first = export(model, self.weights)["model_id"]
            with Runtime(threads=2, models={variant: self.weights}) as old:
                with torch.no_grad():
                    model.output.bias.fill_(-0.25)
                second = export(model, self.weights)["model_id"]
                self.assertNotEqual(first, second)
                with Runtime(threads=2, models={variant: self.weights}) as new:
                    for r, key, sign in [(old, first, -1), (new, second, 1), (old, first, -1)]:
                        with (
                            r.game(variant) as game,
                            game.search(depth=1, quiescence=False) as search,
                            game.annotate([], depth=1, quiescence=False) as teacher,
                        ):
                            search.wait()
                            teacher.wait()
                            report = teacher.poll()
                            self.assertEqual(report["model_id"], key)
                            self.assertEqual(report["scores"], [search.poll()["score"]])
                            self.assertEqual(
                                report["scores"], [sign * (100 if variant == "chess" else 150)]
                            )

    def test_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        for v in ("chess", "xiangqi"):
            prepare(ROOT / "examples" / (v + ".jsonl"), self.shard, v, depth=1)
            shape = {"nnue_width": 512, "nnue_hidden": 64, "nnue_hidden2": 32}
            train(self.shard, v, self.ckpt, epochs=1, device="cuda", architecture=shape)
            model, m = train(self.shard, v, self.ckpt, epochs=2, resume=True, device="cuda")
            self.assertEqual(model.architecture, shape)
            self.assertTrue(model.bias.is_cuda)
            self.assertEqual(m["steps"], 2)
            self.assertLess(export(model, self.weights)["max_error"], 0.1)
