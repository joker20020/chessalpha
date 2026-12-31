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
    def test_deep_relabel_preserves_split_and_resumes(self):
        original = self.make([{"moves": [move], "result": "1-0"}
                              for move in ("a2a3", "b2b3", "c2c3", "d2d3")], depth=0, valid=.25)
        output = self.root / "deeper.cashard"
        cache = self.root / "labels.sqlite3"
        opts = dict(depth=4, threads=2, cache=cache)
        events = []
        with self.assertRaises(InterruptedError):
            prepare(self.shard, output, "chess", **opts,
                    progress=lambda **e: events.append(e),
                    stop=lambda: any(e.get("processed", 0) >= 1 for e in events))
        self.assertFalse(output.exists())
        events.clear()
        marked = prepare(self.shard, output, "chess", **opts, progress=lambda **e: events.append(e))
        self.assertGreater(events[-1]["cached"], 0)
        self.assertEqual(marked["teacher"], "classical-v1")
        self.assertEqual(marked["depth"], 4)
        self.assertEqual(marked["rows"], original["rows"])
        self.assertEqual([(e["id"],e["split"]) for e in marked["games"]],
                         [(e["id"],e["split"]) for e in original["games"]])
        with Runtime() as runtime, runtime.dataset(output, "chess", beta=1) as reader:
            self.assertTrue(any(abs(y)<.9 for _,y in batch(reader)))
        events.clear()
        prepare(self.shard, output, "chess", depth=3, cache=cache, progress=lambda **e: events.append(e))
        self.assertEqual(events[-1]["cached"], 0)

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

    def test_pikafish_train_export_and_search(self):
        for variant in ("xiangqi", "chess"):
            prepare(ROOT / "examples" / (variant + ".jsonl"), self.shard, variant, depth=1)
            shape = dict(nnue_pikafish=True, nnue_width=32, nnue_hidden=13,
                         nnue_hidden2=7, nnue_heads=5, nnue_qat=True)
            net, metrics = train(self.shard, variant, self.ckpt, architecture=shape,
                                 epochs=1, device="cpu")
            self.assertTrue(math.isfinite(metrics["train_loss"]))
            with self.assertRaisesRegex(ValueError, "architecture"):
                train(self.shard, variant, self.ckpt, architecture={"nnue_heads": 2},
                      epochs=2, resume=True, device="cpu")
            net, _ = train(self.shard, variant, self.ckpt, epochs=2, resume=True, device="cpu")
            result = export_checkpoint(self.ckpt, self.weights)
            self.assertIn("-v3-", result["model_id"])
            self.assertLess(result["int8_max_error"], .1)
            self.assertLess(result["max_error"], .1)
            with Runtime(models={variant: self.weights}) as rt, rt.game(variant) as game:
                data = game.evaluate()
                self.assertEqual(data["architecture"], net.architecture)
                for backend, field in (("fp32", "score"), ("int8", "int8_score")):
                    parts = data["breakdown"][backend]
                    self.assertAlmostEqual(sum(parts.values()), data[field], delta=.001)
                self.assertEqual(data["breakdown"]["head"], data["indices"][0][-1] + 1)
                self.assertEqual(data["breakdown"]["relations"], sum(i >= 0 for i in data["indices"][0][32:-1]))
                self.assertEqual(data["indices"][0][-1], 4)
                self.assertGreaterEqual(data["indices"][0][32], 0)
                self.assertLess(abs(data["score"] - data["int8_score"]), 8)
                with game.search(mode="ab", depth=2, quiescence=False, nnue_int8=True) as job:
                    job.wait()
                    self.assertIn(job.poll()["bestmove"], game.snapshot()["legal_moves"])
            bad = bytearray(self.weights.read_bytes())
            struct.pack_into("<I", bad, 56, 17)
            struct.pack_into("<I", bad, 64, zlib.crc32(bad[68:], zlib.crc32(bad[8:64])))
            self.weights.write_bytes(bad)
            with self.assertRaises(ModelError):
                Runtime(models={variant: self.weights})

    def test_pikafish_cursor_and_dataset_shape(self):
        prepare(ROOT / "examples/xiangqi.jsonl", self.shard, "xiangqi", depth=1)
        shape = dict(nnue_pikafish=True, nnue_width=12, nnue_qat=True, nnue_heads=3)
        opts = dict(architecture=shape, epochs=1, batch=2, device="cpu")
        expected, _ = train(self.shard, "xiangqi", self.ckpt, **opts)
        with self.assertRaises(InterruptedError):
            train(self.shard, "xiangqi", self.ckpt, stop=lambda: True, **opts)
        resumed, _ = train(self.shard, "xiangqi", self.ckpt, resume=True, **opts)
        for a, b in zip(expected.parameters(), resumed.parameters()):
            self.assertTrue(torch.equal(a, b))
        with Runtime() as rt, rt.dataset(self.shard, "xiangqi", pika=expected.pika) as data:
            with self.assertRaises(ValueError):
                batch(data)
            ids = torch.empty((1, 2, expected.slots), dtype=torch.int32)
            self.assertEqual(data.read_into(ids, torch.empty(1)), 1)
            with self.assertRaises(ValueError):
                rt.dataset(self.shard, "xiangqi", cursor=data.cursor())

    def test_pikafish_options_and_mirror(self):
        for options in (dict(nnue_width=31), dict(nnue_hidden=1), dict(nnue_heads=17)):
            with self.assertRaises(ValueError):
                NNUE("xiangqi", nnue_pikafish=True, **options)
        net = NNUE("xiangqi", nnue_pikafish=True, nnue_width=31, nnue_hidden=1,
                   nnue_hidden2=0, nnue_heads=1, nnue_pairwise=False, nnue_material=False,
                   nnue_threats=False, nnue_psqt=False, nnue_dual=False, nnue_skip=False)
        export(net, self.weights)
        with Runtime(models={"xiangqi": self.weights}) as rt:
            def view(king, rook):
                fen = f"4k4/9/9/9/9/9/9/9/{rook}/{king} w - - 0 1"
                with rt.game("xiangqi", start=fen) as game:
                    return game.evaluate()["indices"]
            left = view("3K5", "R8")
            right = view("5K3", "8R")
            self.assertEqual(left, right)
            self.assertEqual(len(left[0]), 33)
            self.assertEqual(left[0][-1], 0)

    def test_pikafish_relations_and_routing(self):
        net = NNUE("xiangqi", nnue_pikafish=True, nnue_width=8, nnue_hidden2=1, nnue_heads=16)
        with torch.no_grad():
            for index, head in enumerate(net.heads):
                for param in head.parameters():
                    param.zero_()
                head.output.bias.fill_(index / 100)
        export(net, self.weights)
        with Runtime(models={"xiangqi": self.weights}) as rt:
            def view(rank):
                fen = f"4k4/9/9/9/4p4/9/9/9/{rank}/4K4 w - - 0 1"
                with rt.game("xiangqi", start=fen) as game:
                    data = game.evaluate()
                    row = data["indices"][0]
                    self.assertAlmostEqual(data["score"], 6 * row[-1], places=4)
                    return row, sum(i >= 0 for i in row[32:-1])
            self.assertEqual(view("C2p5")[1], 0)
            self.assertEqual(view("CP1p5")[1], 1)  # cannon over a screen
            self.assertEqual(view("CP1p1p3")[1], 1)
            self.assertEqual(view("CP1p5"), view("5p1PC"))
            self.assertNotEqual(view("R8")[0][-1], view("RRNN5")[0][-1])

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
        for bad in ({"nnue_width": 0}, {"nnue_hidden": True}, {"nnue_hidden2": -1}, {"lr": 1}):
            with self.assertRaises(ValueError):
                NNUE("chess", **bad)
        self.make([{"moves": []}], depth=1)
        train(self.shard, "chess", self.ckpt, epochs=1, device="cpu")
        state = torch.load(self.ckpt, weights_only=True)
        del state["config"]["architecture"]
        torch.save(state, self.ckpt)
        self.assertIn("-v1-", export_checkpoint(self.ckpt, self.weights)["model_id"])
        train(self.shard, "chess", self.ckpt, epochs=2, resume=True, device="cpu")

    def test_wide_nnue_export_and_inference(self):
        # Both input layers exceed the previous fixed scratch buffers.
        net = NNUE("xiangqi", nnue_width=1033, nnue_hidden=2051, nnue_hidden2=273)
        self.assertLess(export(net, self.weights)["max_error"], .1)
        with Runtime(models={"xiangqi": self.weights}) as rt, rt.game("xiangqi") as game:
            data = game.evaluate()
            self.assertLess(abs(data["score"] - data["int8_score"]), 8)

    def test_int8_search_and_reference_across_moves(self):
        torch.manual_seed(123)
        for variant, shape in (("chess", {}), ("xiangqi", {"nnue_width": 73,
                              "nnue_hidden": 37, "nnue_hidden2": 11})):
            net = NNUE(variant, **shape)
            export(net, self.weights)
            with Runtime(models={variant: self.weights}) as rt, rt.game(variant) as game:
                scores = []
                for move in game.snapshot()["legal_moves"]:
                    game.play(move)
                    data = game.evaluate()
                    scores.append(data)
                    self.assertLess(abs(data["int8_score"] - data["score"]), 8)
                    game.undo()
                for fast, field in ((True, "int8_score"), (False, "score")):
                    with game.search(mode="ab", depth=1, quiescence=False, nnue_int8=fast) as job:
                        job.wait()
                        result = job.poll()
                    self.assertEqual(result["nnue_backend"], data["int8_backend"] if fast else "fp32")
                    self.assertEqual(result["score"], max(-round(s[field]) for s in scores))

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

    def test_live_progress_restores_mid_epoch_counts(self):
        prepare(ROOT / "examples/chess.jsonl", self.shard, "chess", depth=1, valid=0.2)
        events = []
        options = dict(
            epochs=2, batch=2, device="cpu", architecture={"nnue_width": 16},
            batch_progress=lambda **e: events.append(e),
        )
        with self.assertRaises(InterruptedError):
            train(self.shard, "chess", self.ckpt, stop=lambda: True, **options)
        last = events[-1]
        self.assertEqual((last["seen"], last["steps"], last["epoch"]), (2, 1, 1))
        events.clear()
        train(self.shard, "chess", self.ckpt, resume=True, **options)
        self.assertEqual(events[0], last)
        self.assertEqual((events[-1]["steps"], events[-1]["update_target"]), (6, 6))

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
            _, multi = train(self.shard, v, self.ckpt, epochs=1, device="cuda", architecture=shape,
                             train_gpus=2)
            self.assertEqual(multi["train_devices"], list(range(min(2, torch.cuda.device_count()))))
            model, m = train(self.shard, v, self.ckpt, epochs=2, resume=True, device="cuda")
            self.assertEqual(model.architecture, shape)
            self.assertTrue(model.bias.is_cuda)
            self.assertEqual(m["steps"], 2)
            self.assertLess(export(model, self.weights)["max_error"], 0.1)
