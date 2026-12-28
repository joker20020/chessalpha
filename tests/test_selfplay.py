"""M5 native replay contracts and real CPU/GPU training workflows."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from chessalpha.app.studio import Studio
from chessalpha.bindings import EngineError, Runtime
from chessalpha.training import arena, league, registry

HAS_TRAIN = all(importlib.util.find_spec(name) for name in ("torch", "onnx", "onnxruntime"))
INVALID = (ValueError, EngineError)
VARIANTS = ("chess", "xiangqi")


def games(folder):
    for path in sorted(folder.glob("game-*.capv")):
        raw = path.read_bytes()
        assert raw[:8] == b"CAPV0001"
        yield json.loads(raw[16:])


def submit(rt, folder, v="chess", **options):
    cfg = {
        "request_id": "test",
        "games": 2,
        "bootstrap": True,
        "max_plies": 5,
        "simulations": 6,
        "write_queue": 1,
    }
    cfg.update(options)
    with rt.selfplay(v, folder, **cfg) as job:
        if not job.wait(30000):
            raise TimeoutError
        return job.poll()


class NativeReplay(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "回放"
        self.rt = self.enterContext(Runtime(threads=4))

    def test_limits_and_cancellation(self):
        for bad in (
            {"fusion": {"final": {"strategy": "root_verify"}}},
            {"profile": "play"},
            {"parallel": {"active_games": 2, "workers_per_tree": 3}},
            {"rules": "wrong"},
            {"bootstrap": False},
            {"limits": {"time_ms": 20}},
            {"write_queue": 0},
        ):
            with self.assertRaises(INVALID):
                submit(self.rt, self.root, **bad)
        with self.rt.selfplay(
            "chess",
            self.root,
            request_id="long",
            games=10,
            simulations=100000,
            bootstrap=True,
            parallel={"active_games": 2},
        ) as job:
            self.assertFalse(job.wait(1))
            job.cancel()
            self.assertTrue(job.wait(5000))
            self.assertEqual(job.poll()["state"], "cancelled")
        self.assertEqual(list(games(self.root)), [])
        with self.assertRaises(INVALID):
            self.rt.policy_dataset([self.root], "chess")

    def test_native_resume_parallel_replay_and_corruption(self):
        for v in VARIANTS:
            d = self.root / v

            def run(d=d, v=v, **opts):
                return submit(
                    self.rt, d, v, parallel={"active_games": 2, "workers_per_tree": 2}, **opts
                )

            result = run()
            self.assertEqual(result["state"], "done", result)
            manifest = registry.read(d / "manifest.json")
            self.assertTrue(manifest["complete"])
            meta = manifest["meta"]
            self.assertEqual((meta["active_games"], meta["workers_per_tree"]), (2, 2))
            self.assertEqual(meta["plan"]["noise"], 0.25)
            self.assertEqual(meta["plan"]["temperature"], 1)
            self.assertTrue(meta["plan"]["virtual_visits"])
            self.assertEqual(run()["reused"], 2)
            original = (d / "game-0.capv").read_bytes()
            (d / "game-1.capv").unlink()
            self.assertEqual(run()["reused"], 1)
            self.assertEqual(original, (d / "game-0.capv").read_bytes())
            self.assertEqual(run(seed=101)["state"], "failed")
            with self.assertRaises(INVALID):
                self.rt.policy_dataset([d, d], v)
            (d / "game-0.capv").write_bytes(original[:-1])
            self.assertEqual(run()["state"], "failed")

    def test_single_worker_reproducible_and_adjudication(self):
        a = self.root / "a"
        b = self.root / "b"
        for d in (a, b):
            result = submit(
                self.rt, d, threads=1, starts=["7k/8/6K1/8/8/8/8/7R b - - 99 1", "startpos"]
            )
            self.assertEqual(result["state"], "done", result)
        draw, truncated = list(games(a))
        self.assertEqual(list(games(a)), list(games(b)))
        self.assertEqual(draw["result"], "1/2-1/2")
        self.assertEqual(draw["reason"], "move_limit")
        self.assertEqual(truncated["reason"], "truncated")
        for game in (draw, truncated):
            for step in game["steps"]:
                self.assertEqual(step["valid"], game is draw)
                self.assertEqual(step["z"], 0)

    def test_studio_child_cleanup_and_resume(self):
        session = Studio(self.root / "db.sqlite3")
        self.addCleanup(session.close)

        def action(name, **args):
            return session.dispatch("training." + name, dict(variant="chess", **args))

        with self.assertRaises(ValueError):
            action("start", kind="nnue", options={"source": "bad"})
        with self.assertRaises(ValueError):
            action("select", key="../")
        opts = {"bootstrap": True, "plies": 8, "games": 2, "simulations": 4}
        uid = action("start", kind="generate", options=opts)["job"]["uid"]
        action("stop")
        session.trainer.process.wait(30)
        self.assertEqual(action("status")["job"]["state"], "cancelled")
        self.assertEqual(action("resume")["job"]["uid"], uid)
        session.trainer.process.wait(30)
        state = action("status")
        self.assertEqual(state["job"]["state"], "done", state)
        self.assertFalse(state["busy"])
        action("start", kind="generate", options={**opts, "simulations": 100000})
        session.close()
        self.assertFalse(session.trainer.running)


@unittest.skipUnless(HAS_TRAIN, "uv sync --group train or cuda")
class Learning(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_masks_recovery_and_checkpoint_equivalence(self):
        import torch

        from chessalpha.training.fit_policy import buffers, train

        folder = self.root / "replay"
        with Runtime() as rt:
            self.assertEqual(
                submit(rt, folder, starts=["7k/8/6K1/8/8/8/8/7R b - - 99 1", "startpos"])["state"],
                "done",
            )
            with rt.policy_dataset([folder], "chess") as source:
                inputs = buffers("chess", 10)
                with self.assertRaises(INVALID):
                    source.read_into(*inputs[:-1])
                with self.assertRaises(INVALID):
                    source.read_into(*inputs[:4], inputs[1].flatten()[:10])
                self.assertEqual(source.cursor()["rows"], 0)
                n = source.read_into(*inputs)
                self.assertEqual(n, 6)
                _, mask, pi, z, known = (t[:n] for t in inputs)
                self.assertTrue(torch.allclose(pi.sum(1), torch.ones(n)))
                self.assertEqual(pi[~mask.bool()].count_nonzero(), 0)
                self.assertEqual(int(known.sum()), 1)
                self.assertFalse(z.any())
        params = {"device": "cpu", "batch": 2, "epochs": 2}
        chk = self.root / "partial.pt"
        reference, _ = train([folder], "chess", self.root / "full.pt", **params)
        tick = []
        with self.assertRaises(InterruptedError):
            train(
                [folder],
                "chess",
                chk,
                **params,
                progress=lambda **m: tick.append(m),
                stop=lambda: bool(tick),
            )
        with self.assertRaises(ValueError):
            train([folder], "chess", chk, **params, seed=100)
        resumed, metrics = train([folder], "chess", chk, **params)
        self.assertEqual(metrics["value_rows"], 1)
        for a, b in zip(reference.state_dict().values(), resumed.state_dict().values()):
            self.assertTrue(torch.equal(a, b))

    def test_two_rounds_each_variant(self):
        import torch

        from chessalpha.training.fit_policy import buffers

        ids = set()
        for v in VARIANTS:
            home = registry.namespace(self.root, v)
            cuda = v == "xiangqi" and torch.cuda.is_available()
            uid = league.create(
                home,
                "rounds",
                bootstrap=True,
                follow_candidate=True,
                rounds=2,
                simulations=4,
                games=2,
                active=2,
                plies=6,
                eval_plies=2,
                eval_ms=50,
                batch=8,
                device="cuda" if cuda else "cpu",
                amp=cuda,
            )
            job = league.job_dir(home, uid)
            (job / "stop").touch()
            self.assertEqual(league.execute(home, uid)["state"], "cancelled")
            (job / "stop").unlink()
            status = league.execute(home, uid)
            self.assertEqual(status["state"], "done")
            self.assertFalse(status["promoted"])
            self.assertEqual(status["amp"], cuda)
            expected = "bootstrap"
            for i in ("1", "2"):
                folder = job / i
                summary = registry.read(folder / "result.json")
                self.assertEqual(summary["policy_id"], expected)
                self.assertEqual(summary["arena"]["pairs"], 1)
                pair = registry.read(folder / "arena.json")["pairs"][0]
                self.assertEqual([g["candidate_first"] for g in pair["games"]], [True, False])
                with Runtime() as rt, rt.policy_dataset([folder / "replay"], v) as dataset:
                    tensors = buffers(v, 20)
                    n = dataset.read_into(*tensors)
                    self.assertEqual(n, summary["rows"])
                    self.assertTrue(torch.allclose(tensors[2][:n].sum(1), torch.ones(n)))
                for game in games(folder / "replay"):
                    self.assertNotIn(game["id"], ids)
                    ids.add(game["id"])
                    self.assertEqual(game["meta"]["policy_id"], expected)
                    for step in game["steps"]:
                        self.assertEqual(step["d_nodes"], 0)
                        self.assertEqual(step["in_flight"], 0)
                        self.assertEqual(sum(n for _, n in step["visits"]), step["simulations"])
                expected = summary["candidate_id"]
            self.assertEqual(league.execute(home, uid)["candidate_id"], expected)
            self.assertEqual(len(registry.catalog(home)["versions"]), 2)
            first, second = uid + "-1", uid + "-2"
            self.assertEqual(registry.current(home)["selected"], registry.EMPTY)
            registry.select(home, first)
            self.assertFalse(registry.select(home, second, expected=registry.EMPTY))
            registry.select(home, second)
            registry.select(home, first)
            self.assertEqual(registry.current(home)["selected"]["policy"], first)
            (registry.version_dir(home, second) / "model.onnx").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                registry.select(home, second)
            self.assertEqual(registry.current(home)["selected"]["policy"], first)
        self.assertEqual(len(ids), 8)

    def test_failure_after_export_reuses_version_and_games(self):
        from unittest.mock import patch

        home = registry.namespace(self.root, "chess")
        uid = league.create(
            home,
            "rounds",
            rounds=1,
            bootstrap=True,
            games=2,
            plies=3,
            simulations=3,
            eval_plies=2,
            device="cpu",
        )
        folder = league.job_dir(home, uid)
        with (
            patch.object(arena, "evaluate", side_effect=RuntimeError("arena unavailable")),
            self.assertRaisesRegex(RuntimeError, "arena unavailable"),
        ):
            league.execute(home, uid)
        self.assertEqual(registry.read(folder / "status.json")["state"], "failed")
        self.assertEqual(registry.current(home)["selected"], registry.EMPTY)
        version = registry.catalog(home)["versions"][0]
        with patch("chessalpha.training.fit_policy.train", side_effect=AssertionError):
            finished = league.execute(home, uid)
        self.assertEqual(finished["reused"], 2)
        self.assertEqual(finished["candidate_id"], version["id"])
        self.assertEqual(finished["state"], "done")
        self.assertEqual(len(list(games(folder / "1" / "replay"))), 2)
        self.assertEqual(registry.catalog(home)["versions"], [version])

    def test_promotion_gate(self):
        win = {"result": "1-0", "score": 1}
        pairs = [{"games": [win, win]}] * 100
        self.assertFalse(arena.summarize(pairs[:99], [1, 1])["eligible"])
        self.assertFalse(arena.summarize(pairs, [1, 0])["eligible"])
        self.assertTrue(arena.summarize(pairs, [1, 1])["eligible"])
        pairs[0] = {"games": [win, {"result": "*", "score": 0.5}]}
        self.assertFalse(arena.summarize(pairs, [1, 1])["eligible"])
