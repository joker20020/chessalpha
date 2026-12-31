"""User-facing options reach native replay/search, optimizers and resumed jobs."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chessalpha.bindings import Runtime
from chessalpha.training import league, registry, settings
from tests.test_selfplay import HAS_TRAIN, INVALID, games, submit


class Parameters(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = registry.namespace(self.root, "chess")

    def test_invalid_settings(self):
        for opts in (
            {"lr": float("nan")},
            {"batch": 1.5},
            {"tt": 1},
            {"beta": -1},
            {"threads": 3, "active": 2, "workers_per_tree": 2},
            {"active": 3, "games": 2},
            {"warmup_samples": 11, "replay_capacity": 10},
            {"warmup_samples": 17, "replay_rounds": 1, "games": 4, "plies": 4, "adaptive_warmup": False},
            {"policy_weight": 0, "value_weight": 0},
            {"keep_checkpoints": 0},
            {"inference_batch": -1},
            {"batch": 0},
            {"policy_channels": 0},
            {"lr": 0},
            {"weight_decay": float("inf")},
            {"adam_beta2": 1.0},
            {"min_pairs": 0},
            {"lmr_reduction": 0},
            {"starts": []},
            {"bad": 1},
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                settings.normalize("rounds", opts)
        self.assertEqual(settings.defaults("generate")["rounds"], 1)
        settings.normalize("rounds", dict(rounds=2, warmup_samples=17, replay_rounds=1, games=4, plies=4))

    def test_extended_paired_openings(self):
        from chessalpha.training import arena
        with Runtime() as runtime:
            starts = arena.openings(runtime, "chess", 405)
            self.assertEqual(starts[:4], arena.openings(runtime, "chess", 4))
            self.assertEqual(len(set(map(tuple, starts))), 405)
            self.assertEqual(len(starts[400]), 3)

    def test_training_scales_and_thresholds(self):
        values = dict(rounds=10001, epochs=12000, batch=4096, shuffle_rows=65536,
                      model_blocks=40, model_channels=384, policy_channels=96,
                      value_channels=64, value_hidden=2048, se_ratio=128,
                      inference_batch=512, queue_size=8192, train_threads=80,
                      lr=1e-12, weight_decay=1.2, policy_weight=200., tree_weight=6.,
                      depth=80, leaf_depth=48, pairs=450, min_pairs=4, min_score=.45)
        cfg = settings.normalize("rounds", values)
        self.assertEqual({k: cfg[k] for k in values}, values)
        self.assertEqual(settings.normalize("rounds", {})["min_pairs"], 100)
        self.assertEqual(registry.version_dir(self.home, "a"*32 + "-10001").name, "a"*32 + "-10001")

    @unittest.skipUnless(HAS_TRAIN, "requires training dependencies")
    def test_large_batch_and_policy_channels_in_job(self):
        from chessalpha.training import policy
        uid = league.create(self.home, "rounds", rounds=1, bootstrap=True, games=1, active=1,
                            threads=1, simulations=2, plies=3, train_threads=1, device="cpu",
                            batch=2048, shuffle_rows=20000, inference_batch=256, queue_size=8192,
                            starts=["7k/8/6K1/8/8/8/8/7R b - - 99 1"], skip_eval=True,
                            compact_policy=True, model_channels=8, model_blocks=1, se_ratio=128,
                            policy_channels=64, value_channels=48, value_hidden=1025, epochs=1)
        status = league.execute(self.home, uid)
        self.assertEqual(status["state"], "done", status.get("error"))
        folder = registry.version_dir(self.home, status["candidate"])
        net = policy.load_weights("chess", folder/"weights.pt")
        self.assertEqual(net.architecture["policy_channels"], 64)
        with Runtime(policies={"chess": folder/"model.onnx"}, batch_size=256, queue_size=8192) as rt:
            with rt.game("chess") as game:
                self.assertTrue(game.policy()["priors"])

    def test_round_window_and_capacity_compose(self):
        window = league.ReplayWindow({"replay_rounds": 2, "replay_capacity": 10})
        self.assertEqual(window.append("a", 12), 10)
        self.assertEqual(window.append("b", 4), 10)
        self.assertEqual(window.paths(), ["a", "b"])
        self.assertEqual(window.append("c", 2), 6)
        self.assertEqual(window.paths(), ["b", "c"])
        self.assertEqual(window.append("d", 10), 10)
        self.assertEqual(window.paths(), ["d"])

    def test_generation_only_and_insufficient_warmup(self):
        opts = {
            "bootstrap": True,
            "games": 1,
            "active": 1,
            "threads": 1,
            "simulations": 2,
            "plies": 3,
            "starts": ["7k/8/6K1/8/8/8/8/7R b - - 99 1"],
        }
        uid = league.create(self.home, "generate", rounds=3, **opts)
        self.assertEqual(league.execute(self.home, uid)["round"], 3)
        uid = league.create(self.home, "rounds", rounds=2, warmup_samples=4, **opts)
        status = league.execute(self.home, uid)
        self.assertEqual((status["phase"], status["replay_rows"]), ("warmup", 2))
        self.assertFalse(registry.catalog(self.home)["versions"])
        self.assertTrue(league.execute(self.home, uid)["warming_up"])

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_fifo_cuts_inside_game_with_history(self):
        import torch

        from chessalpha.training.fit_policy import buffers

        with Runtime() as rt:
            submit(rt, self.root)
            last = list(games(self.root))[-1]
            with rt.game("chess", moves=[s["move"] for s in last["steps"][:-1]]) as g:
                expected = g.policy()["planes"]
            tensors = buffers("chess", 4)
            with rt.policy_dataset([self.root], "chess", capacity=1, shuffle_rows=2) as data:
                self.assertEqual(data.read_into(*tensors), 1)
                torch.testing.assert_close(
                    tensors[0][0].flatten(), torch.tensor(expected, dtype=torch.float32)
                )
                cursor = data.cursor()
                self.assertEqual(data.read_into(*tensors), 0)
            with self.assertRaises(INVALID):
                rt.policy_dataset([self.root], "chess", capacity=2, shuffle_rows=2, cursor=cursor)

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_resume_mid_warmup_exact_weights(self):
        import torch

        from chessalpha.training.fit_policy import train

        with Runtime() as rt:
            submit(rt, self.root)
        path = self.root / "partial.pt"
        options = {
            "device": "cpu",
            "batch": 2,
            "lr": 0.003,
            "warmup_steps": 3,
            "grad_clip": 1.0,
            "updates_per_round": 5,
            "replay_capacity": 5,
            "shuffle_rows": 3,
            "lr_decay": 0.9,
            "save_every": 2,
            "save_epochs": 0,
            "keep_checkpoints": 2,
            "threads": 1,
        }
        reference, _ = train([self.root], "chess", self.root / "full.pt", **options)
        rates = []
        with self.assertRaises(InterruptedError):
            train(
                [self.root],
                "chess",
                path,
                **options,
                progress=lambda **m: rates.append(m["lr"]),
                stop=lambda: len(rates) == 2,
            )
        resumed, metrics = train(
            [self.root], "chess", path, **options, progress=lambda **m: rates.append(m["lr"])
        )
        self.assertEqual(metrics["steps"], 5)
        for actual, expected in zip(rates, [0.001, 0.002, 0.003, 0.0027, 0.0027], strict=True):
            self.assertAlmostEqual(actual, expected)
        for a, b in zip(
            reference.state_dict().values(), resumed.state_dict().values(), strict=True
        ):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(len(list(self.root.glob("partial.pt*"))), 2)
        with self.assertRaises(ValueError):
            train([self.root], "chess", path, **{**options, "warmup_steps": 1})

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_nnue_reports_training_and_validation_between_epochs(self):
        from chessalpha.training.data import prepare

        shard = self.root / "split.cashard"
        header = prepare(league.ROOT / "examples/chess.jsonl", shard, "chess", depth=1, valid=0.2)
        self.assertEqual(header["rows"], {"train": 5, "valid": 1})
        uid = league.create(self.home, "nnue", source=shard, batch=2, epochs=2, device="cpu")
        events = []

        def capture(path, data):
            if path.name == "status.json" and data["phase"] in ("train", "validate"):
                events.append(data.copy())
            registry.write(path, data)

        with patch.object(league, "write", capture):
            status = league.execute(self.home, uid)
        self.assertEqual((status["state"], status["steps"], status["update_target"]), ("done", 6, 6))
        live = [e for e in events if e.get("epochs") == 2 and e.get("epoch")]
        self.assertTrue(any(e["steps"] == 1 and e["seen"] == 2 and e["epoch"] == 1 for e in live))
        self.assertTrue(any(e["phase"] == "validate" and e["valid_seen"] == 1 for e in live))
        totals = [(e["epoch"] - 1) * 6 + e["seen"] + e["valid_seen"] for e in live]
        self.assertEqual(totals, sorted(totals))
        self.assertEqual(totals[-1], 12)

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_nnue_controls(self):
        import torch

        shape = dict(nnue_width=128, nnue_hidden=48, nnue_hidden2=16)
        uid = league.create(
            self.home,
            "nnue",
            **shape,
            seed=127,
            depth=1,
            valid=0.0,
            threads=1,
            device="cpu",
            tt_entries=1025,
            q_depth=3,
            pvs=False,
            batch=1,
            save_every=2,
            save_epochs=0,
            keep_checkpoints=2,
            weight_decay=0.03,
            adam_beta1=0.75,
            warmup_steps=10,
            lr=0.003,
            epochs=1,
        )
        status = league.execute(self.home, uid)
        self.assertEqual(registry.catalog(self.home)["versions"][0]["architecture"], shape)
        folder = league.job_dir(self.home, uid) / "1"
        with (folder / "samples.bin").open("rb") as f:
            size = struct.unpack("<8sII", f.read(16))[1]
            header = json.loads(f.read(size))
        self.assertEqual(header["seed"], 127)
        self.assertEqual(status["update_target"], header["rows"]["train"])
        self.assertEqual(status["valid_seen"], 0)
        self.assertEqual(header["search"]["tt_entries"], 1025)
        self.assertFalse(header["search"]["pvs"])
        self.assertEqual(len(list(folder.glob("train.pt*"))), 2)
        opt = torch.load(folder / "train.pt", weights_only=True)["optimizer"]["param_groups"][0]
        self.assertAlmostEqual(opt["lr"], 0.003 * status["steps"] / 10)
        self.assertEqual((opt["weight_decay"], opt["betas"][0]), (0.03, 0.75))

    @unittest.skipUnless(HAS_TRAIN, "training group required")
    def test_rounds_budget_and_native_settings(self):
        uid = league.create(
            self.home,
            "rounds",
            bootstrap=True,
            follow_candidate=True,
            rounds=3,
            games=2,
            active=2,
            threads=4,
            workers_per_tree=2,
            simulations=5,
            plies=3,
            replay_capacity=8,
            replay_rounds=0,
            warmup_samples=7,
            updates_per_round=4,
            batch=3,
            device="cpu",
            save_every=2,
            save_epochs=0,
            keep_checkpoints=3,
            eval_plies=2,
            eval_ms=250,
            eval_simulations=5,
            eval_verify=True,
            verify_top=4,
            virtual_loss=1.7,
            moves_left_bonus=.04,
            draw_bias=-.05,
            tt=False,
            lmr=False,
            q_depth=3,
            leaf_depth=3,
            on_capture=False,
            inference_batch=3,
            batch_us=350,
            queue_size=23,
        )
        job = league.job_dir(self.home, uid)
        self.assertEqual(league.execute(self.home, uid)["state"], "done")
        self.assertTrue(registry.read(job / "1/result.json")["warming_up"])
        for n in ("2", "3"):
            result = registry.read(job / n / "result.json")
            self.assertEqual((result["steps"], result["replay_rows"]), (4, 8))
        plan = registry.read(job / "3/replay/generation.json")
        self.assertEqual(plan["batching"], {"batch_size": 3, "queue_size": 23, "batch_us": 350})
        self.assertEqual(plan["workers_per_tree"], 2)
        self.assertEqual(plan["plan"]["virtual_loss"], 1.7)
        self.assertEqual(plan["plan"]["q_depth"], 3)
        self.assertFalse(plan["plan"]["tt"])
        self.assertFalse(plan["plan"]["lmr"])
        self.assertFalse(plan["plan"]["fusion"]["leaf"]["on_capture"])
        self.assertEqual(plan["plan"]["fusion"]["final"]["strategy"], "visit_sample")
        spec = registry.read(job / "3/arena.json")["spec"]
        self.assertEqual(spec["search"]["fusion"]["final"]["top_k"], 4)
        for fusion in (plan["plan"]["fusion"], spec["search"]["fusion"]):
            self.assertEqual(fusion["tree"]["moves_left_bonus"], .04)
            self.assertEqual(fusion["tree"]["draw_bias"], -.05)
        self.assertEqual(len(list(job.rglob("train.pt*"))), 3)
        self.assertEqual(league.execute(self.home, uid)["candidate"], uid + "-3")
