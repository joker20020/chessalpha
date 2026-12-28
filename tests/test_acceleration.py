"""Real policy inputs, replay and provider selection for accelerated self-play."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from chessalpha.bindings import ModelError, Runtime
from chessalpha.training import league, registry, settings
from tests.test_selfplay import HAS_TRAIN, submit


class AccelerationSettings(unittest.TestCase):
    def test_cli_help_exposes_acceleration_controls(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "chessalpha.training.league", "--help"], text=True
        )
        for flag in ("--mirror", "--skip-eval", "--inference-gpu"):
            self.assertIn(flag, output)

    def test_old_settings_stay_cpu_and_unaugmented(self):
        cfg = settings.normalize("rounds", {})
        self.assertEqual(cfg["inference_gpu"], -1)
        self.assertFalse(cfg["mirror"])
        for bad in (-2, 0.2, True):
            with self.assertRaises(ValueError):
                settings.normalize("rounds", {"inference_gpu": bad})

@unittest.skipUnless(HAS_TRAIN, "training group required")
class Acceleration(unittest.TestCase):
    def setUp(self):
        import torch

        torch.set_num_threads(2)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_mirror_matches_native_history_mask_and_action_for_both_sides(self):
        import torch

        from chessalpha.training.fit_policy import mirror_positions

        with Runtime() as rt:
            for moves, reflected, action, target in (
                (["b2e2"], ["h2e2"], "b9c7", "h9g7"),
                (["b2e2", "b9c7"], ["h2e2", "h9g7"], "b0c2", "h0g2"),
            ):
                with rt.game("xiangqi", moves=moves) as a, rt.game("xiangqi", moves=reflected) as b:
                    row, expected = a.policy(), b.policy()
                x = torch.tensor([row["planes"]] * 2).view(2, 66, 10, 9)
                mask = torch.tensor([row["mask"]] * 2, dtype=torch.uint8)
                pi = torch.zeros(2, 8100)
                pi[:, row["actions"][action]] = 1
                got = mirror_positions("xiangqi", x, mask, pi, torch.tensor([True, False]))
                self.assertEqual(got[0][0].flatten().tolist(), expected["planes"])
                self.assertEqual(got[1][0].tolist(), expected["mask"])
                self.assertEqual(got[2][0, expected["actions"][target]], 1)
                for original, result in zip((x, mask, pi), got, strict=True):
                    self.assertTrue(torch.equal(original[1], result[1]))

    def test_chess_mirror_promotions_en_passant_and_castling_rights(self):
        import torch

        from chessalpha.training.fit_policy import mirror_positions

        rows, expected, moves = [], [], []
        with Runtime() as rt:
            for fen, history, other, other_history, move, target in (
                ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", [],
                 "3k2r1/7P/8/8/8/8/8/3K4 w - - 0 1", [], "a7b8n", "h7g8n"),
                ("4k3/8/8/8/8/8/6p1/4K2R b - - 0 1", [],
                 "3k4/8/8/8/8/8/1p6/R2K4 b - - 0 1", [], "g2g1b", "b2b1b"),
                ("4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", ["d7d5"],
                 "3k4/4p3/8/3P4/8/8/8/3K4 b - - 0 1", ["e7e5"], "e5d6", "d5e6"),
                ("4k3/8/8/8/8/8/8/4K2R b K - 0 1", [], None, [], "e8d7", "e8d7"),
                ("r3k3/8/8/8/8/8/8/4K3 w q - 0 1", [], None, [], "e1d1", "e1d1"),
                ("startpos", [], None, [], "e2e4", "e2e4"),
            ):
                with rt.game("chess", start=fen, moves=history) as game:
                    rows.append(game.policy())
                with rt.game("chess", start=other or fen, moves=other_history) as game:
                    expected.append(game.policy())
                moves.append((move, target))
        x = torch.tensor([r["planes"] for r in rows]).view(-1, 60, 8, 8)
        mask = torch.tensor([r["mask"] for r in rows], dtype=torch.uint8)
        pi = torch.zeros(len(rows), 4184)
        for i, (move, _) in enumerate(moves):
            pi[i, rows[i]["actions"][move]] = 1
        planes, legal, policy = mirror_positions(
            "chess", x, mask, pi, torch.ones(len(rows), dtype=torch.bool)
        )
        for i, (_, target) in enumerate(moves):
            self.assertEqual(planes[i].flatten().tolist(), expected[i]["planes"])
            self.assertEqual(legal[i].tolist(), expected[i]["mask"])
            self.assertEqual(policy[i, expected[i]["actions"][target]], 1)

    def test_skip_eval_keeps_validated_candidates_and_follows_them(self):
        for variant in ("chess", "xiangqi"):
            home = registry.namespace(self.root, variant)
            opts = dict(
                skip_eval=True, auto_promote=True, mirror=True, device="cpu", batch=4,
                epochs=1, model_channels=8, model_blocks=1, policy_channels=1,
            )
            uid = league.create(
                home, "rounds", rounds=2, games=2, plies=4, simulations=4,
                bootstrap=True, follow_candidate=True, **opts,
            )
            first = league.execute(home, uid)
            self.assertEqual(first["selection"]["policy"], uid + "-1")
            self.assertEqual(first["candidate"], uid + "-2")
            self.assertTrue(league.execute(home, uid)["eval_skipped"])
            standalone = league.create(home, "policy", **opts)
            for status in (first, league.execute(home, standalone)):
                folder = league.job_dir(home, status["uid"])
                self.assertFalse(registry.read(folder / "config.json")["auto_promote"])
                self.assertFalse(list(folder.rglob("arena.json")))
                self.assertEqual(status["state"], "done")
                self.assertTrue(status["eval_skipped"])
                self.assertFalse(status["promoted"])
                self.assertIsNone(status.get("arena"))
                self.assertEqual(registry.current(home)["selected"], registry.EMPTY)
                info = registry.verify(home, status["candidate"], "policy")
                self.assertLess(info["validation"]["max_error"], 1e-4)

    def test_augmented_resume_is_exact_and_cannot_change_mode(self):
        import torch

        from chessalpha.training.fit_policy import train

        with Runtime() as rt:
            submit(rt, self.root, "xiangqi")
        p = self.root / "resume.pt"
        opts = dict(
            batch=3,
            device="cpu",
            updates_per_round=4,
            architecture=dict(model_channels=8, model_blocks=1, policy_channels=1),
        )

        def run(path, **kwargs):
            return train([self.root], "xiangqi", path, **opts, **kwargs)[0].state_dict()

        full = run(self.root / "full.pt", mirror=True)
        plain = run(self.root / "plain.pt", mirror=False)
        self.assertFalse(torch.equal(full["body.0.0.weight"], plain["body.0.0.weight"]))
        steps = []
        with self.assertRaises(InterruptedError):
            run(
                p,
                mirror=True,
                progress=lambda **m: steps.append(m["steps"]),
                stop=lambda: len(steps) == 2,
            )
        with self.assertRaises(ValueError):
            run(p, mirror=False)
        resumed = run(p, mirror=True)
        for key in full:
            self.assertTrue(torch.equal(full[key], resumed[key]), key)

    def test_explicit_cuda_never_silently_runs_cpu(self):
        from chessalpha.training.policy import PolicyValue, export

        path = self.root / "policy.onnx"
        export(PolicyValue("xiangqi", model_channels=8, model_blocks=1), path)
        with self.assertRaisesRegex(ModelError, "CUDA"):
            Runtime(policies={"xiangqi": path}, inference_gpu=127)

    def test_cuda_matches_cpu_and_generates_replay(self):
        from importlib.util import find_spec

        import torch

        capi = Path(find_spec("onnxruntime").origin).parent / "capi"
        if not torch.cuda.is_available() or not list(capi.glob("*providers_cuda.*")):
            self.skipTest("CUDA and onnxruntime-gpu required")
        for variant, move in (("chess", "e2e4"), ("xiangqi", "b2e2")):
            with self.subTest(variant=variant):
                self.check_cuda(variant, move)

    def check_cuda(self, variant, move):
        import torch

        from chessalpha.training.policy import PolicyValue, export

        path = self.root / "policy.onnx"
        export(PolicyValue(variant, model_channels=32, model_blocks=2, wdl=True, moves_left=True), path)
        home = registry.namespace(self.root, variant)
        key = registry.import_model(home, path)
        policies = {variant: path}
        with (
            Runtime(policies=policies) as cpu,
            Runtime(policies=policies, inference_gpu=0, batch_size=8) as gpu,
        ):
            with cpu.game(variant, moves=[move]) as a, gpu.game(variant, moves=[move]) as b:
                ref, got = a.policy(), b.policy()
                self.assertAlmostEqual(ref["value"], got["value"], delta=1e-4)
                self.assertAlmostEqual(ref["moves_left"], got["moves_left"], delta=.005)
                for x, y in zip(ref["wdl"], got["wdl"], strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-4)
                torch.testing.assert_close(
                    torch.tensor(ref["logits"]), torch.tensor(got["logits"]), atol=1e-4, rtol=0
                )
                for move, v in ref["priors"].items():
                    self.assertAlmostEqual(v, got["priors"][move], delta=1e-4)
        job = league.create(
            home, "generate", candidate=key, inference_gpu=0, threads=4,
            active=4, games=4, plies=3, simulations=8,
        )
        status = league.execute(home, job)
        self.assertEqual(status["rows"], 12)
        manifest = registry.read(next(home.rglob("manifest.json")))
        self.assertEqual(manifest["meta"]["batching"]["inference_gpu"], 0)
