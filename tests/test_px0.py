"""Px0-style training, self-play isolation, and native search targets."""

import tempfile
import unittest
from pathlib import Path

from chessalpha.bindings import Runtime
from chessalpha.training import league, registry, settings
from tests.test_selfplay import HAS_TRAIN, games, submit

SHAPE = dict(model_channels=8, model_blocks=1, policy_channels=4, value_channels=2,
             value_hidden=16, se_ratio=4, compact_policy=True, wdl=True, moves_left=True)


@unittest.skipUnless(HAS_TRAIN, "training group required")
class Px0(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = self.root / "xiangqi"

    def test_optional_prediction_heads_survive_export_and_search(self):
        import torch
        from chessalpha.training import policy
        from tests.test_mcts import run

        for variant in ("chess", "xiangqi"):
            for wdl, moves in ((False, False), (False, True), (True, False), (True, True)):
                net = policy.PolicyValue(variant, **{**SHAPE, "wdl": wdl, "moves_left": moves})
                file = self.root / "network.onnx"
                names = ["logits", "value"] + (["draw"] if wdl else []) + (["moves_left"] if moves else [])
                self.assertEqual(policy.export(net, file)["outputs"], names)
                home = self.root / variant
                key = registry.import_model(home, file)
                self.assertEqual(registry.verify(home, key, "policy")["outputs"], names)
                with Runtime(policies={variant: file}) as rt, rt.game(variant) as game:
                    raw = game.policy()
                    report = run(game, mode="puct", simulations=6, threads=1)
                    for output in (raw, report):
                        self.assertEqual("moves_left" in output, moves)
                        self.assertEqual("wdl" in output, wdl)
                        if wdl:
                            win, draw, loss = output["wdl"]
                            self.assertAlmostEqual(win - loss, raw["value"], places=5)
                            self.assertAlmostEqual(draw, raw["draw"], places=5)
                            self.assertAlmostEqual(win + draw + loss, 1., places=5)
                        if moves:
                            x = torch.tensor(raw["planes"]).reshape(1, *policy.SHAPES[variant][:3])
                            self.assertAlmostEqual(output["moves_left"], 128 * net(x)[2].item(), delta=.001)

    def test_onnx_optional_names_and_search_backups(self):
        import onnx
        from chessalpha.training import policy
        from tests.test_mcts import run

        file = self.root / "network.onnx"
        policy.export(policy.PolicyValue("xiangqi", **SHAPE), file)
        graph = onnx.load(file)
        onnx.helper.set_model_props(graph, {"chessalpha": "ca-pv-v1-xiangqi"})
        onnx.save(graph, file)
        with Runtime(policies={"xiangqi": file}) as rt, rt.game("xiangqi") as game:
            self.assertIn("wdl", game.policy())
            for mode in ("puct", "hybrid"):
                report = run(game, mode=mode, threads=1, simulations=1, ab_nodes=0,
                             fusion={"tree": {"moves_left_bonus": .05, "draw_bias": .1},
                                     "final": {"strategy": "visits"}})
                game.play(report["bestmove"])
                child = game.policy()
                game.undo()
                searched = report["searched"]
                self.assertAlmostEqual(searched["moves_left"], child["moves_left"] + 1)
                for actual, expected in zip(searched["wdl"], reversed(child["wdl"]), strict=True):
                    self.assertAlmostEqual(actual, expected, places=6)
                self.assertAlmostEqual(report["root_q"], -child["value"])
                self.assertAlmostEqual(report["root_draw"], child["draw"])

    def test_eval_choice_is_frozen_and_local(self):
        from chessalpha.training import nnue

        keys = []
        for width in (8, 16):
            path = self.root / "model.nnue"
            nnue.export(nnue.NNUE("xiangqi", nnue_width=width), path)
            keys.append(registry.import_model(self.home, path))
        registry.select(self.home, keys[0])
        for choice, key in [("current", keys[0]), ("classical", None), (keys[1], keys[1])]:
            uid = league.create(self.home, "generate", selfplay_eval=choice, games=1,
                                threads=1, bootstrap=True, plies=2, simulations=2, nnue_int8=bool(key))
            result = league.execute(self.home, uid)
            manifest = registry.read(league.job_dir(self.home, uid) / "1/replay/manifest.json")
            self.assertEqual(manifest["meta"]["plan"].get("nnue_int8", False), bool(key))
            self.assertEqual(result["selection"]["nnue"], key)
            self.assertEqual(result["model_id"], registry.verify(self.home, key, "nnue")["id"]
                             if key else "classical-v1")
            self.assertEqual(registry.current(self.home)["selected"]["nnue"], keys[0])
        with self.assertRaises(ValueError):
            league.create(self.home, "generate", selfplay_eval="../bad", bootstrap=True)

    def test_pure_rounds_and_resume(self):
        from chessalpha.training.policy import load_weights

        for variant in ("xiangqi", "chess"):
            home = self.root / variant
            uid = league.create(home, "rounds", **SHAPE, selfplay_eval="pure", rounds=2,
                                bootstrap=True, threads=1, games=2, plies=3, simulations=4,
                                epochs=1, batch=3, q_ratio=.25, moves_weight=.1, skip_eval=True,
                                ema_decay=.95, final_lr_ratio=.2, warmup_steps=0, device="cpu",
                                cpuct_factor=1.2, fpu_reduction=.2)
            result = league.execute(home, uid)
            self.assertEqual(result["state"], "done")
            self.assertAlmostEqual(result["lr"], .0001)
            self.assertEqual(result["q_rows"], 12)
            self.assertEqual(result["value_rows"], 0)
            folder = league.job_dir(home, uid)
            game = next(games(folder / "2/replay"))
            plan = game["meta"]["plan"]
            self.assertEqual(plan["mode"], "puct")
            self.assertEqual(plan["fusion"]["tree"]["cpuct_factor"], 1.2)
            self.assertEqual(plan["ab_nodes"], 0)
            self.assertTrue(all(s["b_triggers"] == 0 for s in game["steps"]))
            for s in game["steps"]:
                self.assertLessEqual(abs(s["q"]) + s["draw"], 1.00001)
                self.assertGreater(s["draw"], 0)
            key = uid + "-2"
            info = registry.verify(home, key, "policy")
            self.assertEqual(info["validation"]["outputs"], ["logits", "value", "draw", "moves_left"])
            net = load_weights(variant, registry.version_dir(home, key) / "weights.pt")
            self.assertEqual(net.architecture, SHAPE)
            self.assertEqual(league.execute(home, uid)["candidate"], key)
            new = league.create(home, "rounds", candidate=key)
            cfg = registry.read(league.job_dir(home, new) / "config.json")
            self.assertEqual(settings.architecture(cfg), SHAPE)
            with self.assertRaises(ValueError):
                league.create(home, "rounds", candidate=key, wdl=False)

    def test_extra_replay_targets(self):
        from chessalpha.training.fit_policy import buffers

        with Runtime(threads=1) as rt:
            submit(rt, self.root, starts=["7k/8/6K1/8/8/8/8/7R b - - 99 1", "startpos"])
            batch = buffers("chess", 6, extra=True)
            with rt.policy_dataset([self.root], "chess") as source:
                self.assertEqual(source.read_into(*batch), 6)
            extra = batch[-1]
            self.assertEqual(extra[:, 2].sum().item(), 1)
            self.assertEqual(extra[batch[4].bool(), 1].item(), 1)
            self.assertEqual(extra[batch[4].bool(), 0].item(), 0)

    def test_wdl_mix_and_unknown_outcome(self):
        import torch
        from chessalpha.training.policy import loss

        pred = torch.tensor([[.6, .3, .1], [.1, .2, .7]]).log().requires_grad_()
        # First row is a win mixed with a draw. Second has no Q or outcome.
        score = loss((torch.zeros(2, 1), pred, torch.ones(2, 1)),
                     torch.ones(2, 1), torch.ones(2, 1), torch.tensor([1., 0.]),
                     torch.tensor([1, 0]), extra=torch.tensor([[0., 1., 128.], [2., -1., 0.]]),
                     q_ratio=.25, moves_weight=.5)
        self.assertAlmostEqual(score.item(), -(.75 * pred[0, 0] + .25 * pred[0, 1]).item(), places=6)
        score.backward()
        self.assertEqual(pred.grad[1].abs().sum().item(), 0)

    def test_ema_resume_matches_uninterrupted_and_legacy_targets(self):
        import torch
        from chessalpha.training import fit_policy, policy

        with Runtime(threads=1) as rt:
            submit(rt, self.root, starts=["7k/8/6K1/8/8/8/8/7R b - - 99 1", "startpos"])
        opts = dict(architecture=SHAPE, device="cpu", epochs=2, batch=2, q_ratio=.25,
                    ema_decay=.99, moves_weight=.3, mirror=True)
        expected, metrics = fit_policy.train([self.root], "chess", self.root / "all.pt", **opts)
        part = self.root / "part.pt"
        events = []
        with self.assertRaises(InterruptedError):
            fit_policy.train([self.root], "chess", part, **opts,
                             progress=lambda **data: events.append(data), stop=lambda: len(events) == 2)
        resumed, actual = fit_policy.train([self.root], "chess", part, **opts)
        self.assertEqual(metrics, actual)
        for name, tensor in expected.state_dict().items():
            self.assertTrue(torch.equal(tensor, resumed.state_dict()[name]), name)
        loaded = policy.load_weights("chess", part)
        for name, tensor in expected.state_dict().items():
            self.assertTrue(torch.equal(tensor, loaded.state_dict()[name]), name)
        logits = torch.tensor([[2., 1., 0.]])
        fallback = policy.loss((torch.zeros(1, 1), logits), torch.ones(1, 1),
                               torch.ones(1, 1), torch.tensor([-1.]), torch.ones(1),
                               q_ratio=1.)
        self.assertAlmostEqual(fallback.item(), -logits.log_softmax(1)[0, 2].item())

    def test_cuda_px0_preset(self):
        import torch
        from importlib.util import find_spec

        capi = Path(find_spec("onnxruntime").origin).parent / "capi"
        if not torch.cuda.is_available() or not list(capi.glob("*providers_cuda.*")):
            self.skipTest("CUDA and onnxruntime-gpu required")
        uid = league.create(
            self.home, "rounds", selfplay_eval="pure", bootstrap=True, rounds=2, games=4,
            threads=4, active=4, simulations=8, plies=4, batch=8, epochs=1, skip_eval=True,
            inference_gpu=0, device="cuda", amp=True, ema_decay=.99, mirror=True, q_ratio=.25,
            model_channels=128, model_blocks=10, se_ratio=8, compact_policy=True, wdl=True,
            moves_left=True, policy_channels=32, value_channels=8, value_hidden=128,
        )
        result = league.execute(self.home, uid)
        self.assertEqual(result["device"], "cuda")
        self.assertTrue(result["amp"])
        self.assertGreater(result["q_rows"], 0)
        self.assertEqual(result["state"], "done")

    def test_active_policy_can_be_bypassed_without_unselecting(self):
        from chessalpha.training import policy

        path = self.root / "external.onnx"
        policy.export(policy.PolicyValue("xiangqi", **SHAPE), path)
        key = registry.import_model(self.home, path)
        registry.select(self.home, key)
        uid = league.create(self.home, "rounds", candidate="scratch", selfplay_eval="pure",
                            **SHAPE, rounds=2, games=1, plies=2, simulations=2, threads=1,
                            device="cpu", epochs=1, skip_eval=True)
        status = league.execute(self.home, uid)
        first = registry.read(league.job_dir(self.home, uid) / "1/result.json")
        self.assertIsNone(first["selection"]["policy"])
        self.assertEqual(status["selection"]["policy"], uid + "-1")
        self.assertEqual(registry.current(self.home)["selected"]["policy"], key)

    def test_root_q_uses_all_real_visits(self):
        from tests.test_mcts import run
        from chessalpha.training import policy

        path = self.root / "model.onnx"
        policy.export(policy.PolicyValue("xiangqi", **SHAPE), path)
        with Runtime(threads=3, policies={"xiangqi": path}) as rt, rt.game("xiangqi") as game:
            report = run(game, mode="puct", profile="selfplay", simulations=60, threads=3,
                         temperature=1.5, fusion={"tree": {"fpu_reduction": .2, "cpuct_factor": 1.5}})
            self.assertTrue(report["sample_valid"])
            self.assertEqual(report["in_flight"], 0)
            self.assertAlmostEqual(report["root_q"], sum(e["w"] for e in report["visits"]) / 60)
            self.assertGreaterEqual(report["root_draw"], 0)
            self.assertEqual(report["b_nodes"], 0)

    def test_nnue_override_survives_round_change_and_resume(self):
        from chessalpha.training import nnue

        path = self.root / "model.nnue"
        identity = nnue.export(nnue.NNUE("xiangqi", nnue_width=8), path)["model_id"]
        chosen = registry.import_model(self.home, path)
        uid = league.create(self.home, "rounds", selfplay_eval=chosen, bootstrap=True,
                            rounds=2, games=1, plies=3, simulations=3, threads=1, device="cpu",
                            **SHAPE, q_ratio=.25, epochs=1, skip_eval=True)
        for _ in range(2):
            status = league.execute(self.home, uid)
            self.assertEqual(status["model_id"], identity)
            self.assertEqual(status["selection"]["nnue"], chosen)
            self.assertEqual(status["selection"]["policy"], uid + "-1")
        self.assertEqual(registry.current(self.home)["selected"], registry.EMPTY)
