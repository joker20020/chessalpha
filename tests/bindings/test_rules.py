import unittest

from chessalpha.bindings import Runtime, StateError


class Rules(unittest.TestCase):
    def setUp(self):
        self.runtime = self.enterContext(Runtime())

    def game(self, fen="startpos", variant="chess", moves=()):
        return self.enterContext(self.runtime.game(variant, start=fen, moves=moves))

    def xq(self, fen="startpos", moves=()):
        return self.game(fen, "xiangqi", moves)

    def roundtrip(self, game, move):
        before = game.snapshot()
        game.play(move)
        after = game.snapshot()
        restored = self.game(after["fen"], after["variant"]).snapshot()
        for key in ("fen", "hash", "turn", "in_check"):
            self.assertEqual(after[key], restored[key])
        game.undo()
        self.assertEqual(before, game.snapshot())
        return after

    def test_perft_divide(self):
        for variant, expected in (("chess", 197281), ("xiangqi", 3290240)):
            game = self.game(variant=variant)
            snap = game.snapshot()
            self.assertEqual(game.perft(0, divide=True)["nodes"], 1)
            counts = game.perft(4, divide=True)
            self.assertEqual(counts["nodes"], expected)
            self.assertEqual(sum(counts["divide"].values()), expected)
            self.assertEqual(set(counts["divide"]), set(snap["legal_moves"]))
            self.assertEqual(game.snapshot(), snap)

    def test_kiwipete(self):
        g = self.game("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
        self.assertEqual([g.perft(d)["nodes"] for d in range(1, 4)], [48, 2039, 97862])

    def test_castling_and_rook_capture(self):
        g = self.game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertIn("/R4RK1 b kq", self.roundtrip(g, "e1g1")["fen"])
        self.assertIn("/2KR3R b kq", self.roundtrip(g, "e1c1")["fen"])
        self.assertIn(" b Kk ", self.roundtrip(g, "a1a8")["fen"])
        g.play("e1c1")
        self.assertTrue(self.roundtrip(g, "e8g8")["fen"].startswith("r4rk1"))
        for top in ("k4r2", "k3r3", "k5r1"):
            g = self.game(top + "/8/8/8/8/8/8/4K2R w K - 0 1")
            self.assertNotIn("e1g1", g.snapshot()["legal_moves"])

    def test_en_passant_with_pin_and_expiry(self):
        g = self.game(moves=["e2e4", "a7a6", "e4e5", "d7d5"])
        self.assertIn(" w KQkq d6 ", g.snapshot()["fen"])
        self.assertEqual(self.roundtrip(g, "e5d6")["fen"],
                         "rnbqkbnr/1pp1pppp/p2P4/8/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3")
        g.play("a2a3")
        self.assertIn(" b KQkq - ", g.snapshot()["fen"])
        pinned = self.game("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
        self.assertNotIn("e5d6", pinned.snapshot()["legal_moves"])

    def test_promotions(self):
        g = self.game("1r5k/P7/8/8/8/8/8/4K3 w - - 0 1")
        for piece in "qrbn":
            self.assertTrue(self.roundtrip(g, "a7a8"+piece)["fen"].startswith(piece.upper()))
            self.assertTrue(self.roundtrip(g, "a7b8"+piece)["fen"].startswith("1"+piece.upper()))
        with self.assertRaises(ValueError):
            g.play("a7a8")

    def test_mate_and_draws(self):
        g = self.game(moves=["f2f3", "e7e5", "g2g4", "d8h4"])
        self.assertEqual(g.snapshot()["result"], "0-1")
        self.assertEqual(g.snapshot()["reason"], "checkmate")
        with self.assertRaises(StateError):
            g.play("a2a3")
        g.undo()
        self.assertEqual(g.snapshot()["result"], "*")
        for fen, reason in (
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "stalemate"),
            ("7k/8/8/8/8/8/8/3BK3 w - - 0 1", "insufficient_material"),
            ("7k/8/8/8/8/8/8/R3K3 w - - 100 51", "move_limit"),
        ):
            s = self.game(fen).snapshot()
            self.assertEqual((s["result"], s["reason"]), ("1/2-1/2", reason))
            self.assertEqual(s["legal_moves"], [])

    def test_repetition_and_undo(self):
        for variant, cycle in (("chess", ["g1f3", "g8f6", "f3g1", "f6g8"]),
                               ("xiangqi", ["b0c2", "b9c7", "c2b0", "c7b9"])):
            g = self.game(variant=variant, moves=cycle*2)
            self.assertEqual(g.snapshot()["reason"], "threefold")
            g.undo()
            self.assertEqual(g.snapshot()["result"], "*")
            g.play(cycle[-1])
            self.assertEqual(g.snapshot()["reason"], "threefold")

    def test_xq_flying_kings_and_palace(self):
        g = self.xq("4k4/9/9/9/4R4/9/9/9/9/4K4 b - - 0 1")
        self.assertTrue(g.snapshot()["in_check"])
        g = self.xq("4k4/9/9/9/4N4/9/9/9/9/4K4 w - - 0 1")
        self.assertFalse(any(m.startswith("e5") for m in g.snapshot()["legal_moves"]))
        g = self.xq("5k3/9/9/9/9/9/9/3K5/9/9 w - - 0 1")
        self.assertEqual(set(g.snapshot()["legal_moves"]), {"d2d1", "d2e2"})

    def test_xq_horse_elephant_and_advisor(self):
        g = self.xq("5k3/9/9/9/9/9/9/9/1P1P5/1NBAK4 w - - 0 1")
        moves = g.snapshot()["legal_moves"]
        self.assertNotIn("b0c2", moves)
        self.assertNotIn("c0e2", moves)
        self.assertIn("d0e1", moves)
        self.assertNotIn("d0c1", moves)
        g = self.xq("5k3/9/9/9/9/2B6/9/9/9/4K4 w - - 0 1")
        self.assertNotIn("c4e6", g.snapshot()["legal_moves"])
        self.assertIn("c4e2", g.snapshot()["legal_moves"])

    def test_xq_cannon(self):
        g = self.xq("5k3/9/r8/9/p8/9/9/C8/9/4K4 w - - 0 1")
        moves = g.snapshot()["legal_moves"]
        self.assertIn("a2a4", moves)
        self.assertNotIn("a2a5", moves)
        self.assertNotIn("a2a6", moves)
        self.assertIn("a2a7", moves)
        self.assertTrue(self.roundtrip(g, "a2a7")["fen"].endswith(" b - - 0 1"))

    def test_xq_pawn_and_clock(self):
        g = self.xq("5k3/9/9/9/2P6/4P4/9/9/9/4K4 w - - 119 61")
        moves = g.snapshot()["legal_moves"]
        self.assertIn("c5b5", moves)
        self.assertNotIn("c5c4", moves)
        self.assertNotIn("e4d4", moves)
        self.assertEqual(self.roundtrip(g, "e4e5")["reason"], "move_limit")

    def test_xq_stalemate_and_checkmate(self):
        for row, reason in (("R8", "stalemate"), ("R3R4", "checkmate")):
            g = self.xq(f"4k4/{row}/3R1R3/9/9/9/9/9/9/3K5 b - - 0 1")
            s = g.snapshot()
            self.assertEqual((s["result"], s["reason"]), ("1-0", reason))

    def test_xq_perpetual_check(self):
        cycle = ["d7e7", "e9d9", "e7d7", "d9e9"]
        g = self.xq("4k4/9/3R5/9/9/9/9/9/9/5K3 w - - 0 1", cycle*2)
        self.assertEqual(g.snapshot()["reason"], "perpetual_check")
        self.assertEqual(g.snapshot()["result"], "0-1")
