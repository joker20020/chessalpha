import unittest
from concurrent.futures import ThreadPoolExecutor

from chessalpha.bindings import Runtime, StateError


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.runtime = self.enterContext(Runtime(threads=8))

    def search(self, g, **options):
        with g.search(**options) as job:
            self.assertTrue(job.wait(30000))
            data = job.poll()
            self.assertEqual(data["state"], "done")
            return data

    def test_parallel_reference(self):
        for variant in ("chess", "xiangqi"):
            with self.runtime.game(variant) as g:
                before = g.snapshot()
                reference = self.search(
                    g, threads=1, depth=3, tt=False, pvs=False, ordering=False, lmr=False
                )
                for threads in (1, 2, 4, 8):
                    actual = self.search(g, depth=3, threads=threads, lmr=False)
                    for key in ("score", "depth", "bestmove"):
                        self.assertEqual(reference[key], actual[key], (variant, threads))
                    self.assertGreater(actual["qnodes"], 0)
                    with self.runtime.game(variant, moves=actual["pv"]):
                        pass
                self.assertEqual(before, g.snapshot())

    def test_mate_and_terminal(self):
        cases = [
            ("chess", "7k/8/5KQ1/8/8/8/8/8 w - - 0 1"),
            ("xiangqi", "4k4/9/3R1R3/R8/9/9/9/9/9/3K5 w - - 0 1"),
        ]
        for variant, fen in cases:
            with self.runtime.game(variant, start=fen) as g:
                best = self.search(g, depth=2)
                self.assertEqual(best["score"], 31999)
                g.play(best["bestmove"])
                terminal = self.search(g)
                self.assertEqual(terminal["score"], -32000)
                self.assertEqual(terminal["pv"], [])

    def test_limits_and_flags(self):
        with self.runtime.game() as g:
            for n in (1, 13, 257):
                result = self.search(g, depth=20, nodes=n, request_id="限额")
                self.assertEqual(result["nodes"], n)
                self.assertEqual(result["request_id"], "限额")
                self.assertEqual(result["stop_reason"], "nodes")
                self.assertIn(result["bestmove"], g.snapshot()["legal_moves"])
            result = self.search(g, depth=24, time_ms=50)
            self.assertEqual(result["stop_reason"], "time")
            self.assertLess(result["elapsed_ms"], 1500)
            self.assertEqual(self.search(g, depth=2, quiescence=False)["qnodes"], 0)
            with self.assertRaises(ValueError):
                g.search(threads=9)
            with self.assertRaises(ValueError):
                g.search(depth=0)

    def test_snapshot_history_and_job_ownership(self):
        cycle = ["g1f3", "g8f6", "f3g1", "f6g8"]
        with self.runtime.game(moves=cycle * 2) as g:
            job = self.enterContext(g.search())
            g.undo()
        self.assertTrue(job.wait(5000))
        self.assertEqual(job.poll()["stop_reason"], "threefold")
        with self.assertRaises(StateError):
            self.runtime.close()

    def test_concurrent_wait_and_cancel(self):
        with self.runtime.game() as g, g.search(depth=32) as job:
            self.assertFalse(job.wait(0))
            with g.search(depth=30) as queued:
                queued.cancel()
                self.assertTrue(queued.wait(100))
                self.assertEqual(queued.poll()["state"], "cancelled")
            with ThreadPoolExecutor(max_workers=1) as pool:
                waiting = pool.submit(job.wait, 5000)
                job.cancel()
                job.cancel()
                self.assertTrue(waiting.result())
            self.assertEqual(job.poll()["state"], "cancelled")
            self.assertFalse(job.poll()["bestmove"])
            self.assertEqual(self.search(g, depth=2)["depth"], 2)

    def test_lmr_exercised(self):
        with self.runtime.game() as g:
            result = self.search(g, depth=5, threads=1, quiescence=False)
            self.assertGreater(result["reductions"], 0)
            self.assertGreater(result["tt_hits"], 0)
