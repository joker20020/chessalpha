"""Exhaust all 729 six-visit streams on three actions, including stable ties."""
from itertools import product
import unittest

from .sampling import blocks, draw


class VisitSampling(unittest.TestCase):
    def test_law_and_values(self):
        for actions in product(range(3), repeat=6):
            for ends in ((2, 4, 6), (1, 4, 5, 6)):
                snapshots = [(tuple(actions[:n].count(i) for i in range(3)),
                              sum(a - 1 for a in actions[:n])) for n in ends]
                ref, total = snapshots[-1]
                for greedy in (False, True):
                    samples = [draw(snapshots, 6, t, greedy) for t in range(6)]
                    for i, count in enumerate(ref):
                        self.assertAlmostEqual(sum(b.counts[i] / b.size for b in samples), count)
                    self.assertAlmostEqual(sum(b.q for b in samples), total)
                    for t, b in enumerate(samples):
                        self.assertLessEqual(b.stop-b.size, t)
                        self.assertLess(t, b.stop)
                        self.assertEqual(b.leader, ref.index(max(ref)) if greedy else None)

    def test_laziness_and_stable_ties(self):
        def snapshots():
            yield (2, 0), 0
            raise AssertionError("no further simulations needed")

        self.assertEqual(draw(snapshots(), 4, 1, True).leader, 0)
        sample = draw([((0, 2), 0), ((2, 2), 0)], 4, 0, True)
        self.assertEqual((sample.stop, sample.leader), (4, 0))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            draw([], 4, 4)
        for snapshots in ([((1, 0), 0)], [((1, 0), 2)], [((1, 0), 0), ((0, 4), 0)]):
            with self.assertRaises(ValueError):
                list(blocks(snapshots, 4, False))
