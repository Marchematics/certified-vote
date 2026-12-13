"""Unit cases for reusable certificates. Run from the directory of the module."""
import unittest

from scale_queries import all_scales, requested_scales


class ScaleQueries(unittest.TestCase):
    def test_shortest_prefix(self):
        values = [.3, .8, .6, .2, .1]
        # A needs its second score to dominate the singleton B.
        self.assertEqual(all_scales("AABAC", values.__getitem__),
                         {0: .3, 1: .8, 2: .6, 4: .1})

    def test_identical_lists_need_priority(self):
        values = [.5, .5, .1]
        self.assertEqual(len(all_scales("ABA", values.__getitem__)), 2)
        self.assertEqual(len(all_scales("BAA", values.__getitem__)), 3)

    def test_changing_winner(self):
        values = [.6, .6, .8]
        self.assertEqual(len(all_scales("AAB", values.__getitem__)), 3)
        log = []

        def query(i):
            self.assertNotIn(i, log)
            log.append(i)
            return values[i]

        requests = requested_scales("AAB", [1, 1, 3], query,
                                    [lambda x: x, lambda x: x**3, lambda x: x])
        self.assertEqual(next(requests), ("A", 2))
        self.assertEqual(log, [0, 1])
        self.assertEqual(list(requests), [("B", 5), ("A", 5)])
        self.assertEqual(log, [0, 1, 2])

    def test_single_answer(self):
        self.assertEqual(all_scales("AAA", self.fail), {})
        self.assertEqual(list(requested_scales("A", [1], self.fail, [float])),
                         [("A", 0)])

    def test_zero_does_not_break_tie(self):
        values = [.5, .5, 0., .1]
        self.assertEqual(len(all_scales("BAAA", values.__getitem__)), 4)


if __name__ == "__main__":
    unittest.main()
