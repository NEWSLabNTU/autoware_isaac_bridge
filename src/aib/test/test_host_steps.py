"""The hosts' physics step, one source (scensim issue 196). Pure."""
import math
import unittest

_paths = __import__("_paths")  # sys.path, for direct runs
from aib import runner, steptest


class HostStepsTest(unittest.TestCase):
    def test_the_default_frame_is_two_substeps_of_a_fortieth(self):
        n, dt = runner.frame_substeps()
        self.assertEqual(n, 2)
        self.assertTrue(math.isclose(dt, 1 / 40))
        self.assertEqual(runner.FRAME_RATE, 20.0)
        self.assertTrue(math.isclose(runner.PHYSICS_DT, 1 / 40))

    def test_steptest_steps_as_the_runner_does(self):
        n, dt = runner.frame_substeps()
        self.assertEqual(steptest.SUB, n)
        self.assertTrue(math.isclose(steptest.FRAME, 1 / runner.FRAME_RATE))
        self.assertTrue(math.isclose(steptest.FRAME / steptest.SUB, dt))

    def test_other_rates(self):
        self.assertEqual(runner.frame_substeps(20.0, 1 / 60)[0], 3)
        self.assertEqual(runner.frame_substeps(20.0, 1 / 240)[0], 12)
        self.assertEqual(runner.frame_substeps(20.0, 0.1)[0], 1)   # never fewer than one


if __name__ == "__main__":
    unittest.main()
