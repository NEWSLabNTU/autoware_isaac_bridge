"""The receiver's seed from the ego node's `gnss_noise_seed` parameter (scensim issue 148, the
Isaac half): set between runs, it seeds the next Gnss built; unset, the rig's seed stands.
And the world server's idle spin, which is what lets `ros2 param set` land between runs.
Pure: stand-ins for the ROS side, as test_gnss_noise and test_taken_command."""
import logging
import unittest
from types import SimpleNamespace as NS

import numpy as np

from _paths import RIG  # noqa: F401  (puts aib on the path)
from aib.ros import GNSS_SEED_PARAM, GNSS_SEED_UNSET, EgoRos, gnss_seed_refusal
from aib.sensing import GnssNoise, gnss_noise_settings


class _Pub:
    def publish(self, m):
        pass


def _gnss(seed_from_param, rig_seed=3, enabled=True):
    from aib.isaac.sensors import Gnss
    from aib.rig import Rig

    rig = Rig.load(RIG).sensors["gnss"]
    rig.noise = {"seed": rig_seed, "enabled": enabled}
    ros = NS(m={}, sensor_publisher=lambda s: (_Pub(), _Pub()))
    if seed_from_param is not ...:
        ros.gnss_noise_seed = lambda: seed_from_param
    return Gnss(rig, ros), rig


def _offsets(noise, n=5):
    return np.array([noise.offset() for _ in range(n)])


class GnssSeedFromParamTest(unittest.TestCase):
    def test_a_set_parameter_seeds_the_receiver_over_the_rigs_seed(self):
        g, rig = _gnss(42)
        self.assertEqual(g.noise.seed, 42)
        want = GnssNoise(gnss_noise_settings({**rig.noise, "seed": 42}))
        self.assertTrue(np.array_equal(_offsets(g.noise), _offsets(want)))
        self.assertEqual(rig.noise["seed"], 3)  # the rig is not changed

    def test_an_unset_parameter_keeps_the_rigs_seed(self):
        g, _ = _gnss(None)
        self.assertEqual(g.noise.seed, 3)

    def test_a_ros_side_without_the_parameter_keeps_the_rigs_seed(self):
        g, _ = _gnss(...)
        self.assertEqual(g.noise.seed, 3)

    def test_the_log_line_names_the_seed_and_where_it_came_from(self):
        with self.assertLogs("aib", logging.INFO) as cm:
            _gnss(42)
        line = [m for m in cm.output if "GNSS " in m][0]
        self.assertRegex(line, r"GNSS \S+: error .* seed 42 \(gnss_noise_seed\)$")
        with self.assertLogs("aib", logging.INFO) as cm:
            _gnss(None)
        line = [m for m in cm.output if "GNSS " in m][0]
        self.assertRegex(line, r"seed 3$")


def _ego_ros(value):
    r = EgoRos.__new__(EgoRos)
    r.node = NS(get_parameter=lambda name: NS(name=name, value=value))
    return r


class EgoRosSeedTest(unittest.TestCase):
    def test_the_parameter_reads_as_its_seed_and_unset_as_none(self):
        self.assertEqual(GNSS_SEED_PARAM, "gnss_noise_seed")
        self.assertEqual(_ego_ros(7).gnss_noise_seed(), 7)
        self.assertEqual(_ego_ros(0).gnss_noise_seed(), 0)
        self.assertIsNone(_ego_ros(GNSS_SEED_UNSET).gnss_noise_seed())

    def test_a_negative_value_other_than_unset_is_refused_by_name(self):
        reason = gnss_seed_refusal([NS(name=GNSS_SEED_PARAM, value=-5)])
        self.assertIn("gnss_noise_seed must be an integer >= 0", reason)
        self.assertIn("gnss_noise_seed", gnss_seed_refusal([NS(name=GNSS_SEED_PARAM,
                                                                 value=True)]))
        for ok in (12, 0, GNSS_SEED_UNSET):
            self.assertIsNone(gnss_seed_refusal([NS(name=GNSS_SEED_PARAM, value=ok)]))
        self.assertIsNone(gnss_seed_refusal([NS(name="other", value=-5)]))


class SpinIdleTest(unittest.TestCase):
    def test_spin_idle_runs_ready_callbacks_without_waiting_or_the_lockstep(self):
        r = EgoRos.__new__(EgoRos)
        calls = []
        r.executor = NS(spin_once=lambda timeout_sec: calls.append(timeout_sec))
        r.wait_localized = lambda: self.fail("spin_idle must not wait for the localizer")
        r.spin_idle()
        self.assertTrue(calls)
        self.assertTrue(all(t == 0 for t in calls), calls)


if __name__ == "__main__":
    unittest.main()
