"""scensim issue 43 (doc-185): with `point_format: xyzircaedt` a scan's point times are the
render's, not the read frame's.

The RTX annotator's per-point times belong to the frame the data is read in, `latency` frames
after the one it was rendered in. aib stamped the scan at the earliest of them (0.1 s late at
20 Hz frames, latency 2) and handed them to `motion_distort`, whose track ends at the read
frame: every point took the last pose, so the cloud moved as a whole by v x 0.1 s and nothing
moved within the revolution. The user's ruling (2026-12-10, O1): each point's time is the
render's plus its offset within the revolution, and the header is the render frame's stamp.
scensim #46's render lag ((n - 1) substeps) is not re-based here.

`Lidar._msg` with stand-ins for the annotator and ROS; no Isaac.
"""
import collections
import unittest
from types import SimpleNamespace

import numpy as np

from aib.sensing import ScanGate

V = 4.5  # m/s along x, as issue 169's probe case B
FRAME_DT, LATENCY = 0.05, 2
CLOCK = 5.0  # the read frame's world time
T_REF = CLOCK - LATENCY * FRAME_DT  # the render frame's, 4.9 s


class _Annotator:
    def __init__(self, xyz, ts_ns):
        self.d = {"data": np.asarray(xyz, dtype=np.float32),
                  "info": {"timestamp": np.asarray(ts_ns, dtype=np.uint64)}}

    def get_data(self):
        return self.d


class _Msg:
    def __init__(self, **kw):
        self.header = SimpleNamespace(stamp=None, frame_id=None)
        self.__dict__.update(kw)


class _PF(_Msg):
    FLOAT32, UINT8, UINT16, UINT32 = 7, 2, 4, 6


def _lidar(xyz, ts_ns):
    from aib.isaac.sensors import Lidar

    li = Lidar.__new__(Lidar)
    li.annotator = _Annotator(xyz, ts_ns)
    li.rig = SimpleNamespace(name="top", frame="lidar_top")
    li.profile, li.table, li.scan, li.jitter = None, None, None, None
    li.per_scan, li.gate = False, ScanGate()
    li.point_format, li.point_times, li.distort = "xyzircaedt", True, True
    li.channels, li.rings = 128, False
    li.deltas, li.q_emit = collections.deque(), (1.0, 0.0, 0.0, 0.0)
    li.clock, li.frame_dt, li.latency = CLOCK, FRAME_DT, LATENCY
    # the sensor's poses a substep (1/480 s) apart, up to the read frame
    t = np.arange(4.6, CLOCK + 1e-9, 1.0 / 480.0)
    li.track = collections.deque((float(s), (V * s, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)) for s in t)
    li.ros = SimpleNamespace(m={"PointCloud2": _Msg, "PointField": _PF},
                             stamp=lambda sec: ("FROM_POINTS", round(sec, 6)))
    return li


def _points(msg):
    rec = np.frombuffer(bytes(msg.data), dtype=np.dtype(
        {"names": ["x", "y", "z", "time_stamp"], "formats": ["<f4", "<f4", "<f4", "<u4"],
         "offsets": [0, 4, 8, 28], "itemsize": 32}))
    return rec


class RenderTimesTest(unittest.TestCase):
    """A wall 10 m ahead, rendered from the pose at T_REF; two points fired 0 and 50 ms into
    the revolution, the annotator's times those of the read frame (5.000 and 5.050 s)."""

    def setUp(self):
        xyz = [(10.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
        ts = [int(5.000e9), int(5.050e9)]
        self.msg = _lidar(xyz, ts)._msg("RENDER_STAMP", 0.0)
        self.rec = _points(self.msg)

    def test_the_header_is_the_render_frames_stamp(self):
        self.assertEqual(self.msg.header.stamp, "RENDER_STAMP")

    def test_point_times_are_offsets_within_the_revolution(self):
        self.assertEqual(list(self.rec["time_stamp"]), [0, 50_000_000])

    def test_the_first_point_fires_from_the_render_pose(self):
        # no constant shift by v x latency (0.45 m)
        self.assertAlmostEqual(float(self.rec["x"][0]), 10.0, places=3)

    def test_a_later_point_sees_the_motion_within_the_revolution(self):
        # fired 50 ms after the render: the sensor 0.225 m on, the wall that much nearer
        self.assertAlmostEqual(float(self.rec["x"][1]), 10.0 - V * 0.05, places=3)


if __name__ == "__main__":
    unittest.main()
