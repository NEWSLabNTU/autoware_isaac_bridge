"""Each frame's wall time (aib.frametimes): the runner's --frame-times file and its summary,
the real-time factor and the percentiles a rate study compares (scensim issue 196). Pure."""
import csv
import math
import re
import tempfile
import unittest
from pathlib import Path

_paths = __import__("_paths")  # sys.path, for direct runs
from aib import frametimes, runner

JUSTFILE = Path(__file__).resolve().parents[3] / "justfile"


class FrameTimesTest(unittest.TestCase):
    def test_writes_a_row_per_frame(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frames.csv"
            ft = frametimes.FrameTimes(path)
            ft.record(1, 0.05, 0.020)
            ft.record(2, 0.10, 0.030)
            ft.close()
            rows = list(csv.reader(path.open()))
        self.assertEqual(rows[0], ["frame", "sim_time_s", "wall_s"])
        self.assertEqual(rows[1:], [["1", "0.05", "0.02"], ["2", "0.1", "0.03"]])

    def test_the_summary(self):
        ft = frametimes.FrameTimes(None)   # no file: the summary alone
        for i in range(1, 11):
            ft.record(i, i * 0.05, i * 0.01)   # 0.01 .. 0.10 s
        s = ft.summary()
        self.assertEqual(s["frames"], 10)
        self.assertTrue(math.isclose(s["sim_s"], 0.5))
        self.assertTrue(math.isclose(s["wall_s"], 0.55))
        self.assertTrue(math.isclose(s["rtf"], 0.5 / 0.55))
        self.assertTrue(math.isclose(s["p50_s"], 0.055))
        self.assertTrue(math.isclose(s["p90_s"], 0.091))
        self.assertTrue(math.isclose(s["max_s"], 0.10))

    def test_an_empty_summary(self):
        self.assertEqual(frametimes.FrameTimes(None).summary(), {"frames": 0})

    def test_the_runner_takes_it_off_by_default(self):
        self.assertIn("--frame-times", Path(runner.__file__).read_text())
        m = re.search(r'"--frame-times", default="([^"]*)"', Path(runner.__file__).read_text())
        self.assertEqual(m.group(1), "")

    def test_isaac_ego_hands_it_to_the_runner(self):
        text = JUSTFILE.read_text()
        self.assertIn('frame_times:=?*) extra+=(--frame-times "${a#frame_times:=}") ;;', text)
        self.assertIn("#   frame_times:=<csv>", text)


if __name__ == "__main__":
    unittest.main()
