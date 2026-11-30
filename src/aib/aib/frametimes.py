"""Each frame's wall time, for a rate or cost study (scensim issue 196): a CSV row per frame
(frame, sim time, the frame's wall time without the real-time pacing's sleep) and a summary, the
real-time factor and the percentiles. Off unless the runner is given --frame-times. Pure."""
import csv


def percentile(values, q):
    """The q-th percentile (0..100) of `values`, linear between the sorted samples."""
    v = sorted(values)
    if not v:
        return None
    k = (len(v) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


class FrameTimes:
    """`record(frame, sim_time, wall_s)` per frame; `summary()` at the end. `path` None keeps
    the summary alone."""

    def __init__(self, path):
        self.walls = []
        self.sim = 0.0
        self._file = open(path, "w", newline="") if path else None
        self._csv = csv.writer(self._file) if self._file else None
        if self._csv:
            self._csv.writerow(["frame", "sim_time_s", "wall_s"])

    def record(self, frame, sim_time, wall_s):
        self.walls.append(wall_s)
        self.sim = sim_time
        if self._csv:
            self._csv.writerow([frame, round(sim_time, 6), round(wall_s, 6)])

    def summary(self):
        if not self.walls:
            return {"frames": 0}
        wall = sum(self.walls)
        return {"frames": len(self.walls), "sim_s": self.sim, "wall_s": wall,
                "rtf": self.sim / wall if wall > 0 else None,
                "p50_s": percentile(self.walls, 50), "p90_s": percentile(self.walls, 90),
                "max_s": max(self.walls)}

    def close(self):
        if self._file:
            self._file.close()
            self._file = None
