"""The ECU's state as a JSON line per frame (scensim issue 222): a diagnostic, off unless the
ego config names a file (`ecu_trace`). Pure: the host hands in the onboard computers after
every substep and the frame's request and readings when it publishes.

Each line: `sim_time`, `stamp` (s, the status reports' stamp), the request (`acceleration`,
`velocity`), the car's `speed` and `accel_x`, the brake module's state after the frame's last
substep (`motor_torque`, `regen_force`, `friction_request`, `pressure`), and over the frame's
substeps each ABS modulator's lowest factor (`abs_min`), the regen slip control's lowest
(`regen_factor_min`) and whether ABS took the stop from regen (`abs_event`). A state the
powertrain does not have (the ideal one, a control component) is null. And (scensim issue 223)
the frame's command take: its wall time (`take_wall`), the taken Control's stamp (`cmd_stamp`,
s) and how many Controls arrived since the take before (`cmd_arrived`); null when the frame's
take was not handed in, or before the first Control.
"""
import json
from pathlib import Path

LAST = ("motor_torque", "regen_force", "friction_request", "pressure")


class EcuTrace:
    def __init__(self, out):
        """`out`: a text stream, one JSON line per frame."""
        self.out = out
        self._fresh()

    @classmethod
    def open(cls, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return cls(path.open("w"))

    def _fresh(self):
        self.n = 0
        self.last = {}
        self.abs_min = None
        self.regen_min = None
        self.abs_event = None
        self.take_wall = None
        self.taken = None

    def take(self, wall, taken):
        """The frame's command take (scensim issue 223): `time.time()` at it, and
        EgoRos.taken_command() after it (None before the first Control)."""
        self.take_wall = float(wall)
        self.taken = taken

    def substep(self, ecu):
        """After one substep's `ecu.step`: its `debug` and its powertrain's `abs_event`."""
        d = getattr(ecu, "debug", None) or {}
        self.n += 1
        self.last = {k: d.get(k) for k in LAST}
        factors = d.get("abs")
        if factors is not None:
            factors = [float(f) for f in factors]
            self.abs_min = (factors if self.abs_min is None
                            else [min(a, b) for a, b in zip(self.abs_min, factors)])
        r = d.get("regen_factor")
        if r is not None:
            self.regen_min = float(r) if self.regen_min is None else min(self.regen_min, r)
        e = getattr(getattr(ecu, "powertrain", None), "abs_event", None)
        if e is not None:
            self.abs_event = bool(e) or bool(self.abs_event)

    def frame(self, sim_time, stamp, acceleration, velocity, speed, accel_x):
        """The frame's line; nothing when no substep ran since the last."""
        if self.n == 0:
            return
        line = {"sim_time": sim_time, "stamp": stamp,
                "request": {"acceleration": acceleration, "velocity": velocity},
                "speed": speed, "accel_x": accel_x, "substeps": self.n,
                **{k: list(v) if isinstance(v, tuple) else v for k, v in self.last.items()},
                "abs_min": self.abs_min, "regen_factor_min": self.regen_min,
                "abs_event": self.abs_event, "take_wall": self.take_wall,
                "cmd_stamp": None if self.taken is None else self.taken["stamp_ns"] / 1e9,
                "cmd_arrived": None if self.taken is None else self.taken["arrived"]}
        self.out.write(json.dumps(line) + "\n")
        self._fresh()

    def close(self):
        self.out.close()
