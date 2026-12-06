"""Sensor faults on the Isaac vehicle side (scensim #198, scensim docs/design/sensor-faults.md):
acb's fault gate (acb_bridge::fault_gate) for aib. Pure (no Isaac, no ROS).

A fault asked for while the latest world frame is at sim time t covers what is stamped in
(t, t + duration]: in lockstep the world does not step while the call is answered, so the same
frames on every repeat of a run. It names a sensor by the spec's id (the rig's names: `top`,
`camera6`, `imu`, `gnss` on the Model 3), one of the reports (`velocity`, `steering`), or, on
a car that runs the shipped ECU, one of the ECU's own sensors (`ecu.wheel_speed.<fl|fr|rl|rr>`,
`ecu.imu`), which it then misses at its physics steps in the window (sim_vehicle_ecu's
degraded mode follows). A fault is reported done GRACE_NS past its end, with the count of what
it held back. The gate is called from the publishing threads and the physics step: one lock,
never held across a wait.
"""
import json
import math
import threading

SENSOR_DROPOUT = "sensor_dropout"
REPORTS = ("velocity", "steering")
WHEELS = ("fl", "fr", "rl", "rr")
ECU = tuple(f"ecu.wheel_speed.{w}" for w in WHEELS) + ("ecu.imu",)
# a message of a frame inside the window may be published after the next frame comes
GRACE_NS = 1_000_000_000


def stamp_ns(stamp):
    """A ROS stamp (builtin_interfaces/Time) as sim ns (BASE_NS included)."""
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def done_json(done):
    """An ended fault as the `fault_done` topic carries it: one JSON object."""
    return json.dumps({"id": done["id"], "sensor": done["sensor"],
                       "affected": done["affected"]})


class FaultGate:
    def __init__(self, sensors, ecu=False):
        """`sensors`: the rig's sensor names (the spec's ids); `ecu`: the car runs the shipped
        ECU (sim_vehicle_ecu's ideal or ev), whose own sensors a fault may then name."""
        self.sensors = tuple(sensors)
        self.ecu = ecu
        self._lock = threading.Lock()
        self._now = None
        self._active = {}   # name -> {"id", "onset", "end", "affected"}
        self._done = []

    def known(self):
        """The names a fault may give, sorted."""
        return sorted(set(self.sensors) | set(REPORTS) | (set(ECU) if self.ecu else set()))

    def on_frame(self, now_ns):
        """A world frame at sim time `now_ns`: faults past their end (and the grace) are done."""
        with self._lock:
            self._now = now_ns
            for name in [n for n, a in self._active.items() if now_ns > a["end"] + GRACE_NS]:
                a = self._active.pop(name)
                self._done.append({"id": a["id"], "sensor": name, "affected": a["affected"]})

    def request(self, fault_id, kind, sensor, duration_s):
        """A fault request (Fault.srv): (applied, reason, onset_sim_ns, end_sim_ns)."""
        def refuse(reason):
            return (False, reason, 0, 0)
        if kind != SENSOR_DROPOUT:
            return refuse(f"fault kind {kind!r}: aib implements {SENSOR_DROPOUT} only")
        if not (math.isfinite(duration_s) and duration_s > 0):
            return refuse(f"duration {duration_s} s: a positive, finite sim time")
        if sensor in ECU and not self.ecu:
            return refuse(f"{sensor}: this car does not run the shipped ECU (sim_vehicle_ecu), "
                          "whose sensors a fault names")
        if sensor not in self.known():
            return refuse(f"no sensor {sensor!r} on this car; its sensors and reports: "
                          + ", ".join(self.known()))
        with self._lock:
            if self._now is None:
                return refuse("no world frame yet")
            if sensor in self._active:
                return refuse(f"{sensor} is already faulted (fault {self._active[sensor]['id']})")
            end = self._now + round(duration_s * 1e9)
            self._active[sensor] = {"id": fault_id, "onset": self._now, "end": end,
                                    "affected": 0}
            return (True, "", self._now, end)

    def allows(self, name, at_ns):
        """Whether `name`'s message (or ECU reading) at `at_ns` goes through; one held back
        counts against its fault."""
        with self._lock:
            a = self._active.get(name)
            if a is not None and a["onset"] < at_ns <= a["end"]:
                a["affected"] += 1
                return False
            return True

    def ecu_mask(self, at_ns):
        """(the four wheels' speeds missing, the IMU missing) at an ECU step at `at_ns`."""
        if not self.ecu or not self._active:
            return ((False,) * 4, False)
        wheels = tuple(not self.allows(f"ecu.wheel_speed.{w}", at_ns) for w in WHEELS)
        return wheels, not self.allows("ecu.imu", at_ns)

    def take_done(self):
        """The faults that ended since the last call."""
        with self._lock:
            out, self._done = self._done, []
            return out


class Gated:
    """A publisher whose messages the gate may hold back, by their header's stamp."""

    def __init__(self, pub, gate, name):
        self.pub, self.gate, self.name = pub, gate, name

    def publish(self, msg):
        if self.gate.allows(self.name, stamp_ns(msg.header.stamp)):
            self.pub.publish(msg)


def masked(sensors, wheels, imu):
    """sim_vehicle_ecu's Sensors with the missing channels None (`ecu_mask`'s answer)."""
    if sensors is None or not (any(wheels) or imu):
        return sensors
    ws = tuple(None if gone else w for w, gone in zip(sensors.wheel_speeds, wheels))
    if imu:
        return sensors._replace(wheel_speeds=ws, yaw_rate=None, accel_x=None, accel_y=None)
    return sensors._replace(wheel_speeds=ws)
