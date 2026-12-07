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

Actuator faults (scensim #196, scensim docs/design/actuator-faults.md), on a car that runs the
shipped ECU only: `drive_loss` and `drive_stuck` on `drive`, `brake_loss` on `brake`, an axle
circuit (`brake.front`, `brake.rear`) or a wheel (`brake.<fl|fr|rl|rr>`), `steer_stuck` and
`steer_assist_loss` on `steering`, with Fault.srv's `value` (NaN: the kind's default). The same
window, over what the ECU applies: at each of its physics steps in (t, t + duration] the gate
gives sim_vehicle_ecu's ActuatorFaults, which the ECU's step takes (its holds start at the
window's first step and end at the first step after it); `affected` counts those steps. A kind
that takes no value (sensor_dropout, drive_stuck, steer_stuck) ignores whatever `value` holds:
an agent that does not send one leaves ROS's 0.0.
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

# Actuator faults (scensim #196): each kind's targets and its value, (name, default, low, high,
# low inclusive), or None for a kind that takes none
BRAKES = {"brake": WHEELS, "brake.front": ("fl", "fr"), "brake.rear": ("rl", "rr"),
          **{f"brake.{w}": (w,) for w in WHEELS}}
ACTUATOR = {
    "drive_loss": (("drive",), ("remaining", 0.0, 0.0, 1.0, True)),
    "drive_stuck": (("drive",), None),
    "brake_loss": (tuple(BRAKES), ("remaining", 0.0, 0.0, 1.0, True)),
    "steer_stuck": (("steering",), None),
    "steer_assist_loss": (("steering",), ("rate", 0.2, 0.0, 1.0, False)),
}
KINDS = (SENSOR_DROPOUT,) + tuple(ACTUATOR)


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
        self._actuators = {}   # target -> {"id", "kind", "value", "onset", "end", "affected"}
        self._done = []

    def known(self):
        """The names a fault may give, sorted."""
        return sorted(set(self.sensors) | set(REPORTS) | (set(ECU) if self.ecu else set()))

    def targets(self):
        """The actuator targets a fault may name, sorted (on the shipped ECU only)."""
        return sorted({t for targets, _ in ACTUATOR.values() for t in targets})

    def on_frame(self, now_ns):
        """A world frame at sim time `now_ns`: faults past their end (and the grace) are done."""
        with self._lock:
            self._now = now_ns
            for table in (self._active, self._actuators):
                for name in [n for n, a in table.items() if now_ns > a["end"] + GRACE_NS]:
                    a = table.pop(name)
                    self._done.append({"id": a["id"], "sensor": name, "affected": a["affected"]})

    def request(self, fault_id, kind, sensor, duration_s, value=math.nan):
        """A fault request (Fault.srv): (applied, reason, onset_sim_ns, end_sim_ns). `sensor`
        is a sensor fault's sensor or an actuator fault's target; `value` the kind's parameter,
        NaN for none (the kind's default)."""
        def refuse(reason):
            return (False, reason, 0, 0)
        if kind not in KINDS:
            return refuse(f"fault kind {kind!r}: aib implements " + ", ".join(KINDS))
        if not (math.isfinite(duration_s) and duration_s > 0):
            return refuse(f"duration {duration_s} s: a positive, finite sim time")
        if kind in ACTUATOR:
            return self._request_actuator(fault_id, kind, sensor, duration_s, value)
        # sensor_dropout takes no value and ignores whatever comes: an agent that does not send
        # one leaves ROS's 0.0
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

    def _request_actuator(self, fault_id, kind, target, duration_s, value):
        def refuse(reason):
            return (False, reason, 0, 0)
        if not self.ecu:
            return refuse(f"{kind} on {target}: this car does not run the shipped ECU "
                          "(sim_vehicle_ecu), in which an actuator fault acts")
        targets, param = ACTUATOR[kind]
        if target not in targets:
            return refuse(f"{kind} has no target {target!r}; its targets: " + ", ".join(targets))
        if param is not None:   # a kind without one ignores whatever value comes (ROS's 0.0)
            name, default, low, high, low_in = param
            if math.isnan(value):
                value = default
            elif not (math.isfinite(value) and (low <= value if low_in else low < value)
                      and value < high):
                return refuse(f"{kind} {name} {value!r}: in {'[' if low_in else '('}{low:g}, "
                              f"{high:g})")
        with self._lock:
            if self._now is None:
                return refuse("no world frame yet")
            for t, a in self._actuators.items():
                if t == target or set(BRAKES.get(t, ())) & set(BRAKES.get(target, ())):
                    return refuse(f"{target} is already faulted (fault {a['id']})")
            end = self._now + round(duration_s * 1e9)
            self._actuators[target] = {"id": fault_id, "kind": kind, "value": value,
                                       "onset": self._now, "end": end, "affected": 0}
            return (True, "", self._now, end)

    def actuator_faults(self, at_ns):
        """sim_vehicle_ecu's ActuatorFaults for an ECU step at `at_ns`, or None when no actuator
        fault's window holds it; each fault in force counts the step."""
        if not self._actuators:
            return None
        with self._lock:
            now = [(t, a) for t, a in self._actuators.items() if a["onset"] < at_ns <= a["end"]]
            if not now:
                return None
            f = {}
            brake = [1.0] * 4
            for target, a in now:
                a["affected"] += 1
                kind, value = a["kind"], a["value"]
                if kind == "drive_loss":
                    f["drive_factor"] = value
                elif kind == "drive_stuck":
                    f["drive_hold"] = True
                elif kind == "brake_loss":
                    for w in BRAKES[target]:
                        brake[WHEELS.index(w)] = value
                elif kind == "steer_stuck":
                    f["steer_hold"] = True
                else:  # steer_assist_loss
                    f["steer_rate_factor"] = value
        from sim_vehicle_ecu.signals import ActuatorFaults   # aib.deps put it on the path
        return ActuatorFaults(brake_factor=tuple(brake), **f)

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
