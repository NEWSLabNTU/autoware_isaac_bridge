"""Sensor faults on the Isaac vehicle side (scensim #198, scensim docs/design/sensor-faults.md):
acb's fault gate for aib. Pure (no Isaac, no ROS).

A fault asked for while the latest world frame is at sim time t covers what is stamped in
(t, t + duration]: a sensor's messages, the velocity and steering reports, or, for the shipped
ECU, one of its own sensors (`ecu.wheel_speed.<fl|fr|rl|rr>`, `ecu.imu`) at its physics steps.
"""

SENSOR_DROPOUT = "sensor_dropout"
REPORTS = ("velocity", "steering")
ECU = ("ecu.wheel_speed.fl", "ecu.wheel_speed.fr", "ecu.wheel_speed.rl", "ecu.wheel_speed.rr",
       "ecu.imu")
GRACE_NS = 1_000_000_000


def stamp_ns(stamp):
    """A ROS stamp (builtin_interfaces/Time) as sim ns."""
    return 0


class FaultGate:
    def __init__(self, sensors, ecu=False):
        """`sensors`: the rig's sensor names (the spec's ids); `ecu`: the car runs the shipped
        ECU, whose own sensors a fault may then name."""
        self.sensors = tuple(sensors)
        self.ecu = ecu

    def known(self):
        return []

    def on_frame(self, now_ns):
        pass

    def request(self, fault_id, kind, sensor, duration_s):
        """(applied, reason, onset_sim_ns, end_sim_ns)"""
        return (False, "", 0, 0)

    def allows(self, name, at_ns):
        return True

    def ecu_mask(self, at_ns):
        """(the four wheels' speeds missing, the IMU missing) at an ECU step at `at_ns`."""
        return ((False,) * 4, False)

    def take_done(self):
        return []


class Gated:
    """A publisher whose messages the gate may hold back, by their header's stamp."""

    def __init__(self, pub, gate, name):
        self.pub, self.gate, self.name = pub, gate, name

    def publish(self, msg):
        self.pub.publish(msg)


def done_json(done):
    return "{}"
