"""scensim #198, plan tasks I1-I2: aib's sensor fault gate, the same window as acb's."""
__import__("_paths")  # sys.path, for direct runs

import json
import math
import sys
import threading
from types import SimpleNamespace as NS

from aib import fault

BASE = 1_000_000_000_000
FRAME = 50_000_000
SENSORS = ("top", "camera6", "imu", "gnss")


def gate(ecu=True):
    return fault.FaultGate(SENSORS, ecu=ecu)


def test_a_dropout_drops_exactly_its_window_at_20_hz():
    g = gate()
    t = BASE + 100 * FRAME
    g.on_frame(t)
    applied, reason, onset, end = g.request("f1", "sensor_dropout", "top", 1.5)
    assert applied, reason
    assert (onset, end) == (t, t + 1_500_000_000)
    dropped = 0
    for k in range(61):
        at = t + k * FRAME
        g.on_frame(at)
        assert g.allows("imu", at)
        if not g.allows("top", at):
            dropped += 1
            assert t < at <= t + 1_500_000_000
    assert dropped == 30
    assert g.take_done() == [{"id": "f1", "sensor": "top", "affected": 30}]
    assert g.take_done() == []


def test_refusals_name_their_reason():
    g = fault.FaultGate(SENSORS, ecu=False)
    assert "no world frame yet" in g.request("f", "sensor_dropout", "top", 1.0)[1]
    g.on_frame(BASE)
    assert "sensor_dropout" in g.request("f", "sensor_freeze", "top", 1.0)[1]
    for d in (0.0, -1.0, float("nan"), float("inf")):
        assert "duration" in g.request("f", "sensor_dropout", "top", d)[1]
    r = g.request("f", "sensor_dropout", "lidar_top", 1.0)[1]
    assert all(s in r for s in ("top", "camera6", "imu", "gnss", "velocity", "steering")), r
    assert "shipped ECU" in g.request("f", "sensor_dropout", "ecu.imu", 1.0)[1]
    assert g.request("a", "sensor_dropout", "top", 1.0)[0]
    assert "already faulted" in g.request("b", "sensor_dropout", "top", 1.0)[1]
    assert g.known() == ["camera6", "gnss", "imu", "steering", "top", "velocity"]


def test_an_ecu_fault_masks_its_channel_at_the_ecu_steps():
    g = gate(ecu=True)
    assert "ecu.wheel_speed.fl" in g.known() and "ecu.imu" in g.known()
    g.on_frame(BASE)
    assert g.request("w", "sensor_dropout", "ecu.wheel_speed.fl", 1.5)[0]
    steps = 0
    for k in range(1, 600):                      # 240 Hz physics steps
        at = BASE + k * 1_000_000_000 // 240
        wheels, imu = g.ecu_mask(at)
        assert not imu and wheels[1:] == (False, False, False)
        steps += wheels[0]
    assert steps == 360
    g.on_frame(BASE + 3_000_000_000)
    assert g.take_done() == [{"id": "w", "sensor": "ecu.wheel_speed.fl", "affected": 360}]


def test_a_gated_publisher_holds_back_by_the_messages_stamp():
    g = gate()
    g.on_frame(BASE)
    assert g.request("f", "sensor_dropout", "top", 0.1)[0]
    sent = []
    pub = fault.Gated(NS(publish=sent.append), g, "top")
    for k in range(4):
        msg = NS(header=NS(stamp=NS(sec=1000, nanosec=k * FRAME)))
        pub.publish(msg)
    assert [m.header.stamp.nanosec for m in sent] == [0, 3 * FRAME]


def test_a_stamp_reads_as_its_sim_ns_and_done_is_json():
    assert fault.stamp_ns(NS(sec=1000, nanosec=FRAME)) == BASE + FRAME
    d = json.loads(fault.done_json({"id": "f1", "sensor": "top", "affected": 30}))
    assert d == {"id": "f1", "sensor": "top", "affected": 30}


def test_concurrent_publishers_count_every_drop_once():
    g = gate()
    g.on_frame(BASE)
    assert g.request("f", "sensor_dropout", "top", 10.0)[0]

    def run(i):
        for k in range(50):
            g.allows("top", BASE + 1 + i * 50 + k)
    ts = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    g.on_frame(BASE + 12_000_000_000)
    assert g.take_done()[0]["affected"] == 200


# --- I2-I3: the gate in the publishing paths (EgoRos without ROS, as test_taken_command) ---------

from collections import defaultdict  # noqa: E402

from aib.ros import EgoRos  # noqa: E402


class _Msgs(dict):
    def __missing__(self, key):
        return lambda: NS(header=NS())


def _ros(gate):
    r = EgoRos.__new__(EgoRos)
    r.profile, r.faults, r.m = "autoware", gate, _Msgs()
    r.cmd, r.turn, r.hazard = NS(gear=2), 1, 1
    sent = defaultdict(list)
    r.pub = defaultdict(lambda: None)
    for k in ("velocity", "steering", "gear", "mode", "turn", "hazard"):
        r.pub[k] = NS(publish=sent[k].append)
    r._fault_done, r._String = NS(publish=sent["done"].append), lambda data: data
    return r, sent


def test_the_status_reports_are_held_back_in_their_window():
    g = gate()
    r, sent = _ros(g)
    r.fault_frame(NS(sec=1000, nanosec=0))
    assert g.request("f", "sensor_dropout", "velocity", 0.1)[0]
    state = NS(velocity=(1.0, 0.0), angular_velocity=(0, 0, 0.0), tire_angle=0.0)
    for k in range(4):
        r.publish_status(state, NS(sec=1000, nanosec=k * FRAME))
    assert len(sent["velocity"]) == 2 and len(sent["steering"]) == 4 and len(sent["gear"]) == 4


def test_an_ended_fault_goes_out_on_fault_done():
    g = gate()
    r, sent = _ros(g)
    r.fault_frame(NS(sec=1000, nanosec=0))
    assert g.request("f", "sensor_dropout", "top", 0.1)[0]
    g.allows("top", BASE + FRAME)
    r.fault_frame(NS(sec=1002, nanosec=0))
    assert [json.loads(d) for d in sent["done"]] == [{"id": "f", "sensor": "top",
                                                       "affected": 1}]


def test_the_ecu_misses_its_faulted_channels_at_its_steps():
    from sim_vehicle_ecu import Sensors
    s = Sensors((1.0, 2.0, 3.0, 4.0), 0.1, 0.2, 0.3)
    assert fault.masked(s, (False,) * 4, False) is s
    assert fault.masked(s, (True, False, False, False), False).wheel_speeds == (None, 2.0, 3.0, 4.0)
    m = fault.masked(s, (False,) * 4, True)
    assert (m.yaw_rate, m.accel_x, m.accel_y, m.wheel_speeds) == (None, None, None,
                                                                  (1.0, 2.0, 3.0, 4.0))


# --- I0: sim_vehicle_interfaces for Isaac's Python ------------------------------------------------

def test_build_msgs_finds_an_interface_packages_headers():
    """The spike (scensim sensor-faults-plan.md section 0): build_msgs.sh put only
    $PREFIX/include/*_msgs on the include path, and sim_vehicle_interfaces failed on its
    fault__struct.h."""
    from pathlib import Path
    script = (Path(__file__).resolve().parents[1] / "scripts" / "build_msgs.sh").read_text()
    assert '"$PREFIX"/include/*_interfaces' in script


def test_setup_builds_sim_vehicle_interfaces_for_isaac():
    from pathlib import Path
    just = (Path(__file__).resolve().parents[3] / "justfile").read_text()
    setup = just.split("\nsetup:", 1)[1].split("\n\n", 1)[0]
    assert "sim_vehicle_interfaces" in setup


# --- scensim #196, plan task I1: the actuator kinds and targets on the shipped ECU ---------------

NAN = float("nan")


def test_the_actuator_kinds_are_taken_on_the_shipped_ecu():
    g = gate(ecu=True)
    g.on_frame(BASE)
    for fid, kind, target, value in (("d", "drive_loss", "drive", 0.3),
                                     ("b", "brake_loss", "brake.front", 0.0),
                                     ("s", "steer_assist_loss", "steering", 0.5)):
        applied, reason, onset, end = g.request(fid, kind, target, 1.0, value)
        assert applied, reason
        assert (onset, end) == (BASE, BASE + 1_000_000_000)
    assert g.targets() == ["brake", "brake.fl", "brake.fr", "brake.front", "brake.rear",
                           "brake.rl", "brake.rr", "drive", "steering"]


def test_every_kind_and_brake_circuit_is_taken():
    for kind, target, value in (("drive_loss", "drive", NAN), ("drive_stuck", "drive", NAN),
                                ("brake_loss", "brake", NAN), ("brake_loss", "brake.rear", 0.5),
                                ("brake_loss", "brake.fl", 0.0), ("brake_loss", "brake.fr", 0.9),
                                ("brake_loss", "brake.rl", NAN), ("brake_loss", "brake.rr", NAN),
                                ("steer_stuck", "steering", NAN),
                                ("steer_assist_loss", "steering", NAN)):
        g = gate(ecu=True)
        g.on_frame(BASE)
        applied, reason, _, _ = g.request("f", kind, target, 1.0, value)
        assert applied, (kind, target, reason)


def test_actuator_faults_are_refused_by_name_without_the_shipped_ecu():
    g = fault.FaultGate(SENSORS, ecu=False)
    g.on_frame(BASE)
    for kind, target in (("drive_loss", "drive"), ("brake_loss", "brake"),
                         ("steer_stuck", "steering")):
        applied, reason, _, _ = g.request("f", kind, target, 1.0, NAN)
        assert not applied
        assert kind in reason and "shipped ECU" in reason, reason


def test_actuator_refusals_name_their_reason():
    g = gate(ecu=True)
    g.on_frame(BASE)
    r = g.request("f", "drive_melt", "drive", 1.0, NAN)[1]
    assert all(k in r for k in ("drive_melt", "sensor_dropout", "drive_loss", "drive_stuck",
                                "brake_loss", "steer_stuck", "steer_assist_loss")), r
    r = g.request("f", "brake_loss", "brake.middle", 1.0, NAN)[1]
    assert "brake.middle" in r and "brake.front" in r and "brake.rr" in r, r
    assert "steering" in g.request("f", "drive_loss", "steering", 1.0, NAN)[1]
    for kind, target, value in (("drive_loss", "drive", 1.0), ("drive_loss", "drive", -0.1),
                                ("brake_loss", "brake", 1.5), ("brake_loss", "brake", math.inf),
                                ("steer_assist_loss", "steering", 0.0),
                                ("steer_assist_loss", "steering", 1.0)):
        r = g.request("f", kind, target, 1.0, value)
        assert not r[0] and kind in r[1] and repr(value) in r[1], (kind, value, r)
    for kind, target in (("drive_stuck", "drive"), ("steer_stuck", "steering"),
                         ("sensor_dropout", "top")):
        r = g.request("f", kind, target, 1.0, 0.5)
        assert not r[0] and kind in r[1] and "no value" in r[1], (kind, r)
    assert "duration" in g.request("f", "drive_loss", "drive", 0.0, NAN)[1]


def test_a_second_fault_on_a_faulted_target_is_refused():
    g = gate(ecu=True)
    g.on_frame(BASE)
    assert g.request("a", "drive_loss", "drive", 1.0, 0.5)[0]
    assert "already faulted (fault a)" in g.request("b", "drive_stuck", "drive", 1.0, NAN)[1]
    assert g.request("c", "steer_stuck", "steering", 1.0, NAN)[0]
    assert "already faulted" in g.request("d", "steer_assist_loss", "steering", 1.0, NAN)[1]
    assert g.request("e", "brake_loss", "brake.front", 1.0, NAN)[0]
    # a circuit sharing a wheel with a faulted one is that target faulted again
    assert "already faulted (fault e)" in g.request("f", "brake_loss", "brake.fl", 1.0, NAN)[1]
    assert "already faulted (fault e)" in g.request("g", "brake_loss", "brake", 1.0, NAN)[1]
    assert g.request("h", "brake_loss", "brake.rear", 1.0, NAN)[0]
    # the steering report and the steering actuator are two names
    assert g.request("i", "sensor_dropout", "steering", 1.0)[0]


def test_a_sensor_fault_takes_no_value_and_behaves_as_before():
    g = gate(ecu=True)
    g.on_frame(BASE)
    assert g.request("f", "sensor_dropout", "top", 1.0, NAN)[0]
    assert not g.allows("top", BASE + FRAME)


def test_the_service_passes_fault_srvs_value(monkeypatch):
    """ros.py's Fault service hands the request's `value` to the gate (Fault.srv, scensim #196)."""
    import types
    srv = types.ModuleType("sim_vehicle_interfaces.srv")
    srv.Fault = object
    msg = types.ModuleType("std_msgs.msg")
    msg.String = lambda data: data
    for name, mod in (("sim_vehicle_interfaces", types.ModuleType("sim_vehicle_interfaces")),
                      ("sim_vehicle_interfaces.srv", srv), ("std_msgs", types.ModuleType("std_msgs")),
                      ("std_msgs.msg", msg)):
        monkeypatch.setitem(sys.modules, name, mod)
    served = {}
    r = EgoRos.__new__(EgoRos)
    r.reliable = None
    r.node = NS(create_service=lambda t, name, cb: served.setdefault("cb", cb),
                create_publisher=lambda *a: None)
    r._make_faults(None)
    r.faults.ecu = True
    r.fault_frame(NS(sec=1000, nanosec=0))
    ans = served["cb"](NS(id="f", kind="drive_loss", sensor="drive", duration_s=1.0, value=0.25),
                       NS())
    assert ans.applied, ans.reason
    ans = served["cb"](NS(id="g", kind="brake_loss", sensor="brake", duration_s=1.0, value=2.0),
                       NS())
    assert not ans.applied and "2.0" in ans.reason
