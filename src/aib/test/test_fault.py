"""scensim #198, plan tasks I1-I2: aib's sensor fault gate, the same window as acb's."""
__import__("_paths")  # sys.path, for direct runs

import json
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
