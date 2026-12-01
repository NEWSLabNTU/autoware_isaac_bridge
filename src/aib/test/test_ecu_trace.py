"""aib.ecu_trace, the ECU's state as a JSON line per frame (scensim issue 222): what the brake
module did between two status reports, read from the onboard computers' `debug` after every
substep. A diagnostic, off unless the ego config names a file. No Isaac, no ROS."""
__import__("_paths")  # sys.path, for direct runs

import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from _paths import RIG

from aib.ecu_trace import EcuTrace
from aib.rig import EgoConfig


def ecu(abs_=(1.0,) * 4, regen_factor=1.0, abs_event=False, regen_force=3500.0,
        pressure=(0.0, 0.0), motor_torque=-130.0):
    return SimpleNamespace(
        debug={"abs": abs_, "regen_factor": regen_factor, "regen_force": regen_force,
               "pressure": pressure, "motor_torque": motor_torque,
               "friction_request": (10.0, 5.0), "estimate": {"speed": 4.0}},
        powertrain=SimpleNamespace(abs_event=abs_event))


def lines(buf):
    return [json.loads(x) for x in buf.getvalue().splitlines()]


def test_one_line_per_frame_with_the_last_substeps_state():
    buf = io.StringIO()
    t = EcuTrace(buf)
    t.substep(ecu(regen_force=3500.0))
    t.substep(ecu(regen_force=3000.0, pressure=(200.0, 100.0)))
    t.frame(sim_time=1.25, stamp=1001.25, acceleration=-4.0, velocity=0.0, speed=4.1,
            accel_x=-3.8)
    (r,) = lines(buf)
    assert r["sim_time"] == 1.25 and r["stamp"] == 1001.25
    assert r["request"] == {"acceleration": -4.0, "velocity": 0.0}
    assert r["speed"] == 4.1 and r["accel_x"] == -3.8
    assert r["regen_force"] == 3000.0 and r["pressure"] == [200.0, 100.0]
    assert r["motor_torque"] == -130.0 and r["friction_request"] == [10.0, 5.0]
    assert r["substeps"] == 2


def test_the_modulators_lowest_factor_and_any_abs_event_within_the_frame():
    # A dip inside a frame is kept even when the last substep is back at 1.0.
    buf = io.StringIO()
    t = EcuTrace(buf)
    t.substep(ecu(abs_=(1.0, 0.7, 1.0, 1.0), regen_factor=0.9, abs_event=True))
    t.substep(ecu())
    t.frame(sim_time=0.1, stamp=1000.1, acceleration=-4.0, velocity=0.0, speed=5.0,
            accel_x=-4.0)
    t.substep(ecu())
    t.frame(sim_time=0.2, stamp=1000.2, acceleration=-4.0, velocity=0.0, speed=4.6,
            accel_x=-4.0)
    a, b = lines(buf)
    assert a["abs_min"] == [1.0, 0.7, 1.0, 1.0] and a["regen_factor_min"] == 0.9
    assert a["abs_event"] is True
    assert b["abs_min"] == [1.0] * 4 and b["regen_factor_min"] == 1.0
    assert b["abs_event"] is False                 # each frame starts afresh


def test_an_ecu_without_the_ev_states_writes_none_for_them():
    # The ideal powertrain (and a control component) has no ABS, regen or abs_event.
    buf = io.StringIO()
    t = EcuTrace(buf)
    t.substep(SimpleNamespace(debug={}, powertrain=SimpleNamespace()))
    t.frame(sim_time=0.1, stamp=1000.1, acceleration=1.0, velocity=6.0, speed=1.0,
            accel_x=1.0)
    (r,) = lines(buf)
    assert r["abs_min"] is None and r["regen_factor_min"] is None and r["abs_event"] is None
    assert r["regen_force"] is None


def test_a_frame_with_no_substep_writes_nothing():
    buf = io.StringIO()
    t = EcuTrace(buf)
    t.frame(sim_time=0.0, stamp=1000.0, acceleration=0.0, velocity=0.0, speed=0.0,
            accel_x=0.0)
    assert buf.getvalue() == ""


def test_the_ego_config_names_the_file_relative_to_itself():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "e.yaml"
        p.write_text(f"rig: {RIG}\necu_trace: trace/ecu.jsonl\n")
        cfg = EgoConfig.load(p)
        assert cfg.ecu_trace == str(Path(tmp).resolve() / "trace/ecu.jsonl")
        p.write_text(f"rig: {RIG}\n")
        assert EgoConfig.load(p).ecu_trace == ""   # off by default


def test_open_makes_the_directory_and_close_flushes():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "d" / "ecu.jsonl"
        t = EcuTrace.open(str(path))
        t.substep(ecu())
        t.frame(sim_time=0.1, stamp=1000.1, acceleration=-1.0, velocity=0.0, speed=5.0,
                accel_x=-1.0)
        t.close()
        assert len(path.read_text().splitlines()) == 1


def test_the_frames_command_take_its_wall_time_stamp_and_arrivals():
    # scensim issue 223: when the frame took its command (wall time), the taken Control's
    # stamp and how many arrived since the last take, beside what the car then ran
    buf = io.StringIO()
    t = EcuTrace(buf)
    t.take(1764590000.25, {"stamp_ns": 1_010_050_000_000, "acceleration": -4.0,
                           "velocity": 0.0, "tire_angle": 0.0, "gear": 2, "arrived": 2})
    t.substep(ecu())
    t.frame(sim_time=10.05, stamp=1010.05, acceleration=-4.0, velocity=0.0, speed=5.0,
            accel_x=-1.0)
    (r,) = lines(buf)
    assert r["take_wall"] == 1764590000.25
    assert r["cmd_stamp"] == 1010.05 and r["cmd_arrived"] == 2


def test_no_take_or_no_command_yet_is_null():
    buf = io.StringIO()
    t = EcuTrace(buf)
    t.take(1764590000.0, None)          # before the first Control
    t.substep(ecu())
    t.frame(sim_time=0.05, stamp=1000.05, acceleration=None, velocity=None, speed=0.0,
            accel_x=0.0)
    t.substep(ecu())                     # a frame whose take was not handed in
    t.frame(sim_time=0.1, stamp=1000.1, acceleration=None, velocity=None, speed=0.0,
            accel_x=0.0)
    a, b = lines(buf)
    assert a["take_wall"] == 1764590000.0 and a["cmd_stamp"] is None and a["cmd_arrived"] is None
    assert b["take_wall"] is None and b["cmd_stamp"] is None and b["cmd_arrived"] is None
