"""aib.ecu_inputs, the onboard computers' inputs per physics step for a recorder (scensim #25):
`Vehicle.apply` hands each step's (request, sensors, dt) to a listener before the ECU steps,
and a recorded step replays through the ECU bit for bit. No Isaac, no ROS."""
__import__("_paths")  # sys.path, for direct runs

import json
import math
import struct

from aib.deps import use

use("sim_vehicle_ecu")
from sim_vehicle_ecu import Calibration, Request, Sensors  # noqa: E402
from sim_vehicle_ecu.ecu import Ecu  # noqa: E402
from sim_vehicle_ecu.signals import AckermannCommand, VescCommand  # noqa: E402

from aib.ecu_inputs import from_json, step_ecu, to_json  # noqa: E402

R = 0.37


def bits(xs):
    return [struct.pack("<d", float(x)).hex() for x in xs]


def drive():
    """A launch, a cruise and a hard stop, with awkward floats."""
    for k in range(600):
        v = min(k * 0.05, 20.0 / 3.0) if k < 400 else max(20.0 / 3.0 - (k - 400) * 0.07, 0.0)
        req = Request(2.5 if k < 400 else -7.3, 20.0 / 3.0 if k < 400 else 0.0, 0.01 * math.sin(k))
        sens = None if k == 0 else Sensors(tuple(v / R * (1 + 1e-3 * i) for i in range(4)),
                                           0.1 / 3.0, 1.0 / 7.0, -2.0 / 9.0)
        yield req, sens, 1.0 / 240.0


def test_the_listener_gets_each_step_before_the_ecu():
    seen, order = [], []
    ecu = Ecu(Calibration())
    real = ecu.step
    ecu.step = lambda *a: (order.append("ecu"), real(*a))[1]
    for req, sens, dt in list(drive())[:3]:
        step_ecu(ecu, req, sens, dt, lambda *a: (order.append("listener"), seen.append(a)))
    assert order == ["listener", "ecu"] * 3
    assert [s[0] for s in seen] == [r for r, _, _ in list(drive())[:3]]


def test_no_listener_is_the_plain_step():
    a, b = Ecu(Calibration()), Ecu(Calibration())
    for req, sens, dt in drive():
        x = step_ecu(a, req, sens, dt, None)
        y = b.step(req, sens, dt)
        assert bits((*x.drive, *x.brake, x.tire_angle)) == bits((*y.drive, *y.brake, y.tire_angle))


def test_a_recorded_drive_replays_bit_for_bit():
    """Through JSON (a state.jsonl line) and back, into a fresh ECU: the same actuation."""
    live, lines = Ecu(Calibration()), []
    out = []
    for req, sens, dt in drive():
        act = step_ecu(live, req, sens, dt, lambda *a: lines.append(json.dumps(to_json(*a))))
        out.append(bits((*act.drive, *act.brake, act.tire_angle)))
    again = Ecu(Calibration())
    for line, want in zip(lines, out):
        act = again.step(*from_json(json.loads(line)))
        assert bits((*act.drive, *act.brake, act.tire_angle)) == want


def test_every_command_kind_round_trips():
    for req in (Request(1.0 / 3.0, 2.0, -0.1, 2), AckermannCommand(3.0, 1.0, 0.5, 0.2, 0.0),
                AckermannCommand(), VescCommand("current", 12.5, 0.4, 0.02), VescCommand()):
        sens = Sensors((1.0, 2.0, 3.0, 4.0), 0.1, 0.2, 0.3)
        got = from_json(json.loads(json.dumps(to_json(req, sens, 0.004))))
        assert type(got[0]) is type(req) and got[0] == req
        assert got[1] == sens and got[2] == 0.004


def test_no_reading_yet_round_trips():
    assert from_json(json.loads(json.dumps(to_json(Request(), None, 0.01))))[1] is None


# scensim #241: an actuator fault's window (scensim #196) is part of a step's inputs

def faulted():
    """The drive above with a stuck drive over steps 100-199 and a front-axle brake loss over
    steps 420-479, both starting and ending mid-drive."""
    from sim_vehicle_ecu.signals import ActuatorFaults
    for k, (req, sens, dt) in enumerate(drive()):
        f = None
        if 100 <= k < 200:
            f = ActuatorFaults(drive_hold=True)
        elif 420 <= k < 480:
            f = ActuatorFaults(brake_factor=(0.25, 0.25, 1.0, 1.0))
        yield req, sens, dt, f


def test_a_recorded_drive_with_actuator_faults_replays_bit_for_bit():
    live, lines, out = Ecu(Calibration()), [], []
    for req, sens, dt, f in faulted():
        act = step_ecu(live, req, sens, dt, lambda *a: lines.append(json.dumps(to_json(*a))),
                       faults=f)
        out.append(bits((*act.drive, *act.brake, act.tire_angle)))
    plain = Ecu(Calibration())
    assert out != [bits((*a.drive, *a.brake, a.tire_angle))
                   for a in (plain.step(r, s, d) for r, s, d, _ in faulted())]
    again = Ecu(Calibration())
    for line, want in zip(lines, out):
        act = again.step(*from_json(json.loads(line)))
        assert bits((*act.drive, *act.brake, act.tire_angle)) == want


def test_the_listener_gets_the_faults_only_inside_a_window():
    seen = []
    ecu = Ecu(Calibration())
    for req, sens, dt, f in faulted():
        step_ecu(ecu, req, sens, dt, lambda *a: seen.append(a), faults=f)
    assert [k for k, a in enumerate(seen) if len(a) == 4] == \
        list(range(100, 200)) + list(range(420, 480))
    assert all(len(a) == 3 for k, a in enumerate(seen) if not (100 <= k < 200 or 420 <= k < 480))


def test_a_step_without_faults_is_written_as_before():
    d = to_json(Request(1.0, 2.0, 0.1), Sensors((1.0, 2.0, 3.0, 4.0), 0.1, 0.2, 0.3), 0.004)
    assert "actuator_faults" not in d
    assert from_json(json.loads(json.dumps(d)))[3] is None


def test_a_recording_made_before_faults_still_replays():
    old = {"kind": "autoware", "request": [2.5, 20.0 / 3.0, 0.01, 2], "dt": 1.0 / 240.0,
           "sensors": {"wheel_speeds": [1.0, 1.0, 1.0, 1.0], "yaw_rate": 0.0, "accel_x": 0.0,
                       "accel_y": 0.0}}
    req, sens, dt, f = from_json(old)
    assert f is None and dt == 1.0 / 240.0
    a, b = Ecu(Calibration()), Ecu(Calibration())
    x, y = a.step(*from_json(old)), b.step(req, sens, dt)
    assert bits((*x.drive, *x.brake, x.tire_angle)) == bits((*y.drive, *y.brake, y.tire_angle))


def test_the_faults_round_trip():
    from sim_vehicle_ecu.signals import ActuatorFaults
    for f in (ActuatorFaults(drive_factor=1.0 / 3.0), ActuatorFaults(drive_hold=True),
              ActuatorFaults(brake_factor=(0.0, 0.1, 1.0, 0.7)), ActuatorFaults(steer_hold=True),
              ActuatorFaults(steer_rate_factor=0.2)):
        got = from_json(json.loads(json.dumps(to_json(Request(), None, 0.01, f))))[3]
        assert type(got) is ActuatorFaults and got == f
