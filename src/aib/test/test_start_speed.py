"""A car started at its scenario's speed (scensim issue 204), the pure parts: which arriving
command applies (acb's rule: before the session's first motion command, a stop command to a car
at rest does nothing), coasting from the start until a command applies, the settling the start
waits for, the grade it refuses, and the wheels' spin. No Isaac here."""
__import__("_paths")  # sys.path, for direct runs

import pytest

from aib.control import (MAX_START_GRADE_DEG, Command, PreMotion, grade_refusal, landed,
                         wheel_spin)


def cmd(velocity, acceleration):
    return Command(acceleration=acceleration, velocity=velocity, received=True)


HOLD = cmd(0.0, -1.5)      # simple_pilot's hold at rest
GO = cmd(8.0, 0.4)


def test_a_hold_at_rest_before_any_motion_command_does_not_apply():
    p = PreMotion()
    assert not p.take(1, HOLD, speed=0.0)
    assert not p.coasting                       # before the start the hold brake stays


def test_from_the_start_the_car_coasts_until_a_command_applies():
    p = PreMotion()
    p.take(1, HOLD, speed=0.0)
    p.start()
    assert p.coasting
    assert not p.take(0, HOLD, speed=8.0)       # nothing new arrived: still coasting
    assert p.coasting
    assert p.take(1, GO, speed=8.0)             # a motion command applies
    assert not p.coasting


def test_a_stop_command_to_a_moving_car_applies():
    """An emergency stop is never dropped: the car is moving, so any command applies."""
    p = PreMotion()
    p.start()
    assert p.take(1, cmd(0.0, -6.0), speed=8.0)
    assert not p.coasting


def test_after_the_first_motion_command_everything_applies():
    p = PreMotion()
    assert p.take(1, GO, speed=0.0)
    assert p.take(1, HOLD, speed=0.0)


def test_a_start_with_no_command_yet_coasts():
    p = PreMotion()
    p.start()
    assert p.coasting and not p.take(0, Command(), speed=8.0)


def test_landed_waits_for_the_drop_then_for_still():
    assert not landed(0.1, 0.0)                 # too soon
    assert not landed(0.3, 0.4)                 # still falling or bouncing
    assert landed(0.3, 0.05)
    assert landed(0.5, 0.5)                     # in any case after 0.5 s


def test_the_grade_limit_matches_carlas():
    assert MAX_START_GRADE_DEG == 7.0
    assert grade_refusal(6.6) is None
    msg = grade_refusal(-7.5)
    assert "7.5" in msg and "7.0" in msg and "issue 204" in msg


def test_the_wheels_spin_at_the_road_speed():
    assert wheel_spin(8.0, 0.35) == pytest.approx(8.0 / 0.35)
    assert wheel_spin(0.0, 0.35) == 0.0


def test_a_coasting_car_gets_no_drive_and_no_brake_but_keeps_its_steering():
    from sim_vehicle_ecu.signals import Actuation
    from aib.control import coasted
    a = coasted(Actuation((50.0,) * 4, (900.0,) * 4, 0.1))
    assert a.drive == (0.0,) * 4 and a.brake == (0.0,) * 4 and a.tire_angle == 0.1


def test_the_start_velocity_lies_along_the_body_and_the_pitch_is_read_from_it():
    import math
    from aib.control import body_pitch_deg, start_velocity
    yaw90 = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))     # w, x, y, z
    assert start_velocity(yaw90, 8.0) == pytest.approx((0.0, 8.0, 0.0), abs=1e-9)
    nose_up = (math.cos(-math.radians(5) / 2), 0.0, math.sin(-math.radians(5) / 2), 0.0)
    v = start_velocity(nose_up, 8.0)
    assert v[2] == pytest.approx(8.0 * math.sin(math.radians(5)))       # up the slope
    assert body_pitch_deg(nose_up) == pytest.approx(5.0)
