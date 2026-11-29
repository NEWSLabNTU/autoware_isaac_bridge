"""Autoware's commands, the vehicle's state and the steering linkage: pure, no Isaac.

The actuation follows acb's contract on CARLA: Autoware's `Control` asks for a longitudinal
acceleration and a tire angle, and the vehicle realizes them. The vehicle interface keeps the
latest `Command` and hands it to the car's onboard computers as their by-wire request
(`sim_vehicle_ecu`: the drive unit, the brakes, the power steering and its actuator); the
linkage here splits the steering actuator's bicycle angle into Ackermann angles for the two
front wheels.
"""
import math
from dataclasses import dataclass, field

# Autoware's GearCommand / GearReport values
GEAR_NEUTRAL, GEAR_DRIVE, GEAR_REVERSE, GEAR_PARK = 1, 2, 20, 22
MOVE_VELOCITY = 0.01  # m/s: a target above this asks the car to move


def driven_wheels(powertrain: str, drive_axle: str) -> tuple:
    """Which wheels (front left, front right, rear left, rear right) the powertrain drives:
    `ideal` all four, otherwise its `drive_axle` (rear, front or all)."""
    if powertrain == "ideal" or drive_axle == "all":
        return (True,) * 4
    front = drive_axle == "front"
    return (front, front, not front, not front)


def release_sticky(drive, brake, velocity, gear, brake_floor, torque, driven, *, speed,
                   standing):
    """The torques PhysX gets: `drive` and `brake` as the onboard computers put them, unless
    the car stands (its own `speed` within `standing`, PhysX's sticky-tyre threshold speed), in
    drive or reverse, asked to move (target `velocity` past MOVE_VELOCITY), with no drive torque
    and every brake below `brake_floor` (released). Then `torque` N m on each `driven` wheel,
    along the target's direction, and no brake: PhysX's sticky tyres hold a standing car until
    a wheel gets drive torque, where a real car with its brakes released rolls (issue 070). A
    target of 0 (stopping, parked) is left to the hold brake.

    Only a standing car: the sticky state exists only below the threshold speed. A moving car
    whose drive torque is 0 because traction control cut it got the release torque on its
    driven wheels too, which kept them spinning past the road. TC read that spin as slip and
    held the torque at 0, so the car never drove again (scensim issue 103)."""
    if (torque <= 0 or abs(speed) > standing or gear not in (GEAR_DRIVE, GEAR_REVERSE)
            or abs(velocity) <= MOVE_VELOCITY
            or any(d != 0.0 for d in drive) or any(b >= brake_floor for b in brake)):
        return tuple(drive), tuple(brake)
    sign = -1.0 if gear == GEAR_REVERSE else 1.0
    return tuple(sign * torque if d else 0.0 for d in driven), (0.0,) * len(brake)


@dataclass
class Command:
    """The latest of Autoware's commands, as the vehicle interface keeps them."""

    acceleration: float = 0.0
    velocity: float = 0.0
    tire_angle: float = 0.0
    gear: int = GEAR_DRIVE
    received: bool = False


@dataclass
class State:
    """The vehicle as Autoware's status topics and the IMU see it, in base_link."""

    position: tuple = (0.0, 0.0, 0.0)
    quat: tuple = (1.0, 0.0, 0.0, 0.0)  # w, x, y, z
    velocity: tuple = (0.0, 0.0, 0.0)  # base_link frame, m/s
    angular_velocity: tuple = (0.0, 0.0, 0.0)  # base_link frame, rad/s
    acceleration: tuple = (0.0, 0.0, 0.0)  # base_link frame, m/s^2, gravity not included
    tire_angle: float = 0.0
    accel_history: list = field(default_factory=list)


def gear_from_command(command):
    """GearCommand.command as the gear the vehicle keeps, or None to ignore it."""
    if command in (GEAR_DRIVE, GEAR_REVERSE, GEAR_PARK, GEAR_NEUTRAL):
        return int(command)
    if 2 <= command <= 19:  # DRIVE_2 ... DRIVE_18
        return GEAR_DRIVE
    return None


def ackermann(tire_angle, wheel_base, wheel_tread):
    """Front (left, right) wheel angles for a bicycle tire angle: tan(inner) = L / (R - t/2),
    tan(outer) = L / (R + t/2), R = L / tan(bicycle)."""
    if abs(tire_angle) < 1e-5:
        return 0.0, 0.0
    radius = wheel_base / math.tan(tire_angle)
    half_t = wheel_tread / 2
    return math.atan(wheel_base / (radius - half_t)), math.atan(wheel_base / (radius + half_t))


def truth_values(state, wheel_states, names, map_origin=(0.0, 0.0, 0.0)):
    """The ground truth a control component declared (sim_vehicle_ecu.component.TRUTH_INPUTS), as
    the world knows it after the last step: only `names`. Pure."""
    w, x, y, z = state.quat
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    vx, vy = state.velocity[0], state.velocity[1]
    out = {}
    for n in names:
        if n == "pose":
            out[n] = (state.position[0] - map_origin[0], state.position[1] - map_origin[1], yaw)
        elif n == "yaw":
            out[n] = yaw
        elif n == "velocity":
            out[n] = (vx, vy)
        elif n == "speed":
            out[n] = vx
        elif n == "yaw_rate":
            out[n] = state.angular_velocity[2]
        elif n == "wheel_slip":
            out[n] = tuple(ws.slip for ws in wheel_states) if wheel_states else (0.0,) * 4
        elif n == "sideslip":
            out[n] = math.atan2(vy, vx) if abs(vx) > 0.1 else 0.0
        else:
            raise ValueError(f"no ground truth {n!r}")
    return out


# --- A car started at its scenario's speed (scensim issue 204) ---------------------------------

STANDSTILL_MPS = 0.1    # a car under this is at rest (acb's STANDSTILL_MPS)
# The start waits for the car to land on its suspension from its spawn: still (vertical speed
# under LANDED_MPS) once SPAWN_DROP_S have passed, or SPAWN_SETTLE_S in any case, as CARLA's
# world server does; otherwise the speed set at the start would be spent on the sag.
SPAWN_DROP_S, SPAWN_SETTLE_S, LANDED_MPS = 0.2, 0.5, 0.1
# Above this pitch a released car does not hold still (CARLA's world server refuses the same).
MAX_START_GRADE_DEG = 7.0


def asks_for_motion(cmd) -> bool:
    """Whether a command asks the car to move (acb's asks_for_motion)."""
    return abs(cmd.velocity) > MOVE_VELOCITY or cmd.acceleration > MOVE_VELOCITY


class PreMotion:
    """Which of a session's arriving commands apply, as acb applies them (acb applies a command
    once, when it arrives; this vehicle runs its latest every substep). Before the session's
    first command asking for motion, a stop command to a car at rest does nothing: before the
    start the car keeps its hold, after it the car keeps its start speed. Anything else applies,
    a stop to a moving car included. `start` (the scenario's start at speed) makes the car coast,
    no drive and no brake, until a command applies."""

    def __init__(self):
        self.motion_commanded = False
        self.coasting = False

    def start(self):
        self.coasting = True

    def take(self, arrived: int, cmd, speed: float) -> bool:
        """`arrived` commands came at this frame's take, the latest being `cmd`, with the car at
        `speed` m/s; whether it applies (False also when nothing arrived)."""
        if not arrived:
            return False
        if asks_for_motion(cmd):
            self.motion_commanded = True
        elif not self.motion_commanded and abs(speed) < STANDSTILL_MPS:
            return False
        self.coasting = False
        return True


def landed(since_spawn: float, vertical_speed: float) -> bool:
    """Whether a car `since_spawn` s after its spawn, moving at `vertical_speed` m/s up or down,
    has landed on its suspension."""
    if since_spawn >= SPAWN_SETTLE_S - 1e-9:
        return True
    return since_spawn >= SPAWN_DROP_S - 1e-9 and abs(vertical_speed) < LANDED_MPS


def grade_refusal(pitch_deg: float):
    """Why a car pitched `pitch_deg` cannot start at speed, or None."""
    if abs(pitch_deg) <= MAX_START_GRADE_DEG:
        return None
    return (f"its pitch {abs(pitch_deg):.1f} deg is over {MAX_START_GRADE_DEG} deg, where a "
            "released car does not hold still before its start (scensim issue 204)")


def wheel_spin(speed: float, wheel_radius: float) -> float:
    """A wheel's rotation speed, rad/s, rolling at `speed` m/s."""
    return speed / wheel_radius if speed else 0.0


def coasted(act):
    """`act` (an Actuation) with no drive and no brake: a car coasting from its start speed
    until a command applies; its steering is kept."""
    n = len(act.drive)
    return act._replace(drive=(0.0,) * n, brake=(0.0,) * len(act.brake)) if n else act


def _body_x(q):
    """The body's x axis in the world for its orientation `q` (w, x, y, z)."""
    w, x, y, z = q
    return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))


def start_velocity(q, speed: float) -> tuple:
    """The world-frame velocity of a car at `speed` m/s along its body x (up or down its
    slope), for its orientation `q` (w, x, y, z)."""
    return tuple(speed * c for c in _body_x(q))


def body_pitch_deg(q) -> float:
    """The body's pitch, deg, nose up positive."""
    return math.degrees(math.asin(max(-1.0, min(1.0, _body_x(q)[2]))))
