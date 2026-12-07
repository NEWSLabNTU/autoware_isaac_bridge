"""The onboard computers' inputs, one physics step at a time, for a recorder (scensim #25).

`Vehicle.apply` steps the control component through `step_ecu`, which first hands that step's
(request, sensors, dt) to the vehicle's listener, if a host set one (`Vehicle.ecu_inputs`;
None by default: nothing is kept). `to_json` makes a JSON-ready dict of them and `from_json`
gives them back as the same types; Python's json writes a float as its repr, which reads back
to the same float, so a recorded drive replays through the ECU bit for bit. A step inside an
actuator fault's window (scensim #196) also carries its faults (sim_vehicle_ecu's ActuatorFaults):
the listener is then told (request, sensors, dt, faults), `to_json` writes them as
`actuator_faults`, and `from_json` gives them back, None for a step without (scensim #241). A
step without faults is written as before, so a recording made before them still replays. Pure."""
from sim_vehicle_ecu import Request, Sensors
from sim_vehicle_ecu.signals import AckermannCommand, ActuatorFaults, VescCommand

KINDS = {"autoware": Request, "ackermann": AckermannCommand, "vesc": VescCommand}
_NAMES = {cls: name for name, cls in KINDS.items()}


def step_ecu(ecu, request, sensors, dt, listener=None, faults=None):
    """`ecu.step(request, sensors, dt)`, the listener told first. `faults`: the actuator faults
    in force this step (sim_vehicle_ecu's ActuatorFaults, scensim #196), handed to the step;
    None: the plain step, as a component without actuator faults takes it. The listener is told
    the faults only when there are any, so a listener of (request, sensors, dt) still serves a
    drive without them."""
    if listener is not None:
        if faults is None:
            listener(request, sensors, dt)
        else:
            listener(request, sensors, dt, faults)
    if faults is None:
        return ecu.step(request, sensors, dt)
    return ecu.step(request, sensors, dt, faults=faults)


def to_json(request, sensors, dt, faults=None):
    """One step's inputs as plain JSON values: the command's kind and fields, the sensors
    (None before the first physics step), dt and, inside an actuator fault's window, the faults
    (`actuator_faults`, absent otherwise). A declared truth input is not kept."""
    out = {"kind": _NAMES[type(request)], "request": list(request), "dt": dt}
    if sensors is None:
        out["sensors"] = None
    else:
        out["sensors"] = {"wheel_speeds": list(sensors.wheel_speeds), "yaw_rate": sensors.yaw_rate,
                          "accel_x": sensors.accel_x, "accel_y": sensors.accel_y}
    if faults is not None:
        f = faults._asdict()
        f["brake_factor"] = list(f["brake_factor"])
        out["actuator_faults"] = f
    return out


def from_json(d):
    """(request, sensors, dt, faults) from `to_json`'s dict, faults None for a step without;
    `ecu.step(*from_json(d))` replays the step."""
    request = KINDS[d["kind"]](*d["request"])
    s = d["sensors"]
    sensors = None if s is None else Sensors(tuple(s["wheel_speeds"]), s["yaw_rate"],
                                             s["accel_x"], s["accel_y"])
    f = d.get("actuator_faults")
    faults = None if f is None else ActuatorFaults(**f)
    return request, sensors, d["dt"], faults
