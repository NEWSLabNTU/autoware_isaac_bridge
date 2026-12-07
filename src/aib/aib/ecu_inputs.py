"""The onboard computers' inputs, one physics step at a time, for a recorder (scensim #25).

`Vehicle.apply` steps the control component through `step_ecu`, which first hands that step's
(request, sensors, dt) to the vehicle's listener, if a host set one (`Vehicle.ecu_inputs`;
None by default: nothing is kept). `to_json` makes a JSON-ready dict of them and `from_json`
gives them back as the same types; Python's json writes a float as its repr, which reads back
to the same float, so a recorded drive replays through the ECU bit for bit. Pure."""
from sim_vehicle_ecu import Request, Sensors
from sim_vehicle_ecu.signals import AckermannCommand, VescCommand

KINDS = {"autoware": Request, "ackermann": AckermannCommand, "vesc": VescCommand}
_NAMES = {cls: name for name, cls in KINDS.items()}


def step_ecu(ecu, request, sensors, dt, listener=None, faults=None):
    """`ecu.step(request, sensors, dt)`, the listener told first. `faults`: the actuator faults
    in force this step (sim_vehicle_ecu's ActuatorFaults, scensim #196), handed to the step;
    None: the plain step, as a component without actuator faults takes it."""
    if listener is not None:
        listener(request, sensors, dt)
    if faults is None:
        return ecu.step(request, sensors, dt)
    return ecu.step(request, sensors, dt, faults=faults)


def to_json(request, sensors, dt):
    """One step's inputs as plain JSON values: the command's kind and fields, the sensors
    (None before the first physics step) and dt. A declared truth input is not kept."""
    out = {"kind": _NAMES[type(request)], "request": list(request), "dt": dt}
    if sensors is None:
        out["sensors"] = None
    else:
        out["sensors"] = {"wheel_speeds": list(sensors.wheel_speeds), "yaw_rate": sensors.yaw_rate,
                          "accel_x": sensors.accel_x, "accel_y": sensors.accel_y}
    return out


def from_json(d):
    """(request, sensors, dt) from `to_json`'s dict."""
    request = KINDS[d["kind"]](*d["request"])
    s = d["sensors"]
    sensors = None if s is None else Sensors(tuple(s["wheel_speeds"]), s["yaw_rate"],
                                             s["accel_x"], s["accel_y"])
    return request, sensors, d["dt"]
