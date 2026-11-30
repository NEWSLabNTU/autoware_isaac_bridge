"""The PhysX vehicle's solver settings as its prim holds them, read back once it is built: the
proof a run gives of what it ran with, whatever set the values (the spec; an ego config's
`vehicle` override, which leaves spec_hash as it is; scensim issue 196). Pure: takes a
PhysxSchema.PhysxVehicleAPI, or anything with the same Get...Attr()."""

FIELDS = (
    ("substeps_low", "LowForwardSpeedSubStepCount"),
    ("substeps_high", "HighForwardSpeedSubStepCount"),
    ("substep_threshold_speed", "SubStepThresholdLongitudinalSpeed"),
    ("min_active_slip_denominator", "MinActiveLongitudinalSlipDenominator"),
    ("min_passive_slip_denominator", "MinPassiveLongitudinalSlipDenominator"),
    ("min_lateral_slip_denominator", "MinLateralSlipDenominator"),
)


def read(vehicle_api):
    """{name: value} of FIELDS, as the prim holds them."""
    return {name: getattr(vehicle_api, f"Get{attr}Attr")().Get() for name, attr in FIELDS}


def line(values):
    """The log line: `physx_substeps <low>/<high>` first, then the rest by name."""
    rest = ", ".join(f"{k} {values[k]:g}" for k, _ in FIELDS[2:])
    return f"PhysX vehicle: physx_substeps {values['substeps_low']}/{values['substeps_high']}, {rest}"
