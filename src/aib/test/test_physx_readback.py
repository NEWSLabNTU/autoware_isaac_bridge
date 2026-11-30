"""The PhysX vehicle's solver settings read back from its prim (aib.physx_readback): the proof a
run gives of the substeps it ran with, whatever set them (the spec, an ego config's `vehicle`
override; scensim issue 196). Pure: a stand-in for PhysxSchema.PhysxVehicleAPI."""
import re
import unittest
from pathlib import Path

_paths = __import__("_paths")  # sys.path, for direct runs
from aib import physx_readback


class _Attr:
    def __init__(self, value):
        self.value = value

    def Get(self):
        return self.value


class _VehicleAPI:
    def __init__(self, **values):
        self.values = values

    def __getattr__(self, name):
        m = re.fullmatch(r"Get(\w+)Attr", name)
        if not m:
            raise AttributeError(name)
        return lambda: _Attr(self.values.get(m.group(1)))


class PhysxReadbackTest(unittest.TestCase):
    def test_reads_the_substeps_and_slip_denominators(self):
        v = _VehicleAPI(LowForwardSpeedSubStepCount=12, HighForwardSpeedSubStepCount=12,
                        SubStepThresholdLongitudinalSpeed=5.0,
                        MinActiveLongitudinalSlipDenominator=1.0,
                        MinPassiveLongitudinalSlipDenominator=1.0,
                        MinLateralSlipDenominator=0.1)
        got = physx_readback.read(v)
        self.assertEqual(got["substeps_low"], 12)
        self.assertEqual(got["substeps_high"], 12)
        self.assertEqual(got["substep_threshold_speed"], 5.0)
        self.assertEqual(got["min_active_slip_denominator"], 1.0)
        self.assertEqual(got["min_passive_slip_denominator"], 1.0)
        self.assertEqual(got["min_lateral_slip_denominator"], 0.1)

    def test_the_log_line_names_them(self):
        line = physx_readback.line({"substeps_low": 12, "substeps_high": 12,
                                    "substep_threshold_speed": 5.0,
                                    "min_active_slip_denominator": 1.0,
                                    "min_passive_slip_denominator": 1.0,
                                    "min_lateral_slip_denominator": 0.1})
        self.assertIn("physx_substeps 12/12", line)
        self.assertIn("min_active_slip_denominator 1", line)

    def test_the_vehicle_logs_it_once_built(self):
        src = (Path(physx_readback.__file__).parent / "isaac" / "vehicle.py").read_text()
        self.assertIn("physx_readback.line(physx_readback.read(v))", src)


if __name__ == "__main__":
    unittest.main()
