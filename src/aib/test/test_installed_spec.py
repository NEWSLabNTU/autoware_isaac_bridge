"""Scensim issue 266: a rig names its spec by package (`sim_vehicle_spec/vehicles/<car>.yaml`),
and aib found it only under its own checkout's `deps/`. An install that is not a symlink to a
checkout (a plain `colcon build`, the release tarball) has no `deps/` beside aib's module, so
an installed rig could not load. Now the checkout's `deps/` comes first, as before (a workspace
sourced on a checkout host must not hand the rig its own, older spec), then the installed
package's share, found by the ament index on AMENT_PREFIX_PATH. Pure: the install is a
temporary prefix laid out as colcon lays one out."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _paths import RIG, SPEC
from aib import rig as rigmod
from aib.rig import Rig

NAMED = "sim_vehicle_spec/vehicles/tesla_model3.yaml"  # as the shipped rig names its spec


def prefix(root, package, files=()):
    """An install prefix holding `package`: its ament index marker and its share."""
    root = Path(root)
    marker = root / "share/ament_index/resource_index/packages" / package
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("")
    share = root / "share" / package
    for rel, src in files:
        (share / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, share / rel)
    return share


class InstalledSpec(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.install = self.tmp / "install"
        self.share = prefix(self.install, "sim_vehicle_spec", [("vehicles/tesla_model3.yaml", SPEC)])
        self.rig = prefix(self.install, "aib", [("config/tesla_model3.rig.yaml", RIG)]) \
            / "config/tesla_model3.rig.yaml"
        # no checkout beside the module, as in a copied install
        no_deps = mock.patch.object(rigmod, "DEPS", self.tmp / "no-checkout/deps")
        no_deps.start()
        self.addCleanup(no_deps.stop)

    def env(self, *prefixes):
        return mock.patch.dict(os.environ, {"AMENT_PREFIX_PATH": os.pathsep.join(map(str, prefixes))})

    def test_the_spec_is_the_installed_packages(self):
        with self.env(self.install):
            self.assertEqual(rigmod.spec_path(self.rig, NAMED), self.share / "vehicles/tesla_model3.yaml")

    def test_an_installed_rig_loads(self):
        with self.env(self.install):
            r = Rig.load(self.rig)
        self.assertEqual(r.name, "tesla_model3")
        self.assertEqual(r.vehicle.mass, 1760.0)

    def test_the_first_prefix_that_has_the_package(self):
        """As ament_index_python: prefixes in order, a prefix without the package's marker
        skipped (an overlay that does not hold the spec)."""
        other = self.tmp / "overlay"
        prefix(other, "aib")
        with self.env(other, self.install):
            self.assertEqual(rigmod.spec_path(self.rig, NAMED), self.share / "vehicles/tesla_model3.yaml")

    def test_the_checkout_is_the_fallback(self):
        """Nothing sourced (Isaac's Python on a checkout): the checkout's deps/, as before."""
        deps = self.tmp / "checkout/deps"
        (deps / "sim_vehicle_spec/vehicles").mkdir(parents=True)
        shutil.copy(SPEC, deps / NAMED)
        with self.env(), mock.patch.object(rigmod, "DEPS", deps):
            self.assertEqual(rigmod.spec_path(self.rig, NAMED), deps / NAMED)

    def test_a_checkout_comes_before_a_sourced_install(self):
        """A checkout host with another workspace sourced: its install may hold an older spec
        (seen on a lab host: spec_hash 01b4d3f5 against the rig's 4087f140), so the checkout's
        deps/, at aib's pins, wins."""
        deps = self.tmp / "checkout/deps"
        (deps / "sim_vehicle_spec/vehicles").mkdir(parents=True)
        shutil.copy(SPEC, deps / NAMED)
        with self.env(self.install), mock.patch.object(rigmod, "DEPS", deps):
            self.assertEqual(rigmod.spec_path(self.rig, NAMED), deps / NAMED)

    def test_a_path_beside_the_rig_still_wins(self):
        """A vehicle kept in another repository names its spec relative to the rig."""
        beside = self.rig.parent / "mine.yaml"
        shutil.copy(SPEC, beside)
        with self.env(self.install):
            self.assertEqual(Path(rigmod.spec_path(self.rig, "mine.yaml")), beside)


if __name__ == "__main__":
    unittest.main()
