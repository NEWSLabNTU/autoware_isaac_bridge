"""The justfile's recipes that run aib.runner: the physics step as an argument (scensim issue
196: vehicle_check at a chosen rate, e.g. 60 Hz against the 40 Hz default). Pure: reads the
justfile, runs nothing."""
import re
import unittest
from pathlib import Path

JUSTFILE = Path(__file__).resolve().parents[3] / "justfile"


def recipe(name):
    text = JUSTFILE.read_text()
    m = re.search(rf"^{re.escape(name)} \*args:\n((?:    .*\n|\n)+)", text, re.M)
    assert m, name
    return m.group(1)


class RecipesTest(unittest.TestCase):
    def test_isaac_ego_hands_physics_dt_to_the_runner(self):
        body = recipe("isaac-ego")
        self.assertIn('physics_dt:=?*) extra+=(--physics-dt "${a#physics_dt:=}") ;;', body)

    def test_vehicle_check_passes_physics_dt_to_isaac_ego(self):
        body = recipe("vehicle-check")
        self.assertIn('physics_dt:=?*) rate+=("$a") ;;', body)
        self.assertRegex(body, r'isaac-ego ego:="\$ego" \\\n\s+realtime:=true "\$\{rate\[@\]\}"')

    def test_the_usage_lines_name_it(self):
        text = JUSTFILE.read_text()
        self.assertIn("physics_dt:=<s>", text)
        self.assertIn("Usage: just vehicle-check [ego:=<yaml>] [out:=<dir>] [physics_dt:=<s>]", text)


if __name__ == "__main__":
    unittest.main()


class WebHostTest(unittest.TestCase):
    """scensim #179: the play_launch web UI binds loopback unless SCENSIM_WEB_HOST opens it."""

    def test_every_web_ui_is_loopback_unless_opened(self):
        lines = [ln for ln in JUSTFILE.read_text().splitlines() if "--web-addr" in ln and not ln.lstrip().startswith("#")]
        self.assertTrue(lines)
        for ln in lines:
            self.assertIn("--web-addr ${SCENSIM_WEB_HOST:-127.0.0.1}:", ln)
            self.assertNotRegex(ln, r"--web-addr\s+(0\.0\.0\.0|\*|\[::\])")
