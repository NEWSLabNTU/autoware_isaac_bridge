"""The lint rule: ruff F (pyflakes) over every Python file of this repository, deps/ excluded
(each submodule is linted in its own repository), in CI's PR lane and in `just check`, at the
ruff version scensim's CI image pins. The submodule paths are read from .gitmodules where the
check runs, so a new submodule cannot slip in or out of the list. Pure: reads files, runs
nothing."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUFF = "ruff check --isolated --select F --extend-exclude"
SUBS = "git config -f .gitmodules --get-regexp '^submodule\\..*\\.path$'"


def check_recipe():
    m = re.search(r"^check:.*\n((?:    .*\n|\n)+)", (ROOT / "justfile").read_text(), re.M)
    assert m, "check"
    return m.group(1)


class LintRuleTest(unittest.TestCase):
    def test_ci_runs_ruff_f_over_the_repository(self):
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn('"ruff==0.16.10"', ci)
        self.assertIn(SUBS, ci)
        self.assertIn(f'{RUFF} "$subs" --output-format github .', ci)
        self.assertNotIn("pyflakes src/aib", ci)

    def test_just_check_runs_ruff_f_over_the_repository(self):
        body = check_recipe()
        self.assertIn(SUBS, body)
        self.assertIn(f'{RUFF} "$subs" .', body)
        self.assertNotIn("pyflakes src/aib", body)


if __name__ == "__main__":
    unittest.main()
