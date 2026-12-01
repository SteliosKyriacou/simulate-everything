"""The Lean <-> solver differential test must catch transcription bugs that the numerical tests cannot see
(each mutation below leaves the 12 solver tests and the gradient checks passing)."""
import shutil
from pathlib import Path

import pytest

from simulate_everything import difftest
from simulate_everything.contract import load_meta
from simulate_everything.paths import lake

HERE = Path(__file__).resolve().parents[1]
MUTATIONS = {
    "wall pressure stencil": ("pw = 1.5 * Q[:, 0, 0] - 0.5 * Q[:, 1, 0]", "pw = 1.5 * Q[:, 0, 0] - 0.5 * Q[:, 2, 0]"),
    "far-field vortex sign": ("v - g * dx / r2", "v + g * dx / r2"),
    "radial ghost order": ("2 * W[:, :1] - W[:, 1:2]", "W[:, :1]"),
    "moment arm": ("(xf[:, 0] - 0.25)", "(xf[:, 0] - 0.33)"),
}


@pytest.mark.skipif(lake() is None, reason="Lean not installed")
def test_difftest_passes_on_solver():
    r = difftest.run(HERE, load_meta(HERE))
    assert r["ok"], r


@pytest.mark.skipif(lake() is None, reason="Lean not installed")
@pytest.mark.parametrize("name", list(MUTATIONS))
def test_difftest_catches_mutation(tmp_path, name):
    a, b = MUTATIONS[name]
    d = tmp_path / "hydrofoil"
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("results", "__pycache__", ".pytest_cache", "tests"))
    src = (d / "solver.py").read_text()
    assert a in src
    (d / "solver.py").write_text(src.replace(a, b, 1))
    r = difftest.run(d, load_meta(d))
    assert not r["ok"] and any(s["failures"] for s in r["functions"].values()), name
