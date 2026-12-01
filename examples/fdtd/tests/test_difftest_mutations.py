"""The Lean <-> solver differential test must catch plausible transcription bugs (several of them leave the
numerical tests passing: the solver stays self-consistent, only for the wrong model)."""
import shutil
from pathlib import Path

import pytest

from simulate_everything import difftest
from simulate_everything.contract import load_meta
from simulate_everything.paths import lake

HERE = Path(__file__).resolve().parents[1]
MUTATIONS = {
    # file, original, mutant
    "edge average neighbour": ("fdtd.py", "sx[:, 1:, :-1] + sx[:, :-1, 1:]", "sx[:, 1:, :-1] + sx[:, 1:, 1:]"),
    "CN half step": ("fdtd.py", "b = sig * (0.5 * dt)", "b = sig * dt"),
    "padded curl sign": ("fdtd.py", "Cy = _dpad(Hx, -1) - _dpad(Hz, -3)", "Cy = _dpad(Hz, -3) - _dpad(Hx, -1)"),
    "source half-step phase": ("fdtd.py", "m = torch.arange(Vs.shape[0], dtype=DT, device=device) + 0.5",
                               "m = torch.arange(Vs.shape[0], dtype=DT, device=device) + 1.0"),
    "de-embedding factor": ("fdtd.py", "c = math.cos(0.5 * w * dt)", "c = 1.0"),
    "projection threshold": ("capacitor.py", "math.tanh(b * (1 - e))", "math.tanh(b * (1 + e))"),
    "CPML coefficient sign": ("fdtd.py", "return s / (s + a) * (b - 1.0)", "return s / (s + a) * (1.0 - b)"),
    "CPML memory weights swapped": ("fdtd.py", "P[key] = b * psi[key] + c * D", "P[key] = c * psi[key] + b * D"),
    "FIT factors y/z swapped": ("fdtd.py", "return (sy * sz / sx, sx * sz / sy, sx * sy / sz)",
                                "return (sy * sz / sx, sx * sy / sz, sx * sz / sy)"),
}


@pytest.mark.skipif(lake() is None, reason="Lean not installed")
def test_difftest_passes_on_solver():
    r = difftest.run(HERE, load_meta(HERE))
    assert r["ok"], r


@pytest.mark.skipif(lake() is None, reason="Lean not installed")
@pytest.mark.parametrize("name", list(MUTATIONS))
def test_difftest_catches_mutation(tmp_path, name):
    f, a, b = MUTATIONS[name]
    d = tmp_path / "fdtd"
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("results", "__pycache__", ".pytest_cache", "tests"))
    src = (d / f).read_text()
    assert a in src, (f, a)
    (d / f).write_text(src.replace(a, b, 1))
    r = difftest.run(d, load_meta(d))
    assert not r["ok"] and any(s["failures"] for s in r["functions"].values()), name
