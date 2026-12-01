"""The Lean <-> solver differential test must catch plausible transcription bugs: each mutation below is planted
in a copy of the solver, and the differential test against proofs/RANS3D.lean must report a mismatch."""
import shutil
from pathlib import Path

import pytest

from simulate_everything import difftest
from simulate_everything.contract import load_meta
from simulate_everything.paths import lake

HERE = Path(__file__).resolve().parents[1]
MUTATIONS = {  # name: (file, original, mutated)
    "Roe contact-wave entropy fix": ("rans.py", "l2 = sabs(Un, num.ef_contact * c)", "l2 = sabs(Un, num.ef_acoustic * c)"),
    "van Albada denominator": ("rans.py", "(a * a + b * b + 2 * eps2)", "(a * a + b * b + eps2)"),
    "stress trace factor": ("rans.py", "(2.0 / 3.0) * div[..., None, None]", "(1.0 / 3.0) * div[..., None, None]"),
    "SST F1 exponent": ("rans.py", "F1 = torch.tanh(arg1 ** 4)", "F1 = torch.tanh(arg1 ** 2)"),
    "SST cross-diffusion factor": ("rans.py", "cross = 2 * (1 - F1)", "cross = (1 - F1)"),
    "k-face centre node order": ("rans.py", "xf_k = 0.25 * (Xp[:-1, :-1] + Xp[1:, :-1] + Xp[1:, 1:] + Xp[:-1, 1:])",
                                 "xf_k = 0.25 * (Xp[:-1, :-1] + Xp[1:, :-1] + Xp[1:, 1:] + Xp[1:, 1:])"),
    "pitching-moment arm": ("wing.py", "r[..., 2] * dF[..., 0] - r[..., 0] * dF[..., 2]",
                            "r[..., 0] * dF[..., 2] - r[..., 2] * dF[..., 0]"),
    "closed trailing-edge basis": ("mesh.py", "Nu[:, 0] += Nu[:, NU_SEC]", "Nu[:, 0] += Nu[:, NU_SEC - 1]"),
}
IGNORE = shutil.ignore_patterns("results", "__pycache__", ".pytest_cache", "tests", "raw", "*.json")


@pytest.mark.skipif(lake() is None, reason="Lean not installed")
def test_difftest_passes_on_solver():
    r = difftest.run(HERE, load_meta(HERE))
    assert r["ok"], r


@pytest.mark.skipif(lake() is None, reason="Lean not installed")
@pytest.mark.parametrize("name", list(MUTATIONS))
def test_difftest_catches_mutation(tmp_path, name):
    f, a, b = MUTATIONS[name]
    d = tmp_path / "rans3d"
    shutil.copytree(HERE, d, ignore=IGNORE)
    src = (d / f).read_text()
    assert a in src, name
    (d / f).write_text(src.replace(a, b, 1))
    r = difftest.run(d, load_meta(d))
    assert not r["ok"] and any(s["failures"] for s in r.get("functions", {}).values()), name
