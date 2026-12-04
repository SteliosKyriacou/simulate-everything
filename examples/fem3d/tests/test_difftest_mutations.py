"""The Lean <-> solver differential test must catch plausible transcription bugs in the element formulas."""
import os
import shutil
from pathlib import Path

import pytest

from simulate_everything import difftest
from simulate_everything.contract import load_meta
from simulate_everything.paths import lake

HERE = Path(__file__).resolve().parents[1]
MUTATIONS = {
    # name: (file, original, mutant)
    "G0 missing a term": ("fem.py", "g0 = -(g1 + g2 + g3)", "g0 = -(g1 + g2)"),
    "curl factor 2 dropped": ("fem.py", "torch.stack([2.0 * cross(G[..., p, :], G[..., q, :])",
                              "torch.stack([1.0 * cross(G[..., p, :], G[..., q, :])"),
    "tet integral 1/20 -> 1/24": ("fem.py", "return _whitney_mass(G, V, eps, TET_EDGES, 20.0)",
                                  "return _whitney_mass(G, V, eps, TET_EDGES, 24.0)"),
    "triangle dual-basis sign": ("fem.py", "g1 = (a22[..., None] * e1 - a12[..., None] * e2) / det[..., None]",
                                 "g1 = (a22[..., None] * e1 + a12[..., None] * e2) / det[..., None]"),
    "lumped-port integral A/3 -> A/2": ("fem.py", "torch.stack([A / 3.0 * dot(", "torch.stack([A / 2.0 * dot("),
    "face function sign": ("basis.py", "B.append([(1, _e(nv, j, i), k), (-1, _e(nv, j, k), i)])",
                           "B.append([(1, _e(nv, j, i), k), (1, _e(nv, j, k), i)])"),
    "monomial integral factorial": ("basis.py", "return Fraction(num, factorial(sum(alpha) + dim))",
                                    "return Fraction(num, factorial(sum(alpha) + dim - 1))"),
    "curl coefficient alpha_k dropped": ("basis.py", "C[a, b, s, k, t, l] = _icast_int(ca * al[k] * cb * be[l])",
                                         "C[a, b, s, k, t, l] = _icast_int(ca * cb * be[l])"),
}


@pytest.mark.skipif(lake() is None, reason="Lean not installed")
@pytest.mark.parametrize("name", list(MUTATIONS))
def test_difftest_catches_mutation(tmp_path, name, monkeypatch):
    f, a, b = MUTATIONS[name]
    d = tmp_path / "fem3d"
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("results", "__pycache__", ".pytest_cache", "tests"))
    src = (d / f).read_text()
    assert a in src, (f, a)
    (d / f).write_text(src.replace(a, b, 1))
    monkeypatch.setenv("FEM3D_DIFFTEST_QUICK", "1")
    r = difftest.run(d, load_meta(d))
    assert not r["ok"] and any(s["failures"] for s in r["functions"].values()), name
