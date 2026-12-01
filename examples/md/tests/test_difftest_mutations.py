"""The Lean <-> solver differential test must catch transcription bugs. Each mutation below is a plausible
slip; the comment says whether the numerical tests in test_md.py also see it."""
import shutil
from pathlib import Path

import pytest

from simulate_everything import difftest
from simulate_everything.contract import load_meta
from simulate_everything.paths import lake

HERE = Path(__file__).resolve().parents[1]
MUTATIONS = {
    # energy shift with the wrong sign: forces, dynamics and energy conservation are unchanged (missed by tests)
    "shift sign": ("u = 4 * eps * (s12 - s6) - 4 * eps * (c12 - c6)", "u = 4 * eps * (s12 - s6) + 4 * eps * (c12 - c6)"),
    # g(r) normalised with N²/2 pairs instead of N(N-1)/2: a 1/N bias inside any statistical tolerance (missed)
    "rdf pair count": ("ideal = nframes * (n * (n - 1) / 2) * shell / vol", "ideal = nframes * (n * n / 2) * shell / vol"),
    # S(k) divided by N-1: a 1/N bias (missed by the statistical S(k) test)
    "S(k) normalisation": ("return (c * c + s * s) / x.shape[0]", "return (c * c + s * s) / (x.shape[0] - 1)"),
    # pressure tail coefficient copied from the energy tail (caught also by the quadrature test)
    "pressure tail": ("(2 / 3 * s9 - s3)", "(1 / 3 * s9 - s3)"),
    # half-box rounding with the wrong offset: identical except near |d| = L/2 (missed: those pairs are beyond r_c)
    "minimum image offset": ("torch.floor(d / box + 0.5)", "torch.floor(d / box + 0.4999)"),
}


@pytest.mark.skipif(lake() is None, reason="Lean not installed")
def test_difftest_passes_on_solver():
    r = difftest.run(HERE, load_meta(HERE))
    assert r["ok"], r


@pytest.mark.skipif(lake() is None, reason="Lean not installed")
@pytest.mark.parametrize("name", list(MUTATIONS))
def test_difftest_catches_mutation(tmp_path, name):
    a, b = MUTATIONS[name]
    d = tmp_path / "md"
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("results", "__pycache__", ".pytest_cache", "tests", "data"))
    src = (d / "md.py").read_text()
    assert a in src
    (d / "md.py").write_text(src.replace(a, b, 1))
    r = difftest.run(d, load_meta(d))
    assert not r["ok"] and any(s["failures"] for s in r["functions"].values()), name
