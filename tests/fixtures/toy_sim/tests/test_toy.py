import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sim


def test_residual_zero():
    import numpy as np
    u = sim._solve(np.array([2.5]), 1e-14)
    assert abs(u[0] ** 3 + u[0] - 2.5) < 1e-13
