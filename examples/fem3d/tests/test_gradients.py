"""Exact discrete adjoint vs central finite differences on the check case (shape knots and permittivity)."""
import numpy as np

import sim


def test_adjoint_matches_finite_differences():
    p = sim.default_params()
    g = sim.gradients(p, ["S11_dB", "S21_dB"], ["knots", "eps"])
    for o in ("S11_dB", "S21_dB"):
        for key in ("knots", "eps"):
            for i in range(len(p[key])):
                h = 1e-7 if key == "knots" else 1e-5
                pp = {k: v.copy() for k, v in p.items()}
                pm = {k: v.copy() for k, v in p.items()}
                pp[key][i] += h
                pm[key][i] -= h
                fd = (sim.simulate(pp)[o] - sim.simulate(pm)[o]) / (2 * h)
                assert abs(fd - g[o][key][i]) <= 1e-6 * abs(fd) + 1e-9, (o, key, i, fd, g[o][key][i])
