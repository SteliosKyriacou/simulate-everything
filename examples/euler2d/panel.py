"""Hess–Smith panel method (constant-strength sources + one uniform vortex, Kutta condition).

Independent cross-check for the Euler solver: both solve inviscid incompressible flow, so the Euler
lift must approach the panel-method lift as the Euler mesh is refined (the panel method is itself
mesh-converged with ~400 panels).
"""
from __future__ import annotations

import math

import numpy as np


def hess_smith(x: np.ndarray, y: np.ndarray, alpha_deg: float):
    """x, y: closed polygon, clockwise from the TE along the lower surface to the LE and back along the upper
    (first point = last point = TE). Returns (CL, Cp at panel midpoints, midpoints)."""
    a = math.radians(alpha_deg)
    n = len(x) - 1
    xm, ym = 0.5 * (x[:-1] + x[1:]), 0.5 * (y[:-1] + y[1:])
    dx, dy = np.diff(x), np.diff(y)
    L = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    st, ct = np.sin(th), np.cos(th)
    A = np.zeros((n + 1, n + 1))
    bt = np.zeros((n, n + 1))  # tangential velocity influence
    for i in range(n):
        for j in range(n):
            if i == j:
                A[i, j] = 0.5
                bt[i, j] = 0.0
                A[i, n] += 0.0
                bt[i, n] += 0.5
                continue
            # panel j in its local frame
            xr, yr = xm[i] - x[j], ym[i] - y[j]
            xl = xr * ct[j] + yr * st[j]
            yl = -xr * st[j] + yr * ct[j]
            r1 = np.hypot(xl, yl)
            r2 = np.hypot(xl - L[j], yl)
            b = math.atan2(yl, xl - L[j]) - math.atan2(yl, xl)
            lg = math.log(r1 / r2)
            us, vs = lg / (2 * math.pi), b / (2 * math.pi)     # source velocity (local)
            uv, vv = vs, -us                                    # vortex velocity (local)
            # to global, then normal / tangential of panel i
            def proj(u, v):
                ug, vg = u * ct[j] - v * st[j], u * st[j] + v * ct[j]
                return -ug * st[i] + vg * ct[i], ug * ct[i] + vg * st[i]
            sn, stt = proj(us, vs)
            vn, vt = proj(uv, vv)
            A[i, j] = sn
            A[i, n] += vn
            bt[i, j] = stt
            bt[i, n] += vt
    rhs = np.zeros(n + 1)
    rhs[:n] = -(math.cos(a) * -st + math.sin(a) * ct)
    # Kutta: tangential velocities of first and last panels equal in magnitude (opposite directions)
    A[n] = bt[0] + bt[n - 1]
    rhs[n] = -((math.cos(a) * ct[0] + math.sin(a) * st[0]) + (math.cos(a) * ct[n - 1] + math.sin(a) * st[n - 1]))
    q = np.linalg.solve(A, rhs)
    vt = bt @ q + math.cos(a) * ct + math.sin(a) * st
    cp = 1 - vt**2
    gamma = q[n]
    CL = 2 * gamma * L.sum()
    return CL, cp, np.stack([xm, ym], -1)
