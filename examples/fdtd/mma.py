"""Method of Moving Asymptotes (Svanberg 1987) for  min f(x)  s.t.  g(x) <= 0,  xmin <= x <= xmax,
one inequality constraint, solved exactly through its 1-D concave dual (bisection on the multiplier)."""
from __future__ import annotations

import numpy as np


class MMA:
    def __init__(self, n, move=0.2, asyinit=0.5, asyincr=1.2, asydecr=0.7, xmin=0.0, xmax=1.0):
        self.n, self.move = n, move
        self.asyinit, self.asyincr, self.asydecr = asyinit, asyincr, asydecr
        self.xmin, self.xmax = xmin, xmax
        self.it = 0
        self.xold1 = self.xold2 = None
        self.low = self.upp = None

    def step(self, x, f, df, g, dg):
        x = np.asarray(x, float)
        rng = self.xmax - self.xmin
        if self.it < 2:
            low, upp = x - self.asyinit * rng, x + self.asyinit * rng
        else:
            s = (x - self.xold1) * (self.xold1 - self.xold2)
            fac = np.where(s > 0, self.asyincr, np.where(s < 0, self.asydecr, 1.0))
            low = x - fac * (self.xold1 - self.low)
            upp = x + fac * (self.upp - self.xold1)
            low = np.clip(low, x - 10 * rng, x - 0.01 * rng)
            upp = np.clip(upp, x + 0.01 * rng, x + 10 * rng)
        alpha = np.maximum.reduce([self.xmin * np.ones_like(x), low + 0.1 * (x - low), x - self.move * rng])
        beta = np.minimum.reduce([self.xmax * np.ones_like(x), upp - 0.1 * (upp - x), x + self.move * rng])
        ux, xl = upp - x, x - low

        def pq(d):
            p = ux ** 2 * (1.001 * np.maximum(d, 0) + 0.001 * np.maximum(-d, 0) + 1e-5 / rng)
            q = xl ** 2 * (0.001 * np.maximum(d, 0) + 1.001 * np.maximum(-d, 0) + 1e-5 / rng)
            return p, q

        p0, q0 = pq(df)
        p1, q1 = pq(dg)
        b = -g + (p1 / ux + q1 / xl).sum()          # g~(x) = sum(p1/(U-x) + q1/(x-L)) - b

        def xof(lam):
            P, Q = p0 + lam * p1, q0 + lam * q1
            sp, sq = np.sqrt(P), np.sqrt(Q)
            xn = (sp * low + sq * upp) / (sp + sq)
            return np.clip(xn, alpha, beta)

        def gt(lam):
            xn = xof(lam)
            return (p1 / (upp - xn) + q1 / (xn - low)).sum() - b

        lo, hi = 0.0, 1.0
        if gt(0.0) <= 0:
            lam = 0.0
        else:
            while gt(hi) > 0 and hi < 1e12:
                hi *= 10
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if gt(mid) > 0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 1e-12 * max(1.0, hi):
                    break
            lam = hi
        xn = xof(lam)
        self.xold2, self.xold1 = self.xold1, x.copy()
        self.low, self.upp = low, upp
        self.it += 1
        return xn, lam


class MMAm:
    """MMA (Svanberg 1987/2002) for  min f(x)  s.t.  g_i(x) <= 0 (i = 1..m),  xmin <= x <= xmax.
    Standard form with elastic variables y_i (a0 = 1, a_i = 0, c_i = cbig, d_i = 1): the subproblem is solved
    through its concave dual in lambda >= 0 (L-BFGS-B), x(lambda) in closed form per variable."""

    def __init__(self, n, m, move=0.2, asyinit=0.5, asyincr=1.2, asydecr=0.7, xmin=0.0, xmax=1.0, cbig=1e3):
        self.n, self.m, self.move = n, m, move
        self.asyinit, self.asyincr, self.asydecr = asyinit, asyincr, asydecr
        self.xmin, self.xmax, self.cbig = xmin, xmax, cbig
        self.it = 0
        self.xold1 = self.xold2 = None
        self.low = self.upp = None
        self.lam = np.zeros(m)

    def step(self, x, f, df, g, dg):
        """g: (m,), dg: (m, n). Returns new x and the multipliers."""
        from scipy.optimize import minimize
        x = np.asarray(x, float)
        g = np.asarray(g, float)
        dg = np.asarray(dg, float)
        rng = self.xmax - self.xmin
        if self.it < 2:
            low, upp = x - self.asyinit * rng, x + self.asyinit * rng
        else:
            s = (x - self.xold1) * (self.xold1 - self.xold2)
            fac = np.where(s > 0, self.asyincr, np.where(s < 0, self.asydecr, 1.0))
            low = x - fac * (self.xold1 - self.low)
            upp = x + fac * (self.upp - self.xold1)
            low = np.clip(low, x - 10 * rng, x - 0.01 * rng)
            upp = np.clip(upp, x + 0.01 * rng, x + 10 * rng)
        alpha = np.maximum.reduce([self.xmin * np.ones_like(x), low + 0.1 * (x - low), x - self.move * rng])
        beta = np.minimum.reduce([self.xmax * np.ones_like(x), upp - 0.1 * (upp - x), x + self.move * rng])
        ux, xl = upp - x, x - low

        def pq(d):
            p = ux ** 2 * (1.001 * np.maximum(d, 0) + 0.001 * np.maximum(-d, 0) + 1e-5 / rng)
            q = xl ** 2 * (0.001 * np.maximum(d, 0) + 1.001 * np.maximum(-d, 0) + 1e-5 / rng)
            return p, q

        p0, q0 = pq(df)
        P, Q = zip(*[pq(dg[i]) for i in range(self.m)])
        P, Q = np.array(P), np.array(Q)
        b = -g + (P / ux + Q / xl).sum(1)                       # g~_i(x) = sum(P_i/(U-x) + Q_i/(x-L)) - b_i

        def xof(lam):
            Pl, Ql = p0 + lam @ P, q0 + lam @ Q
            sp, sq = np.sqrt(Pl), np.sqrt(Ql)
            return np.clip((sp * low + sq * upp) / (sp + sq), alpha, beta)

        def negdual(lam):
            xn = xof(lam)
            y = np.maximum(0.0, lam - self.cbig)                 # elastic variables (d_i = 1)
            gt = (P / (upp - xn) + Q / (xn - low)).sum(1) - b
            Lval = ((p0 + lam @ P) / (upp - xn) + (q0 + lam @ Q) / (xn - low)).sum() - lam @ b \
                + (self.cbig * y + 0.5 * y * y - lam * y).sum()
            return -Lval, -(gt - y)

        res = minimize(negdual, np.maximum(self.lam, 0.0), jac=True, method="L-BFGS-B",
                       bounds=[(0.0, None)] * self.m, options=dict(maxiter=500, ftol=1e-14, gtol=1e-10))
        lam = res.x
        xn = xof(lam)
        self.xold2, self.xold1 = self.xold1, x.copy()
        self.low, self.upp = low, upp
        self.lam = lam
        self.it += 1
        return xn, lam
