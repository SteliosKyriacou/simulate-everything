import numpy as np
from simulate_everything.difftest import emit
from sim import residual

rng = np.random.default_rng(0)
for _ in range(200):
    u, p = rng.normal(size=2) * 10
    emit("resid", [u, p], [residual(u, p)])
