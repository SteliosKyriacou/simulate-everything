"""Adjoint gradients of CL, CD, CM w.r.t. every NURBS control-point coordinate and weight, with verification:
python run_grad.py <tag> [n_fd]
  * adjoint (one GMRES solve per output, all 360 parameters)        -> results/<tag>_gradients.npz
  * tangent (forward-mode) along random directions (one solve each) -> adjoint . d == tangent
  * central finite differences along the same directions (re-solving the flow to 1e-13)
  -> results/<tag>_gradient_verification.json"""
import json
import sys
import time

import numpy as np
import torch
from torch.func import jvp

import sim
from rans import DT
from solver import NewtonOptions, newton_solve, tangent_solve

tag = sys.argv[1]
n_dir = int(sys.argv[2]) if len(sys.argv) > 2 else 2
dat = torch.load(f"results/{tag}_solution.pt", weights_only=False)
cfg = {**dat["cfg"], "verbose": False}
s = sim._sim(cfg)
p0 = sim.default_params()
pt = s.tensors(p0)
with torch.no_grad():
    G = s.geometry(pt)
Q = dat["Q"].to(G["vol"].device)
# polish the stored state to the gradient tolerance
Q, info = newton_solve(s.rans, G, Q, NewtonOptions(tol=1e-12, cfl0=1e4, max_iter=60, verbose=True))
s._last = (pt, Q)
t0 = time.time()
grads, infos = s.gradients(p0, outputs=("CL", "CD", "CM"), Q=Q, verbose=True)
t_adj = time.time() - t0
np.savez(f"results/{tag}_gradients.npz", **{f"{o}_{k}": v for o, d in grads.items() for k, v in d.items()})

rng = np.random.default_rng(1)
rows = []
base = {k: float(v) for k, v in s.outputs(Q, G).items()}
for n in range(n_dir):
    d = {k: rng.normal(size=v.shape) for k, v in p0.items()}
    d["cp"] *= 1e-4                      # 0.1 mm moves (1 mm can cross the sharp TE: self-intersection)
    d["cp"][:, 0, 1] = 0.0
    d["weights"] *= 1e-3
    dt = {k: torch.tensor(v, dtype=DT, device=Q.device) for k, v in d.items()}
    adj = {o: float(sum((grads[o][k] * d[k]).sum() for k in d)) for o in grads}
    # tangent
    t0_ = torch.zeros((), dtype=DT, device=Q.device)
    _, Rb = jvp(lambda t: s.rans.residual(Q, s.geometry({k: pt[k] + t * dt[k] for k in pt})), (t0_,), (torch.ones_like(t0_),))
    w, ti, _ = tangent_solve(s.rans, G, Q, -Rb, tol=1e-10, maxiter=800)
    print(f"[tangent] direction {n}: gmres {ti['iters']} its, rel {ti['rel']:.1e}", flush=True)
    tan = {}
    for o in grads:
        _, fb = jvp(lambda t: s.outputs(Q, s.geometry({k: pt[k] + t * dt[k] for k in pt}))[o], (t0_,), (torch.ones_like(t0_),))
        _, fq = jvp(lambda q: s.outputs(q, G)[o], (Q,), (w,))
        tan[o] = float(fb + fq)
    # central FD
    fd = {}
    for h in (1.0,):
        vals = []
        for sg in (1, -1):
            pp = {k: p0[k] + sg * h * d[k] for k in p0}
            ppt = s.tensors(pp)
            with torch.no_grad():
                Gp = s.geometry(ppt)
            Qp, ip = newton_solve(s.rans, Gp, Q, NewtonOptions(tol=1e-12, cfl0=1e4, max_iter=60, verbose=False))
            print(f"[fd] direction {n} sign {sg}: newton {ip.iterations} its, res {ip.history[-1]:.1e}", flush=True)
            vals.append({k: float(v) for k, v in s.outputs(Qp, Gp).items()})
        fd = {o: (vals[0][o] - vals[1][o]) / (2 * h) for o in grads}
    rows.append({"direction": n, "adjoint": adj, "tangent": tan, "fd": fd,
                 "rel_adj_tan": {o: abs(adj[o] - tan[o]) / max(abs(tan[o]), 1e-300) for o in grads},
                 "rel_adj_fd": {o: abs(adj[o] - fd[o]) / max(abs(fd[o]), 1e-300) for o in grads}})
    print(json.dumps(rows[-1]), flush=True)
out = {"tag": tag, "outputs": base, "adjoint_seconds": t_adj,
       "adjoint_info": {o: {k: v for k, v in i.items()} for o, i in infos.items()}, "checks": rows}
json.dump(out, open(f"results/{tag}_gradient_verification.json", "w"), indent=1)
print("adjoint time", t_adj)
