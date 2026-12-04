"""Run one configuration: python run_case.py <config> [json overrides] [tag] [options]
-> <tag>_solution.pt (default results/), printed coefficients.

options
  --out PATH          where to write the solution (large; keep it outside the repository if you like)
  --checkpoint DIR    save the state every 5 Newton steps of every level to DIR/L<level>_<ni>.pt ({"Q", "it", "res"})
  --resume PATH       skip grid sequencing: start the finest-level Newton solve from the state in PATH (a solution
                      or checkpoint file of the same grid)
  --newton JSON       NewtonOptions overrides for that resumed solve, e.g. '{"line_search": 0, "cfl0": 1.0}'
                      (pure pseudo-transient continuation; see NOTES.md, "Validation grid fine_le")
"""
import json
import os
import sys
import time

import torch

import sim
import solver
import wing
from solver import NewtonOptions

args, opts = [], {}
it = iter(sys.argv[1:])
for a in it:
    if a.startswith("--"):
        opts[a[2:]] = next(it)
    else:
        args.append(a)
name = args[0]
over = json.loads(args[1]) if len(args) > 1 else {}
tag = args[2] if len(args) > 2 else name
cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in sim.CONFIGS[name].items()}
for k, v in over.items():
    if isinstance(v, dict):
        cfg.setdefault(k, {}).update(v)
    else:
        cfg[k] = v
cfg["verbose"] = True
s = sim._sim(cfg)

if "checkpoint" in opts:
    os.makedirs(opts["checkpoint"], exist_ok=True)
    _newton, level = solver.newton_solve, [0]

    def _checkpointed(rans, G, Q0, opt=None, callback=None):
        level[0] += 1
        f = f"{opts['checkpoint']}/L{level[0]}_{rans.topo.ni}.pt"

        def cb(i, Q, res):
            if i % 5 == 0:
                torch.save({"Q": Q.detach().cpu(), "it": i, "res": res}, f)
        return _newton(rans, G, Q0, opt, cb)
    wing.newton_solve = _checkpointed

t0 = time.time()
if "resume" in opts:
    Q0 = torch.load(opts["resume"], map_location="cpu")["Q"].to(s.cfg.device)
    p = s.tensors(sim.default_params())
    with torch.no_grad():
        G = s.geometry(p)
    no = dict(tol=s.cfg.tol, max_iter=s.cfg.max_iter, verbose=True)
    no.update(json.loads(opts.get("newton", "{}")))
    print("resume from", opts["resume"].split("/")[-1], "with NewtonOptions", no, flush=True)
    Q, info = wing.newton_solve(s.rans, G, Q0, NewtonOptions(**no))
else:
    Q, G, info = s.solve(sim.default_params())
out = {k: float(v) for k, v in s.outputs(Q, G).items()}
print("RESULT", tag, json.dumps(out), "converged", info.converged, "iters", info.iterations, "time", time.time() - t0, flush=True)
extra = {"resumed_from": opts["resume"].split("/")[-1], "newton": opts.get("newton", "{}")} if "resume" in opts else {}
torch.save({"Q": Q.cpu(), "cfg": cfg, "out": out,
            "info": {"converged": bool(info.converged), "newton_iterations": info.iterations,
                     "residual": float(info.history[-1]), "seconds": time.time() - t0, **extra}},
           opts.get("out", f"results/{tag}_solution.pt"))
