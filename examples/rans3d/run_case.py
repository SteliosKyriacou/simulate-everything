"""Run one configuration: python run_case.py <config> [json overrides] -> results/<tag>_solution.pt, printed coefficients."""
import json
import sys
import time

import torch

import sim

name = sys.argv[1]
over = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
tag = sys.argv[3] if len(sys.argv) > 3 else name
cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in sim.CONFIGS[name].items()}
for k, v in over.items():
    if isinstance(v, dict):
        cfg.setdefault(k, {}).update(v)
    else:
        cfg[k] = v
cfg["verbose"] = True
s = sim._sim(cfg)
t0 = time.time()
Q, G, info = s.solve(sim.default_params())
out = {k: float(v) for k, v in s.outputs(Q, G).items()}
print("RESULT", tag, json.dumps(out), "converged", info.converged, "iters", info.iterations, "time", time.time() - t0, flush=True)
torch.save({"Q": Q.cpu(), "cfg": cfg, "out": out}, f"results/{tag}_solution.pt")
