"""Analysis of the 2 mm cube capacitor run (results/opt_cube): final design vs standard designs in the same box.

    python analysis_cube.py results/opt_cube
Writes <dir>/analysis.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analysis import electrode_labels  # noqa: E402
from capacitor import CapConfig, Capacitor  # noqa: E402
from fdtd import DT, EPS0  # noqa: E402
from optimize import comb_design, stack_design  # noqa: E402
from reference import electrostatic_C  # noqa: E402


def metrics(cap, x):
    with torch.no_grad():
        o, _, sig = cap.evaluate(x)
    r = {k: float(o[k]) for k in ("C_fF", "G_uS", "C11_fF", "C22_fF")}
    r["volume"] = float(cap.volume(x))
    metal, labels, short = electrode_labels(sig, cap)
    r["shorted"] = bool(short)
    r["floating_metal_cells"] = int(((labels == 0) & metal).sum())
    if not short:
        Cs = electrostatic_C(metal, labels) * EPS0 * cap.cfg.h * 1e15
        r["C_electrostatic_fF"] = float(-Cs[0, 1])
    return r


def main(d: Path):
    conf = json.loads((d / "config.json").read_text())
    c = conf["cfg"]
    base = dict(nxd=c["nxd"], nyd=c["nyd"], nzd=c["nzd"], f0=c["f0"], nsteps=c["nsteps"], sigma_floor=c["sigma_floor"])
    cap = Capacitor(CapConfig(**base, rmin=c["rmin"], beta=32.0))
    x = torch.as_tensor(np.load(d / "x_final.npy"), dtype=DT, device=cap.device)
    out = {"design": metrics(cap, x)}
    for name, eta in (("eroded", 0.7), ("dilated", 0.3)):
        cap.cfg.eta = eta
        with torch.no_grad():
            out["design"][f"C_{name}_fF"] = float(cap.evaluate(x)[0]["C_fF"])
    cap.cfg.eta = 0.5
    shape = (c["nxd"], c["nyd"], c["nzd"])
    bcap = Capacitor(CapConfig(**base, rmin=1.0, beta=0.0))          # binary designs, no filtering
    designs = {"stacked plates, 7 x 150 um, 150 um gaps": stack_design(*shape),
               "interdigitated comb, 150 um, 75 % height": comb_design(*shape, height=0.75)}
    out["baselines"] = {}
    for k, xb in designs.items():
        xb = torch.as_tensor(xb, dtype=DT, device=bcap.device)
        rb = metrics(bcap, xb)
        cap.cfg.eta = 0.7
        with torch.no_grad():
            rb["C_eroded_pipeline_fF"] = float(cap.evaluate(xb.to(cap.device))[0]["C_fF"])
        cap.cfg.eta = 0.5
        out["baselines"][k] = rb
    (d / "analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
