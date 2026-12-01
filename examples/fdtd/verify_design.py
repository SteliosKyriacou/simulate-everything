"""Strict verification of a capacitor design: threshold at rho = 0.5 (copper/air), full-wave C, G, Q at f0
(and at 2x run length), independent electrostatic C, short check, DC insulation. Usage: verify_design.py DIR"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import electrode_labels  # noqa: E402
from capacitor import CapConfig, Capacitor  # noqa: E402
from fdtd import EPS0  # noqa: E402
from optimize import comb_design, stack_design  # noqa: E402
from reference import electrostatic_C  # noqa: E402
from scipy import ndimage  # noqa: E402


def binary_metrics(c, xb, nsteps):
    cap = Capacitor(CapConfig(nxd=c["nxd"], nyd=c["nyd"], nzd=c["nzd"], f0=c["f0"], nsteps=nsteps, rmin=1.0, beta=0.0,
                              sigma_floor=c["sigma_floor"]))
    with torch.no_grad():
        o, _, sig = cap.evaluate(torch.as_tensor(xb, device=cap.device))
    C, G = float(o["C_fF"]), float(o["G_uS"])
    r = {"C_fF": C, "G_uS": G, "Q": 2 * np.pi * c["f0"] * C * 1e-15 / (G * 1e-6) if G else float("inf"),
         "metal": float(xb.mean())}
    metal = xb > 0.5
    full = np.zeros((xb.shape[0] + 2,) + xb.shape[1:], bool)
    full[1:-1] = metal
    full[0] = full[-1] = True
    lab, _ = ndimage.label(full, structure=ndimage.generate_binary_structure(3, 1))      # face connectivity
    r["shorted_face_conn"] = bool(lab[0, 0, 0] == lab[-1, 0, 0])
    m2, labels, short = electrode_labels(sig, cap)
    r["shorted"] = bool(short)
    if not short:
        r["C_electrostatic_fF"] = float(-(electrostatic_C(m2, labels) * EPS0 * cap.cfg.h * 1e15)[0, 1])
    return r


def main(d):
    d = Path(d)
    c = json.loads((d / "config.json").read_text())["cfg"]
    cap = Capacitor(CapConfig(nxd=c["nxd"], nyd=c["nyd"], nzd=c["nzd"], f0=c["f0"], nsteps=c["nsteps"], rmin=c["rmin"],
                              beta=32.0, sigma_floor=c["sigma_floor"]))
    x = torch.as_tensor(np.load(d / "x_final.npy"), device=cap.device)
    rho = cap.physical(x)
    out = {"grey_fraction": float(((rho > 0.1) & (rho < 0.9)).double().mean())}
    xb = (rho > 0.5).double().cpu().numpy()
    out["design_thresholded"] = binary_metrics(c, xb, c["nsteps"])
    out["design_thresholded_2x_steps_C_fF"] = binary_metrics(c, xb, 2 * c["nsteps"])["C_fF"]
    shape = (c["nxd"], c["nyd"], c["nzd"])
    out["stack_textbook"] = binary_metrics(c, stack_design(*shape), c["nsteps"])
    (d / "verification.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
