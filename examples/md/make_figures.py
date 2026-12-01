"""Figures from the cached results: results/overview.png (README), results/structure.png, results/diffusion.png,
results/fit.png. Run after validation_runs.py, gradient_study.py and fit.py."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def exp_gr(q, s, rho, r):
    """g(r) = 1 + 1/(2π²ρr) ∫ Q (S(Q) − 1) sin(Qr) dQ from the tabulated S(Q) (Q ≤ 11.7 1/Å, no window)."""
    return np.array([1 + np.trapezoid(q * (s - 1) * np.sin(q * x), q) / (2 * np.pi ** 2 * rho * x) for x in r])


def main():
    runs = json.loads((RES / "validation_runs.json").read_text())
    fitted = json.loads((RES / "validation_runs_fitted.json").read_text()) if (RES / "validation_runs_fitted.json").exists() else None
    ye = np.loadtxt(HERE / "data/yarnell1973_argon_85K_sq.txt", comments="#")
    sq = np.loadtxt(RES / "argon85_sq.csv", delimiter=",", skiprows=1)
    gr = np.loadtxt(RES / "argon85_gr.csv", delimiter=",", skiprows=1)
    sqf = np.loadtxt(RES / "argon85_sq_fitted.csv", delimiter=",", skiprows=1) if fitted else None
    rho = runs["A"]["rho_A3"]
    r = gr[:, 0]
    ge = exp_gr(ye[:, 0], ye[:, 1], rho, r[r > 2.5])

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    ax[0].plot(ye[:, 0], ye[:, 1], "k.", ms=3, label="neutron scattering, Yarnell et al. 1973 (85 K)")
    ax[0].plot(sq[:, 0], sq[:, 1], "C0-", lw=1.4, label="MD, LJ 120 K / 3.40 Å (Rahman)")
    if sqf is not None:
        ax[0].plot(sqf[:, 0], sqf[:, 1], "C3--", lw=1.2,
                   label=f"MD, LJ fitted {fitted['A']['eps_K']:.1f} K / {fitted['A']['sigma_A']:.3f} Å")
    ax[0].set_xlim(0, 12)
    ax[0].set_xlabel("Q (1/Å)")
    ax[0].set_ylabel("S(Q)")
    ax[0].set_title("liquid argon, 85 K: structure factor")
    ax[0].legend(fontsize=8)
    ax[1].plot(r[r > 2.5], ge, "k-", lw=1, label="Fourier transform of measured S(Q)")
    ax[1].plot(r, gr[:, 1], "C0-", lw=1.4, label="MD (2048 atoms, 200 ps)")
    ax[1].set_xlim(2.5, 15)
    ax[1].set_xlabel("r (Å)")
    ax[1].set_ylabel("g(r)")
    ax[1].set_title("radial distribution function")
    ax[1].legend(fontsize=8)
    D = runs["D"]
    L = np.array([x["box_A"] for x in D["runs"]])
    Dv = np.array([x["D_cm2s"] for x in D["runs"]]) * 1e5
    ax[2].axhspan(1.53 - 0.03, 1.53 + 0.03, color="C2", alpha=0.3, label="Cini-Castagnoli & Ricci 1960 (84.56 K)")
    ax[2].axhspan(2.07 - 0.06, 2.07 + 0.06, color="C1", alpha=0.3, label="Corbett & Wang 1956 (84.31 K)")
    ax[2].plot(1 / L, Dv, "C0o", label="MD, N = 864 / 2048 / 4000 (NVE)")
    xx = np.linspace(0, 1.1 / L.min(), 10)
    ax[2].plot(xx, D["D_inf_extrap_cm2s"] * 1e5 + D["slope_A3ps"] * 1e-4 * 1e5 * xx, "C0--", lw=1,
               label=f"1/L extrapolation: {D['D_inf_extrap_cm2s'] * 1e5:.2f}e-5 cm²/s")
    if fitted:
        Lf = np.array([x["box_A"] for x in fitted["D"]["runs"]])
        ax[2].plot(1 / Lf, [x["D_cm2s"] * 1e5 for x in fitted["D"]["runs"]], "C3s", label="MD, fitted ε, σ")
    ax[2].set_xlim(0, None)
    ax[2].set_xlabel("1/L (1/Å)")
    ax[2].set_ylabel("D (1e-5 cm²/s)")
    ax[2].set_title("self-diffusion near the triple point (84.4 K)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "overview.png", dpi=100)

    fit = RES / "fit.json"
    if fit.exists():
        F = json.loads(fit.read_text())
        H = F["history"]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        ax[0].errorbar(range(len(H)), [h["E"] for h in H], [h["E_err"] for h in H], fmt="o-", label="MD ⟨E_conf⟩")
        ax[0].axhline(F["targets"]["E_conf"], color="k", ls="--", label="NIST")
        ax[0].set_xlabel("Newton iteration")
        ax[0].set_ylabel("E_conf (kJ/mol)")
        ax[0].legend()
        ax[1].errorbar(range(len(H)), [h["P"] for h in H], [h["P_err"] for h in H], fmt="o-", label="MD ⟨P⟩")
        ax[1].axhline(F["targets"]["P_MPa"], color="k", ls="--", label="NIST")
        ax[1].set_xlabel("Newton iteration")
        ax[1].set_ylabel("P (MPa)")
        ax[1].legend()
        for i, h in enumerate(H):
            ax[1].annotate(f"{h['eps_K']:.1f} K\n{h['sigma_A']:.3f} Å", (i, h["P"]), fontsize=7,
                           textcoords="offset points", xytext=(4, 6))
        fig.suptitle("fitting ε, σ to the NIST argon EOS at 85 K with fluctuation-formula Jacobians")
        fig.tight_layout()
        fig.savefig(RES / "fit.png", dpi=100)


if __name__ == "__main__":
    main()
