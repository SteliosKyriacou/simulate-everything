# simulate-everything

**A harness that lets coding agents (Claude Code or Google Antigravity) write simulation code for any
problem, and verify it with Lean proofs and public experimental benchmark cases.**

Ask for a simulator in plain words, for example CFD, electromagnetics, molecular dynamics, heat transfer,
reservoirs or biology. The agent writes the solver and its gradients. The harness accepts the solver only if:

| | check |
|---|---|
| **Proof** | a Lean 4 proof (Mathlib) of the discrete scheme compiles, with no `sorry` and standard axioms only |
| **Proof ↔ code** | the Lean definitions, executed, reproduce the solver's own functions bit for bit (differential test) |
| **Reality** | the solver reproduces published experimental data within stated tolerances |
| **Gradients** | adjoint gradients with respect to any control parameter pass a Taylor test against finite differences |

Each solver also records what worked and what failed. Later solvers reuse that knowledge, and their code and
proofs, so the harness gets better over time.

## Install

Linux or macOS, Python ≥ 3.10, git, curl and about 8 GB of disk (for Mathlib). An NVIDIA GPU is optional.
You also need [Claude Code](https://docs.claude.com/en/docs/claude-code) (`claude`) or Google Antigravity (`agy`).

```bash
git clone https://github.com/SteliosKyriacou/simulate-everything.git
cd simulate-everything
./install.sh        # Python env + PyTorch + Lean 4 + Mathlib + the `simulate` command in ~/.local/bin
simulate doctor     # checks the installation
```

## Use

Go to any folder and ask:

```bash
simulate "2-D heat conduction in a cooling fin; give me the tip temperature and its gradient w.r.t. the fin profile"
```

This opens the agent with the harness's instructions. It asks what you need, proposes a plan, and then builds,
proves, validates and verifies. When you exit, `simulate` runs the verification gate on every solver that changed.

```bash
simulate -c                      # continue the last conversation in this folder
simulate -b agy "..."            # use Antigravity instead of Claude Code
simulate check path/to/solver    # run the verification gate yourself
simulate grad path/to/solver --of CL,CD --wrt shape    # gradients of any solver
```

## Examples

Each folder's README covers the results, how to run it, and the limits. Two examples are published
**not verified** on purpose: the gate reports what failed, and the tolerances set beforehand are kept.

| solver | example application | validated against (measured data) | gradients | gate |
|---|---|---|---|---|
| [`euler2d`](examples/euler2d) — 2-D incompressible Euler, finite volumes, Newton | NACA 4412 hydrofoil, Bézier shape | NACA wind-tunnel pressures and lift (Reports 563, 824): 7/7 cases | discrete adjoint: CL, CD, CM w.r.t. shape and angle | ✅ VERIFIED |
| [`md`](examples/md) — Lennard-Jones molecular dynamics | liquid argon at 85 K | neutron-scattering S(Q) (Yarnell 1973), self-diffusion, NIST data: 9/9 cases | trajectory adjoint + fluctuation formula w.r.t. ε, σ | ✅ VERIFIED |
| [`fdtd`](examples/fdtd) — 3-D Maxwell FDTD, GPU | topology-optimised capacitor; Sheen 1990 microstrip filter | measured filter S-parameters: 7/11 cases | discrete adjoint + reciprocity w.r.t. 16,000 cell densities | ⚠️ NOT VERIFIED: an honest miss, with the audit and a plan |
| [`rans3d`](examples/rans3d) — 3-D compressible RANS-SST, GPU | ONERA M6 transonic wing, NURBS shape | AGARD AR-138 wind-tunnel pressures, NASA TMR: 10/11 cases | discrete adjoint w.r.t. 480 NURBS parameters | ⚠️ NOT VERIFIED: 1 pressure station misses; audit and plan included |
| [`fem3d`](examples/fem3d) — 3-D frequency-domain FEM (Nédélec, orders 1–2), wave/lumped ports, PML | patch antenna, 300 GHz waveguide filter, microstrip filter | measured S-parameters (Vandenbosch 2011, Lin & Cheng 2022, Sheen 1990) and six commercial solvers (HFSS, CST, Momentum …): 13/13 cases | discrete adjoint w.r.t. shape knots and permittivity | ✅ VERIFIED (4 tolerances revised after the first comparison; the originals are kept and printed as superseded) |

| | |
|---|---|
| ![rans3d](examples/rans3d/results/cp_stations.png) | ![euler2d](examples/euler2d/results/validation_cp.png) |
| ![md](examples/md/results/overview.png) | ![fdtd](examples/fdtd/results/validation_lowpass.png) |

## Learn more

[docs/GUIDE.md](docs/GUIDE.md) covers every command, the solver contract, what the proofs do and do not
guarantee, the validation rules, and how the knowledge base works.

## License

MIT
