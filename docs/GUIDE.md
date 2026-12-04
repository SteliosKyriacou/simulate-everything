# simulate-everything: user guide

The [README](../README.md) is the short version. This guide covers installation details, every command,
the solver contract, what the proofs and the validation mean, and how the harness learns.

## Install

Install once and use `simulate` from any folder, like `claude`. It needs Linux or macOS, Python 3.10 or newer,
`git` and `curl`, and about 8 GB of disk for Mathlib. An NVIDIA GPU is optional.

```bash
git clone https://github.com/SteliosKyriacou/simulate-everything.git
cd simulate-everything
./install.sh          # venv + PyTorch + editable install + Lean 4 (elan) + prebuilt Mathlib + launcher ~/.local/bin/simulate
simulate doctor        # from anywhere: python, torch/CUDA, Lean toolchain, LLM backbones, memory
```

What `install.sh` does:
- creates `<repo>/.venv`, installs PyTorch (CUDA wheels if `nvidia-smi` exists, else CPU) and simulate (editable);
- installs **elan** into `~/.elan`, pins the Lean toolchain to Mathlib's, downloads the **prebuilt Mathlib cache**
  (`lake exe cache get`), and builds the simulate Lean library (`lean/`);
- writes the launcher `~/.local/bin/simulate`. If `~/.local/bin` is not on your `PATH`, add `export PATH="$HOME/.local/bin:$PATH"` to your shell rc.

Options: `--no-lean` skips Lean (proofs are then written but not checked); `--venv DIR` and `--bin-dir DIR`
change the locations. The install is editable, so `git pull` updates the command; re-run `./install.sh` to repair it.
Uninstall: `rm ~/.local/bin/simulate` (and `<repo>/.venv`, `<repo>/lean/.lake`, `~/.elan` if you like).

**LLM backbone.** Install at least one of these and log in once:

| `--backend` | binary | how simulate drives it |
|---|---|---|
| `claude_code` (default, alias `claude`) | `claude` | interactive: `--append-system-prompt <brief> --permission-mode acceptEdits`; headless: `-p --permission-mode bypassPermissions` |
| `antigravity` (alias `agy`) | `agy` | interactive: `--prompt-interactive` with the brief in `GEMINI.md`/`AGENTS.md`; headless: `--print --dangerously-skip-permissions` |
| `command` | anything | your own script (tests use a scripted agent) |

Both backbones get the same kickoff and brief, so switching changes nothing else. `--model` and `--effort`
are passed through to the backbone.

> ⚠️ Headless sessions run with the backbone's permission-bypass mode, so the agent can run any command as
> your user. Use a machine or account where you are comfortable with that.

Tests: `.venv/bin/python -m pytest -q tests` (CPU, under a minute).

---

## Quick start

The simplest way to use it, like `claude`: go to any folder, type `simulate`, and ask for what you want.

```bash
cd ~/my-project                     # any folder
simulate                             # opens Claude Code here with the simulate brief, then just talk to it
simulate "3-D compressible Euler around a NURBS wing on the GPU, with adjoint gradients of CL and CD"
simulate -b agy                      # same, with Google Antigravity as the backbone
simulate -c                          # continue the last conversation in this folder
```

In this mode the agent works in the current folder. Each new simulator goes into its own sub-folder.
Your own `CLAUDE.md`/`AGENTS.md` files are left untouched; simulate's brief and references go in `./.simulate/`.
When you exit, simulate runs the verification gate on every solver folder that changed, and records what was learned.

Dedicated commands, for scripting or when you want a fixed folder:

```bash
simulate new fin-heat --prompt "steady 2-D heat conduction in a cooling fin with k(T); \
  I want the tip temperature and its gradient w.r.t. the fin thickness profile (8 B-spline coefficients)"
# -> opens Claude Code in ./sims/fin-heat with the brief; it asks you questions, proposes a plan, builds,
#    proves, verifies. When you exit, simulate runs the verification gate and offers to promote the solver.

simulate new fin-heat --backend agy ...          # same, with Google Antigravity as the backbone
simulate new reservoir --headless --prompt "..." # no conversation: the agent records assumptions in NOTES.md
simulate resume fin-heat --prompt "now add gradients w.r.t. the base temperature"

simulate check sims/fin-heat         # Lean + difftest + tests + validation + Taylor test -> VERIFIED
simulate run   sims/fin-heat --set alpha_deg=6                     # run a solver through its contract
simulate grad  sims/fin-heat --of T_tip --wrt thickness            # gradients (JSON)
simulate promote sims/fin-heat       # its proofs become `import SimulateLib.FinHeat` for future solvers
simulate learn search fin conduction # what simulate knows about a topic
simulate list                        # every solver built so far
```

---

## Commands

| command | does |
|---|---|
| `simulate [PROMPT] [-b claude\|agy] [-c] [--model M] [--effort E]` | **default:** open the agent in the current folder, ask it anything; gate + learnings on exit |
| `simulate new NAME [--prompt T] [--backend claude\|agy] [--model M] [--effort E] [--headless] [--dir D]` | create `./sims/NAME`, write the brief + references, run the agent, then the gate |
| `simulate resume NAME\|DIR [--prompt T]` | continue a solver (new outputs, gradients, fixes, studies) |
| `simulate check DIR [--no-lean --no-tests --no-validation --no-grads --grad-tol 1e-5 --config check]` | verification gate (Lean + axiom audit, PROOF.md, Lean↔solver differential test, tests, benchmark validation, Taylor test) → `VERIFICATION.json`; updates registry and learnings. A run with any `--no-*` flag is partial and never reports VERIFIED |
| `simulate run DIR [--set k=JSON ...] [--config NAME] [--cfg JSON]` | `simulate()` through the contract |
| `simulate grad DIR --of OUT[,OUT] [--wrt P[,P]] ...` | `gradients()` through the contract |
| `simulate lean FILE.lean` | compile one proof file against Mathlib + Simulate and audit its axioms |
| `simulate promote DIR` | verified proofs → `lean/SimulateLib/<Name>.lean` (importable); outside solvers are copied to `library/` |
| `simulate list` | registry of solvers |
| `simulate learn [show\|search WORDS\|add TEXT --kind K --tags a,b --evidence E\|ingest DIR]` | knowledge base |
| `simulate doctor` | installation check |

Solvers are created in `./sims/` of the folder you are in. The harness memory (`knowledge/`, `library/`) is in
the repo by default, so it is versioned with git. Point it elsewhere with `SIMULATE_HOME=/path`.

## The solver contract

Each solver folder is self-describing, so every command works on every solver:

```
sim.yaml       name, description, domain, tags, outputs, params, gradient_method, check_outputs, check_wrt
sim.py         default_params() · simulate(params, config) -> {QoI: float} · gradients(params, outputs, wrt, config)
               CONFIGS = {"check": cheap, "default": ..., ...}
proofs/*.lean  import Simulate (and/or Mathlib, SimulateLib.*)
proofs/PROOF.md  plain-language explanation of the proof: claims, why they matter, proof ideas, theorem ↔ code ↔ test
difftest.py    case producer for the differential test, in the solver's language (or `difftest: <cmd>` in sim.yaml)
validate.py    comparison with public benchmark data -> results/VALIDATION.json (or `validation: <cmd>` / `cached`)
data/          benchmark data as downloaded + data/SOURCES.md (citations, URLs)
tests/         pytest verification
results/       figures, data, REPORT.md      NOTES.md  LEARNINGS.md  README.md
```

Reusable numerics for agents (and you): `simulate_everything.numerics.sparse_jacobian` (exact coloured Jacobians of stencil
residuals), `simulate_everything.numerics.steady` (`SteadyProblem` with field and global unknowns, `solve_steady`,
`adjoint_gradients`, `tangent_gradients`), and `simulate_everything.numerics.bezier`.

## What the Lean proofs mean

The Lean files restate the **discrete scheme**: fluxes, boundary conditions, residual and objective, written over ℝ.
They prove the properties that make the scheme correct, and the theorem that makes the gradient correct.
The core library (`lean/Simulate/Core/`, `import Simulate`) provides:

| module | theorems |
|---|---|
| `Adjoint` | `adjoint_gradient` (steady discrete adjoint, any normed spaces), `state_sensitivity`, `adjoint_eq_tangent`, `adjoint_component`, `unsteady_adjoint` / `chain_hasFDerivAt` / `reverse_sweep_eq` (time-stepping adjoint) |
| `Conservation` | `sum_antisymm`, `fv_conservation`, `periodic_telescope`, `structured_conservation` |
| `Polygon` | `closed_normals_sum_zero` (GCL), `uniform_pressure_no_force`, `freestream_preservation` |
| `Dissipation` | `sbp_second_difference`, `fourth_difference_energy` / `_nonneg` (JST is dissipative), `jst_flux_difference` |
| `Exec` | `Transc` (ℝ / Float), `npow`, `sumN`, `mod_telescope`, `Exec.serve` (the differential-test server) |
| `Bezier` | `bernstein_sum`, `bezier_zero` / `_one`, `bezier_affine`, `bezier_update`, `bezier_hasFDerivAt_ctrl` |

**How the proof is tied to the code: the differential test.** The solver's formulas are written in Lean once,
generic over the scalar type (`+ − × ÷`, numerals, `Simulate.Transc` for sqrt/sin/cos/π). The theorems are proved
with the type set to ℝ. A `def main := Simulate.Exec.serve [...]` at the end of the proof file runs **the same
definitions** on `Float`. The solver folder has a *case producer* in its own language (`difftest.py`, or any
command named by `difftest:` in `sim.yaml`). It calls the solver's own functions on many inputs and prints
`fn <arg bits> ; <result bits>`, with every double as its exact 64-bit pattern. `simulate check` feeds the
inputs to Lean and requires the results to agree to round-off (1e-12 of the case's scale), with every exported
function covered. It reports how many outputs are bit-identical.

On the hydrofoil (708 cases, including the whole residual assembly on three grids), 10,113 of 10,230 outputs
are bit-identical and the rest agree to 2e-16. Seven planted transcription bugs were all caught; five of them
passed every numerical test ([details](../examples/euler2d/proofs/PROOF.md#11-the-differential-test-is-the-python-the-code-that-was-proved)).
A C producer is tested too (`tests/test_harness.py`). Writing one in any language takes a few lines:

```c
uint64_t b; memcpy(&b, &x, 8); printf("%llu ", (unsigned long long)b);   // C/C++/CUDA host code
```
`reinterpret(UInt64, x)` (Julia) · `x.to_bits()` (Rust) · `transfer(x, 0_int64)` (Fortran) · `simulate_everything.difftest.emit` (Python)

**What is still not proved:** the differential test is strong evidence on many inputs, not a proof for all
inputs. Floating-point round-off and the convergence of the nonlinear solve are checked numerically (residual
tolerances, Taylor tests), not proved. Inputs the Lean side does not model, such as mesh generation, are checked
by the solver's tests. Proofs about the continuous PDE, such as the convergence of the scheme to it, exist only
where the agent states them.
`simulate check` fails on `sorry`/`admit`, on `axiom`, and on any theorem that depends on an axiom other than
`propext`, `Classical.choice` or `Quot.sound`. The audit runs on the compiled environment, not on the source text.

## Validation against public benchmarks

A proof shows that the code solves its equations; it cannot show that the equations describe reality.
So every solver also ships a comparison with **published measurements** (`validate.py`, format documented in
`simulate_everything/validation.py`). Each case states its kind (`experiment`, `reference` simulation or
`analytic`), the source it came from, the data file (in `data/`, with `data/SOURCES.md`), the error and a
tolerance chosen from the measurement uncertainty and the model's known limits. `simulate check` fails unless
every case passes and at least one is an experiment. When a problem has no public measured data, the solver
must declare `validation_waiver: <reason>` in `sim.yaml`, and the check prints the waiver.
Comparisons that the model is known to miss, such as inviscid lift against viscous measurements, go in an
`informational` list. They are printed but do not gate. A case set in advance and later replaced stays in a
`superseded` list with the reason; the check always prints it, so it cannot disappear silently.

## Learning over time

- `knowledge/learnings.jsonl` holds one entry per learning: `worked`, `failed` (a refuted approach, with
  evidence), `pitfall`, `insight` or `idea`. Each has tags, a solver and evidence. `knowledge/LEARNINGS.md` is the
  readable digest. Entries can supersede older ones (`--supersedes L0007`).
- Agents write `LEARNINGS.md` in their solver folder. `simulate check` ingests it, and records failed
  verification steps as pitfalls automatically.
- At `simulate new` / `resume`, the brief includes the learnings relevant to the request, with all failures and
  pitfalls. It also includes the registry of verified solvers (with paths, to reuse code) and an index of every
  Lean theorem available to import.
- The innovation policy in the brief: prefer what is proven to work. Retry a refuted approach only with an
  explicit new hypothesis. A bounded part of the effort may go to new ideas. Record the outcome either way.

## Repository layout
```
install.sh                 install once, use anywhere (venv, Lean+Mathlib, launcher)
simulate_everything/cli.py             new · resume · check · run · grad · lean · promote · list · learn · doctor
simulate_everything/agents.py          LLM backbones: claude_code (claude), antigravity (agy), command
simulate_everything/verify.py          the verification gate          simulate_everything/lean.py      compile + axiom audit, library index
simulate_everything/knowledge.py       learnings + registry           simulate_everything/contract.py  solver contract, Taylor test
simulate_everything/templates/BUILDER.md   the agent's brief
simulate_everything/numerics/          sparse_jacobian (colouring) · steady (Newton + discrete adjoint) · bezier
lean/                      Lake workspace: Simulate/Core (core theorems), SimulateLib/ (promoted solver proofs)
knowledge/                 learnings.jsonl, LEARNINGS.md, registry.json   (the harness's memory)
examples/                  verified example solvers (see the README)
docs/                      this guide
tests/                     harness tests (knowledge, backends, colouring, Lean audit, end-to-end `new` with a scripted agent)
```
