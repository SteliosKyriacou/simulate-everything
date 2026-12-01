"""simulate — a harness that lets coding agents write simulation code for any problem and verify it with Lean
proofs and public experimental benchmarks (and that learns as it goes).

  simulate [PROMPT] [--backend claude|agy] [-c]   open the agent HERE (any folder) and ask it anything
  simulate new NAME [--prompt TEXT] [--backend claude|agy] [--headless]   build a new solver in ./sims/NAME
  simulate resume NAME|DIR [--prompt TEXT]                                continue working on a solver
  simulate check DIR                    verification gate: Lean + difftest + tests + benchmark validation + Taylor test
  simulate run DIR [--set k=v ...] [--config NAME]                        run a solver (contract)
  simulate grad DIR --of OUT[,OUT] [--wrt P[,P]] [--set k=v] [--config NAME]   gradients
  simulate lean FILE.lean               compile + axiom-audit one proof file
  simulate list                         solvers in the registry
  simulate learn [add|search|show|ingest] ...                             the knowledge base
  simulate promote DIR                  add a verified solver's proofs to the Lean library (SimulateLib)
  simulate doctor                       check the installation

Solvers are created in ./sims/NAME of the current folder (override with --dir).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

from . import __version__, knowledge
from .paths import EXAMPLES, HOME, KNOWLEDGE, LEAN_DIR, LEAN_LIB, LIBRARY, PKG, REPO, lake

BACKENDS = ["claude_code", "antigravity", "claude", "agy", "command"]


def _rel(p) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else p.name


# ---------------------------------------------------------------- workspace
def _prepare_workspace(sim_dir: Path, request: str, stubs: bool = True) -> str:
    """Write the agent brief + reference material into the solver folder. Returns the brief."""
    from .lean import library_index
    ref = sim_dir / ".simulate" / "reference"
    ref.mkdir(parents=True, exist_ok=True)
    rel = knowledge.search(request + " " + sim_dir.name, k=40) if request else []
    general = [e for e in knowledge.load_learnings() if e["kind"] in ("failed", "pitfall") or "general" in e["tags"]]
    seen, sel = set(), []
    for e in rel + general:
        if e["id"] not in seen:
            seen.add(e["id"])
            sel.append(e)
    (ref / "LEARNINGS.md").write_text(
        "# Learnings relevant to this task\n\n" + knowledge.format_learnings(sel)
        + f"\nFull knowledge base: {KNOWLEDGE / 'LEARNINGS.md'} (search: `simulate learn search <words>`)\n")
    (ref / "REGISTRY.md").write_text("# Solvers simulate has already built\n\n" + knowledge.format_registry())
    (ref / "LEAN_LIBRARY.md").write_text("# Lean library available to your proofs\n\n" + library_index())
    shutil.copy2(PKG / "contract.py", ref / "contract.py")
    brief = (PKG / "templates" / "BUILDER.md").read_text().format(
        sim_dir=sim_dir, repo=REPO, python=sys.executable, lean_dir=LEAN_DIR)
    (sim_dir / ".simulate" / "BRIEF.md").write_text(brief)
    if request:
        (sim_dir / ".simulate" / "REQUEST.md").write_text(request + "\n")
    for f in ("LEARNINGS.md", "NOTES.md") if stubs else ():
        if not (sim_dir / f).exists():
            (sim_dir / f).write_text(f"# {f[:-3].title()} — {sim_dir.name}\n\n")
    if stubs and not (sim_dir / "sim.yaml").exists():
        (sim_dir / "sim.yaml").write_text(f"name: {sim_dir.name}\ndescription: >-\n  {request.strip()[:300] or 'TODO'}\n"
                                          "domain: TODO\ntags: []\noutputs: []\nparams: []\ngradient_method: TODO\n")
    return brief


def _session(sim_dir: Path, a, kickoff: str) -> None:
    from .agents import AgentSpec, make_backend
    brief = _prepare_workspace(sim_dir, a.prompt or "")
    instr = ["CLAUDE.md", "AGENTS.md", "GEMINI.md"]
    backup = {}
    for f in instr:
        p = sim_dir / f
        if p.exists():
            backup[f] = p.read_text()
        p.write_text(brief)
    spec = AgentSpec(backend=a.backend, model=a.model, effort=a.effort, timeout_s=a.timeout,
                     command=a.command.split() if getattr(a, "command", None) else [])
    backend = make_backend(spec)
    if not backend.available():
        sys.exit(f"agent backend '{a.backend}' is not installed (see `simulate doctor`)")
    extra = [REPO, LEAN_DIR] + ([HOME] if HOME != REPO else [])
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        if a.headless:
            kickoff += (" I am not available for questions: choose sensible defaults, record every assumption in "
                        "NOTES.md, and do everything in 'Before you finish'.")
            print(f"[simulate] {backend.name} working headless in {sim_dir} (transcript: .simulate/logs/) ...")
            res = backend.run(kickoff, sim_dir, extra, sim_dir / ".simulate" / "logs" / time.strftime("%Y%m%d-%H%M%S"))
            print(res.final_text[-4000:] or res.error)
        else:
            print(f"[simulate] {backend.name} in {sim_dir} — exit the session when you are done.\n")
            backend.interactive(kickoff, brief, sim_dir, extra)
    finally:
        for f in instr:
            if f in backup:
                (sim_dir / f).write_text(backup[f])
            else:
                (sim_dir / f).unlink(missing_ok=True)
    if (sim_dir / "sim.py").exists():
        from .verify import check
        print("\n[simulate] running the verification gate ...")
        rep = check(sim_dir)
        if rep["ok"] and not a.headless and input("\nPromote it to the Lean/solver library? [y/N] ").strip().lower() in ("y", "yes"):
            promote(sim_dir)
    else:
        print(f"[simulate] no sim.py yet in {sim_dir}. Continue with: simulate resume {sim_dir}")


def _solver_dirs(root: Path, since: float) -> list[Path]:
    """Solver folders (containing sim.py) under root changed since `since` (depth <= 3)."""
    out = []
    for f in root.glob("**/sim.py"):
        rel = f.relative_to(root).parts
        if len(rel) > 4 or any(p.startswith(".") or p in ("node_modules", "venv", ".venv") for p in rel):
            continue
        d = f.parent
        if any(x.stat().st_mtime >= since for x in d.rglob("*") if x.is_file() and ".simulate" not in x.parts):
            out.append(d)
    return sorted(set(out))


def cmd_chat(a) -> None:
    """Open the agent in the current folder with the simulate brief; ask it anything."""
    from .agents import AgentSpec, make_backend
    cwd = Path.cwd().resolve()
    prompt = " ".join(a.prompt or []).strip()
    _prepare_workspace(cwd, prompt, stubs=False)
    brief = (cwd / ".simulate" / "BRIEF.md").read_text()
    brief += ("\n## This session\nThe user opened simulate in this folder and will tell you what they want. "
              "It may be a new simulator, changes to one here, studies/optimisations with existing solvers, "
              "or questions. Put each new simulator in its own sub-folder `./<short-name>/` (with the solver "
              "contract) unless the user says otherwise. Reference material is in `.simulate/reference/`.\n")
    (cwd / ".simulate" / "BRIEF.md").write_text(brief)
    spec = AgentSpec(backend=a.backend, model=a.model, effort=a.effort,
                     extra_args=["--continue"] if a.cont else [])
    backend = make_backend(spec)
    if not backend.available():
        sys.exit(f"agent backend '{a.backend}' is not installed (see `simulate doctor`)")
    if backend.name == "antigravity" and not prompt and not a.cont:
        prompt = "Read .simulate/BRIEF.md (your brief as simulate's Simulation Engineer), then ask me what I want."
    elif backend.name == "antigravity" and prompt:
        prompt = "Read .simulate/BRIEF.md (your brief) first. " + prompt
    extra = [REPO, LEAN_DIR] + ([HOME] if HOME != REPO else [])
    t0 = time.time()
    print(f"[simulate] {backend.name} in {cwd} — ask for anything; exit the session when you are done.\n")
    backend.interactive(prompt, brief, cwd, extra)
    dirs = _solver_dirs(cwd, t0)
    if dirs:
        from .verify import check
        for d in dirs:
            print(f"\n[simulate] verification gate for {d} ...")
            check(d)
    elif (cwd / "LEARNINGS.md").exists():
        print(f"[simulate] ingested {len(knowledge.ingest(cwd / 'LEARNINGS.md', cwd.name))} learnings")


def cmd_new(a) -> None:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", a.name).strip("-")
    sim_dir = Path(a.dir or Path("sims") / name).resolve()
    sim_dir.mkdir(parents=True, exist_ok=True)
    kickoff = (f"Hi! I want a new simulator '{name}'. Read CLAUDE.md/AGENTS.md (your brief) and "
               ".simulate/reference/* first.")
    if a.prompt:
        kickoff += " Here is what I need: " + a.prompt
    else:
        kickoff += " Ask me what I need."
    _session(sim_dir, a, kickoff)


def _resolve_sim(x: str) -> Path:
    p = Path(x)
    if p.exists():
        return p.resolve()
    for c in (Path("sims") / x, LIBRARY / x):
        if c.exists():
            return c.resolve()
    reg = knowledge.load_registry()
    if x in reg:
        return knowledge.solver_path(reg[x])
    sys.exit(f"no solver folder '{x}' (looked in ., ./sims, {LIBRARY}, registry)")


def cmd_resume(a) -> None:
    sim_dir = _resolve_sim(a.target)
    kickoff = ("Let's continue work on this simulator. Read CLAUDE.md/AGENTS.md (your brief), NOTES.md, "
               "VERIFICATION.json (if any) and .simulate/reference/* first.")
    if a.prompt:
        kickoff += " Today: " + a.prompt
    _session(sim_dir, a, kickoff)


# ---------------------------------------------------------------- contract runners
def _parse_sets(sets) -> dict:
    out = {}
    for s in sets or []:
        k, v = s.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _jsonable(x):
    from .contract import as_array
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, bool, int)) or x is None:
        return x
    try:
        a = as_array(x)
        return a.tolist() if a.ndim else float(a)
    except Exception:  # noqa: BLE001
        return str(x)


def cmd_run(a) -> None:
    from .contract import config, load_module
    d = _resolve_sim(a.dir)
    mod = load_module(d)
    p = {**mod.default_params(), **_parse_sets(a.set)}
    cfg = {**config(mod, a.config), **json.loads(a.cfg or "{}")}
    t0 = time.time()
    out = mod.simulate(p, cfg)
    print(json.dumps({**_jsonable({k: v for k, v in out.items() if k != "fields"}), "seconds": round(time.time() - t0, 2)}, indent=1))


def cmd_grad(a) -> None:
    from .contract import config, load_module
    d = _resolve_sim(a.dir)
    mod = load_module(d)
    if not hasattr(mod, "gradients"):
        sys.exit(f"{d}/sim.py has no gradients(): ask the agent for them (simulate resume {d} --prompt 'gradients of ... w.r.t. ...')")
    p = {**mod.default_params(), **_parse_sets(a.set)}
    cfg = {**config(mod, a.config), **json.loads(a.cfg or "{}")}
    outs = a.of.split(",")
    wrt = a.wrt.split(",") if a.wrt else list(p)
    t0 = time.time()
    g = mod.gradients(p, outs, wrt, cfg)
    print(json.dumps({"gradients": _jsonable(g), "seconds": round(time.time() - t0, 2)}, indent=1))


# ---------------------------------------------------------------- library
def promote(d: Path) -> None:
    """Copy a verified solver's proofs into the Lean library (SimulateLib.<Name>) so later proofs can import them,
    and (unless it already lives in the repo/library) the solver into library/."""
    from .contract import load_meta
    from .lean import build_library
    d = Path(d).resolve()
    ver = json.loads((d / "VERIFICATION.json").read_text()) if (d / "VERIFICATION.json").exists() else {}
    if not ver.get("ok"):
        sys.exit(f"{d} is not verified: run `simulate check {d}` first")
    meta = load_meta(d)
    camel = "".join(w.capitalize() for w in re.split(r"[^A-Za-z0-9]+", meta["name"]) if w)
    if not (str(d).startswith(str(REPO)) or str(d).startswith(str(LIBRARY))):
        dst = LIBRARY / meta["name"]
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(d, dst, ignore=shutil.ignore_patterns(".simulate", "__pycache__", "*.npz", "*.pt"))
        d = dst
        print(f"[simulate] solver copied to {dst}")
    LEAN_LIB.mkdir(parents=True, exist_ok=True)
    proofs = sorted((d / "proofs").glob("*.lean"))
    mods = []
    for i, f in enumerate(proofs):
        mname = camel if len(proofs) == 1 else f"{camel}{f.stem}"
        src = re.split(r"^def main\b", f.read_text(), maxsplit=1, flags=re.M)[0]   # library: no test server
        (LEAN_LIB / f"{mname}.lean").write_text(f"-- promoted from {_rel(f)} by `simulate promote`\n" + src)
        mods.append(mname)
    root = LEAN_DIR / "SimulateLib.lean"
    existing = set(re.findall(r"import SimulateLib\.(\S+)", root.read_text())) if root.exists() else set()
    existing |= set(mods)
    root.write_text("-- Verified solver proofs promoted by `simulate promote`.\nimport Simulate\n"
                    + "".join(f"import SimulateLib.{m}\n" for m in sorted(existing)))
    ok, log = build_library()
    print(f"[simulate] Lean library {'built' if ok else 'BUILD FAILED'}: import SimulateLib.{', SimulateLib.'.join(mods)}")
    if not ok:
        print(log)
    knowledge.register({"name": meta["name"], "path": str(d), "promoted": ok,
                        "lean_modules": [f"SimulateLib.{m}" for m in mods]})


def cmd_list(_a) -> None:
    print(knowledge.format_registry())


def cmd_learn(a) -> None:
    if a.action == "add":
        e = knowledge.add_learning(" ".join(a.text), a.kind, (a.tags or "").split(","), sim=a.sim or "",
                                   evidence=a.evidence or "", supersedes=a.supersedes)
        print(f"recorded {e['id']} ({e['kind']})")
    elif a.action == "search":
        print(knowledge.format_learnings(knowledge.search(" ".join(a.text), k=a.k)))
    elif a.action == "ingest":
        d = _resolve_sim(a.text[0])
        from .contract import load_meta
        meta = load_meta(d)
        print(f"ingested {len(knowledge.ingest(d / 'LEARNINGS.md', meta['name'], meta.get('tags', [])))} learnings")
    else:
        knowledge.render_digest()
        print((KNOWLEDGE / "LEARNINGS.md").read_text())


def cmd_lean(a) -> None:
    from .lean import check_file
    r = check_file(Path(a.file))
    for n, axs in sorted(r["theorems"].items()):
        print(f"  {'✓' if set(axs) <= {'propext', 'Classical.choice', 'Quot.sound'} else '✗'} {n}  {axs}")
    for e in r["errors"]:
        print("  error:", e)
    if r["banned"]:
        print("  banned constructs:", r["banned"])
    print("OK" if r["ok"] else "FAILED", f"({r.get('n_declared', 0)} theorems and lemmas declared, {len(r['theorems'])} audited)")
    sys.exit(0 if r["ok"] else 1)


def cmd_doctor() -> None:
    import shutil as sh
    import subprocess
    print(f"simulate {__version__}")
    print(f"  package   : {PKG}")
    print(f"  python    : {sys.executable}")
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"  torch     : {torch.__version__}  cuda={cuda}  {torch.cuda.get_device_name(0) if cuda else ''}")
    except Exception as e:  # noqa: BLE001
        print(f"  torch     : not usable ({e})")
    lk = lake()
    if lk:
        tc = (LEAN_DIR / "lean-toolchain").read_text().strip() if (LEAN_DIR / "lean-toolchain").exists() else "?"
        built = (LEAN_DIR / ".lake" / "build" / "lib" / "lean" / "Simulate.olean").exists()
        print(f"  lean      : {lk}  toolchain {tc}  Simulate library {'built' if built else 'NOT built (run ./install.sh)'}")
    else:
        print("  lean      : not installed (run ./install.sh; proofs cannot be checked)")
    for name, b in (("claude_code", "claude"), ("antigravity", "agy")):
        print(f"  backbone  : {name:<12} {sh.which(b) or 'not found'}")
    reg = knowledge.load_registry()
    print(f"  memory    : {HOME}  ({len(knowledge.load_learnings())} learnings, {len(reg)} solvers)")
    print(f"  examples  : {EXAMPLES if EXAMPLES.exists() else 'not available'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="simulate", description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--version", action="version", version=f"simulate {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ch = sub.add_parser("chat", help="(default) open the agent in the current folder; ask it anything")
    ch.add_argument("prompt", nargs="*", help="optional first message")
    ch.add_argument("--backend", "-b", default="claude_code", choices=BACKENDS)
    ch.add_argument("--model")
    ch.add_argument("--effort")
    ch.add_argument("-c", "--continue", dest="cont", action="store_true", help="continue the last conversation here")

    def agent_opts(p):
        p.add_argument("--prompt", help="what you want (starts the conversation)")
        p.add_argument("--backend", default="claude_code", choices=BACKENDS, help="LLM backbone (default claude_code)")
        p.add_argument("--model", help="model name for the backbone")
        p.add_argument("--effort", help="reasoning effort (low|medium|high|xhigh|max)")
        p.add_argument("--headless", action="store_true", help="no conversation: work from --prompt alone")
        p.add_argument("--timeout", type=int, default=6 * 3600, help="headless: max seconds")
        p.add_argument("--command", help="backend=command: argv with {prompt} / {workspace}")

    n = sub.add_parser("new", help="build a new solver with an agent")
    n.add_argument("name")
    n.add_argument("--dir", help="solver folder (default ./sims/NAME)")
    agent_opts(n)
    r = sub.add_parser("resume", help="continue working on a solver")
    r.add_argument("target", help="solver folder, ./sims/NAME, or registry name")
    agent_opts(r)
    c = sub.add_parser("check", help="verification gate (Lean + tests + gradients)")
    c.add_argument("dir")
    c.add_argument("--no-lean", action="store_true")
    c.add_argument("--no-tests", action="store_true")
    c.add_argument("--no-grads", action="store_true")
    c.add_argument("--no-validation", action="store_true", help="skip the comparison with benchmark data")
    c.add_argument("--grad-tol", type=float, default=1e-5)
    c.add_argument("--config", default="check", help="CONFIGS entry for the Taylor test (default: check)")
    for name, fn in (("run", "run a solver"), ("grad", "gradients of outputs w.r.t. parameters")):
        s = sub.add_parser(name, help=fn)
        s.add_argument("dir")
        s.add_argument("--set", nargs="*", help="parameter overrides k=JSON")
        s.add_argument("--config", help="CONFIGS entry (default: default)")
        s.add_argument("--cfg", help="JSON overrides of the config")
        if name == "grad":
            s.add_argument("--of", required=True, help="outputs, comma separated")
            s.add_argument("--wrt", help="parameters, comma separated (default: all)")
    lf = sub.add_parser("lean", help="compile + axiom-audit a Lean file")
    lf.add_argument("file")
    sub.add_parser("list", help="solvers in the registry")
    le = sub.add_parser("learn", help="knowledge base: show | add | search | ingest")
    le.add_argument("action", nargs="?", default="show", choices=["show", "add", "search", "ingest"])
    le.add_argument("text", nargs="*")
    le.add_argument("--kind", default="insight", choices=list(knowledge.KINDS))
    le.add_argument("--tags", default="")
    le.add_argument("--sim")
    le.add_argument("--evidence")
    le.add_argument("--supersedes", help="id of a learning this one replaces")
    le.add_argument("-k", type=int, default=20)
    pr = sub.add_parser("promote", help="add a verified solver's proofs to the Lean library")
    pr.add_argument("dir")
    sub.add_parser("doctor", help="check the installation")
    argv = list(sys.argv[1:] if argv is None else argv)
    known = set(sub.choices) | {"-h", "--help", "--version"}
    if not argv or argv[0] not in known:
        argv = ["chat"] + argv          # `simulate`, `simulate "do X"`, `simulate -b agy` -> chat here
    a = ap.parse_args(argv)

    if a.cmd == "chat":
        cmd_chat(a)
    elif a.cmd == "new":
        cmd_new(a)
    elif a.cmd == "resume":
        cmd_resume(a)
    elif a.cmd == "check":
        from .verify import check
        rep = check(_resolve_sim(a.dir), lean=not a.no_lean, tests=not a.no_tests, grads=not a.no_grads, validation=not a.no_validation,
                    grad_tol=a.grad_tol, config_name=a.config)
        sys.exit(0 if rep["ok"] else 1)
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "grad":
        cmd_grad(a)
    elif a.cmd == "lean":
        cmd_lean(a)
    elif a.cmd == "list":
        cmd_list(a)
    elif a.cmd == "learn":
        cmd_learn(a)
    elif a.cmd == "promote":
        promote(_resolve_sim(a.dir))
    elif a.cmd == "doctor":
        cmd_doctor()


if __name__ == "__main__":
    main()
