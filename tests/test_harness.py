"""Tests of the simulate harness itself (CPU; ~1-2 min with Lean installed)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from simulate_everything import knowledge
from simulate_everything.agents import AgentSpec, make_backend
from simulate_everything.numerics.sparse_jacobian import StencilJacobian, cross_offsets
from simulate_everything.paths import lake

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "tests" / "fixtures" / "toy_sim"
needs_lean = pytest.mark.skipif(lake() is None, reason="Lean not installed")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolated knowledge base."""
    monkeypatch.setattr(knowledge, "KNOWLEDGE", tmp_path / "knowledge")
    return tmp_path


def test_learnings_add_search_supersede(home):
    a = knowledge.add_learning("Plain far field gives spurious drag", "failed", ["cfd", "farfield"], evidence="CD ~ CL^2")
    b = knowledge.add_learning("Vortex far field fixes it", "worked", ["cfd", "farfield"])
    knowledge.add_learning("Plain far field gives spurious drag", "failed", ["cfd"])  # duplicate: ignored
    assert len(knowledge.load_learnings()) == 2
    hits = knowledge.search("far field drag airfoil")
    assert hits[0]["id"] == a["id"]                      # failures rank first
    knowledge.add_learning("Use the vortex far field with Gamma=CL/2", "worked", ["cfd"], supersedes=b["id"])
    assert b["id"] not in {e["id"] for e in knowledge.load_learnings()}
    assert "Refuted approaches" in (home / "knowledge" / "LEARNINGS.md").read_text()


def test_ingest_format(home, tmp_path):
    md = tmp_path / "L.md"
    md.write_text("# x\n- [failed] (em, fdtd) Staircased boundaries lose 2nd order\n  evidence: order 1.1 measured\n"
                  "- [idea] try conformal Dey-Mittra\n")
    added = knowledge.ingest(md, "em-sim", ["em"])
    assert [e["kind"] for e in added] == ["failed", "idea"]
    assert added[0]["evidence"] == "order 1.1 measured"
    assert "em" in added[1]["tags"] and "em-sim" in added[1]["tags"]


def test_backends_command_lines():
    c = make_backend(AgentSpec(backend="claude", model="claude-opus-5-5"))
    cmd = c.command("hi", Path("."), [Path("/r")])
    assert cmd[0] == "claude" and "--add-dir" in cmd and "bypassPermissions" in cmd and cmd[-2:] == ["--", "hi"]
    ic = c.interactive_command("hi", "SYS", [Path("/r"), Path("/l")])
    assert "--append-system-prompt" in ic and ic[-2:] == ["--", "hi"]   # prompt not swallowed by variadic --add-dir
    g = make_backend(AgentSpec(backend="agy"))
    cmd = g.command("hi", Path("."), [])
    assert cmd[0] == "agy" and "--dangerously-skip-permissions" in cmd and cmd[-2:] == ["--print", "hi"]
    assert "--prompt-interactive" in g.interactive_command("hi", "SYS", [])


def test_stencil_jacobian_matches_dense():
    torch.manual_seed(0)
    a = torch.randn(10, 7, 2, dtype=torch.float64)

    def R(q):  # nonlinear radius-2 cross stencil, periodic in i, bounded in j
        r = q**2 * a + torch.roll(q, 2, 0) * q - 0.3 * torch.roll(q, -1, 0) ** 3
        qj = torch.nn.functional.pad(q.permute(2, 0, 1), (2, 2)).permute(1, 2, 0)
        r = r + torch.sin(qj[:, 4:]) * qj[:, :-4] + q[..., [1, 0]] * q
        return r
    J = StencilJacobian((10, 7), 2, cross_offsets(2), (True, False))
    assert J.dense_check(R, torch.randn(10, 7, 2, dtype=torch.float64)) < 1e-12


@needs_lean
def test_lean_rejects_sorry(tmp_path):
    from simulate_everything.lean import check_file
    f = tmp_path / "Bad.lean"
    f.write_text("import Simulate\ntheorem bad : (1:ℕ) = 2 := by sorry\ntheorem good : (1:ℕ) = 1 := rfl\n")
    r = check_file(f)
    assert not r["ok"] and r["theorems"]["bad"] == ["sorryAx"]
    f.write_text("import Simulate\naxiom cheat : False\ntheorem t : (1:ℕ) = 2 := cheat.elim\n")
    r = check_file(f)
    assert not r["ok"] and "cheat" in r["nonstandard_axioms"]["t"]


@needs_lean
def test_end_to_end_new_with_scripted_agent(tmp_path, monkeypatch):
    """`simulate new` with a scripted agent: workspace + brief, agent writes a solver, gate verifies it,
    learnings are ingested and the solver is registered — in an isolated SIMULATE_HOME."""
    home = tmp_path / "home"
    env = {**__import__("os").environ, "SIMULATE_HOME": str(home)}
    r = subprocess.run([sys.executable, "-m", "simulate_everything.cli", "new", "toy", "--headless", "--backend", "command",
                        "--command", f"python {TOY / 'fake_agent.py'} {{workspace}}", "--prompt", "a toy cubic"],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    ws = tmp_path / "sims" / "toy"
    ver = json.loads((ws / "VERIFICATION.json").read_text())
    assert ver["ok"], ver
    assert (ws / ".simulate" / "BRIEF.md").exists() and not (ws / "CLAUDE.md").exists()
    reg = json.loads((home / "knowledge" / "registry.json").read_text())
    assert reg["toy-cubic"]["verification"]["ok"]
    assert "Newton on u^3+u=p" in (home / "knowledge" / "LEARNINGS.md").read_text()
    out = subprocess.run([sys.executable, "-m", "simulate_everything.cli", "grad", str(ws), "--of", "J"], env=env,
                         capture_output=True, text=True)
    g = json.loads(out.stdout)["gradients"]["J"]["p"][0]
    u = np.roots([1, 0, 1, -2.5]).real.max()
    assert abs(g - 2 * u / (3 * u**2 + 1)) < 1e-10


def test_chat_here_default_mode(tmp_path, monkeypatch):
    """`simulate` / `simulate "text"` opens the agent in the current folder without touching the user's files."""
    from simulate_everything import agents, cli
    seen = {}
    monkeypatch.setattr(agents.AgentBackend, "available", lambda self: True)
    monkeypatch.setattr(agents.AgentBackend, "interactive",
                        lambda self, prompt, system, cwd, extra: seen.update(
                            cmd=self.interactive_command(prompt, system, extra), cwd=cwd) or 0)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("my own instructions")
    cli.main(["simulate", "a", "pendulum"])
    cmd = seen["cmd"]
    assert cmd[0] == "claude" and cmd[-2:] == ["--", "simulate a pendulum"] and "--append-system-prompt" in cmd
    assert seen["cwd"] == tmp_path.resolve()
    assert (tmp_path / "CLAUDE.md").read_text() == "my own instructions"
    assert (tmp_path / ".simulate" / "BRIEF.md").exists() and not (tmp_path / "sim.yaml").exists()
    cli.main([])                                     # bare `simulate`: no prompt, user types
    assert seen["cmd"][-1] != "--" and "--" not in seen["cmd"]
    cli.main(["-b", "agy", "-c"])
    assert seen["cmd"][0] == "agy" and "--continue" in seen["cmd"]


C_PRODUCER = r'''
#include <stdio.h>
#include <stdint.h>
#include <string.h>
static unsigned long long b(double x) { uint64_t u; memcpy(&u, &x, 8); return (unsigned long long)u; }
static double residual(double u, double p) { return u * u * u + u - p; }   /* the "solver" */
int main(void) {
  for (int k = 0; k < 100; k++) {
    double u = -5.0 + 0.1 * k, p = 0.37 * k - 3.0;
    printf("resid %llu %llu ; %llu\n", b(u), b(p), b(residual(u, p)));
  }
  return 0;
}
'''


@needs_lean
@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
def test_difftest_any_language_c_producer(tmp_path):
    """The differential test is language-agnostic: a C solver's cases are checked against the Lean definition,
    and a transcription bug in the C code is caught."""
    from simulate_everything import difftest
    d = tmp_path / "toy"
    shutil.copytree(TOY, d)
    for src, name in ((C_PRODUCER, "ok"), (C_PRODUCER.replace("u * u * u + u - p", "u * u * u - u - p"), "bug")):
        (d / f"{name}.c").write_text(src)
        subprocess.run(["cc", "-O2", "-o", str(d / name), str(d / f"{name}.c")], check=True)
    good = difftest.run(d, {"difftest": "./ok"})
    assert good["ok"] and good["functions"]["resid"]["bit_exact"] == 100, good
    bad = difftest.run(d, {"difftest": "./bug"})
    assert not bad["ok"] and bad["functions"]["resid"]["failures"]


def test_validation_assess(tmp_path):
    """The validation step needs sources, tolerances, passing cases and at least one experiment."""
    from simulate_everything.validation import assess, run
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "exp.csv").write_text("x,y\n")
    good = {"name": "a", "kind": "experiment", "source": "Doe 1999", "data": "data/exp.csv",
            "error": 0.01, "tolerance": 0.05, "ok": True}
    assert assess(tmp_path, {"cases": [good]})["ok"]
    assert not assess(tmp_path, {"cases": [{**good, "kind": "analytic"}]})["ok"]          # no experiment
    assert not assess(tmp_path, {"cases": [{**good, "source": ""}]})["ok"]                # no source
    assert not assess(tmp_path, {"cases": [{**good, "ok": False}]})["ok"]                 # outside tolerance
    assert not assess(tmp_path, {"cases": [{**good, "data": "data/missing.csv"}]})["ok"]  # data not shipped
    assert not run(tmp_path, {})["ok"]                                                    # nothing provided
    assert run(tmp_path, {"validation_waiver": "synthetic"})["waived"]
