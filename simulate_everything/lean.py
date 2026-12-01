"""Checking Lean proofs: compile against the simulate Lake workspace (Mathlib + Simulate core + promoted
solver library) and audit the axioms of every theorem in the compiled environment.

A proof file passes iff
  * it compiles with no errors,
  * it states at least one theorem,
  * every theorem depends only on Lean's standard axioms (propext, Classical.choice, Quot.sound) —
    so no `sorry` (sorryAx), no `axiom` declarations, no `native_decide` (Lean.ofReduceBool),
  * it uses no escape hatches (`unsafe`, `implemented_by`, `extern`, `debug.skipKernelTC`).
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from .paths import LEAN_DIR, LEAN_LIB, lake, rel

STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
BANNED = [r"\bsorry\b", r"\badmit\b", r"^\s*axiom\s", r"\bunsafe\b", r"implemented_by", r"@\[extern",
          r"skipKernelTC", r"\bnative_decide\b"]

AUDIT = """

open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  for (n, ci) in env.constants.map₂.toList do
    if n.isInternal then continue
    match ci with
    | .thmInfo _ =>
      let axs ← liftCoreM (Lean.collectAxioms n)
      logInfo m!"SIMULATE_AXIOMS {n} {axs.toList}"
    | _ => pure ()
"""


def _strip_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.S)
    return re.sub(r"--[^\n]*", "", src)


def check_file(path: Path, timeout_s: int = 1800) -> dict:
    path = Path(path).resolve()
    res = {"file": rel(path), "ok": False, "theorems": {}, "errors": [], "banned": []}
    lk = lake()
    if lk is None:
        res["errors"].append("Lean is not installed (run ./install.sh in the simulate repo)")
        return res
    src = path.read_text()
    code = _strip_comments(src)
    res["banned"] = [b for b in BANNED if re.search(b, code, flags=re.M)]
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=path.parent, prefix=".audit_", delete=False) as f:
        f.write(src + AUDIT)
        tmp = Path(f.name)
    try:
        r = subprocess.run([lk, "env", "lean", str(tmp)], cwd=LEAN_DIR, capture_output=True, text=True,
                           timeout=timeout_s)
    except subprocess.TimeoutExpired:
        res["errors"].append(f"lean timed out after {timeout_s}s")
        return res
    finally:
        tmp.unlink(missing_ok=True)
    out = (r.stdout + r.stderr).replace(str(tmp), path.name)
    for line in out.splitlines():
        m = re.search(r"SIMULATE_AXIOMS (\S+) \[(.*)\]", line)
        if m:
            name = m.group(1)
            if re.search(r"\.(eq_\d+|eq_def)$", name):
                continue
            axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
            res["theorems"][name] = axs
        elif ": error" in line or line.startswith("error"):
            res["errors"].append(line.strip())
    bad = {n: [a for a in axs if a not in STANDARD_AXIOMS] for n, axs in res["theorems"].items()}
    res["nonstandard_axioms"] = {n: a for n, a in bad.items() if a}
    # every theorem in the environment is audited; the count reports only those written in the file
    declared = set(re.findall(r"^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)*(?:theorem|lemma)\s+([^\s(:\[{]+)",
                              code, flags=re.M))
    res["n_declared"] = sum(1 for n in res["theorems"] if any(n == d or n.endswith("." + d) for d in declared))
    res["ok"] = (r.returncode == 0 and not res["errors"] and bool(res["theorems"])
                 and not res["nonstandard_axioms"] and not res["banned"])
    return res


def check_dir(proofs: Path) -> dict:
    files = sorted(Path(proofs).glob("**/*.lean"))
    results = [check_file(f) for f in files if not f.name.startswith(".audit_")]
    return {"ok": bool(results) and all(r["ok"] for r in results), "files": results,
            "n_theorems": sum(r.get("n_declared", 0) for r in results)}


def library_index() -> str:
    """Markdown list of every theorem in the core library and the promoted solver library."""
    lines = []
    for root, title in ((LEAN_DIR / "Simulate", "Core library (`import Simulate`)"),
                        (LEAN_LIB, "Promoted solver library (`import SimulateLib.<Name>`)")):
        lines.append(f"## {title}\n")
        for f in sorted(root.glob("**/*.lean")) if root.exists() else []:
            mod = ".".join(f.relative_to(LEAN_DIR).with_suffix("").parts)
            src = f.read_text()
            head = re.search(r"/-!(.*?)-/", src, flags=re.S)
            lines.append(f"### `{mod}`  ({f})\n")
            if head:
                lines.append(head.group(1).strip() + "\n")
            for m in re.finditer(r"(?:/--(.*?)-/\s*)?theorem\s+(\S+)", src, flags=re.S):
                doc = " ".join((m.group(1) or "").split())
                lines.append(f"- `{m.group(2)}`" + (f" — {doc}" if doc else ""))
            lines.append("")
    return "\n".join(lines)


def build_library() -> tuple[bool, str]:
    lk = lake()
    if lk is None:
        return False, "Lean not installed"
    r = subprocess.run([lk, "build"], cwd=LEAN_DIR, capture_output=True, text=True)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "module system" not in l)
    return r.returncode == 0, out[-3000:]
