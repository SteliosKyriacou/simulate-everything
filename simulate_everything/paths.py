"""Where things live.

REPO          the simulate checkout (editable install): numerics, Lean project, examples
LEAN_DIR      REPO/lean — one Lake workspace (one Mathlib) for every proof
HOME          the harness's memory: knowledge/ (learnings + registry) and library/ (promoted solvers).
              Default: the repo itself, so the memory is versioned with git. Override: $SIMULATE_HOME.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

PKG = Path(__file__).resolve().parent
REPO = PKG.parent
LEAN_DIR = Path(os.environ.get("SIMULATE_LEAN", REPO / "lean"))
HOME = Path(os.environ.get("SIMULATE_HOME", REPO))
KNOWLEDGE = HOME / "knowledge"
LIBRARY = HOME / "library"
LEAN_LIB = LEAN_DIR / "SimulateLib"          # promoted solver proofs: `import SimulateLib.<Name>`
EXAMPLES = REPO / "examples"


def lake() -> str | None:
    return shutil.which("lake") or (str(Path.home() / ".elan/bin/lake") if (Path.home() / ".elan/bin/lake").exists() else None)


def rel(p) -> str:
    """Path relative to the repo when inside it (portable reports), else absolute."""
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)
