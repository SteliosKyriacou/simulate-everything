"""Validation against public benchmark data (experiments first).

Proofs show that the code solves its equations correctly. Validation shows that the equations describe
reality. A solver folder provides a **validation command** (`validation: <command>` in sim.yaml, default
`python validate.py`), in any language. It compares the solver with published data and writes
`results/VALIDATION.json` (or prints the same JSON as the last line of stdout):

    {"cases": [
       {"name": "ONERA M6, CL", "kind": "experiment",
        "source": "Schmitt & Charpin, AGARD AR-138 (1979), test 2308",
        "data": "data/m6_exp_cp.csv",            # the benchmark data file in the solver folder
        "measured": 0.27, "computed": 0.285,     # numbers (or arrays), optional for summary-type cases
        "metric": "relative error", "error": 0.055, "tolerance": 0.10, "ok": true,
        "note": "coarse grid; see REPORT.md"}],
     "informational": [ {...} ],   # comparisons reported but not gated (e.g. known model limits)
     "superseded": [ {...} ],      # pre-registered cases replaced after the fact: keep them, say why (printed)
     "summary": "..."}

`kind` is one of: experiment (measured data), reference (published high-fidelity simulation or a reference
equation of state fitted to measurements), analytic (exact solution). Expensive validations may run once
and leave results/VALIDATION.json, with `validation: cached` in sim.yaml; `simulate check` then only reads it.

The step passes when every case states a source and a tolerance and passes it, and at least one case is an
experiment. Without a public experimental benchmark (rare), set `validation_waiver: <reason>` in sim.yaml.
The check reports the waiver; it does not hide it.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

KINDS = ("experiment", "reference", "analytic")


def command(d: Path, meta: dict) -> list[str] | None:
    cmd = meta.get("validation")
    if cmd == "cached":
        return []
    if cmd:
        argv = shlex.split(str(cmd))
        if argv and argv[0] in ("python", "python3"):
            argv[0] = sys.executable
        return argv
    if (d / "validate.py").exists():
        return [sys.executable, "validate.py"]
    return None


def run(d: Path, meta: dict, timeout_s: int = 3 * 3600) -> dict:
    d = Path(d).resolve()
    if meta.get("validation_waiver") and not meta.get("validation") and not (d / "validate.py").exists():
        return {"ok": True, "waived": str(meta["validation_waiver"]), "cases": []}
    argv = command(d, meta)
    out_file = d / "results" / "VALIDATION.json"
    if argv is None:
        return {"ok": False, "error": "no validation against public benchmark data (validate.py, or "
                                      "`validation: <command>` in sim.yaml)"}
    data = None
    if argv:
        p = subprocess.run(argv, cwd=d, capture_output=True, text=True, timeout=timeout_s)
        if p.returncode != 0:
            return {"ok": False, "error": f"validation command failed ({p.returncode}): {p.stderr[-800:]}"}
        for line in reversed(p.stdout.strip().splitlines()):
            if line.lstrip().startswith("{"):
                try:
                    data = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass
    if data is None:
        if not out_file.exists():
            return {"ok": False, "error": "validation produced no JSON (stdout last line or results/VALIDATION.json)"}
        data = json.loads(out_file.read_text())
    return assess(d, data)


def assess(d: Path, data: dict) -> dict:
    cases = data.get("cases", [])
    problems = []
    for c in cases:
        name = c.get("name", "?")
        if c.get("kind") not in KINDS:
            problems.append(f"{name}: kind must be one of {KINDS}")
        if not c.get("source"):
            problems.append(f"{name}: no source (cite the publication / database)")
        if c.get("tolerance") is None:
            problems.append(f"{name}: no tolerance")
        if c.get("data") and not (d / c["data"]).exists():
            problems.append(f"{name}: data file {c['data']} not found")
        if not c.get("ok"):
            problems.append(f"{name}: outside tolerance (error {c.get('error')} vs {c.get('tolerance')})")
    n_exp = sum(c.get("kind") == "experiment" for c in cases)
    if not cases:
        problems.append("no cases")
    elif n_exp == 0:
        problems.append("no case compares with experimental (measured) data")
    return {"ok": not problems, "n_cases": len(cases), "n_experiment": n_exp, "problems": problems,
            "cases": cases, "informational": data.get("informational", []),
            "superseded": data.get("superseded", []), "summary": data.get("summary", "")}
