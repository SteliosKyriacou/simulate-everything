"""Lean ↔ solver differential test (language-agnostic).

The Lean proof file defines the solver's formulas once, generically over the scalar type, proves them at ℝ,
and exposes them at Float through `def main := Simulate.Exec.serve [("name", fn), ...]`.
The solver folder provides a **case producer**: any executable, in any language (Python, C++, CUDA, Julia,
Fortran, Rust, ...). It evaluates the solver's *own* functions on many inputs and prints one line per case:

    <fn> <arg bits> ... ; <expected output bits> ...

Every number is an IEEE-754 double written as its 64-bit pattern in decimal, so values cross languages exactly:
  Python  struct.unpack('<Q', struct.pack('<d', x))[0]      (or simulate_everything.difftest.bits)
  C/C++   uint64_t b; memcpy(&b, &x, 8); printf("%llu", (unsigned long long)b);
  Julia   reinterpret(UInt64, x)          Rust  x.to_bits()          Fortran  transfer(x, 0_int64)
Lines starting with '#' are ignored. The producer command is `difftest:` in sim.yaml (default:
`python difftest.py`). simulate feeds `<fn> <args>` to the Lean server and compares Lean's outputs with
the expected ones: |lean − solver| ≤ rtol · max(1, |inputs|, |outputs|) per case, and reports how many
outputs agree to the last bit.
"""
from __future__ import annotations

import math
import re
import shlex
import struct
import subprocess
import sys
from pathlib import Path

from .paths import LEAN_DIR, lake, rel


def bits(x: float) -> str:
    return str(struct.unpack("<Q", struct.pack("<d", float(x)))[0])


def unbits(s: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(s)))[0]


def case_line(fn: str, args, expected) -> str:
    return f"{fn} {' '.join(bits(a) for a in args)} ; {' '.join(bits(e) for e in expected)}"


def emit(fn: str, args, expected, file=None) -> None:
    """Python producers: print one case."""
    print(case_line(fn, list(map(float, args)), list(map(float, expected))), file=file or sys.stdout)


def lean_server(d: Path, meta: dict) -> Path | None:
    if meta.get("difftest_lean"):
        return (d / meta["difftest_lean"]).resolve()
    for f in sorted((d / "proofs").glob("*.lean")):
        if re.search(r"^def main\b", f.read_text(), flags=re.M):
            return f.resolve()
    return None


def exported(lean_file: Path) -> list[str]:
    src = lean_file.read_text()
    m = re.search(r"serve\s*\[(.*?)\]\s*$", src, flags=re.S | re.M)
    return re.findall(r'\(\s*"([^"]+)"\s*,', m.group(1)) if m else []


def producer(d: Path, meta: dict) -> list[str] | None:
    cmd = meta.get("difftest")
    if cmd:
        argv = shlex.split(cmd)
        if argv and argv[0] in ("python", "python3"):
            argv[0] = sys.executable
        return argv
    if (d / "difftest.py").exists():
        return [sys.executable, "difftest.py"]
    return None


def run(d: Path, meta: dict, rtol: float = 1e-12, timeout_s: int = 1800) -> dict:
    d = Path(d).resolve()
    res = {"ok": False}
    srv = lean_server(d, meta)
    if srv is None:
        res["error"] = "no Lean file with `def main := Simulate.Exec.serve [...]` in proofs/"
        return res
    argv = producer(d, meta)
    if argv is None:
        res["error"] = "no case producer (difftest.py, or `difftest: <command>` in sim.yaml)"
        return res
    if lake() is None:
        res["error"] = "Lean is not installed"
        return res
    p = subprocess.run(argv, cwd=d, capture_output=True, text=True, timeout=timeout_s)
    if p.returncode != 0:
        res["error"] = f"case producer failed ({p.returncode}): {p.stderr[-800:]}"
        return res
    cases = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ";" not in line:
            continue
        lhs, rhs = line.split(";", 1)
        toks = lhs.split()
        cases.append((toks[0], toks[1:], rhs.split()))
    if not cases:
        res["error"] = "the case producer printed no cases"
        return res
    lean_in = "\n".join(f"{fn} {' '.join(a)}" for fn, a, _ in cases) + "\n"
    q = subprocess.run([lake(), "env", "lean", "--run", str(srv)], cwd=LEAN_DIR, input=lean_in,
                       capture_output=True, text=True, timeout=timeout_s)
    # keep only result lines (bit patterns, or ERROR): compiler messages such as linter warnings may precede them
    outs = [l for l in q.stdout.splitlines()
            if l.startswith("ERROR") or (l.strip() == "" or all(t.isdigit() for t in l.split()))]
    if q.returncode != 0 or len(outs) < len(cases):
        res["error"] = f"Lean server failed ({q.returncode}): {(q.stderr or q.stdout)[-800:]}"
        return res
    per = {}
    for (fn, a, e), o in zip(cases, outs):
        s = per.setdefault(fn, {"cases": 0, "outputs": 0, "bit_exact": 0, "max_abs_err": 0.0,
                                "max_scaled_err": 0.0, "failures": []})
        s["cases"] += 1
        if o.startswith("ERROR"):
            s["failures"].append(o)
            continue
        lv, ev = [unbits(x) for x in o.split()], [unbits(x) for x in e]
        av = [unbits(x) for x in a]
        if len(lv) != len(ev):
            s["failures"].append(f"{len(lv)} outputs from Lean vs {len(ev)} expected")
            continue
        scale = max([1.0] + [abs(x) for x in av + ev if math.isfinite(x)])
        for k, (lv_, ev_) in enumerate(zip(lv, ev)):
            s["outputs"] += 1
            if struct.pack("<d", lv_) == struct.pack("<d", ev_):
                s["bit_exact"] += 1
                continue
            err = abs(lv_ - ev_)
            s["max_abs_err"] = max(s["max_abs_err"], err)
            s["max_scaled_err"] = max(s["max_scaled_err"], err / scale)
            if not err <= rtol * scale:
                if len(s["failures"]) < 5:
                    s["failures"].append(f"case {s['cases']}, output {k}: Lean {lv_!r} vs solver {ev_!r}")
    names = exported(srv)
    untested = [n for n in names if n not in per]
    res.update(functions=per, untested=untested, n_cases=len(cases), lean_file=rel(srv), rtol=rtol,
               ok=not untested and all(not s["failures"] for s in per.values()))
    return res
