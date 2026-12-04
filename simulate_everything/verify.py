"""`simulate check DIR` — the verification gate every solver must pass before it is trusted or reused.

  1. Lean   every proofs/*.lean compiles against Mathlib + Simulate, states theorems, uses only the
            standard axioms (no sorry / axiom / native_decide) — audited in the compiled environment;
            proofs/PROOF.md explains the proof in plain language and names every theorem.
  2. Diff   the Lean definitions, run on Float, reproduce the solver's own functions (any language) on many
            inputs, to round-off (simulate_everything.difftest)
  3. Tests  tests/ (pytest): the solver's own verification (MMS / analytic solutions / invariants).
  4. Valid. comparison with public benchmark data, at least one experiment (simulate_everything.validation)
  5. Grads  Taylor test of every gradient against central finite differences (if gradients() exists).
Writes DIR/VERIFICATION.json, updates the registry, ingests DIR/LEARNINGS.md, and records failures as
learnings so the next agent knows.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from . import knowledge
from .contract import config, load_meta, load_module, taylor_test
from .lean import check_dir


def proof_doc_step(d: Path, lean_step: dict) -> dict:
    """proofs/PROOF.md must exist and mention every theorem (short name) of the proof files."""
    import re
    doc = d / "proofs" / "PROOF.md"
    if not doc.exists():
        return {"ok": False, "error": "proofs/PROOF.md missing (plain-language explanation of the Lean proof)"}
    text = doc.read_text()
    names = set()
    for f in sorted((d / "proofs").glob("*.lean")):
        names |= set(re.findall(r"^\s*(?:private\s+)?theorem\s+([^\s(:\[{]+)", f.read_text(), flags=re.M))
    missing = sorted(n for n in names if n.split(".")[-1] not in text)
    return {"ok": not missing and len(text) > 200, "missing": missing, "n_explained": len(names) - len(missing)}


def check(d: Path, lean: bool = True, tests: bool = True, grads: bool = True, validation: bool = True,
          grad_tol: float = 1e-5,
          config_name: str | None = "check", quiet: bool = False, register: bool = True) -> dict:
    d = Path(d).resolve()
    say = (lambda *a: None) if quiet else (lambda *a: print("[simulate check]", *a, flush=True))
    meta = load_meta(d)
    from .paths import REPO
    rep = {"name": meta["name"], "dir": str(d.relative_to(REPO)) if d.is_relative_to(REPO) else d.name, "date": time.strftime("%Y-%m-%d %H:%M"), "steps": {}}

    if lean:
        say("Lean proofs ...")
        if (d / "proofs").exists():
            lr = check_dir(d / "proofs")
            rep["steps"]["lean"] = {"ok": lr["ok"], "n_theorems": lr["n_theorems"],
                                    "files": [{k: v for k, v in f.items()} for f in lr["files"]]}
            for f in lr["files"]:
                say(f"  {Path(f['file']).name}: {'OK' if f['ok'] else 'FAIL'}  {f.get('n_declared', 0)} theorems (+{len(f['theorems']) - f.get('n_declared', 0)} generated, all audited)"
                    + (f"  errors: {f['errors'][:3]}" if f["errors"] else "")
                    + (f"  non-standard axioms: {f['nonstandard_axioms']}" if f.get("nonstandard_axioms") else "")
                    + (f"  banned: {f['banned']}" if f["banned"] else ""))
        else:
            rep["steps"]["lean"] = {"ok": False, "n_theorems": 0, "error": "no proofs/ folder"}
            say("  no proofs/ folder")

        if (d / "proofs").exists():
            rep["steps"]["proof_doc"] = proof_doc_step(d, rep["steps"]["lean"])
            pd = rep["steps"]["proof_doc"]
            say(f"  proofs/PROOF.md: {'OK' if pd['ok'] else 'FAIL'}"
                + (f" ({pd['error']})" if pd.get("error") else "")
                + (f" — theorems not explained: {', '.join(pd['missing'][:8])}" if pd.get("missing") else ""))

    if lean:
        from .difftest import run as run_difftest
        say("Lean <-> solver differential test ...")
        dt = run_difftest(d, meta)
        rep["steps"]["difftest"] = dt
        if dt.get("error"):
            say(f"  FAIL: {dt['error']}")
        for fn, s in dt.get("functions", {}).items():
            say(f"  {fn:<12} {s['cases']:>5} cases  {s['bit_exact']:>6}/{s['outputs']:<6} outputs bit-identical  "
                f"max scaled diff {s['max_scaled_err']:.1e}  {'OK' if not s['failures'] else 'MISMATCH: ' + s['failures'][0]}")
        if dt.get("untested"):
            say(f"  Lean exports with no cases: {', '.join(dt['untested'])}")

    if tests and (d / "tests").exists():
        say("tests ...")
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(d / "tests")], cwd=d,
                           capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip().splitlines()[-15:]
        rep["steps"]["tests"] = {"ok": r.returncode == 0, "seconds": round(time.time() - t0, 1), "tail": tail}
        say(f"  {'OK' if r.returncode == 0 else 'FAIL'}: {tail[-1] if tail else ''}")

    if validation:
        from .validation import run as run_validation
        say("validation against public benchmark data ...")
        try:
            va = run_validation(d, meta)
        except Exception as e:  # noqa: BLE001
            va = {"ok": False, "error": repr(e)}
        rep["steps"]["validation"] = va
        if va.get("waived"):
            say(f"  WAIVED: {va['waived']}")
        elif va.get("error"):
            say(f"  FAIL: {va['error']}")
        for c in va.get("cases", []):
            say(f"  [{c.get('kind', '?'):<10}] {c.get('name', '?')}: error {c.get('error')} "
                f"(tolerance {c.get('tolerance')}) {'OK' if c.get('ok') else 'FAIL'}  [{c.get('source', 'no source')}]")
        for c in va.get("informational", []):
            det = "; ".join(f"{k} {c[k]}" for k in ("measured", "computed", "comparison", "error") if k in c)
            say(f"  [info] {c.get('name', '?')}: {det or c.get('note', '')}")
        for c in va.get("superseded", []):
            say(f"  [superseded, failed when pre-registered] {c.get('name', '?')}: error {c.get('error')} "
                f"(tolerance {c.get('tolerance')}): {c.get('note', '')[:160]}")
        for pr in va.get("problems", []):
            say(f"  problem: {pr}")

    if grads:
        mod = load_module(d)
        if hasattr(mod, "gradients"):
            say("gradients: Taylor test vs central finite differences ...")
            try:
                cfg = config(mod, config_name) if config_name in (getattr(mod, "CONFIGS", {}) or {}) else config(mod, None)
                tt = taylor_test(mod, meta.get("check_outputs"), meta.get("check_wrt"), cfg)
                ok = all(v["min_rel_err"] < grad_tol for v in tt["results"].values())
                rep["steps"]["gradients"] = {"ok": ok, "tol": grad_tol, **tt}
                for o, v in tt["results"].items():
                    say(f"  {o}: adjoint.d = {v['directional_adjoint']:.10g}   min rel. err vs FD = {v['min_rel_err']:.2e}")
            except Exception as e:  # noqa: BLE001
                rep["steps"]["gradients"] = {"ok": False, "error": repr(e)}
                say(f"  FAIL: {e!r}")

    # a partial run (--no-lean, --no-tests, --no-grads, --no-validation) never counts as verified
    rep["skipped"] = [n for n, on in (("lean", lean), ("tests", tests), ("gradients", grads),
                                      ("validation", validation)) if not on]
    rep["ok"] = bool(rep["steps"]) and all(s.get("ok") for s in rep["steps"].values()) and not rep["skipped"]
    rep["n_theorems"] = rep["steps"].get("lean", {}).get("n_theorems", 0)
    (d / "VERIFICATION.json").write_text(json.dumps(rep, indent=1, default=str))
    partial = f" (partial check, skipped: {', '.join(rep['skipped'])})" if rep["skipped"] else ""
    say(f"{'VERIFIED' if rep['ok'] else 'NOT VERIFIED'}{partial} -> {d / 'VERIFICATION.json'}")

    if register:
        knowledge.register({
            "name": meta["name"], "path": str(d), "description": meta.get("description", ""),
            "domain": meta.get("domain", ""), "tags": meta.get("tags", []), "outputs": meta.get("outputs", []),
            "params": meta.get("params", []), "gradient_method": meta.get("gradient_method", ""),
            "verification": {"ok": rep["ok"], "date": rep["date"], "n_theorems": rep["n_theorems"],
                             **({"skipped": rep["skipped"]} if rep["skipped"] else {}),
                             **{k: v.get("ok") for k, v in rep["steps"].items()}}})
        new = knowledge.ingest(d / "LEARNINGS.md", meta["name"], meta.get("tags", []))
        if new:
            say(f"ingested {len(new)} learnings from LEARNINGS.md")
        for step, s in rep["steps"].items():
            if not s.get("ok"):
                detail = s.get("error") or (s.get("tail") or [""])[-1] if step != "lean" else \
                    "; ".join(e for f in s.get("files", []) for e in f.get("errors", [])[:2]) or str(s.get("error", ""))
                knowledge.add_learning(f"{meta['name']}: verification step '{step}' failed", "pitfall",
                                       list(meta.get("tags", [])) + ["verification", step], sim=meta["name"],
                                       evidence=str(detail)[:400], source="harness")
    return rep
