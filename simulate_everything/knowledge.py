"""The harness's memory: learnings (what worked, what failed and why, ideas) and the registry of solvers.

knowledge/learnings.jsonl   one JSON object per learning (append-only; superseded entries are marked)
knowledge/LEARNINGS.md      human-readable digest, regenerated on every change
knowledge/registry.json     every solver built: domain, tags, outputs, parameters, gradient method,
                            verification status, Lean theorems, location

Kinds: worked (a technique that works, with evidence) · failed (an approach that was tried and refuted,
with evidence: future agents must not repeat it without a new, explicit hypothesis) · insight (a fact
about a domain/method/tool) · idea (untested, worth trying) · pitfall (a trap that cost time).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .paths import KNOWLEDGE, REPO

KINDS = ("worked", "failed", "insight", "idea", "pitfall")
_STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with".split())


def _files():
    KNOWLEDGE.mkdir(parents=True, exist_ok=True)
    return KNOWLEDGE / "learnings.jsonl", KNOWLEDGE / "LEARNINGS.md", KNOWLEDGE / "registry.json"


def load_learnings(include_superseded: bool = False) -> list[dict]:
    f, _, _ = _files()
    if not f.exists():
        return []
    out = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return out if include_superseded else [e for e in out if not e.get("superseded_by")]


def add_learning(text: str, kind: str = "insight", tags=(), sim: str = "", evidence: str = "",
                 source: str = "user", supersedes: str | None = None) -> dict:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    f, _, _ = _files()
    allx = load_learnings(include_superseded=True)
    # de-duplicate: identical text + kind
    for e in allx:
        if e["text"].strip() == text.strip() and e["kind"] == kind:
            return e
    e = {"id": f"L{len(allx) + 1:04d}", "date": time.strftime("%Y-%m-%d"), "kind": kind,
         "tags": sorted({t.strip().lower() for t in tags if t.strip()}), "sim": sim, "text": text.strip(),
         "evidence": evidence.strip(), "source": source}
    with f.open("a") as fh:
        fh.write(json.dumps(e) + "\n")
    if supersedes:
        _mark_superseded(supersedes, e["id"])
    render_digest()
    return e


def _mark_superseded(old_id: str, new_id: str) -> None:
    f, _, _ = _files()
    rows = load_learnings(include_superseded=True)
    for r in rows:
        if r["id"] == old_id:
            r["superseded_by"] = new_id
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9_+-]*", s.lower()) if w not in _STOP and len(w) > 1}


def search(query: str, k: int = 25) -> list[dict]:
    """Keyword relevance (text, tags, sim), with failures and pitfalls boosted: knowing what not to do is
    the cheapest knowledge to apply."""
    q = _tokens(query)
    scored = []
    for e in load_learnings():
        toks = _tokens(e["text"] + " " + e.get("evidence", "")) | set(e["tags"]) | _tokens(e.get("sim", ""))
        s = len(q & toks) + 2 * len(q & set(e["tags"]))
        if e["kind"] in ("failed", "pitfall"):
            s *= 1.5
        if "general" in e["tags"]:
            s += 1
        if s > 0:
            scored.append((s, e))
    scored.sort(key=lambda x: -x[0])
    return [e for _, e in scored[:k]]


def format_learnings(entries: list[dict]) -> str:
    if not entries:
        return "_(no learnings recorded yet)_\n"
    icon = {"worked": "✅", "failed": "❌", "insight": "💡", "idea": "🧪", "pitfall": "⚠️"}
    lines = []
    for e in entries:
        tags = ", ".join(e["tags"])
        lines.append(f"- {icon.get(e['kind'], '-')} **{e['kind']}** `{e['id']}` [{tags}]"
                     + (f" ({e['sim']})" if e.get("sim") else "") + f": {e['text']}")
        if e.get("evidence"):
            lines.append(f"  - evidence: {e['evidence']}")
    return "\n".join(lines) + "\n"


def render_digest() -> None:
    _, md, _ = _files()
    rows = load_learnings()
    parts = ["# simulate learnings\n",
             "Generated from `learnings.jsonl` by simulate (do not edit by hand: use `simulate learn add`).\n",
             "Agents read the entries relevant to their task before designing a solver. ❌ failed = refuted "
             "approach: do not repeat it without a new, explicit hypothesis, and record the outcome.\n"]
    for kind, title in (("failed", "Refuted approaches"), ("pitfall", "Pitfalls"), ("worked", "What works"),
                        ("insight", "Insights"), ("idea", "Untested ideas")):
        sel = [e for e in rows if e["kind"] == kind]
        if sel:
            parts.append(f"\n## {title}\n")
            parts.append(format_learnings(sel))
    md.write_text("\n".join(parts))


_ENTRY = re.compile(r"^\s*[-*]\s*\[(worked|failed|insight|idea|pitfall)\]\s*(?:\(([^)]*)\))?\s*(.+)$", re.I)


def ingest(md_file: Path, sim: str, default_tags=()) -> list[dict]:
    """Ingest an agent's LEARNINGS.md. Entry format (one per line, optional indented evidence line):
        - [failed] (cfd, adjoint) Text of the learning
          evidence: what showed it
    """
    if not Path(md_file).exists():
        return []
    added, cur = [], None
    lines = Path(md_file).read_text().splitlines()
    pending = []
    for line in lines:
        m = _ENTRY.match(line)
        if m:
            if cur:
                pending.append(cur)
            own = [t for t in (m.group(2) or "").split(",") if t.strip()]
            tags = (own or list(default_tags)) + [sim]
            cur = {"kind": m.group(1).lower(), "tags": tags, "text": m.group(3).strip(), "evidence": ""}
        elif cur and re.match(r"^\s+evidence:\s*", line, re.I):
            cur["evidence"] = re.sub(r"^\s+evidence:\s*", "", line, flags=re.I)
    if cur:
        pending.append(cur)
    known = {e["id"] for e in load_learnings(include_superseded=True)}
    for p in pending:
        e = add_learning(p["text"], p["kind"], p["tags"], sim=sim, evidence=p["evidence"], source="agent")
        if e["id"] not in known:
            added.append(e)
    return added


# ---------------------------------------------------------------- registry
def load_registry() -> dict:
    _, _, reg = _files()
    return json.loads(reg.read_text()) if reg.exists() else {}


def solver_path(entry: dict) -> Path:
    """Registry paths inside the repo are stored relative to it (portable); others are absolute."""
    p = Path(entry.get("path", ""))
    return p if p.is_absolute() else REPO / p


def register(entry: dict) -> None:
    _, _, reg = _files()
    r = load_registry()
    if entry.get("path"):
        p = Path(entry["path"]).resolve()
        entry = {**entry, "path": str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)}
    r[entry["name"]] = {**r.get(entry["name"], {}), **entry, "updated": time.strftime("%Y-%m-%d %H:%M")}
    reg.write_text(json.dumps(r, indent=1, sort_keys=True))


def format_registry(reg: dict | None = None) -> str:
    reg = load_registry() if reg is None else reg
    if not reg:
        return "_(no solvers registered yet)_\n"
    lines = ["| solver | domain | outputs | parameters (gradients) | verified | location |", "|---|---|---|---|---|---|"]
    for n, e in sorted(reg.items()):
        v = e.get("verification", {})
        ok = "✅" if v.get("ok") else ("❌" if v else "—")
        lines.append(f"| `{n}` | {e.get('domain', '')} | {', '.join(e.get('outputs', []))} | "
                     f"{', '.join(e.get('params', []))} ({e.get('gradient_method', '-')}) | {ok} "
                     f"{v.get('n_theorems', 0)} thm | `{solver_path(e)}` |")
    lines.append("")
    for n, e in sorted(reg.items()):
        lines.append(f"- **{n}**: {e.get('description', '')}")
    return "\n".join(lines) + "\n"
