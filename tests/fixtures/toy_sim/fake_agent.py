"""Scripted stand-in for an LLM agent: copies the toy solver into the workspace and writes learnings."""
import shutil
import sys
from pathlib import Path

src, ws = Path(__file__).resolve().parent, Path(sys.argv[1])
for f in ("sim.py", "sim.yaml", "difftest.py"):
    shutil.copy2(src / f, ws / f)
for d in ("proofs", "tests"):
    shutil.copytree(src / d, ws / d, dirs_exist_ok=True)
(ws / "LEARNINGS.md").write_text("- [worked] (toy, newton) Newton on u^3+u=p converges in <8 steps from u=p\n")
print("fake agent done")
