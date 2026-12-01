"""LLM backbones: headless/interactive coding-agent CLIs.

Every backend gets the same short kickoff prompt; the real instructions live in the workspace
(CLAUDE.md = AGENTS.md = GEMINI.md), so switching the backbone changes nothing else.
  claude_code  ->  `claude`  (Claude subscription / API via the Claude Code CLI)
  antigravity  ->  `agy`     (Google Antigravity CLI)
  command      ->  any argv (tests, scripted agents)
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class AgentSpec:
    backend: str = "claude_code"
    model: Optional[str] = None
    effort: Optional[str] = None
    timeout_s: int = 4 * 3600
    max_budget_usd: Optional[float] = None
    command: list = field(default_factory=list)       # backend=command: argv with {prompt} / {workspace}
    extra_args: list = field(default_factory=list)


@dataclass
class AgentResult:
    ok: bool
    returncode: Optional[int]
    seconds: float
    transcript: Path
    final_text: str = ""
    cost_usd: Optional[float] = None
    error: str = ""


class AgentBackend:
    name, binary = "base", ""

    def __init__(self, spec: AgentSpec):
        self.spec = spec

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def command(self, prompt: str, workspace: Path, extra_dirs: list[Path]) -> list[str]:
        raise NotImplementedError

    def interactive_command(self, prompt: str, system: str, extra_dirs: list[Path]) -> list[str]:
        raise NotImplementedError

    def complete_command(self, prompt: str) -> list[str]:
        raise NotImplementedError

    @staticmethod
    def parse_final(transcript: Path) -> tuple[str, Optional[float]]:
        text, cost = "", None
        try:
            for line in transcript.read_text(errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict) and ev.get("type") == "result":
                    text = ev.get("result") or text
                    cost = ev.get("total_cost_usd", cost)
        except FileNotFoundError:
            pass
        return text, cost

    def complete(self, prompt: str, cwd: Path, timeout_s: int = 900) -> str:
        """One-shot text answer (no tools)."""
        cwd.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(self.complete_command(prompt), cwd=cwd, capture_output=True, text=True,
                           timeout=timeout_s, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            raise RuntimeError(f"{self.name} completion failed ({r.returncode}): {r.stderr[-500:]}")
        out = r.stdout.strip()
        try:
            obj = json.loads(out)
            if isinstance(obj, dict) and obj.get("result") is not None:
                return str(obj["result"])
        except json.JSONDecodeError:
            pass
        return out

    def interactive(self, prompt: str, system: str, cwd: Path, extra_dirs: list[Path]) -> int:
        return subprocess.call(self.interactive_command(prompt, system, extra_dirs), cwd=cwd,
                               env={**os.environ, **_env()})

    def run(self, prompt: str, workspace: Path, extra_dirs: list[Path], log_dir: Path,
            timeout_s: Optional[int] = None) -> AgentResult:
        if not self.available():
            raise RuntimeError(f"agent backend '{self.name}': '{self.binary}' not found on PATH")
        log_dir.mkdir(parents=True, exist_ok=True)
        transcript, stderr = log_dir / "agent_transcript.jsonl", log_dir / "agent_stderr.log"
        cmd = self.command(prompt, workspace, extra_dirs) + list(self.spec.extra_args)
        t0 = time.time()
        with open(transcript, "w") as out, open(stderr, "w") as err:
            proc = subprocess.Popen(cmd, cwd=workspace, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                    env={**os.environ, **_env()}, start_new_session=True)
            timeout_s = timeout_s or self.spec.timeout_s
            try:
                rc = proc.wait(timeout=timeout_s)
                error = "" if rc == 0 else f"exit code {rc}"
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                rc, error = None, f"timeout after {timeout_s}s"
        text, cost = self.parse_final(transcript)
        return AgentResult(rc == 0, rc, round(time.time() - t0, 1), transcript, text, cost, error)


def _env() -> dict:
    """The agent's `python` is simulate's interpreter and Lean's `lake` is on PATH."""
    path = os.environ.get("PATH", "")
    extra = [str(Path(sys.executable).parent), str(Path.home() / ".elan" / "bin")]
    return {"PATH": ":".join(extra + [path]), "SIMULATE_PYTHON": sys.executable}


class ClaudeCode(AgentBackend):
    name, binary = "claude_code", "claude"

    def _common(self, extra_dirs):
        cmd = []
        for d in extra_dirs:
            cmd += ["--add-dir", str(d)]
        if self.spec.model:
            cmd += ["--model", self.spec.model]
        if self.spec.effort:
            cmd += ["--effort", self.spec.effort]
        return cmd

    def command(self, prompt, workspace, extra_dirs):
        cmd = ["claude", "-p", "--output-format", "stream-json", "--verbose",
               "--permission-mode", "bypassPermissions"] + self._common(extra_dirs)
        if self.spec.max_budget_usd:
            cmd += ["--max-budget-usd", str(self.spec.max_budget_usd)]
        return cmd + ["--", prompt]          # `--add-dir` is variadic: `--` stops it eating the prompt

    def interactive_command(self, prompt, system, extra_dirs):
        cmd = ["claude", "--append-system-prompt", system, "--permission-mode", "acceptEdits"] \
            + self._common(extra_dirs) + list(self.spec.extra_args)
        return cmd + (["--", prompt] if prompt else [])

    def complete_command(self, prompt):
        cmd = ["claude", "-p", "--output-format", "json", "--permission-mode", "dontAsk", "--no-session-persistence"]
        if self.spec.model:
            cmd += ["--model", self.spec.model]
        return cmd + ["--", prompt]


class Antigravity(AgentBackend):
    name, binary = "antigravity", "agy"

    def _common(self, extra_dirs):
        cmd = []
        for d in extra_dirs:
            cmd += ["--add-dir", str(d)]
        if self.spec.model:
            cmd += ["--model", self.spec.model]
        if self.spec.effort:
            cmd += ["--effort", self.spec.effort]
        return cmd

    def command(self, prompt, workspace, extra_dirs):
        return ["agy", "--output-format", "stream-json", "--dangerously-skip-permissions"] \
            + self._common(extra_dirs) + ["--print", prompt]

    def interactive_command(self, prompt, system, extra_dirs):
        # agy has no system-prompt flag: the brief travels in GEMINI.md / AGENTS.md or in the kickoff prompt.
        cmd = ["agy", "--mode", "accept-edits"] + self._common(extra_dirs) + list(self.spec.extra_args)
        return cmd + (["--prompt-interactive", prompt] if prompt else [])

    def complete_command(self, prompt):
        cmd = ["agy", "--output-format", "json", "--mode", "plan"]
        if self.spec.model:
            cmd += ["--model", self.spec.model]
        return cmd + ["--print", prompt]


class Command(AgentBackend):
    """Any executable: '{prompt}' and '{workspace}' are substituted; `python` = simulate's interpreter."""
    name = "command"

    def _argv(self):
        c = list(self.spec.command)
        return [sys.executable] + c[1:] if c and c[0] in ("python", "python3") else c

    def available(self) -> bool:
        a = self._argv()
        return bool(a) and shutil.which(a[0]) is not None

    def command(self, prompt, workspace, extra_dirs):
        return [a.replace("{prompt}", prompt).replace("{workspace}", str(workspace)) for a in self._argv()]

    def interactive_command(self, prompt, system, extra_dirs):
        return self.command(prompt, Path("."), extra_dirs)


BACKENDS = {b.name: b for b in (ClaudeCode, Antigravity, Command)}
ALIASES = {"claude": "claude_code", "agy": "antigravity", "gemini": "antigravity"}


def make_backend(spec: AgentSpec) -> AgentBackend:
    return BACKENDS[ALIASES.get(spec.backend, spec.backend)](spec)
