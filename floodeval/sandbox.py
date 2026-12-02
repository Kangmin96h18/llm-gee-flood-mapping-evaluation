"""Run one generated program in its own directory with a timeout.

This is execution control, not a security boundary: the child process runs with
the same operating-system user. Only public inputs are copied into the working
directory; reference outputs, hidden tests and labels must never be placed
there. The environment is reduced to a small allowlist plus ``extra_env``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

_ENV_ALLOW = (
    "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT",
    "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
    "PROJ_LIB", "PROJ_DATA", "GDAL_DATA", "LANG", "LC_ALL",
)


@dataclass
class ExecResult:
    returncode: int | None
    timed_out: bool
    duration_s: float
    stdout_tail: str
    stderr_tail: str

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.returncode == 0

    def to_dict(self) -> dict:
        return asdict(self)


def _tail(text: str, limit: int) -> str:
    return text if len(text) <= limit else "...[truncated]...\n" + text[-limit:]


def run_program(
    code: str,
    workdir: str | Path,
    *,
    inputs: dict[str, str | bytes] | None = None,
    timeout_s: float = 60.0,
    python: str | None = None,
    extra_env: dict[str, str] | None = None,
    tail_chars: int = 4000,
) -> ExecResult:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "solution.py").write_text(code, encoding="utf-8")
    for name, content in (inputs or {}).items():
        target = workdir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k in _ENV_ALLOW}
    env.update({"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
    env.update(extra_env or {})
    # -E ignores PYTHON* variables, -s ignores the user site directory. The script
    # directory stays importable so runner-supplied helpers (runner_io.py) work.
    command = [python or sys.executable, "-E", "-s", "solution.py"]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=workdir,
            env=env,
            capture_output=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        return ExecResult(
            returncode=completed.returncode,
            timed_out=False,
            duration_s=time.perf_counter() - started,
            stdout_tail=_tail(completed.stdout.decode("utf-8", "replace"), tail_chars),
            stderr_tail=_tail(completed.stderr.decode("utf-8", "replace"), tail_chars),
        )
    except subprocess.TimeoutExpired as error:
        return ExecResult(
            returncode=None,
            timed_out=True,
            duration_s=time.perf_counter() - started,
            stdout_tail=_tail((error.stdout or b"").decode("utf-8", "replace"), tail_chars),
            stderr_tail=_tail((error.stderr or b"").decode("utf-8", "replace"), tail_chars),
        )
