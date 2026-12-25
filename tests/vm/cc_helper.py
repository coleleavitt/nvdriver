"""Shared C compiler command resolution for offline tests under tests/vm."""
from __future__ import annotations

from collections.abc import Mapping
import os
import shlex
import shutil
import subprocess


def _resolve_relative_executable(argv: list[str]) -> list[str]:
    if argv and (os.sep in argv[0] or (os.altsep and os.altsep in argv[0])) and not os.path.isabs(argv[0]):
        return [os.path.join(os.getcwd(), argv[0]), *argv[1:]]
    return argv


def cc_cmd(env: Mapping[str, str] | None = None) -> list[str]:
    """Return argv prefix for the configured C compiler, preserving executable paths with spaces."""
    raw_cc = (os.environ if env is None else env).get("CC", "cc")
    if os.path.isfile(raw_cc) and os.access(raw_cc, os.X_OK):
        return _resolve_relative_executable([raw_cc])
    return _resolve_relative_executable(shlex.split(raw_cc) or ["cc"])


def available_cc_cmds(env: Mapping[str, str] | None = None) -> list[list[str]]:
    """Return installed gcc/clang argv prefixes, or [cc_cmd(env)] when neither is on PATH."""
    effective_env = os.environ if env is None else env
    path = effective_env.get("PATH") if env is None else effective_env.get("PATH", "")
    found = [[name] for name in ("gcc", "clang") if shutil.which(name, path=path)]
    return found or [cc_cmd(effective_env)]


def run_probe(
    probe: str | os.PathLike[str],
    case_name: str,
    *,
    cwd: str | os.PathLike[str] | None = None,
    input: bytes | str | None = None,
    timeout: float = 15,
    capture_output: bool = False,
    text: bool = False,
) -> subprocess.CompletedProcess:
    """Run a compiled-C probe binary with a bounded timeout and case-named failure."""
    try:
        return subprocess.run(
            [os.fspath(probe)],
            cwd=cwd,
            input=input,
            check=True,
            timeout=timeout,
            capture_output=capture_output,
            text=text,
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f"{case_name} probe timed out after {timeout}s") from exc
