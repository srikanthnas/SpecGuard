"""Apply and test candidate patches in a disposable copy of a trusted project."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import site
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Callable

from config import get_settings
from core.schemas import PatchProposal, SandboxResult

_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?")
_IGNORED = {".git", ".venv", "venv", ".specguard", ".pytest_cache", "__pycache__", ".env"}
_TEST_DIRS = {"test", "tests"}


def _test_path(path: PurePosixPath) -> bool:
    name = path.name.lower()
    return (
        any(part.lower() in _TEST_DIRS for part in path.parts[:-1])
        or name in {"conftest.py", "test.py"}
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _path(header: str, prefix: str) -> PurePosixPath:
    name = header.split("\t", 1)[0]
    if name.startswith(prefix):
        name = name[2:]
    parts = name.split("/")
    if any(
        part in {"", ".", ".."} or part.endswith((" ", ".")) or any(
            char in '\\:<>"|?*' or ord(char) < 32 for char in part
        )
        for part in parts
    ):
        raise ValueError(f"Unsafe patch path: {name!r}")
    return PurePosixPath(name)


def _parse(diff: str) -> dict[PurePosixPath, list[tuple[int, int, list[str], list[str]]]]:
    lines = diff.replace("\r\n", "\n").split("\n")
    if lines[-1] == "":
        lines.pop()
    index = 0
    patches = {}
    while index < len(lines):
        if lines[index].startswith("diff --git "):
            index += 1
            if index < len(lines) and lines[index].startswith("index "):
                index += 1
        if index + 1 >= len(lines) or not lines[index].startswith("--- ") or not lines[index + 1].startswith("+++ "):
            raise ValueError("Expected unified diff file headers")
        old = _path(lines[index][4:], "a/")
        new = _path(lines[index + 1][4:], "b/")
        if old != new or new in patches:
            raise ValueError("Diff must edit each existing file at most once")
        index += 2
        hunks = []
        while index < len(lines) and lines[index].startswith("@@"):
            match = _HUNK.fullmatch(lines[index])
            if match is None:
                raise ValueError("Invalid unified diff hunk header")
            old_line, old_count, new_line, new_count = (int(value or "1") for value in match.groups())
            before, after = [], []
            index += 1
            while len(before) < old_count or len(after) < new_count:
                if index >= len(lines) or lines[index][:1] not in {" ", "+", "-"}:
                    raise ValueError("Incomplete unified diff hunk")
                line = lines[index]
                index += 1
                value = line[1:] + "\n"
                if index < len(lines) and lines[index] == r"\ No newline at end of file":
                    value = value[:-1]
                    index += 1
                if line[0] != "+":
                    before.append(value)
                if line[0] != "-":
                    after.append(value)
            if (len(before), len(after)) != (old_count, new_count) or before == after:
                raise ValueError("Invalid unified diff hunk contents")
            if (old_count and not old_line) or (new_count and not new_line):
                raise ValueError("Invalid unified diff line number")
            hunks.append((old_line - bool(old_count), new_line - bool(new_count), before, after))
        if not hunks:
            raise ValueError("Expected at least one hunk per file")
        patches[new] = hunks
    if not patches:
        raise ValueError("Patch is empty")
    return patches


def _changes(root: Path, patches: dict) -> dict[Path, bytes]:
    changes = {}
    for relative, hunks in patches.items():
        target = root.joinpath(*relative.parts)
        if not target.is_file() or not target.resolve().is_relative_to(root):
            raise ValueError(f"Patch target is not an existing project file: {relative}")
        raw = target.read_bytes()
        original = raw.decode("utf-8")
        lines = original.replace("\r\n", "\n").splitlines(keepends=True)
        result = []
        previous = 0
        for old_index, new_index, before, after in hunks:
            if old_index < previous or old_index > len(lines) or lines[old_index:old_index + len(before)] != before:
                raise ValueError(f"Patch context mismatch in {relative}")
            result.extend(lines[previous:old_index])
            if len(result) != new_index:
                raise ValueError(f"Invalid patched line number in {relative}")
            result.extend(after)
            previous = old_index + len(before)
        result.extend(lines[previous:])
        updated = "".join(result)
        if b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""):
            updated = updated.replace("\n", "\r\n")
        changes[target] = updated.encode("utf-8")
    return changes


def _test_hashes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).digest()
        for path in root.rglob("*")
        if path.is_file()
        and not _IGNORED.intersection(path.relative_to(root).parts)
        and _test_path(PurePosixPath(path.relative_to(root).as_posix()))
    }


def _ignore(directory: str, names: list[str]) -> set[str]:
    return {
        name for name in names
        if name in _IGNORED
        or Path(directory, name).is_symlink()
        or getattr(Path(directory, name), "is_junction", lambda: False)()
    }


class Sandbox:
    """Run pytest against a unified diff in a temporary working tree.

    Use a trusted repository and trusted Python changes. A working-tree copy
    isolates project edits and does not restrict Python's OS privileges.
    """

    def __init__(self, repo_root: str | Path, timeout_s: float | None = None) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.timeout_s = get_settings().sandbox_timeout_s if timeout_s is None else timeout_s
        if self.timeout_s <= 0:
            raise ValueError("Sandbox timeout must be positive")

    def run(
        self,
        proposal: PatchProposal | str,
        *,
        verify: Callable[[Path], None] | None = None,
        allowed_paths: set[str] | None = None,
    ) -> SandboxResult:
        started = monotonic()
        result = SandboxResult()
        try:
            diff = proposal.diff if isinstance(proposal, PatchProposal) else proposal
            patches = _parse(diff)
            result.blocked_paths = [
                p.as_posix() for p in patches
                if _test_path(p) or p.suffix != ".py"
                or any(part.startswith(".") for part in p.parts)
                or (allowed_paths is not None and p.as_posix() not in allowed_paths)
            ]
            if result.blocked_paths:
                result.tests_modified = any(_test_path(PurePosixPath(p)) for p in result.blocked_paths)
                result.error = "Patch targets protected paths"
                return result
            with TemporaryDirectory(prefix="specguard-") as tmp:
                root = Path(tmp, "project").resolve()
                shutil.copytree(self.repo_root, root, ignore=_ignore)
                before = _test_hashes(root)
                for path, data in _changes(root, patches).items():
                    path.write_bytes(data)
                result.applied = True
                env = {
                    key: value for key, value in os.environ.items()
                    if key.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "SYSTEMDRIVE", "COMSPEC", "PATHEXT"}
                }
                env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1",
                           PYTHONUSERBASE=site.getuserbase(),
                           HOME=tmp, USERPROFILE=tmp, TEMP=tmp, TMP=tmp, TMPDIR=tmp)
                try:
                    completed = subprocess.run(
                        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                        cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                        timeout=self.timeout_s,
                    )
                    result.returncode = completed.returncode
                    result.stdout = completed.stdout.decode("utf-8", errors="replace")
                    result.stderr = completed.stderr.decode("utf-8", errors="replace")
                except subprocess.TimeoutExpired as exc:
                    result.timed_out = True
                    result.error = "Pytest timed out"
                    result.stdout = (exc.stdout or b"").decode("utf-8", errors="replace")
                    result.stderr = (exc.stderr or b"").decode("utf-8", errors="replace")
                result.tests_modified = before != _test_hashes(root)
                result.failed_tests = re.findall(r"^(?:FAILED|ERROR) (.+?)(?: - .*|$)", result.stdout, re.M)
                if result.tests_modified:
                    result.error = "Test files changed during verification"
                result.passed = result.returncode == 0 and not result.tests_modified
                if result.passed and verify is not None:
                    verify(root)
        except (OSError, ValueError, RuntimeError) as exc:
            result.error = str(exc)
            result.passed = False
        finally:
            result.duration_s = monotonic() - started
        return result


def run_sandbox(repo_root: str | Path, proposal: PatchProposal | str, timeout_s: float | None = None) -> SandboxResult:
    """Apply a candidate and report pytest results."""
    return Sandbox(repo_root, timeout_s).run(proposal)
