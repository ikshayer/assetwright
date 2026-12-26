"""Run worker processes that cannot outlive us.

A model server left behind holds most of the GPU, so every child joins a Windows Job Object
that kills its whole process tree when this process exits, however it exits.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from contextlib import nullcontext
from ctypes import wintypes
from pathlib import Path


class WorkerError(RuntimeError):
    """A worker failed. The message carries the end of its log."""


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", ctypes.c_uint64 * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_KILL_ON_JOB_CLOSE = 0x2000
_EXTENDED_LIMIT_INFORMATION = 9


class KillOnCloseJob:
    """Owns a process tree; `close` ends every process in it."""

    def __init__(self) -> None:
        self._handle = None
        if os.name != "nt":
            return
        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self._kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self._kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self._kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self._handle = self._kernel.CreateJobObjectW(None, None)
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
        if not self._handle or not self._kernel.SetInformationJobObject(
                self._handle, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits),
                ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())

    def add(self, child: subprocess.Popen) -> None:
        if self._handle is None:
            return
        if not self._kernel.AssignProcessToJobObject(self._handle, int(child._handle)):
            error = ctypes.WinError(ctypes.get_last_error())
            child.kill()
            raise error

    def close(self) -> None:
        if self._handle is not None:
            self._kernel.CloseHandle(self._handle)
            self._handle = None


def log_tail(path: Path, lines: int = 25) -> str:
    if not path.is_file():
        return "(no log)"
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def run_worker(command: list[str | Path], *, log: Path, env: dict[str, str] | None = None,
               stdin: Path | None = None, cwd: Path | None = None, time_limit_s: float | None = None) -> None:
    """Run to completion with output in `log`; raise WorkerError on a non-zero exit or past the time limit."""
    log.parent.mkdir(parents=True, exist_ok=True)
    job = KillOnCloseJob()
    try:
        with log.open("wb") as stream, stdin.open("rb") if stdin else nullcontext(subprocess.DEVNULL) as source:
            child = subprocess.Popen(
                [str(part) for part in command], stdout=stream, stderr=subprocess.STDOUT,
                stdin=source, cwd=cwd, env={**os.environ, **(env or {})})
            job.add(child)
            code = child.wait(timeout=time_limit_s)
    except subprocess.TimeoutExpired as exc:
        raise WorkerError(f"{Path(command[0]).name} did not finish in {time_limit_s:.0f} s; log {log}\n{log_tail(log)}") from exc
    finally:
        job.close()
    if code != 0:
        raise WorkerError(f"{Path(command[0]).name} exited with {code}; log {log}\n{log_tail(log)}")
