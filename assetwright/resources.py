"""Wait for our turn, then for room on the GPU and in memory, before loading a model.

Other programs, including other AI tools, share this PC. Starting a model without room does not
only fail: it slows the other job to a crawl or crashes it.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from assetwright.process import WorkerError


@dataclass(frozen=True)
class Room:
    """Gigabytes. `memory` is physical RAM: Windows grows the page file by itself, so free commit
    can read near zero while there is plenty of room."""

    vram: float
    memory: float


#: What each stage needs free before it starts.
NEEDS = {
    "image": Room(vram=8.0, memory=6.0),
    "cutout": Room(vram=3.0, memory=4.0),
    "mesh-low": Room(vram=3.0, memory=6.0),
    "mesh-medium": Room(vram=5.0, memory=8.0),
    "mesh-high": Room(vram=7.0, memory=11.0),
    "rig": Room(vram=5.0, memory=5.0),
    "creature": Room(vram=4.5, memory=5.0),
    "video": Room(vram=2.0, memory=3.0),
    "prop": Room(vram=1.5, memory=3.0),
    "sound": Room(vram=6.5, memory=6.0),
}


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                *((name, ctypes.c_ulonglong) for name in (
                    "total_physical", "free_physical", "total_commit", "free_commit",
                    "total_virtual", "free_virtual", "free_extended"))]


def _physical_memory_gb() -> tuple[float, float]:
    status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise WorkerError("Could not measure physical system memory") from ctypes.WinError()
    total = status.total_physical / 2**30
    free = status.free_physical / 2**30
    if not math.isfinite(total) or not math.isfinite(free) or total <= 0 or free < 0 or free > total:
        raise WorkerError("Windows returned invalid physical-memory values")
    return total, free


def free_ram_gb() -> float:
    """Return free physical RAM using only Windows GlobalMemoryStatusEx."""
    return _physical_memory_gb()[1]


def _measure_room() -> tuple[Room, float, float]:
    total_memory, free_memory = _physical_memory_gb()
    try:
        output = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise WorkerError(f"Could not measure GPU memory with nvidia-smi: {exc}") from exc
    values = output.split(",")
    if len(values) != 2:
        raise WorkerError(f"nvidia-smi returned invalid GPU memory values: {output!r}")
    try:
        free_mib, total_mib = (float(value.strip()) for value in values)
    except ValueError as exc:
        raise WorkerError(f"nvidia-smi returned invalid GPU memory values: {output!r}") from exc
    if (not math.isfinite(free_mib) or not math.isfinite(total_mib)
            or free_mib < 0 or total_mib <= 0 or free_mib > total_mib):
        raise WorkerError(f"nvidia-smi returned invalid GPU memory values: {output!r}")
    free_vram = free_mib / 1024
    total_vram = total_mib / 1024
    return Room(vram=free_vram, memory=free_memory), total_vram, total_memory


def free_room() -> Room:
    return _measure_room()[0]


def _validate_room(room: Room) -> None:
    if not isinstance(room, Room):
        raise WorkerError("Resource measurement returned an invalid result")
    values = (room.vram, room.memory)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0 for value in values):
        raise WorkerError("Resource measurement returned invalid free-memory values")


@cache
def _mutex(name: str) -> int:
    ctypes.windll.kernel32.CreateMutexW.restype = ctypes.c_void_p
    handle = ctypes.windll.kernel32.CreateMutexW(None, False, ctypes.c_wchar_p(name))
    if not handle:
        raise ctypes.WinError()
    return handle


def take_turn(say: Callable[[str], None], name: str = "assetwright-stage") -> None:
    """Let one assetwright process at a time use models. The turn ends when the process does.

    Measuring free memory is not enough: a job that has just started has not loaded anything yet,
    so jobs started together would all see an empty GPU.
    """
    timed_out, waiting = 0x102, False
    # Windows serves waiters in order, but each new wait joins the end, so wait long once in line.
    while (state := ctypes.windll.kernel32.WaitForSingleObject(
            ctypes.c_void_p(_mutex(name)), 20_000 if waiting else 500)) == timed_out:
        if not waiting:
            say("waiting for another assetwright job to finish")
            waiting = True
    if state not in (0, 0x80):  # ours, or ours because its last owner died
        raise ctypes.WinError()


def wait_for_room(stage: str, *, turn: Callable[[Callable[[str], None]], None] = take_turn,
                  measure: Callable[[], Room] = free_room,
                  sleep: Callable[[float], None] = time.sleep,
                  say: Callable[[str], None] = lambda text: print(text, flush=True)) -> None:
    """Block until the stage's needs are free. Ctrl+C gives up; nothing has started yet."""
    turn(say)
    need = NEEDS[stage]
    if measure is free_room:
        free, total_vram, total_memory = _measure_room()
        if need.vram > total_vram:
            raise WorkerError(
                f"{stage} needs {need.vram:.1f} GiB of GPU memory, but the GPU has "
                f"{total_vram:.1f} GiB total")
        if need.memory > total_memory:
            raise WorkerError(
                f"{stage} needs {need.memory:.1f} GiB of system memory, but the system has "
                f"{total_memory:.1f} GiB total")
    else:
        free = measure()
    _validate_room(free)
    last = None
    while True:
        short = []
        if free.vram < need.vram:
            short.append(f"GPU memory ({free.vram:.1f} of {need.vram:.1f} GB free)")
        if free.memory < need.memory:
            short.append(f"system memory ({free.memory:.1f} of {need.memory:.1f} GB free)")
        if not short:
            return
        message = f"{stage}: waiting for " + " and ".join(short)
        if message != last:
            say(message)
            last = message
        sleep(10)
        free = measure()
        _validate_room(free)
