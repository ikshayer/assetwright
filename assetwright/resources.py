"""Wait for our turn, then for room on the GPU and in memory, before loading a model.

Other programs, including other AI tools, share this PC. Starting a model without room does not
only fail: it slows the other job to a crawl or crashes it.
"""

from __future__ import annotations

import ctypes
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache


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


def free_room() -> Room:
    status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    vram = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=30).stdout
    return Room(vram=float(vram) / 1024, memory=status.free_physical / 2**30)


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
    last = None
    while True:
        free = measure()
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
