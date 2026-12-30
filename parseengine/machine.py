"""How much this computer can carry: real cores and free memory."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

MB = 2**20
SPARE = 500 * MB  # left alone, for the results and for other programs


def workers_that_fit(wanted: int, each: int, base: int = 0) -> int:
    """At most `wanted` workers of `each` bytes, after `base` bytes they share. Always at least one.

    Too many are far worse than too few: once memory is full, the machine reads from disk
    instead of parsing, and the same file takes ten times as long.
    """
    free = free_memory()
    return wanted if free is None else max(1, min(wanted, (free - SPARE - base) // each))


def free_memory() -> int | None:
    """Bytes that can be used without pushing anything to disk, or None if unknown."""
    try:
        if sys.platform == "win32":
            s = _Status(length=ctypes.sizeof(_Status))
            return min(s.free, s.free_commit) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
        lines = Path("/proc/meminfo").read_text().splitlines()
        free = next(int(ln.split()[1]) * 1024 for ln in lines if ln.startswith("MemAvailable"))
    except (OSError, AttributeError, StopIteration, ValueError):
        return None
    try:  # a container may allow less than the machine has
        group = Path("/sys/fs/cgroup")
        limit = int((group / "memory.max").read_text())  # "max", so a ValueError, when there is no limit
        stat = dict(ln.split() for ln in (group / "memory.stat").read_text().splitlines())
        used = int((group / "memory.current").read_text()) - int(stat["inactive_file"])
        free = min(free, limit - used)
    except (OSError, ValueError, KeyError):
        pass
    return max(free, 0)


class _Status(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32), ("total", ctypes.c_uint64),
                ("free", ctypes.c_uint64), ("total_commit", ctypes.c_uint64), ("free_commit", ctypes.c_uint64),
                ("total_virtual", ctypes.c_uint64), ("free_virtual", ctypes.c_uint64), ("extended", ctypes.c_uint64)]


def cores() -> int:
    """Real cores, without the extra threads each may offer."""
    count = os.cpu_count() or 4
    try:
        if sys.platform == "win32":
            size = ctypes.c_uint32(0)
            ask = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
            ask(0, None, ctypes.byref(size))
            buf = (ctypes.c_ubyte * size.value)()
            if not ask(0, buf, ctypes.byref(size)):
                return count
            at = found = 0
            while at < size.value:  # one record per core; its length is in the second field
                at += int.from_bytes(bytes(buf[at + 4 : at + 8]), "little")
                found += 1
            return found
        pairs = Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/thread_siblings_list")
        return len({p.read_text() for p in pairs}) or count
    except (OSError, AttributeError):
        return count
