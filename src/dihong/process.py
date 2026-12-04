from __future__ import annotations

import os
from typing import Any


def process_memory_sample() -> dict[str, Any]:
    """Return contextual process memory counters without attributing deltas to one run."""
    if os.name != "nt":
        return {"supported": False, "reason": "working-set sampling is implemented for Windows only"}
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(ProcessMemoryCounters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_current_process = kernel32.GetCurrentProcess
    get_current_process.argtypes = []
    get_current_process.restype = wintypes.HANDLE
    get_memory_info = psapi.GetProcessMemoryInfo
    get_memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    get_memory_info.restype = wintypes.BOOL
    process = get_current_process()
    ok = get_memory_info(process, ctypes.byref(counters), counters.cb)
    if not ok:
        return {"supported": False, "reason": f"GetProcessMemoryInfo failed: {ctypes.get_last_error()}"}
    return {
        "supported": True,
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes_lifetime": int(counters.PeakWorkingSetSize),
        "pagefile_bytes": int(counters.PagefileUsage),
        "note": "Whole-process context only; before/after differences are not per-meeting allocations.",
    }
