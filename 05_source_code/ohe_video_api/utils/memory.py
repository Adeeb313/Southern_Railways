"""Windows-safe process RSS and peak working-set memory measurement utilities."""

from __future__ import annotations

import ctypes
import os
from typing import Dict


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_rss_mb() -> Dict[str, float]:
    """
    Returns current RSS and peak RSS in MB using Windows Psapi.dll (`GetProcessMemoryInfo`),
    with `psutil` fallback on non-Windows or if Win32 call fails.
    """
    if os.name == "nt":
        try:
            psapi = ctypes.WinDLL("Psapi.dll")
            kernel32 = ctypes.WinDLL("Kernel32.dll")
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return {
                    "rss_mb": round(pmc.WorkingSetSize / (1024 * 1024), 2),
                    "peak_rss_mb": round(pmc.PeakWorkingSetSize / (1024 * 1024), 2),
                }
        except Exception:
            pass

    try:
        import psutil

        mi = psutil.Process(os.getpid()).memory_info()
        rss = round(mi.rss / (1024 * 1024), 2)
        peak = round(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024), 2)
        return {"rss_mb": rss, "peak_rss_mb": peak}
    except Exception:
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0}
