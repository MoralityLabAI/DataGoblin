"""Apply a hard 6 GiB in-process limit before importing numerical libraries."""

import ctypes
import os

LIMIT = 6 * 1024**3


def cap():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name != "nt":
        import resource

        old = resource.getrlimit(resource.RLIMIT_AS)[1]
        hard = LIMIT if old == resource.RLIM_INFINITY else min(old, LIMIT)
        resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
        return "RLIMIT_AS"
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_longlong),
            ("job_time", ctypes.c_longlong),
            ("flags", w.DWORD),
            ("min_ws", ctypes.c_size_t),
            ("max_ws", ctypes.c_size_t),
            ("active", w.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority", w.DWORD),
            ("scheduling", w.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("basic", Basic),
            ("io", ctypes.c_ulonglong * 6),
            ("process_limit", ctypes.c_size_t),
            ("job_limit", ctypes.c_size_t),
            ("peak_process", ctypes.c_size_t),
            ("peak_job", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = w.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    info = Extended()
    info.basic.flags = 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
    info.job_limit = LIMIT
    if not job or not kernel.SetInformationJobObject(w.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.AssignProcessToJobObject(w.HANDLE(job), w.HANDLE(-1)):
        raise ctypes.WinError(ctypes.get_last_error())
    # Keep handle open for the entire lifetime of this worker.
    return "Windows job commit limit"
