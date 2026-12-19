"""Apply Windows process limits before importing a single-process CPU scorer."""
import ctypes as ct
import json
import os
import runpy
import subprocess
import sys
import time
from ctypes import wintypes as wt
from pathlib import Path

import psutil


def limits():
    size = ct.c_size_t

    class Basic(ct.Structure):
        _fields_ = [("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", wt.DWORD),
                    ("min_ws", size), ("max_ws", size), ("active", wt.DWORD), ("affinity", size),
                    ("priority", wt.DWORD), ("scheduling", wt.DWORD)]

    class Extended(ct.Structure):
        _fields_ = [("basic", Basic), ("io", ct.c_uint64 * 6), ("proc_mem", size),
                    ("job_mem", size), ("peak_proc", size), ("peak_job", size)]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wt.HANDLE
    job = wt.HANDLE(kernel.CreateJobObjectW(None, None))
    proc = wt.HANDLE(-1)
    bound = 8 * 1024**3
    info = Extended()
    info.basic.flags = 0x100 | 0x8  # process commit and active-process limits
    info.basic.active = 1
    info.proc_mem = bound
    for ok in (job, kernel.SetInformationJobObject(job, 9, ct.byref(info), ct.sizeof(info)),
               kernel.AssignProcessToJobObject(job, proc),
               kernel.SetProcessWorkingSetSizeEx(proc, size(1024**2), size(bound), 4)):
        if not ok:
            raise ct.WinError(ct.get_last_error())
    this = psutil.Process()
    this.cpu_affinity(this.cpu_affinity()[:2])
    os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                      RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="-1")
    return job


if __name__ == "__main__":
    if sys.argv[1] == "child":
        handle = limits()
        module = sys.argv[2]
        sys.argv = sys.argv[2:]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
        print("P2RL_PEAK_RSS", psutil.Process().memory_info().peak_wset, flush=True)
    else:
        dest = Path(sys.argv[1])
        timeout = int(sys.argv[2])
        start = time.monotonic()
        with dest.with_suffix(".log").open("x", encoding="utf-8") as log:
            try:
                result = subprocess.run([sys.executable, __file__, "child", *sys.argv[3:]],
                                        stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
                status = result.returncode
            except subprocess.TimeoutExpired:
                status = 124
        dest.write_text(json.dumps({"exit": status, "wall_s": time.monotonic()-start,
                                    "wall_cap_s": timeout, "process_memory_cap_bytes": 8*1024**3,
                                    "logical_cpus": 2})+"\n")
        sys.exit(status)
