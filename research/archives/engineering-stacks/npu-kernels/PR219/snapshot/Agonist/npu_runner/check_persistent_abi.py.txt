"""Offline DLL ABI probe. Invalid calls must fail before any HRX initialization."""
import ctypes as ct
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from q4p16 import sha
from windows_full import verify_package
from windows_stream import HERE, prepare_runtime


def child(root):
    manifest = verify_package()
    original = prepare_runtime(root)
    dll = original.parent / 'dg-win-persist.dll'
    shutil.copyfile(HERE / dll.name, dll)
    if sha(dll) != manifest['files'][dll.name]:
        raise ValueError('persistent DLL digest mismatch')
    with os.add_dll_directory(str(dll.parent)):
        lib = ct.CDLL(str(dll))
        vp, size, ip = ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_int64)
        lib.dg_persist_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_uint, ct.c_uint, ip]
        lib.dg_persist_open.restype = vp
        lib.dg_persist_dispatch.argtypes = [vp, vp, size, vp, size, vp, size, ip, size]
        lib.dg_persist_dispatch.restype = ct.c_int
        lib.dg_persist_close.argtypes = [vp]
        lib.dg_persist_close.restype = ct.c_int
        elapsed = ct.c_int64(-1)
        assert lib.dg_persist_open(None, None, 32, 5, ct.byref(elapsed)) is None
        assert lib.dg_persist_open(b'x', b'y', 8, 1, ct.byref(elapsed)) is None
        assert lib.dg_persist_open(b'x', b'y', 32, 6, ct.byref(elapsed)) is None
        assert lib.dg_persist_dispatch(None, None, 0, None, 0, None, 0, None, 0) == -1
        assert lib.dg_persist_close(None) == -1
        assert elapsed.value == -1
    print(json.dumps({'status': 'passed', 'backend': 'offline_abi', 'rejected_calls': 5}))


def main():
    if len(sys.argv) == 2:
        child(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory(prefix='dg-full-abi-') as tmp:
            subprocess.run([sys.executable, __file__, tmp], timeout=30, check=True)


if __name__ == '__main__':
    main()
