"""Full trained MLP verification in a disposable Windows child process."""
import argparse
import ctypes as ct
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from capture_packed import inspect_packed
from projection_bridge import verify_stream_bundle
from q4p16 import DOTS, WEIGHT_BYTES, K, sha
from shadow_bridge import make_callback, probe
from stream_q4p16 import WORKERS, cpu_stream_runner
from windows_stream import HERE, TARGET, gate, package_files, prepare_runtime

GEOMETRY = {'gate_up': (1, 17920, 2048, 280, 1), 'down': (2, 2048, 8960, 32, 5)}


def verify_package():
    manifest = package_files()
    for name in ('dg-win-persist.dll', 'aleph_cpu_shadow.dll'):
        if manifest['files'][name] != sha(HERE / name):
            raise ValueError(f'wrong full-mode package file: {name}')
    return manifest


class PersistentRunner:
    """Exactly one native context per disposable process; one full projection."""
    def __init__(self, rounds, count, root, manifest, receipt):
        self.rounds, self.count = rounds, count
        self.receipt = receipt
        self.calls = 0
        self.handle = None
        self.poisoned = False
        self.bundle = HERE / 'bundles' / f'{TARGET}-stream-{rounds}'
        receipt['artifacts'] = verify_stream_bundle(self.bundle, TARGET, rounds)
        if receipt['artifacts'] != manifest['bundles'][self.bundle.name]:
            raise ValueError('stream graph differs from package')
        original = prepare_runtime(root)
        dll = original.parent / 'dg-win-persist.dll'
        if dll.exists():
            raise ValueError('unexpected persistent DLL')
        shutil.copyfile(HERE / dll.name, dll)
        if sha(dll) != manifest['files'][dll.name]:
            raise ValueError('copied DLL digest mismatch')
        os.environ['HRX_GPU_DRIVER'] = 'amdxdna'
        self.search_dir = os.add_dll_directory(str(dll.parent))
        self.lib = ct.CDLL(str(dll))
        vp, size, i64p = ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_int64)
        self.lib.dg_persist_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_uint, ct.c_uint, i64p]
        self.lib.dg_persist_open.restype = vp
        self.lib.dg_persist_dispatch.argtypes = [vp, vp, size, vp, size, vp, size, i64p, size]
        self.lib.dg_persist_dispatch.restype = ct.c_int
        self.lib.dg_persist_close.argtypes = [vp]
        self.lib.dg_persist_close.restype = ct.c_int

    def open_context(self):
        if self.poisoned:
            raise RuntimeError('persistent context poisoned')
        if self.handle is None:
            elapsed = ct.c_int64()
            self.handle = self.lib.dg_persist_open(
                os.fsencode(self.bundle / 'design.xclbin'), os.fsencode(self.bundle / 'design.insts.bin'),
                self.rounds, self.count, ct.byref(elapsed))
            if not self.handle:
                raise RuntimeError('persistent context open rejected')
            self.receipt['setup_ns'] = elapsed.value

    def __call__(self, w, x):
        if self.poisoned or self.calls >= self.count:
            raise RuntimeError('persistent context unavailable or exhausted')
        slots = WORKERS * self.rounds
        if len(w) != slots*WEIGHT_BYTES or len(x) != K or any(not -128 <= v <= 127 for v in x):
            raise ValueError('wrong persistent packet size or type')
        try:
            self.open_context()
            wb = (ct.c_uint8*len(w)).from_buffer_copy(w)
            xb = (ct.c_int8*K)(*x)
            out = (ct.c_int32*(slots*DOTS))()
            times = (ct.c_int64*4)()
            rc = self.lib.dg_persist_dispatch(self.handle, wb, len(w), xb, K, out, len(out), times, 4)
            if rc or any(v < 0 for v in times) or sum(times[:3]) != times[3]:
                raise RuntimeError('persistent dispatch or timing rejected')
            self.calls += 1
            self.receipt['dispatches'].append(dict(zip(
                ('prepare_ns', 'dispatch_wait_ns', 'readback_ns', 'total_ns'), times, strict=True)))
            return list(out)
        except BaseException:
            self.poisoned = True
            raise

    def close(self):
        if self.handle and not self.poisoned:
            if self.lib.dg_persist_close(self.handle):
                raise RuntimeError('persistent context close rejected')
            self.handle = None
        self.search_dir.close()


def native_test(a, receipt, runner):
    vocab = inspect_packed(a.checkpoint, a.source_sha256)
    lib = ct.CDLL(str(HERE / 'aleph_cpu_shadow.dll'))
    vp, i, f = ct.c_void_p, ct.c_int32, ct.c_float
    pf, pi, pi64 = ct.POINTER(f), ct.POINTER(i), ct.POINTER(ct.c_int64)

    def bind_native(name, args, result=None):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
        return fn

    load = bind_native('aleph_model_load_packed', [ct.c_char_p, ct.c_char_p, i], vp)
    free = bind_native('aleph_model_destroy', [vp])
    pool_create = bind_native('aleph_pool_create', [i, i], vp)
    pool_free = bind_native('aleph_pool_destroy', [vp])
    session_create = bind_native('aleph_session_create', [vp, i, i, pi, i, i, i, i], vp)
    session_free = bind_native('aleph_session_destroy', [vp])
    advance = bind_native('aleph_session_advance', [vp, vp, vp, pi64, i, pf, i, f, i, i, i])
    for name in list(os.environ):
        if name.startswith('DG_NPU_CAPTURE_'):
            del os.environ[name]
    op, rows, cols, rounds, calls = GEOMETRY[a.op]
    t = time.perf_counter_ns()
    model = load(str(a.checkpoint.resolve()).encode('utf-8'), a.source_sha256.lower().encode(), 1)
    if not model:
        raise RuntimeError('native packed checkpoint verification failed')
    receipt['model_load_ns'] = time.perf_counter_ns()-t
    pool = None
    try:
        pool = pool_create(2, 0)
        if not pool:
            raise RuntimeError('pool creation failed')
        schedule = (i*24)(0, *range(1, 11), *range(1, 11), 11, 12, 13)
        arithmetic = 1 if a.isa == 'scalar' else 3
        metadata = {}
        if a.native_host:
            from native_host import make_native_callback
            callback = make_native_callback(runner, HERE / 'dg-native-host.dll', rounds, calls, metadata,
                                            live=a.allow_device_execution)
        else:
            callback = make_callback(runner, HERE / 'dg-q4-host.dll', rounds, metadata, full=True)

        def tokens(candidate=False):
            session = session_create(model, 1, 3, schedule, 24, 0, 0, 0)
            if not session:
                raise RuntimeError('session creation failed')
            result = []
            start = time.perf_counter_ns()
            try:
                for pos, token in enumerate((3, 7, 11)):
                    logits = (f*vocab)()
                    ids = (ct.c_int64*1)(token)

                    def step(ids=ids, logits=logits):
                        advance(pool, model, session, ids, 1, logits, arithmetic, 0, 0, 0, 0)

                    if candidate and pos == 1:
                        _, status = probe(lib, session, (1, 11, 1, op, 0), callback, step, full=True)
                        receipt['projection'] = {**metadata, **status}
                        if status['status_code'] != 2:
                            raise RuntimeError('full projection failed exact commit gate')
                    else:
                        step()
                    result.append(bytes(logits))
                return result, time.perf_counter_ns()-start
            finally:
                session_free(session)

        reference, receipt['cpu_reference_ns'] = tokens()
        candidate, receipt['verified_session_ns'] = tokens(True)
        if (metadata.get('physical'), metadata.get('visit'), metadata.get('position'),
                metadata.get('op'), metadata.get('rows'), metadata.get('cols'), metadata.get('calls')) != (
                    1, 11, 1, op, rows, cols, calls):
            raise ValueError('unexpected native projection identity or submission count')
        if reference != candidate:
            raise RuntimeError('native downstream logits differ')
        receipt['unchanged_logit_bytes'] = sum(map(len, reference))
        receipt['unchanged_tokens'] = 3
        receipt['source_sha256'] = a.source_sha256.lower()
    finally:
        if pool:
            pool_free(pool)
        free(model)


def child(a):
    receipt = {'status': 'started', 'projection_op': a.op, 'requested_isa': a.isa, 'dispatches': [],
               'backend': 'hrx_requested' if a.allow_device_execution else 'cpu_stream',
               'native_host': a.native_host}
    try:
        manifest = verify_package()
        if a.native_host and sha(HERE / 'dg-native-host.dll') != manifest['files']['dg-native-host.dll']:
            raise ValueError('native host DLL digest mismatch')
        rounds, calls = GEOMETRY[a.op][3:]
        if a.allow_device_execution:
            receipt['host'] = gate()
        if a.allow_device_execution:
            if a.runtime_dir is None or not a.runtime_dir.is_dir() or any(a.runtime_dir.iterdir()):
                raise ValueError('fresh parent-owned runtime directory required')
            runner = PersistentRunner(rounds, calls, a.runtime_dir, manifest, receipt)
            native_test(a, receipt, runner)
            if runner.calls != calls:
                raise RuntimeError('persistent call count mismatch')
            runner.close()
        else:
            native_test(a, receipt, cpu_stream_runner(HERE / 'dg-q4-host.dll', rounds))
        receipt['status'] = 'passed'
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        receipt['status'] = 'failed'
        receipt['error'] = f'{type(exc).__name__}: {exc}'
    print(json.dumps(receipt, indent=2))
    return int(receipt['status'] != 'passed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--source-sha256', required=True)
    p.add_argument('--op', choices=GEOMETRY, required=True)
    p.add_argument('--isa', choices=('scalar', 'avx512'), default='scalar')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--allow-local-weights', action='store_true', required=True)
    p.add_argument('--accept-unverified-partition', action='store_true')
    p.add_argument('--native-host', action='store_true')
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--runtime-dir', type=Path, help=argparse.SUPPRESS)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--offline-check', action='store_true')
    modes.add_argument('--allow-device-execution', action='store_true')
    a = p.parse_args()
    if a.allow_device_execution and not a.accept_unverified_partition:
        p.error('explicit partition acknowledgement required')
    if a.child:
        return child(a)
    receipt = {'status': 'started', 'projection_op': a.op, 'device_execution_requested': a.allow_device_execution}
    with a.out.open('x') as f:
        json.dump(receipt, f)
    t = time.perf_counter_ns()
    try:
        # Windows cannot delete mapped DLL files while the child is alive.
        # The parent owns and removes this runtime directory after process exit.
        with tempfile.TemporaryDirectory(prefix='dg-full-') as tmp:
            env = os.environ.copy()
            env['HRX_GPU_DRIVER'] = 'amdxdna'
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                                   '--child', '--runtime-dir', tmp], env=env,
                                  capture_output=True, text=True, timeout=240, check=False)
        receipt['child_returncode'] = proc.returncode
        if proc.stdout.strip():
            receipt['child'] = json.loads(proc.stdout)
        if proc.returncode or receipt.get('child', {}).get('status') != 'passed':
            receipt['status'] = 'failed'
            receipt['error'] = 'child failed or rejected parity; stop'
            receipt['stderr'] = proc.stderr[-2000:]
        else:
            receipt['status'] = 'passed'
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        receipt['status'] = 'failed'
        receipt['error'] = f'{type(exc).__name__}: child execution failed; stop'
    receipt['wall_ns'] = time.perf_counter_ns()-t
    a.out.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))
    return int(receipt['status'] != 'passed')


if __name__ == '__main__':
    sys.exit(main())
