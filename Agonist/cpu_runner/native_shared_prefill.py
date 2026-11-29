"""Single-owner ctypes API for the DG-CERTSTOP-05 native core reuse extension.

The model and worker pool must remain live and immutable while the session
exists. This is not a thread-safe or batched API. A depth change invalidates
the previous answer tail; promote commits the *fed* token history.
"""
from __future__ import annotations

import ctypes
import threading

import numpy as np
import torch

from .native_backend import ISA_MAP, KV_DTYPE_MAP


class NativeSharedPrompt:
    def __init__(self, model, pool, ids, capacity, max_depth=10, *,
                 kv_dtype='fp32', isa='auto', persistent_cap=2 << 30):
        self._ptr = None
        self._thread = threading.get_ident()
        self.model, self.pool = model, pool
        self.model_ptr, self.pool_ptr = model.ptr, pool.ptr
        if not self.model_ptr or not self.pool_ptr:
            raise ValueError('closed model or pool')
        if (
            not isinstance(ids, torch.Tensor)
            or ids.device.type != 'cpu'
            or ids.dtype != torch.long
            or ids.ndim != 2
            or ids.shape[0] != 1
        ):
            raise ValueError('expected CPU int64 tensor [1, prompt_tokens]')
        if type(capacity) is not int or not 1 <= ids.shape[1] <= capacity <= model.cfg.context:
            raise ValueError('invalid capacity')
        if type(max_depth) is not int or not 1 <= max_depth <= 10:
            raise ValueError('invalid maximum depth')
        if type(persistent_cap) is not int or not 1 <= persistent_cap < 1 << 64:
            raise ValueError('invalid persistent cap')
        if model.cfg.num_physical_blocks != 14 or (model.cfg.core_start,model.cfg.core_end)!=(1,11):
            raise ValueError('requires full Aleph geometry')
        if int(ids.min()) < 0 or int(ids.max()) >= model.cfg.vocab:
            raise ValueError('invalid token')
        self.lib = model.lib
        vp, i32, i64, u64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64
        fp, ip, up = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(i64), ctypes.POINTER(u64)
        self.lib.aleph_shared_prompt_create.argtypes = [vp,vp,ip,i32,i32,i32,i32,i32,u64]
        self.lib.aleph_shared_prompt_create.restype = vp
        self.lib.aleph_shared_prompt_open.argtypes = [vp,vp,vp,i32,i32,fp]
        self.lib.aleph_shared_prompt_open.restype = i32
        self.lib.aleph_shared_prompt_advance.argtypes = [vp,vp,vp,i64,fp]
        self.lib.aleph_shared_prompt_advance.restype = i32
        self.lib.aleph_shared_prompt_stats.argtypes = [vp,up]
        self.lib.aleph_shared_prompt_stats.restype = i32
        self.lib.aleph_shared_prompt_destroy.argtypes = [vp]
        self.lib.aleph_shared_prompt_destroy.restype = None
        arr=np.ascontiguousarray(ids.detach().numpy(),dtype=np.int64)
        self._out=np.empty((1,model.cfg.vocab),dtype=np.float32)
        self._ptr=self.lib.aleph_shared_prompt_create(
            self.pool_ptr,self.model_ptr,arr.ctypes.data_as(ip),ids.shape[1],
            capacity,max_depth,KV_DTYPE_MAP[kv_dtype],ISA_MAP[isa],persistent_cap)
        if not self._ptr:
            raise ValueError('native shared prompt rejected configuration or persistent budget')

    def _check(self):
        if (
            self._thread != threading.get_ident()
            or not self._ptr
            or self.model.ptr != self.model_ptr
            or self.pool.ptr != self.pool_ptr
        ):
            raise RuntimeError('wrong owner or closed session/model/pool')

    def _open(self,depth,promote):
        self._check()
        if type(depth) is not int or not 1<=depth<=10:
            raise ValueError('invalid depth')
        rc=self.lib.aleph_shared_prompt_open(
            self.pool_ptr,self.model_ptr,self._ptr,depth,int(promote),
            self._out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc:
            raise ValueError('native depth transition rejected')
        return torch.from_numpy(self._out.copy())

    def open(self,depth):
        """Reopen the original (or most recently committed) prefix at depth."""
        return self._open(depth,False)

    def promote(self,depth):
        """Commit already-fed suffix and extend depth; conditional continuation."""
        return self._open(depth,True)

    def advance(self,ids):
        self._check()
        if (
            not isinstance(ids, torch.Tensor)
            or ids.device.type != 'cpu'
            or ids.dtype != torch.long
            or tuple(ids.shape) != (1, 1)
        ):
            raise ValueError('expected CPU int64 tensor [1,1]')
        token=int(ids.item())
        if not 0 <= token < self.model.cfg.vocab:
            raise ValueError('invalid token')
        rc=self.lib.aleph_shared_prompt_advance(
            self.pool_ptr,self.model_ptr,self._ptr,token,
            self._out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc:
            raise ValueError('native token advance rejected')
        return torch.from_numpy(self._out.copy())

    @property
    def stats(self):
        self._check()
        arr=(ctypes.c_uint64*7)()
        if self.lib.aleph_shared_prompt_stats(self._ptr,arr):
            raise RuntimeError('native stats error')
        names = ('visits', 'prefill_visits', 'decode_visits', 'persistent_bytes',
                 'prefix_tokens', 'fed_tokens', 'depth')
        return dict(zip(names, map(int, arr), strict=True))

    def close(self):
        if getattr(self,'_ptr',None):
            if self._thread != threading.get_ident():
                raise RuntimeError('session must be closed by its owner')
            self.lib.aleph_shared_prompt_destroy(self._ptr)
            self._ptr=None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
