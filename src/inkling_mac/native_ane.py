"""Zero-copy Apple Neural Engine (ANE) runtime bridge built on paoloanzn/ane-native."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import mlx.core as mx
import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "native" / "libinkling_ane.dylib"
_ANE_LIB: Optional[ctypes.CDLL] = None
_ANE_LOAD_TRIED = False


class InklingAneTopology(ctypes.Structure):
    _fields_ = [
        ("available", ctypes.c_int32),
        ("engines", ctypes.c_uint32),
        ("cores", ctypes.c_uint32),
        ("direct_eval", ctypes.c_int32),
        ("architecture", ctypes.c_char * 64),
    ]


class InklingAneLinearSpec(ctypes.Structure):
    _fields_ = [
        ("k_in", ctypes.c_int32),
        ("n_out", ctypes.c_int32),
        ("seq_len", ctypes.c_int32),
        ("w_bf16_ptr", ctypes.c_uint64),
        ("w_bytes", ctypes.c_size_t),
    ]


def get_ane_lib() -> Optional[ctypes.CDLL]:
    global _ANE_LIB, _ANE_LOAD_TRIED
    if os.environ.get("INKLING_NO_ANE", "").strip() in ("1", "true", "yes"):
        return None
    if _ANE_LOAD_TRIED:
        return _ANE_LIB
    _ANE_LOAD_TRIED = True
    if not _LIB_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        lib.inkling_ane_init.argtypes = []
        lib.inkling_ane_init.restype = ctypes.c_int

        lib.inkling_ane_topology.argtypes = [ctypes.POINTER(InklingAneTopology)]
        lib.inkling_ane_topology.restype = ctypes.c_int

        lib.inkling_ane_destroy.argtypes = []
        lib.inkling_ane_destroy.restype = None

        lib.inkling_ane_register_linear.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_size_t,
        ]
        lib.inkling_ane_register_linear.restype = ctypes.c_int

        lib.inkling_ane_register_linears_batch.argtypes = [
            ctypes.POINTER(InklingAneLinearSpec),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.inkling_ane_register_linears_batch.restype = ctypes.c_int

        lib.inkling_ane_release_linear.argtypes = [ctypes.c_int32]
        lib.inkling_ane_release_linear.restype = None

        lib.inkling_ane_linear_bf16.argtypes = [
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_int32,
        ]
        lib.inkling_ane_linear_bf16.restype = ctypes.c_int

        lib.inkling_ane_linear_submit.argtypes = [
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_int32,
        ]
        lib.inkling_ane_linear_submit.restype = ctypes.c_int

        lib.inkling_ane_linear_wait.argtypes = [
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_size_t,
        ]
        lib.inkling_ane_linear_wait.restype = ctypes.c_int

        lib.inkling_ane_linear_gpu_bf16.argtypes = [
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_int32,
        ]
        lib.inkling_ane_linear_gpu_bf16.restype = ctypes.c_int

        if lib.inkling_ane_init() == 0:
            _ANE_LIB = lib
    except Exception:
        _ANE_LIB = None
    return _ANE_LIB


def probe_ane_topology() -> dict[str, object]:
    lib = get_ane_lib()
    if lib is None:
        return {"available": False, "engines": 0, "cores": 0, "direct_eval": False, "architecture": ""}
    topo = InklingAneTopology()
    if lib.inkling_ane_topology(ctypes.byref(topo)) != 0:
        return {"available": False, "engines": 0, "cores": 0, "direct_eval": False, "architecture": ""}
    return {
        "available": bool(topo.available),
        "engines": int(topo.engines),
        "cores": int(topo.cores),
        "direct_eval": bool(topo.direct_eval),
        "architecture": topo.architecture.decode("utf-8", errors="replace"),
    }


def _bf16_ptr_bytes(arr: mx.array) -> tuple[np.ndarray, int, int]:
    view = arr.view(mx.uint16)
    nv = np.asarray(view)
    return nv, int(nv.ctypes.data), int(nv.nbytes)


class AneLinearRunner:
    """Manages compiled ANE FP16 conv1x1 linear sessions for BF16 matrices."""

    def __init__(self) -> None:
        self.lib = get_ane_lib()
        self._handles: list[int] = []
        self._weights_keep: list[tuple[mx.array, np.ndarray]] = []

    @property
    def available(self) -> bool:
        return self.lib is not None

    def register_linear(self, weight_nk_bf16: mx.array, seq_len: int) -> int:
        if self.lib is None:
            raise RuntimeError("ANE runtime unavailable")
        w_c = mx.contiguous(weight_nk_bf16.astype(mx.bfloat16))
        mx.eval(w_c)
        nw, wp, wn = _bf16_ptr_bytes(w_c)
        n_out, k_in = int(w_c.shape[0]), int(w_c.shape[1])
        h = self.lib.inkling_ane_register_linear(k_in, n_out, int(seq_len), wp, wn)
        if h < 0:
            raise RuntimeError(f"inkling_ane_register_linear failed ({h})")
        self._weights_keep.append((w_c, nw))
        self._handles.append(h)
        return h

    def register_batch(self, items: list[tuple[mx.array, int]]) -> list[int]:
        if self.lib is None:
            raise RuntimeError("ANE runtime unavailable")
        if not items:
            return []
        specs_arr = (InklingAneLinearSpec * len(items))()
        kept: list[tuple[mx.array, np.ndarray]] = []
        for idx, (w_nk, seq_len) in enumerate(items):
            w_c = mx.contiguous(w_nk.astype(mx.bfloat16))
            kept.append((w_c, np.empty(0)))
        mx.eval(*[k[0] for k in kept])
        for idx, ((w_c, _), (_, seq_len)) in enumerate(zip(kept, items)):
            nw, wp, wn = _bf16_ptr_bytes(w_c)
            kept[idx] = (w_c, nw)
            specs_arr[idx] = InklingAneLinearSpec(
                k_in=int(w_c.shape[1]),
                n_out=int(w_c.shape[0]),
                seq_len=int(seq_len),
                w_bf16_ptr=wp,
                w_bytes=wn,
            )
        out_handles = (ctypes.c_int32 * len(items))()
        rc = self.lib.inkling_ane_register_linears_batch(specs_arr, len(items), out_handles)
        if rc != 0:
            raise RuntimeError(f"inkling_ane_register_linears_batch failed ({rc})")
        self._weights_keep.extend(kept)
        res = [int(out_handles[i]) for i in range(len(items))]
        for h in res:
            if h >= 0:
                self._handles.append(h)
        return res

    def run(self, handle: int, x_sc_bf16: mx.array, n_out: int, *, use_gpu_pack: bool = False) -> mx.array:
        if self.lib is None:
            raise RuntimeError("ANE runtime unavailable")
        s_len = int(x_sc_bf16.shape[0])
        x_c = mx.contiguous(x_sc_bf16.astype(mx.bfloat16))
        out = mx.zeros((s_len, n_out), dtype=mx.bfloat16)
        mx.eval(x_c, out)
        vx, xp, xn = _bf16_ptr_bytes(x_c)
        vo, op, on = _bf16_ptr_bytes(out)
        fn = self.lib.inkling_ane_linear_gpu_bf16 if use_gpu_pack else self.lib.inkling_ane_linear_bf16
        rc = fn(int(handle), xp, xn, op, on, s_len)
        _ = (vx, vo)
        if rc != 0:
            raise RuntimeError(f"ANE linear eval failed ({rc})")
        return out

    def submit_async(self, handle: int, x_sc_bf16: mx.array) -> tuple[mx.array, np.ndarray]:
        if self.lib is None:
            raise RuntimeError("ANE runtime unavailable")
        s_len = int(x_sc_bf16.shape[0])
        x_c = mx.contiguous(x_sc_bf16.astype(mx.bfloat16))
        mx.eval(x_c)
        vx, xp, xn = _bf16_ptr_bytes(x_c)
        rc = self.lib.inkling_ane_linear_submit(int(handle), xp, xn, s_len)
        if rc != 0:
            raise RuntimeError(f"ANE async submit failed ({rc})")
        return x_c, vx

    def wait_async(
        self,
        handle: int,
        seq_len: int,
        n_out: int,
        resid_sc_bf16: Optional[mx.array] = None,
    ) -> mx.array:
        if self.lib is None:
            raise RuntimeError("ANE runtime unavailable")
        out = mx.zeros((seq_len, n_out), dtype=mx.bfloat16)
        if resid_sc_bf16 is not None:
            r_c = mx.contiguous(resid_sc_bf16.astype(mx.bfloat16))
            mx.eval(out, r_c)
            vr, rp, rn = _bf16_ptr_bytes(r_c)
        else:
            mx.eval(out)
            r_c, vr, rp, rn = None, None, 0, 0
        vo, op, on = _bf16_ptr_bytes(out)
        rc = self.lib.inkling_ane_linear_wait(int(handle), op, on, rp, rn)
        _ = (vo, vr, r_c)
        if rc != 0:
            raise RuntimeError(f"ANE async wait failed ({rc})")
        return out

    def close(self) -> None:
        if self.lib is not None:
            for h in self._handles:
                self.lib.inkling_ane_release_linear(h)
        self._handles.clear()
        self._weights_keep.clear()
