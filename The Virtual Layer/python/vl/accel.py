r"""Zero-Copy Buffer-Protocol & Raw-Pointer C-ABI Bridge to `vl-core` (`vl.accel`).

Architectural Law (from Stage 1 R2 Exp 4B):
Native kernels MUST accept contiguous memory pointers (`ndarray.ctypes.data` or `ctypes.from_buffer(memoryview)`)
and NEVER flatten or unpack Python `list[list[float]]` element-by-element across `ctypes`.

Automatically falls back to deterministic pure-Python / NumPy implementations when `vl-core` CDLL
is unavailable on a host platform.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
import ctypes
import hashlib
import math
from pathlib import Path
import struct
import sys
from typing import Any

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def _find_vl_core_cdll() -> ctypes.CDLL | None:
    if sys.platform == "win32":
        names = ("vl_core.dll",)
    elif sys.platform == "darwin":
        names = ("libvl_core.dylib",)
    else:
        names = ("libvl_core.so",)

    if sys.platform == "win32":
        search_dirs = (
            _WORKSPACE_ROOT / "target" / "release",
            _WORKSPACE_ROOT / "target" / "debug",
            Path(__file__).resolve().parent,
        )
    else:
        search_dirs = (
            _WORKSPACE_ROOT / "target" / "linux" / "release",
            _WORKSPACE_ROOT / "target" / "release",
            _WORKSPACE_ROOT / "target" / "linux" / "debug",
            _WORKSPACE_ROOT / "target" / "debug",
            Path(__file__).resolve().parent,
        )
    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                try:
                    return ctypes.CDLL(str(cand))
                except OSError:
                    continue
    return None


class NativeCoreBridge:
    """Zero-copy raw-pointer wrapper around `vl-core` with verified pure-Python/NumPy fallbacks."""

    def __init__(self) -> None:
        self._lib = _find_vl_core_cdll()
        if self._lib is not None:
            self._bind_signatures(self._lib)

    @property
    def is_native_loaded(self) -> bool:
        return self._lib is not None

    @staticmethod
    def _bind_signatures(lib: ctypes.CDLL) -> None:
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_f64_p = ctypes.POINTER(ctypes.c_double)

        lib.vl_sha256.argtypes = [c_u8_p, ctypes.c_size_t, c_u8_p]
        lib.vl_sha256.restype = ctypes.c_int32

        lib.vl_domain_sha256.argtypes = [c_u8_p, ctypes.c_size_t, c_u8_p, ctypes.c_size_t, c_u8_p]
        lib.vl_domain_sha256.restype = ctypes.c_int32

        lib.vl_k3_eval.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8]
        lib.vl_k3_eval.restype = ctypes.c_uint8

        lib.vl_k3_guard_interval_f64.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
        lib.vl_k3_guard_interval_f64.restype = ctypes.c_uint8

        lib.vl_lcg_jump_u64.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64
        ]
        lib.vl_lcg_jump_u64.restype = ctypes.c_uint64

        lib.vl_lcg_jump_dual_u64.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, c_u64_p
        ]
        lib.vl_lcg_jump_dual_u64.restype = ctypes.c_int32

        lib.vl_reversible_shear_jump_u32.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64, c_u32_p
        ]
        lib.vl_reversible_shear_jump_u32.restype = ctypes.c_int32

        lib.vl_gf2_transpose_u64.argtypes = [c_u64_p, ctypes.c_size_t, c_u64_p]
        lib.vl_gf2_transpose_u64.restype = ctypes.c_int32

        lib.vl_gf2_affine_steps_u64.argtypes = [
            c_u64_p, c_u64_p, c_u64_p, ctypes.c_size_t, ctypes.c_uint64, c_u64_p
        ]
        lib.vl_gf2_affine_steps_u64.restype = ctypes.c_int32

        lib.vl_gf2_affine_pow_u64.argtypes = [
            c_u64_p, c_u64_p, c_u64_p, ctypes.c_size_t, ctypes.c_uint64, c_u64_p
        ]
        lib.vl_gf2_affine_pow_u64.restype = ctypes.c_int32

        lib.vl_gf2_operator_pow_u64.argtypes = [
            c_u64_p, c_u64_p, ctypes.c_size_t, ctypes.c_uint64, c_u64_p, c_u64_p
        ]
        lib.vl_gf2_operator_pow_u64.restype = ctypes.c_int32

        lib.vl_gf2_byte_program_exec.argtypes = [
            c_u32_p, ctypes.c_size_t, c_u8_p, ctypes.c_size_t, ctypes.c_uint64, c_u8_p
        ]
        lib.vl_gf2_byte_program_exec.restype = ctypes.c_int32

        lib.vl_rms_norm_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p
        ]
        lib.vl_rms_norm_f32.restype = ctypes.c_int32

        lib.vl_centered_rms_norm_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int32, ctypes.c_void_p
        ]
        lib.vl_centered_rms_norm_f32.restype = ctypes.c_int32

        lib.vl_bilinear_periodic_matvec_f64.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            c_f64_p, ctypes.c_size_t, ctypes.c_size_t, c_f64_p, c_f64_p,
        ]
        lib.vl_bilinear_periodic_matvec_f64.restype = ctypes.c_int32

        lib.vl_dequant_f8_e4m3_ue8m0_block_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            c_u8_p, c_u8_p, ctypes.c_size_t, c_f32_p,
        ]
        lib.vl_dequant_f8_e4m3_ue8m0_block_f32.restype = ctypes.c_int32

        lib.vl_sinkhorn_birkhoff_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ]
        lib.vl_sinkhorn_birkhoff_f32.restype = ctypes.c_int32

        lib.vl_online_flash_merge_f64.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t,
            c_f64_p, c_f64_p, c_f64_p,
            c_f64_p, c_f64_p, c_f64_p,
        ]
        lib.vl_online_flash_merge_f64.restype = ctypes.c_int32

        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        if hasattr(lib, "vl_rule90_navigate_u8"):
            lib.vl_rule90_navigate_u8.argtypes = [c_u8_p, ctypes.c_size_t, ctypes.c_uint64, c_u8_p]
            lib.vl_rule90_navigate_u8.restype = ctypes.c_int32
        if hasattr(lib, "vl_rho_atlas_build_i32"):
            lib.vl_rho_atlas_build_i32.argtypes = [
                c_i32_p, ctypes.c_size_t, c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p
            ]
            lib.vl_rho_atlas_build_i32.restype = ctypes.c_int32
        if hasattr(lib, "vl_capsule_step_binary"):
            lib.vl_capsule_step_binary.argtypes = [
                c_u8_p,
                ctypes.c_size_t,
                ctypes.c_int64,
                c_u8_p,
                ctypes.c_size_t,
                c_u8_p,
            ]
            lib.vl_capsule_step_binary.restype = ctypes.c_int32
        if hasattr(lib, "vl_stream_vision_scan"):
            c_sz_p = ctypes.POINTER(ctypes.c_size_t)
            lib.vl_stream_vision_scan.argtypes = [
                c_u8_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                c_f64_p,
                c_f64_p,
                c_f64_p,
                c_u64_p,
                c_u8_p,
                c_u8_p,
                c_u8_p,
                c_f64_p,
                c_f64_p,
                c_u8_p,
                ctypes.c_size_t,
                c_sz_p,
            ]
            lib.vl_stream_vision_scan.restype = ctypes.c_int32
        if hasattr(lib, "vl_active_observer_batch_f64"):
            lib.vl_active_observer_batch_f64.argtypes = [
                c_f64_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                c_f64_p,
                c_f64_p,
                c_f64_p,
                c_u64_p,
                c_u8_p,
                c_f64_p,
                c_f64_p,
            ]
            lib.vl_active_observer_batch_f64.restype = ctypes.c_int32

    def lcg_jump_u64(self, a: int, c: int, modulus: int, x0: int, steps: int) -> int:
        if modulus < 2:
            raise ValueError("modulus must be >= 2.")
        if steps < 0:
            raise ValueError("steps must be >= 0.")
        if self._lib is not None and modulus < (1 << 64) and steps < (1 << 64):
            out = ctypes.c_uint64(0)
            rc = self._lib.vl_lcg_jump_dual_u64(
                a % modulus, c % modulus, modulus, x0 % modulus, steps, ctypes.byref(out)
            )
            if rc != 0:
                raise RuntimeError(f"vl_lcg_jump_dual_u64 failed with status {rc}.")
            return int(out.value)
        # Pure-Python arbitrary-precision dual-derivation fallback
        acc_a, acc_b = 1, 0
        cur_a, cur_b = a % modulus, c % modulus
        n = steps
        while n > 0:
            if n & 1:
                acc_a = (cur_a * acc_a) % modulus
                acc_b = (cur_a * acc_b + cur_b) % modulus
            cur_b = (cur_a * cur_b + cur_b) % modulus
            cur_a = (cur_a * cur_a) % modulus
            n >>= 1
        return (acc_a * (x0 % modulus) + acc_b) % modulus

    def reversible_shear_jump_u32(self, x: int, k: int, steps: int) -> int:
        if not (0 <= x < (1 << 32)) or not (0 <= k < (1 << 32)):
            raise ValueError("x and k must be unsigned 32-bit words.")
        if (k & 0xFFFF) != 0:
            raise ValueError("Reversible shear requires 65536 | k (low 16 bits zero).")
        if self._lib is not None and -(1 << 63) <= steps < (1 << 63):
            out = ctypes.c_uint32(0)
            rc = self._lib.vl_reversible_shear_jump_u32(x, k, steps, ctypes.byref(out))
            if rc != 0:
                raise ValueError(f"vl_reversible_shear_jump_u32 refused with code {rc}.")
            return int(out.value)
        low = x & 0xFFFF
        cube = (low * low * low) & 0xFFFF_FFFF
        total_k = (k * (steps % (1 << 32))) & 0xFFFF_FFFF
        return (x + ((total_k * cube) & 0xFFFF_FFFF)) & 0xFFFF_FFFF

    def rms_norm_f32(self, x: Any, weight: Any, eps: float = 1e-6, out: Any | None = None) -> Any:
        """Zero-copy contiguous FP32 RMSNorm supporting `numpy.ndarray`, `array('f')`, or buffer views."""
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError("eps must be finite and >= 0.")
        # Fast path 1: NumPy contiguous float32 ndarray (ZERO COPY!)
        if hasattr(x, "__array_interface__") and hasattr(x, "ctypes"):
            import numpy as np
            if not (isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags["C_CONTIGUOUS"]):
                x_arr = np.ascontiguousarray(x, dtype=np.float32)
            else:
                x_arr = x
            if x_arr.ndim < 1 or int(x_arr.shape[-1]) == 0:
                raise ValueError("rms_norm_f32 expects >=1D non-empty float32 array.")
            cols = int(x_arr.shape[-1])
            rows = int(x_arr.size // cols)
            if not (isinstance(weight, np.ndarray) and weight.dtype == np.float32 and weight.flags["C_CONTIGUOUS"]):
                w_arr = np.ascontiguousarray(weight, dtype=np.float32)
            else:
                w_arr = weight
            if w_arr.ndim != 1 or int(w_arr.shape[0]) != cols:
                raise ValueError("weight must be 1D float32 array matching cols.")
            if out is None:
                out_arr = np.empty_like(x_arr)
            else:
                if not (isinstance(out, np.ndarray) and out.dtype == np.float32 and out.flags["C_CONTIGUOUS"] and out.shape == x_arr.shape):
                    raise ValueError("out must be C-contiguous float32 ndarray matching x shape.")
                if np.shares_memory(out, x_arr) or np.shares_memory(out, w_arr):
                    raise ValueError("out must not alias x or weight in rms_norm_f32.")
                out_arr = out
            if self._lib is not None:
                rc = self._lib.vl_rms_norm_f32(
                    rows,
                    cols,
                    x_arr.ctypes.data,
                    w_arr.ctypes.data,
                    eps,
                    out_arr.ctypes.data,
                )
                if rc != 0:
                    raise ValueError(f"vl_rms_norm_f32 rejected non-finite/invalid buffer (rc={rc}).")
                return out_arr
            # NumPy fallback
            if not np.isfinite(x_arr).all() or not np.isfinite(w_arr).all():
                raise ValueError("Non-finite float in rms_norm_f32.")
            x64 = x_arr.astype(np.float64)
            denom = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
            safe_denom = np.where(denom > 0.0, denom, 1.0)
            scale = np.where(denom > 0.0, 1.0 / safe_denom, 0.0)
            prod = x64 * scale * w_arr.astype(np.float64)
            f32_max = float(np.finfo(np.float32).max)
            if not np.isfinite(prod).all() or float(np.max(np.abs(prod), initial=0.0)) > f32_max:
                raise ValueError("Output overflow in rms_norm_f32.")
            out_arr[...] = prod.astype(np.float32)
            return out_arr

        # Fast path 2: Python stdlib `array('f')` / `memoryview` buffer protocol
        x_buf = x if isinstance(x, array) and x.typecode == "f" else array("f", x)
        w_buf = weight if isinstance(weight, array) and weight.typecode == "f" else array("f", weight)
        cols = len(w_buf)
        if cols == 0 or len(x_buf) % cols != 0:
            raise ValueError("Invalid buffer dimensions for rms_norm_f32.")
        rows = len(x_buf) // cols
        if out is None:
            out_buf = array("f", [0.0]) * len(x_buf)
        else:
            if not (isinstance(out, array) and out.typecode == "f" and len(out) == len(x_buf)):
                raise ValueError("out must be array('f') matching len(x) in rms_norm_f32.")
            if out is x_buf or out is w_buf:
                raise ValueError("out must not alias x or weight in rms_norm_f32.")
            out_buf = out
        if self._lib is not None:
            x_ptr = (
                ctypes.addressof((ctypes.c_float * len(x_buf)).from_buffer(x_buf))
                if len(x_buf) > 0
                else 0
            )
            w_ptr = ctypes.addressof((ctypes.c_float * len(w_buf)).from_buffer(w_buf))
            o_ptr = (
                ctypes.addressof((ctypes.c_float * len(out_buf)).from_buffer(out_buf))
                if len(out_buf) > 0
                else 0
            )
            rc = self._lib.vl_rms_norm_f32(rows, cols, x_ptr, w_ptr, eps, o_ptr)
            if rc != 0:
                raise ValueError(f"vl_rms_norm_f32 rejected buffer (rc={rc}).")
            return out_buf

        if any(not math.isfinite(v) for v in w_buf):
            raise ValueError("Non-finite float in rms_norm_f32.")
        f32_max = 3.4028234663852886e38
        for r in range(rows):
            row = x_buf[r * cols:(r + 1) * cols]
            if any(not math.isfinite(v) for v in row):
                raise ValueError("Non-finite float in rms_norm_f32.")
            mean_sq = math.fsum(float(v) * float(v) for v in row) / cols
            denom = math.sqrt(mean_sq + float(eps))
            sc = (1.0 / denom) if denom > 0.0 else 0.0
            for c in range(cols):
                y = float(row[c]) * sc * float(w_buf[c])
                if not math.isfinite(y) or abs(y) > f32_max:
                    raise ValueError("Output overflow in rms_norm_f32.")
                out_buf[r * cols + c] = y
        return out_buf

    def centered_rms_norm_f32(self, x: Any, weight: Any, eps: float = 1e-6, unit_offset: bool = True) -> Any:
        """Zero-copy contiguous centered RMSNorm (`(x - mean(x)) * rsqrt(var + eps) * (offset + w)`)."""
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError("eps must be finite and >= 0.")
        import numpy as np
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        w_arr = np.ascontiguousarray(weight, dtype=np.float32)
        if x_arr.ndim < 1 or int(x_arr.shape[-1]) == 0:
            raise ValueError("centered_rms_norm_f32 expects >=1D non-empty float32 array.")
        cols = int(x_arr.shape[-1])
        rows = int(x_arr.size // cols)
        if w_arr.ndim != 1 or int(w_arr.shape[0]) != cols:
            raise ValueError("weight must be 1D float32 array matching cols.")
        out_arr = np.empty_like(x_arr)
        if self._lib is not None:
            rc = self._lib.vl_centered_rms_norm_f32(
                rows,
                cols,
                x_arr.ctypes.data,
                w_arr.ctypes.data,
                eps,
                1 if unit_offset else 0,
                out_arr.ctypes.data,
            )
            if rc != 0:
                raise ValueError(f"vl_centered_rms_norm_f32 failed with status {rc}.")
            return out_arr
        if not np.isfinite(x_arr).all() or not np.isfinite(w_arr).all():
            raise ValueError("Non-finite float in centered_rms_norm_f32.")
        x64 = x_arr.astype(np.float64)
        centered = x64 - np.mean(x64, axis=-1, keepdims=True)
        denom = np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + float(eps))
        safe_denom = np.where(denom > 0.0, denom, 1.0)
        scale = np.where(denom > 0.0, 1.0 / safe_denom, 0.0)
        off = 1.0 if unit_offset else 0.0
        prod = centered * scale * (off + w_arr.astype(np.float64))
        f32_max = float(np.finfo(np.float32).max)
        if not np.isfinite(prod).all() or float(np.max(np.abs(prod), initial=0.0)) > f32_max:
            raise ValueError("Output overflow in centered_rms_norm_f32.")
        return prod.astype(np.float32)

    def gf2_operator_pow_u64(
        self, a_cols: Sequence[int] | array, b_words: Sequence[int] | array, n_words: int, steps: int
    ) -> tuple[array, array]:
        """Compute `(A^{(steps)}, b^{(steps)})` over `F_2^{64 * n_words}` via Four-Russians squaring."""
        if not (1 <= n_words <= 16) or steps < 0:
            raise ValueError("Require 1 <= n_words <= 16 and steps >= 0.")
        w = 64 * n_words
        mat_len = w * n_words
        a_buf = a_cols if isinstance(a_cols, array) and a_cols.typecode == "Q" else array("Q", a_cols)
        b_buf = b_words if isinstance(b_words, array) and b_words.typecode == "Q" else array("Q", b_words)
        if len(a_buf) != mat_len or len(b_buf) != n_words:
            raise ValueError("Invalid GF(2) operator buffer lengths.")
        out_a = array("Q", [0]) * mat_len
        out_b = array("Q", [0]) * n_words
        if self._lib is not None and steps < (1 << 64):
            c_u64_p = ctypes.POINTER(ctypes.c_uint64)
            rc = self._lib.vl_gf2_operator_pow_u64(
                ctypes.cast(ctypes.addressof((ctypes.c_uint64 * mat_len).from_buffer(a_buf)), c_u64_p),
                ctypes.cast(ctypes.addressof((ctypes.c_uint64 * n_words).from_buffer(b_buf)), c_u64_p),
                n_words,
                steps,
                ctypes.cast(ctypes.addressof((ctypes.c_uint64 * mat_len).from_buffer(out_a)), c_u64_p),
                ctypes.cast(ctypes.addressof((ctypes.c_uint64 * n_words).from_buffer(out_b)), c_u64_p),
            )
            if rc != 0:
                raise RuntimeError(f"vl_gf2_operator_pow_u64 failed with status {rc}.")
            return out_a, out_b

        # Pure-Python 8-bit Four-Russians fallback over arbitrary-precision Python `int` bitsets
        mask64 = (1 << 64) - 1
        cols_init = [
            sum(int(a_buf[j * n_words + u]) << (64 * u) for u in range(n_words))
            for j in range(w)
        ]
        off_init = sum(int(b_buf[u]) << (64 * u) for u in range(n_words))

        if steps == 0:
            for j in range(w):
                out_a[j * n_words + (j >> 6)] = 1 << (j & 63)
            return out_a, out_b
        if steps == 1:
            return array("Q", a_buf), array("Q", b_buf)

        def _compose_int(c2: list[int], o2: int, c1: list[int], o1: int) -> tuple[list[int], int]:
            oc = [0] * w
            oo = o2
            for g in range(w >> 3):
                sh = g << 3
                base = g << 3
                lut = [0] * 256
                for bit in range(8):
                    st = 1 << bit
                    cv = c2[base + bit]
                    for pr in range(st):
                        lut[st + pr] = lut[pr] ^ cv
                for k in range(w):
                    idx = (c1[k] >> sh) & 0xFF
                    if idx:
                        oc[k] ^= lut[idx]
                b_idx = (o1 >> sh) & 0xFF
                if b_idx:
                    oo ^= lut[b_idx]
            return oc, oo

        acc_c = list(cols_init)
        acc_o = off_init
        top_bit = steps.bit_length() - 1
        for bit in range(top_bit - 1, -1, -1):
            acc_c, acc_o = _compose_int(acc_c, acc_o, acc_c, acc_o)
            if (steps >> bit) & 1:
                acc_c, acc_o = _compose_int(cols_init, off_init, acc_c, acc_o)

        for j in range(w):
            cj = acc_c[j]
            base_off = j * n_words
            for u in range(n_words):
                out_a[base_off + u] = (cj >> (64 * u)) & mask64
        for u in range(n_words):
            out_b[u] = (acc_o >> (64 * u)) & mask64
        return out_a, out_b

    def gf2_affine_pow_u64(
        self, a_cols: Sequence[int] | array, b_words: Sequence[int] | array, x0_words: Sequence[int] | array, n_words: int, steps: int
    ) -> array:
        """Advance `x0` by `steps` transitions under `(A, b)` over `F_2^{64 * n_words}`."""
        if not (1 <= n_words <= 16) or steps < 0:
            raise ValueError("Require 1 <= n_words <= 16 and steps >= 0.")
        w = 64 * n_words
        mat_len = w * n_words
        a_buf = a_cols if isinstance(a_cols, array) and a_cols.typecode == "Q" else array("Q", a_cols)
        b_buf = b_words if isinstance(b_words, array) and b_words.typecode == "Q" else array("Q", b_words)
        x_buf = x0_words if isinstance(x0_words, array) and x0_words.typecode == "Q" else array("Q", x0_words)
        if len(a_buf) != mat_len or len(b_buf) != n_words or len(x_buf) != n_words:
            raise ValueError("Invalid GF(2) affine buffer lengths.")
        out = array("Q", [0]) * n_words
        if self._lib is not None and steps < (1 << 64):
            c_u64_p = ctypes.POINTER(ctypes.c_uint64)
            rc = self._lib.vl_gf2_affine_pow_u64(
                ctypes.cast(ctypes.addressof((ctypes.c_uint64 * mat_len).from_buffer(a_buf)), c_u64_p),
                ctypes.cast(ctypes.addressof((ctypes.c_uint64 * n_words).from_buffer(b_buf)), c_u64_p),
                ctypes.cast(ctypes.addressof((ctypes.c_uint64 * n_words).from_buffer(x_buf)), c_u64_p),
                n_words,
                steps,
                ctypes.cast(ctypes.addressof((ctypes.c_uint64 * n_words).from_buffer(out)), c_u64_p),
            )
            if rc != 0:
                raise RuntimeError(f"vl_gf2_affine_pow_u64 failed with status {rc}.")
            return out

        mask64 = (1 << 64) - 1
        state_int = sum(int(x_buf[u]) << (64 * u) for u in range(n_words))
        if steps == 0:
            return array("Q", x_buf)

        cur_c = [
            sum(int(a_buf[j * n_words + u]) << (64 * u) for u in range(n_words))
            for j in range(w)
        ]
        cur_o = sum(int(b_buf[u]) << (64 * u) for u in range(n_words))

        def _apply_int(cols: list[int], off: int, vec: int) -> int:
            res = off
            bits = vec
            while bits:
                lsb = bits & -bits
                res ^= cols[lsb.bit_length() - 1]
                bits ^= lsb
            return res

        def _square_int(cols: list[int], off: int) -> tuple[list[int], int]:
            oc = [0] * w
            oo = off
            for g in range(w >> 3):
                sh = g << 3
                base = g << 3
                lut = [0] * 256
                for bit in range(8):
                    st = 1 << bit
                    cv = cols[base + bit]
                    for pr in range(st):
                        lut[st + pr] = lut[pr] ^ cv
                for k in range(w):
                    idx = (cols[k] >> sh) & 0xFF
                    if idx:
                        oc[k] ^= lut[idx]
                b_idx = (off >> sh) & 0xFF
                if b_idx:
                    oo ^= lut[b_idx]
            return oc, oo

        n = steps
        while n > 0:
            if n & 1:
                state_int = _apply_int(cur_c, cur_o, state_int)
            n >>= 1
            if n > 0:
                cur_c, cur_o = _square_int(cur_c, cur_o)

        for u in range(n_words):
            out[u] = (state_int >> (64 * u)) & mask64
        return out

    def gf2_byte_program_exec(self, packed_ops: Sequence[int] | array, initial: bytes, cycles: int) -> bytes:
        """Execute packed `ByteOp` u32 words natively in `vl-core` (`O(cycles * len(ops))`) when CDLL is loaded."""
        if cycles < 0 or not (1 <= len(initial) <= 128):
            raise ValueError("Invalid byte-program state or cycles.")
        ops_arr = packed_ops if isinstance(packed_ops, array) and packed_ops.typecode == "I" else array("I", packed_ops)
        if self._lib is not None and cycles < (1 << 64):
            c_u32_p = ctypes.POINTER(ctypes.c_uint32)
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            in_buf = (ctypes.c_uint8 * len(initial)).from_buffer_copy(initial)
            out_buf = (ctypes.c_uint8 * len(initial))()
            ops_ptr = (
                ctypes.cast(ctypes.addressof((ctypes.c_uint32 * len(ops_arr)).from_buffer(ops_arr)), c_u32_p)
                if len(ops_arr) > 0
                else ctypes.cast(0, c_u32_p)
            )
            rc = self._lib.vl_gf2_byte_program_exec(
                ops_ptr,
                len(ops_arr),
                ctypes.cast(in_buf, c_u8_p),
                len(initial),
                cycles,
                ctypes.cast(out_buf, c_u8_p),
            )
            if rc != 0:
                raise ValueError(f"vl_gf2_byte_program_exec failed with status {rc}.")
            return bytes(out_buf)
        raise RuntimeError("Native vl-core CDLL not loaded for symmetric Rust byte-program execution.")

    def dequant_f8_e4m3_ue8m0_f32(
        self, weights_u8: Any, scales_u8: Any, block_r: int, block_c: int
    ) -> Any:
        """Zero-copy OCP `F8_E4M3` + `UE8M0` block-scaled dequantization."""
        import numpy as np
        w_arr = np.ascontiguousarray(weights_u8, dtype=np.uint8)
        s_arr = np.ascontiguousarray(scales_u8, dtype=np.uint8)
        if w_arr.ndim != 2 or s_arr.ndim != 2 or block_r <= 0 or block_c <= 0:
            raise ValueError("Invalid shapes or block dimensions for dequant_f8_e4m3_ue8m0_f32.")
        rows, cols = int(w_arr.shape[0]), int(w_arr.shape[1])
        req_sr = (rows + block_r - 1) // block_r
        req_sc = (cols + block_c - 1) // block_c
        if int(s_arr.shape[0]) != req_sr or int(s_arr.shape[1]) != req_sc:
            raise ValueError("scales_u8 shape mismatch with block_r/block_c.")
        scale_cols = int(s_arr.shape[1])
        out_arr = np.empty((rows, cols), dtype=np.float32)
        if self._lib is not None:
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            c_f32_p = ctypes.POINTER(ctypes.c_float)
            rc = self._lib.vl_dequant_f8_e4m3_ue8m0_block_f32(
                rows, cols, block_r, block_c,
                ctypes.cast(w_arr.ctypes.data, c_u8_p),
                ctypes.cast(s_arr.ctypes.data, c_u8_p),
                scale_cols,
                ctypes.cast(out_arr.ctypes.data, c_f32_p),
            )
            if rc != 0:
                raise ValueError(f"vl_dequant_f8_e4m3_ue8m0_block_f32 rejected input (rc={rc}).")
            return out_arr

        # Pure-Python fallback
        f32_max = float(np.finfo(np.float32).max)
        for r in range(rows):
            for c in range(cols):
                b = int(w_arr[r, c])
                if (b & 0x7F) == 0x7F:
                    raise ValueError("NaN byte 0x7F/0xFF in F8_E4M3.")
                sb = int(s_arr[r // block_r, c // block_c])
                if sb == 255:
                    raise ValueError("NaN scale 0xFF in UE8M0.")
                sign = -1.0 if (b & 0x80) else 1.0
                exp = (b >> 3) & 0x0F
                man = float(b & 0x07)
                val_e4m3 = sign * man * (2.0 ** -9) if exp == 0 else sign * (1.0 + man * 0.125) * (2.0 ** (exp - 7))
                scale = 2.0 ** (sb - 127)
                prod = val_e4m3 * scale
                if not math.isfinite(prod) or abs(prod) > f32_max:
                    raise ValueError("Dequantized F8_E4M3 * UE8M0 value overflows float32.")
                out_arr[r, c] = np.float32(prod)
        return out_arr

    def sinkhorn_birkhoff_f32(
        self, mixes: Any, scale: Any, base: Any, hc: int, sinkhorn_iters: int = 8, eps: float = 1e-6
    ) -> tuple[Any, Any, Any]:
        """Zero-copy Manifold-Constrained Hyper-Connections (`mHC`) Birkhoff Sinkhorn-Knopp projection."""
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError("eps must be finite and >= 0.")
        import numpy as np
        m_arr = np.ascontiguousarray(mixes, dtype=np.float32)
        s_arr = np.ascontiguousarray(scale, dtype=np.float32)
        b_arr = np.ascontiguousarray(base, dtype=np.float32)
        mix_hc = (2 + hc) * hc
        if hc <= 0 or sinkhorn_iters <= 0 or m_arr.ndim != 2 or int(m_arr.shape[1]) != mix_hc:
            raise ValueError("Invalid mixes shape or hc for sinkhorn_birkhoff_f32.")
        if s_arr.ndim != 1 or int(s_arr.shape[0]) != 3 or b_arr.ndim != 1 or int(b_arr.shape[0]) != mix_hc:
            raise ValueError("Invalid scale or base vector length for sinkhorn_birkhoff_f32.")
        n_tokens = int(m_arr.shape[0])
        pre_out = np.empty((n_tokens, hc), dtype=np.float32)
        post_out = np.empty((n_tokens, hc), dtype=np.float32)
        comb_out = np.empty((n_tokens, hc, hc), dtype=np.float32)
        if self._lib is not None:
            c_f32_p = ctypes.POINTER(ctypes.c_float)
            rc = self._lib.vl_sinkhorn_birkhoff_f32(
                n_tokens, hc, sinkhorn_iters, eps,
                ctypes.cast(m_arr.ctypes.data, c_f32_p) if n_tokens > 0 else ctypes.cast(0, c_f32_p),
                ctypes.cast(s_arr.ctypes.data, c_f32_p),
                ctypes.cast(b_arr.ctypes.data, c_f32_p),
                ctypes.cast(pre_out.ctypes.data, c_f32_p) if n_tokens > 0 else ctypes.cast(0, c_f32_p),
                ctypes.cast(post_out.ctypes.data, c_f32_p) if n_tokens > 0 else ctypes.cast(0, c_f32_p),
                ctypes.cast(comb_out.ctypes.data, c_f32_p) if n_tokens > 0 else ctypes.cast(0, c_f32_p),
            )
            if rc != 0:
                raise ValueError(f"vl_sinkhorn_birkhoff_f32 failed (rc={rc}).")
            return pre_out, post_out, comb_out

        # Fallback (branch-free overflow-safe sigmoid + strict finiteness parity with vl-core)
        if not np.isfinite(s_arr).all() or not np.isfinite(b_arr).all() or not np.isfinite(m_arr).all():
            raise ValueError("Non-finite float in sinkhorn_birkhoff_f32.")
        f32_max = float(np.finfo(np.float32).max)
        if float(eps) > f32_max - 1.0:
            raise ValueError("eps overflows float32 in sinkhorn_birkhoff_f32.")
        s0, s1, s2 = float(s_arr[0]), float(s_arr[1]), float(s_arr[2])
        b64 = b_arr.astype(np.float64)
        for i in range(n_tokens):
            row = m_arr[i].astype(np.float64)
            z0 = row[:hc] * s0 + b64[:hc]
            ez0 = np.exp(-np.abs(z0))
            sig0 = np.where(z0 >= 0.0, 1.0 / (1.0 + ez0), ez0 / (1.0 + ez0))
            pre_out[i] = (sig0 + float(eps)).astype(np.float32)

            z1 = row[hc:2 * hc] * s1 + b64[hc:2 * hc]
            ez1 = np.exp(-np.abs(z1))
            sig1 = np.where(z1 >= 0.0, 1.0 / (1.0 + ez1), ez1 / (1.0 + ez1))
            post_out[i] = (2.0 * sig1).astype(np.float32)

            z2 = (row[2 * hc:] * s2 + b64[2 * hc:]).reshape(hc, hc)
            z2 = np.exp(z2 - np.max(z2, axis=-1, keepdims=True))
            z2 = z2 / (np.sum(z2, axis=-1, keepdims=True) + float(eps))
            for _ in range(sinkhorn_iters):
                z2 = z2 / (np.sum(z2, axis=-1, keepdims=True) + float(eps))
                z2 = z2 / (np.sum(z2, axis=-2, keepdims=True) + float(eps))
            if not np.isfinite(z2).all() or float(np.max(np.abs(z2), initial=0.0)) > f32_max:
                raise ValueError("Non-finite Birkhoff matrix in sinkhorn_birkhoff_f32.")
            comb_out[i] = z2.astype(np.float32)
        return pre_out, post_out, comb_out

    def rule90_navigate_u8(self, x0: Any, steps: int) -> Any:
        r"""Navigate 1D ring Rule 90 by `steps` ticks in `O(popcount(steps) * N)` XOR ops."""
        import numpy as np

        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
            raise ValueError("steps must be a non-negative integer.")
        x_arr = np.ascontiguousarray(x0, dtype=np.uint8)
        if x_arr.ndim != 1 or x_arr.size == 0:
            raise ValueError("x0 must be a non-empty 1D binary uint8 array.")
        if int(x_arr.max()) > 1:
            raise ValueError("x0 cells must be binary (0 or 1).")
        n_cells = int(x_arr.size)
        if self._lib is not None and hasattr(self._lib, "vl_rule90_navigate_u8") and steps < (1 << 64):
            out = np.empty_like(x_arr)
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            rc = self._lib.vl_rule90_navigate_u8(
                ctypes.cast(x_arr.ctypes.data, c_u8_p),
                n_cells,
                steps,
                ctypes.cast(out.ctypes.data, c_u8_p),
            )
            if rc != 0:
                raise ValueError(f"vl_rule90_navigate_u8 failed (rc={rc}).")
            return out

        # Arbitrary-precision horizon fallback (also handles steps >= 2^64!)
        cur = x_arr.copy()
        rem = steps
        k = 0
        while rem:
            if rem & 1:
                s = pow(2, k, n_cells)
                cur = np.roll(cur, s) ^ np.roll(cur, -s)
            rem >>= 1
            k += 1
        return cur

    def rho_atlas_build_i32(self, f_next: Any) -> tuple[Any, Any, Any, Any, int]:
        r"""Build exact `O(N)` Rho-Orbit Atlas `(height, entry, cyc_id, pos, n_cycles)` for any finite map."""
        import numpy as np

        f_arr = np.ascontiguousarray(f_next, dtype=np.int32)
        if f_arr.ndim != 1 or f_arr.size == 0:
            raise ValueError("f_next must be a non-empty 1D int32 transition array.")
        n_states = int(f_arr.size)
        height = np.empty(n_states, dtype=np.int32)
        entry = np.empty(n_states, dtype=np.int32)
        cyc_id = np.empty(n_states, dtype=np.int32)
        pos = np.empty(n_states, dtype=np.int32)
        if self._lib is not None and hasattr(self._lib, "vl_rho_atlas_build_i32"):
            c_i32_p = ctypes.POINTER(ctypes.c_int32)
            n_cyc = ctypes.c_int32(0)
            rc = self._lib.vl_rho_atlas_build_i32(
                ctypes.cast(f_arr.ctypes.data, c_i32_p),
                n_states,
                ctypes.cast(height.ctypes.data, c_i32_p),
                ctypes.cast(entry.ctypes.data, c_i32_p),
                ctypes.cast(cyc_id.ctypes.data, c_i32_p),
                ctypes.cast(pos.ctypes.data, c_i32_p),
                ctypes.byref(n_cyc),
            )
            if rc != 0:
                raise ValueError(f"vl_rho_atlas_build_i32 failed (rc={rc}).")
            return height, entry, cyc_id, pos, int(n_cyc.value)

        # Exact O(N) pure-Python fallback
        f_list = f_arr.tolist()
        if any(v < 0 or v >= n_states for v in f_list):
            raise ValueError("Transition out of bounds in rho_atlas_build_i32.")
        mark = bytearray(n_states)
        h_l = [0] * n_states
        e_l = [0] * n_states
        c_l = [0] * n_states
        p_l = [0] * n_states
        next_cid = 0
        for start in range(n_states):
            if mark[start] == 2:
                continue
            path: list[int] = []
            u = start
            while mark[u] == 0:
                mark[u] = 1
                p_l[u] = len(path)
                path.append(u)
                u = f_list[u]
            if mark[u] == 1:
                cstart = p_l[u]
                cid = next_cid
                next_cid += 1
                for off, v in enumerate(path[cstart:]):
                    h_l[v] = 0
                    e_l[v] = v
                    c_l[v] = cid
                    p_l[v] = off
                    mark[v] = 2
                ent = path[cstart]
                for d_m1, v in enumerate(reversed(path[:cstart])):
                    h_l[v] = d_m1 + 1
                    e_l[v] = ent
                    c_l[v] = cid
                    p_l[v] = -1
                    mark[v] = 2
            else:
                cid = c_l[u]
                ent = e_l[u]
                base_h = h_l[u]
                for d_m1, v in enumerate(reversed(path)):
                    h_l[v] = base_h + d_m1 + 1
                    e_l[v] = ent
                    c_l[v] = cid
                    p_l[v] = -1
                    mark[v] = 2
        return (
            np.asarray(h_l, dtype=np.int32),
            np.asarray(e_l, dtype=np.int32),
            np.asarray(c_l, dtype=np.int32),
            np.asarray(p_l, dtype=np.int32),
            next_cid,
        )

    def capsule_step_binary(
        self, capsule_bytes: bytes | bytearray, delta_steps: int, *, force_python: bool = False
    ) -> tuple[bytes, str]:
        r"""Step a binary `VLKC` v1 key-state capsule by `delta_steps`.
        Returns `(updated_capsule_bytes, wire_sha256_hex)` with bit-exact parity across
        native Rust `vl-core`, pure Python, and zero-import `vl_wasm.wasm`.
        """
        if isinstance(delta_steps, bool) or not isinstance(delta_steps, int):
            raise ValueError("delta_steps must be an integer.")
        raw = bytes(capsule_bytes)
        if len(raw) < 64:
            raise ValueError("VLKC binary capsule must be at least 64 bytes.")
        if (
            not force_python
            and self._lib is not None
            and hasattr(self._lib, "vl_capsule_step_binary")
            and -(1 << 63) <= delta_steps < (1 << 63)
        ):
            in_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
            out_buf = (ctypes.c_uint8 * len(raw))()
            dg_buf = (ctypes.c_uint8 * 32)()
            rc = self._lib.vl_capsule_step_binary(
                in_buf, len(raw), delta_steps, out_buf, len(raw), dg_buf
            )
            if rc <= 0:
                raise ValueError(f"vl_capsule_step_binary refused capsule/step (rc={rc}).")
            return bytes(out_buf[:rc]), bytes(dg_buf).hex()

        # Bit-exact pure-Python fallback
        if raw[:4] != b"VLKC" or raw[4] != 1:
            raise ValueError("Invalid VLKC magic or version.")
        kind = raw[5]
        flags = struct.unpack_from("<H", raw, 6)[0]
        if (flags & ~1) != 0:
            raise ValueError("Invalid VLKC flags.")
        if (flags & 1) != 0 and kind not in (3, 4):
            raise ValueError("VLKC flags bit 0 (RV32 block) is only valid on kinds 3 and 4.")
        origin, stride, tick = struct.unpack_from("<qQq", raw, 8)
        if stride == 0 or (tick - origin) % stride != 0:
            raise ValueError("VLKC Observable Time coordinate violates explicit (origin, stride) frame.")
        new_tick = tick + delta_steps * stride
        if not (-(1 << 63) <= new_tick < (1 << 63)):
            raise ValueError("VLKC new_tick overflows signed 64-bit Observable Time.")
        out = bytearray(raw)
        struct.pack_into("<q", out, 24, new_tick)

        if kind == 1:  # lcg_mod
            if len(raw) != 96 or delta_steps < 0:
                raise ValueError("VLKC lcg_mod requires 96 bytes and delta_steps >= 0.")
            a, c, modulus, x0 = struct.unpack_from("<QQQQ", raw, 64)
            if modulus < 2 or x0 >= modulus:
                raise ValueError("VLKC lcg_mod requires modulus >= 2 and 0 <= x0 < modulus.")
            y = self.lcg_jump_u64(a, c, modulus, x0, delta_steps)
            struct.pack_into("<Q", out, 88, y)
        elif kind == 2:  # cubic_shear_u32
            if len(raw) != 72:
                raise ValueError("VLKC cubic_shear_u32 requires 72 bytes.")
            x0, k = struct.unpack_from("<II", raw, 64)
            y = self.reversible_shear_jump_u32(x0, k, delta_steps)
            struct.pack_into("<I", out, 64, y)
        elif kind == 3:  # affine_z32 / rv32_block_z32
            if len(raw) < 68 or delta_steps < 0:
                raise ValueError("VLKC affine_z32 requires delta_steps >= 0.")
            dim = raw[64]
            if not (1 <= dim <= 5) or raw[65:68] != b"\x00\x00\x00":
                raise ValueError("VLKC affine_z32 requires 1 <= dim <= 5 and zero padding.")
            exp_len = 68 + 4 * dim + 4 * dim * dim
            if len(raw) != exp_len:
                raise ValueError("VLKC affine_z32 byte length mismatch.")
            state = list(struct.unpack_from(f"<{dim}I", raw, 68))
            flat_m = struct.unpack_from(f"<{dim * dim}I", raw, 68 + 4 * dim)
            mat = [list(flat_m[i * dim : (i + 1) * dim]) for i in range(dim)]
            mask32 = 0xFFFF_FFFF

            def _mul32(m1: list[list[int]], m2: list[list[int]]) -> list[list[int]]:
                res = [[0] * dim for _ in range(dim)]
                for i in range(dim):
                    for k_idx in range(dim):
                        v = m1[i][k_idx]
                        if v:
                            for j in range(dim):
                                res[i][j] = (res[i][j] + v * m2[k_idx][j]) & mask32
                return res

            acc = [[1 if i == j else 0 for j in range(dim)] for i in range(dim)]
            cur = mat
            n = delta_steps
            while n > 0:
                if n & 1:
                    acc = _mul32(cur, acc)
                n >>= 1
                if n > 0:
                    cur = _mul32(cur, cur)
            nxt = [sum(acc[i][j] * state[j] for j in range(dim)) & mask32 for i in range(dim)]
            struct.pack_into(f"<{dim}I", out, 68, *nxt)
        elif kind == 4:  # gf2_affine / rv32_block_gf2
            if len(raw) < 68 or delta_steps < 0:
                raise ValueError("VLKC gf2_affine requires delta_steps >= 0.")
            n_words = raw[64]
            if not (1 <= n_words <= 8) or raw[65:68] != b"\x00\x00\x00":
                raise ValueError("VLKC gf2_affine requires 1 <= n_words <= 8 and zero padding.")
            mat_u64s = 64 * n_words * n_words
            exp_len = 68 + 16 * n_words + 8 * mat_u64s
            if len(raw) != exp_len:
                raise ValueError("VLKC gf2_affine byte length mismatch.")
            x0_w = array("Q", struct.unpack_from(f"<{n_words}Q", raw, 68))
            b_w = array("Q", struct.unpack_from(f"<{n_words}Q", raw, 68 + 8 * n_words))
            a_cols = array("Q", struct.unpack_from(f"<{mat_u64s}Q", raw, 68 + 16 * n_words))
            if force_python:
                # Pure-Python arbitrary-precision GF(2) fallback
                out_a, out_b = self._gf2_pow_python_only(a_cols, b_w, n_words, delta_steps)
                w = 64 * n_words
                mask64 = (1 << 64) - 1
                x_int = sum(int(x0_w[u]) << (64 * u) for u in range(n_words))
                res_int = sum(int(out_b[u]) << (64 * u) for u in range(n_words))
                for j in range(w):
                    if (x_int >> j) & 1:
                        col_int = sum(int(out_a[j * n_words + u]) << (64 * u) for u in range(n_words))
                        res_int ^= col_int
                nxt_w = [(res_int >> (64 * u)) & mask64 for u in range(n_words)]
            else:
                nxt_arr = self.gf2_affine_pow_u64(a_cols, b_w, x0_w, n_words, delta_steps)
                nxt_w = [int(v) for v in nxt_arr]
            struct.pack_into(f"<{n_words}Q", out, 68, *nxt_w)
        else:
            raise ValueError(f"Unsupported VLKC kind {kind}.")

        final_bytes = bytes(out)
        return final_bytes, hashlib.sha256(final_bytes).hexdigest()

    @staticmethod
    def _gf2_pow_python_only(
        a_buf: array, b_buf: array, n_words: int, steps: int
    ) -> tuple[array, array]:
        w = 64 * n_words
        mat_len = w * n_words
        out_a = array("Q", [0]) * mat_len
        out_b = array("Q", [0]) * n_words
        if steps == 0:
            for j in range(w):
                out_a[j * n_words + (j >> 6)] = 1 << (j & 63)
            return out_a, out_b
        if steps == 1:
            return array("Q", a_buf), array("Q", b_buf)
        mask64 = (1 << 64) - 1
        cols_init = [
            sum(int(a_buf[j * n_words + u]) << (64 * u) for u in range(n_words))
            for j in range(w)
        ]
        off_init = sum(int(b_buf[u]) << (64 * u) for u in range(n_words))

        def _compose(c2: list[int], o2: int, c1: list[int], o1: int) -> tuple[list[int], int]:
            oc = [0] * w
            oo = o2
            for g in range(w >> 3):
                sh = g << 3
                lut = [0] * 256
                for bit in range(8):
                    st = 1 << bit
                    cv = c2[sh + bit]
                    for pr in range(st):
                        lut[st + pr] = lut[pr] ^ cv
                for k_idx in range(w):
                    idx = (c1[k_idx] >> sh) & 0xFF
                    if idx:
                        oc[k_idx] ^= lut[idx]
                b_idx = (o1 >> sh) & 0xFF
                if b_idx:
                    oo ^= lut[b_idx]
            return oc, oo

        acc_c = list(cols_init)
        acc_o = off_init
        for bit in range(steps.bit_length() - 2, -1, -1):
            acc_c, acc_o = _compose(acc_c, acc_o, acc_c, acc_o)
            if (steps >> bit) & 1:
                acc_c, acc_o = _compose(cols_init, off_init, acc_c, acc_o)
        for j in range(w):
            cj = acc_c[j]
            base_off = j * n_words
            for u in range(n_words):
                out_a[base_off + u] = (cj >> (64 * u)) & mask64
        for u in range(n_words):
            out_b[u] = (acc_o >> (64 * u)) & mask64
        return out_a, out_b

    def stream_vision_scan(
        self,
        data: bytes | bytearray | memoryview,
        *,
        window_size: int,
        dim: int,
        fast_state: array,
        slow_state: array,
        cfg_state: array,
        meta_state: array,
        force_python: bool = False,
    ) -> dict[str, Any]:
        r"""Real-time streaming Structural Vision scan over contiguous byte buffer `data`.
        Mutates caller-owned `fast_state`, `slow_state`, `cfg_state`, and `meta_state` in place
        with zero per-window heap allocation on the native Rust path, and matches the pure-Python
        reference fallback bit-for-bit on routes, modalities, law flags, and residuals.
        """
        if not (1 <= dim <= 1024) or window_size < 1:
            raise ValueError("Require 1 <= dim <= 1024 and window_size >= 1.")
        if (
            fast_state.typecode != "d"
            or slow_state.typecode != "d"
            or cfg_state.typecode != "d"
            or meta_state.typecode != "Q"
            or len(fast_state) != dim
            or len(slow_state) != dim
            or len(cfg_state) != 12
            or len(meta_state) != 10
        ):
            raise ValueError("Invalid state buffer types or lengths for stream_vision_scan.")

        mv = memoryview(data)
        if mv.format != "B" or not mv.c_contiguous:
            mv = memoryview(bytes(data))
        data_len = len(mv)
        if data_len == 0:
            return {
                "backend": "rust-vl-core" if (not force_python and self._lib is not None) else "python-ref",
                "last_window_sha256": hashlib.sha256(b"").hexdigest(),
                "law_flags": bytearray(),
                "modalities": bytearray(),
                "residuals": array("d"),
                "routes": bytearray(),
                "surprises": array("d"),
                "windows_written": 0,
            }

        n_win = (data_len + window_size - 1) // window_size
        out_routes = bytearray(n_win)
        out_mods = bytearray(n_win)
        out_laws = bytearray(n_win)
        out_res = array("d", [0.0]) * n_win
        out_surp = array("d", [0.0]) * n_win

        if not force_python and self._lib is not None and hasattr(self._lib, "vl_stream_vision_scan"):
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            c_f64_p = ctypes.POINTER(ctypes.c_double)
            c_u64_p = ctypes.POINTER(ctypes.c_uint64)
            if isinstance(data, bytearray):
                d_ptr = ctypes.cast(ctypes.addressof((ctypes.c_uint8 * data_len).from_buffer(data)), c_u8_p)
            else:
                d_buf = (ctypes.c_uint8 * data_len).from_buffer_copy(mv)
                d_ptr = ctypes.cast(d_buf, c_u8_p)
            fast_p = ctypes.cast(ctypes.addressof((ctypes.c_double * dim).from_buffer(fast_state)), c_f64_p)
            slow_p = ctypes.cast(ctypes.addressof((ctypes.c_double * dim).from_buffer(slow_state)), c_f64_p)
            cfg_p = ctypes.cast(ctypes.addressof((ctypes.c_double * 12).from_buffer(cfg_state)), c_f64_p)
            meta_p = ctypes.cast(ctypes.addressof((ctypes.c_uint64 * 10).from_buffer(meta_state)), c_u64_p)
            rt_p = ctypes.cast(ctypes.addressof((ctypes.c_uint8 * n_win).from_buffer(out_routes)), c_u8_p)
            mo_p = ctypes.cast(ctypes.addressof((ctypes.c_uint8 * n_win).from_buffer(out_mods)), c_u8_p)
            lw_p = ctypes.cast(ctypes.addressof((ctypes.c_uint8 * n_win).from_buffer(out_laws)), c_u8_p)
            re_p = ctypes.cast(ctypes.addressof((ctypes.c_double * n_win).from_buffer(out_res)), c_f64_p)
            su_p = ctypes.cast(ctypes.addressof((ctypes.c_double * n_win).from_buffer(out_surp)), c_f64_p)
            dg_buf = (ctypes.c_uint8 * 32)()
            written = ctypes.c_size_t(0)
            rc = self._lib.vl_stream_vision_scan(
                d_ptr,
                data_len,
                window_size,
                dim,
                fast_p,
                slow_p,
                cfg_p,
                meta_p,
                rt_p,
                mo_p,
                lw_p,
                re_p,
                su_p,
                dg_buf,
                n_win,
                ctypes.byref(written),
            )
            if rc != 0:
                raise ValueError(f"vl_stream_vision_scan failed (rc={rc}).")
            return {
                "backend": "rust-vl-core",
                "last_window_sha256": bytes(dg_buf).hex(),
                "law_flags": out_laws,
                "modalities": out_mods,
                "residuals": out_res,
                "routes": out_routes,
                "surprises": out_surp,
                "windows_written": int(written.value),
            }

        # Bit-exact pure-Python reference implementation
        return self._stream_vision_scan_python(
            mv, window_size, dim, fast_state, slow_state, cfg_state, meta_state
        )

    _DET_SQRT2: float = struct.unpack("<d", struct.pack("<Q", 0x3FF6_A09E_667F_3BCD))[0]
    _DET_LN2_HI: float = struct.unpack("<d", struct.pack("<Q", 0x3FE6_2E42_FEE0_0000))[0]
    _DET_LN2_LO: float = struct.unpack("<d", struct.pack("<Q", 0x3DEA_39EF_3579_3C76))[0]
    _DET_INV_LN2: float = struct.unpack("<d", struct.pack("<Q", 0x3FF7_1547_652B_82FE))[0]
    _DET_LN_C: tuple[float, ...] = tuple(
        struct.unpack("<d", struct.pack("<Q", h))[0]
        for h in (
            0x3FD5_5555_5555_5555,  # 1/3
            0x3FC9_9999_9999_999A,  # 1/5
            0x3FC2_4924_9249_2492,  # 1/7
            0x3FBC_71C7_1C71_C71C,  # 1/9
            0x3FB7_45D1_745D_1746,  # 1/11
            0x3FB3_B13B_13B1_3B14,  # 1/13
            0x3FB1_1111_1111_1111,  # 1/15
            0x3FAE_1E1E_1E1E_1E1E,  # 1/17
            0x3FAA_F286_BCA1_AF28,  # 1/19
        )
    )

    @classmethod
    def _det_ln_poly(cls, s: float) -> float:
        c = cls._DET_LN_C
        z = s * s
        p = c[8]
        p = p * z + c[7]
        p = p * z + c[6]
        p = p * z + c[5]
        p = p * z + c[4]
        p = p * z + c[3]
        p = p * z + c[2]
        p = p * z + c[1]
        p = p * z + c[0]
        return (2.0 * s) * (p * z + 1.0)

    @classmethod
    def _det_split_f64(cls, x: float) -> tuple[int, float]:
        bits = struct.unpack("<Q", struct.pack("<d", x))[0]
        exp_bits = (bits >> 52) & 0x7FF
        e_adj = 0
        if exp_bits == 0:
            x = x * 18_014_398_509_481_984.0
            bits = struct.unpack("<Q", struct.pack("<d", x))[0]
            exp_bits = (bits >> 52) & 0x7FF
            e_adj = -54
        e = (exp_bits - 1023) + e_adj
        m = struct.unpack(
            "<d",
            struct.pack("<Q", 0x3FF0_0000_0000_0000 | (bits & 0x000F_FFFF_FFFF_FFFF)),
        )[0]
        if m >= cls._DET_SQRT2:
            m = m * 0.5
            e += 1
        return e, m

    @classmethod
    def _det_ln_f64(cls, x: float) -> float:
        e, m = cls._det_split_f64(x)
        s = (m - 1.0) / (m + 1.0)
        ln_m = cls._det_ln_poly(s)
        ef = float(e)
        return ef * cls._DET_LN2_HI + (ef * cls._DET_LN2_LO + ln_m)

    @classmethod
    def _det_log2_f64(cls, x: float) -> float:
        e, m = cls._det_split_f64(x)
        s = (m - 1.0) / (m + 1.0)
        ln_m = cls._det_ln_poly(s)
        return float(e) + ln_m * cls._DET_INV_LN2

    @classmethod
    def _det_ln1p_f64(cls, x: float) -> float:
        if x == 0.0:
            return 0.0
        if x < 0.4:
            u = x / (2.0 + x)
            return cls._det_ln_poly(u)
        return cls._det_ln_f64(1.0 + x)

    @staticmethod
    def _validate_stream_cfg_py(
        cfg_state: array, fast_state: array, slow_state: array, seq: int
    ) -> tuple[float, ...]:
        vals = tuple(float(cfg_state[i]) for i in range(12))
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("Non-finite float in observer cfg_state.")
        fw, fa, sa, gain, max_fa, max_sa, err_a, min_scale, ins_r, nov_r, set_r, cur_scale = vals
        if not (
            0.0 <= fw <= 1.0
            and 0.0 <= fa <= 1.0
            and 0.0 <= sa <= 1.0
            and 0.0 <= gain <= 1.0
            and 0.0 <= max_fa <= 1.0
            and 0.0 <= max_sa <= 1.0
            and 0.0 <= err_a <= 1.0
            and fa <= max_fa
            and sa <= max_sa
            and min_scale > 0.0
            and cur_scale >= 0.0
            and 0.0 < set_r < ins_r < nov_r
            and nov_r > 1.0
        ):
            raise ValueError("Invalid observer cfg_state thresholds.")
        if seq > 0 and (
            any(not math.isfinite(v) for v in fast_state)
            or any(not math.isfinite(v) for v in slow_state)
        ):
            raise ValueError("Non-finite float in fast_state or slow_state.")
        return vals

    @staticmethod
    def _splitmix64(x: int) -> int:
        mask = 0xFFFF_FFFF_FFFF_FFFF
        x = (x + 0x9E37_79B9_7F4A_7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D0_49BB_1331_11EB) & mask
        return (x ^ (x >> 31)) & mask

    @classmethod
    def _stream_vision_scan_python(
        cls,
        mv: memoryview,
        window_size: int,
        dim: int,
        fast_state: array,
        slow_state: array,
        cfg_state: array,
        meta_state: array,
    ) -> dict[str, Any]:
        rv32_ops = frozenset({0x03, 0x13, 0x17, 0x23, 0x33, 0x37, 0x63, 0x67, 0x6F, 0x73})
        mask64 = 0xFFFF_FFFF_FFFF_FFFF
        data_len = len(mv)
        n_win = (data_len + window_size - 1) // window_size
        out_routes = bytearray(n_win)
        out_mods = bytearray(n_win)
        out_laws = bytearray(n_win)
        out_res = array("d", [0.0]) * n_win
        out_surp = array("d", [0.0]) * n_win

        seq = int(meta_state[0])
        fw, fa, sa, gain, max_fa, max_sa, err_a, min_scale, ins_r, nov_r, set_r, cur_scale = (
            cls._validate_stream_cfg_py(cfg_state, fast_state, slow_state, seq)
        )
        stable_steps = int(meta_state[1])
        total_bytes = int(meta_state[2])
        routine_cnt = int(meta_state[3])
        inspect_cnt = int(meta_state[4])
        novel_cnt = int(meta_state[5])
        warmup_cnt = int(meta_state[6])
        law_hits = int(meta_state[7])
        prev_key = int(meta_state[8])
        prev_delta = int(meta_state[9])

        # Precompute deterministic slot/sign mapping for 48 features
        slots = []
        signs = []
        for idx in range(48):
            h = cls._splitmix64((idx + 0x564C_5356_0001) & mask64)
            slots.append(h % dim)
            signs.append(1.0 if ((h >> 32) & 1) == 0 else -1.0)

        last_slice = b""
        for w_idx in range(n_win):
            start = w_idx * window_size
            end = min(start + window_size, data_len)
            win = bytes(mv[start:end])
            last_slice = win
            n = len(win)
            hist = [0] * 256
            sum_b = 0
            sum_sq = 0
            transitions = 0
            prev_b = win[0]
            fnv = 0xCBF2_9CE4_8422_2325
            for b in win:
                hist[b] += 1
                sum_b += b
                sum_sq += b * b
                if b != prev_b:
                    transitions += 1
                    prev_b = b
                fnv = ((fnv ^ b) * 0x0000_0100_0000_01B3) & mask64

            inv_n = 1.0 / n
            printable = whitespace = digits = alpha_u = alpha_l = ctrl_bad = high_bit = unique_b = 0
            entropy = 0.0
            for bv, cnt in enumerate(hist):
                if cnt == 0:
                    continue
                unique_b += 1
                p = cnt * inv_n
                entropy -= p * cls._det_log2_f64(p)
                if bv <= 8 or (14 <= bv <= 31) or bv == 127:
                    ctrl_bad += cnt
                elif bv in (9, 10, 11, 12, 13, 32):
                    whitespace += cnt
                    printable += cnt
                elif 48 <= bv <= 57:
                    digits += cnt
                    printable += cnt
                elif 65 <= bv <= 90:
                    alpha_u += cnt
                    printable += cnt
                elif 97 <= bv <= 122:
                    alpha_l += cnt
                    printable += cnt
                elif 33 <= bv <= 126:
                    printable += cnt
                else:
                    high_bit += cnt

            n_words32 = n // 4
            rv32_hits = 0
            if n >= 16 and (n & 3) == 0 and (ctrl_bad > 0 or high_bit > 0):
                for idx32 in range(n_words32):
                    if (win[4 * idx32] & 0x7F) in rv32_ops:
                        rv32_hits += 1

            trimmed = win.lstrip(b" \t\r\n")
            head = win[:256]
            has_nl = (hist[10] > 0) or (hist[13] > 0)
            is_http = has_nl and head.startswith(
                (b"HTTP/1.", b"HTTP/2 ", b"GET ", b"POST ", b"PUT ", b"DELETE ", b"HEAD ", b"PATCH ")
            )
            pr_ratio = printable * inv_n
            low_trim = trimmed[:20].lower()
            if is_http:
                mod = 5
            elif (
                ctrl_bad == 0
                and pr_ratio >= 0.90
                and trimmed
                and trimmed[0] in (ord("{"), ord("["))
                and (hist[ord(":")] > 0 or hist[ord(",")] > 0 or hist[ord("}")] > 0 or hist[ord("]")] > 0)
            ):
                mod = 2
            elif ctrl_bad == 0 and pr_ratio >= 0.90 and (
                low_trim.startswith((b"<!doctype html", b"<html", b"<body", b"<div", b"<a "))
                or (hist[ord("<")] >= 2 and hist[ord(">")] >= 2 and hist[ord("/")] >= 1)
            ):
                mod = 3
            elif ctrl_bad == 0 and high_bit == 0 and pr_ratio >= 0.95:
                is_table = False
                if hist[10] >= 1 and (hist[ord(",")] >= 2 or hist[9] >= 2):
                    for delim in (ord(","), 9):
                        lcnts: list[int] = []
                        cur_c = 0
                        has_nw = False
                        for b in win:
                            if b == 10:
                                if has_nw:
                                    lcnts.append(cur_c)
                                    if len(lcnts) == 4:
                                        break
                                cur_c = 0
                                has_nw = False
                            else:
                                if b == delim:
                                    cur_c += 1
                                if b not in (32, 9, 13):
                                    has_nw = True
                        if len(lcnts) < 4 and has_nw:
                            lcnts.append(cur_c)
                        if len(lcnts) >= 2 and lcnts[0] >= 1 and all(c == lcnts[0] for c in lcnts[1:]):
                            is_table = True
                            break
                mod = 4 if is_table else 1
            elif n_words32 >= 4 and rv32_hits * 5 >= n_words32 * 3:
                mod = 6
            else:
                mod = 0

            mean = sum_b * inv_n
            std = math.sqrt(max(0.0, sum_sq * inv_n - mean * mean))
            feats = [0.0] * 48
            feats[0] = cls._det_ln1p_f64(float(n))
            feats[1] = entropy / 8.0
            feats[2] = unique_b / 256.0
            feats[3] = mean / 255.0
            feats[4] = std / 128.0
            feats[5] = transitions * inv_n
            feats[6] = pr_ratio
            feats[7] = whitespace * inv_n
            feats[8] = digits * inv_n
            feats[9] = alpha_u * inv_n
            feats[10] = alpha_l * inv_n
            feats[11] = ctrl_bad * inv_n
            feats[12] = high_bit * inv_n
            feats[13] = hist[0] * inv_n
            feats[14] = (hist[123] + hist[125] + hist[91] + hist[93]) * inv_n
            feats[15] = (hist[58] + hist[34]) * inv_n
            feats[16] = (hist[60] + hist[62] + hist[47] + hist[61]) * inv_n
            feats[17] = (hist[44] + hist[9]) * inv_n
            feats[18] = (hist[10] + hist[13]) * inv_n
            feats[19] = (rv32_hits / n_words32) if n_words32 > 0 else 0.0
            feats[20] = win[0] / 255.0
            feats[21] = win[-1] / 255.0
            feats[22] = win[n // 2] / 255.0
            feats[23] = 1.0 if is_http else 0.0
            feats[24 + mod] = 1.0
            feats[31] = 1.0
            for bk in range(16):
                feats[32 + bk] = sum(hist[bk * 16 : (bk + 1) * 16]) * inv_n

            latent = [0.0] * dim
            for idx, raw_v in enumerate(feats):
                if raw_v != 0.0:
                    sc = math.copysign(cls._det_ln1p_f64(abs(raw_v)), raw_v)
                    latent[slots[idx]] += signs[idx] * sc
            norm_sq = 0.0
            for v in latent:
                norm_sq += v * v
            norm = math.sqrt(norm_sq)
            if norm > 0.0:
                inv_norm = 1.0 / norm
                latent = [v * inv_norm for v in latent]

            if seq == 0:
                for j in range(dim):
                    fast_state[j] = latent[j]
                    slow_state[j] = latent[j]
                if cur_scale < min_scale:
                    cur_scale = min_scale
                seq = 1
                stable_steps = 0
                rt, residual, ratio = 0, -1.0, -1.0
            else:
                one_m_fw = 1.0 - fw
                sq_err = 0.0
                for j in range(dim):
                    pred = fw * fast_state[j] + one_m_fw * slow_state[j]
                    d = latent[j] - pred
                    sq_err += d * d
                residual = math.sqrt(sq_err / dim)
                scale_before = max(cur_scale, min_scale)
                ratio = residual / scale_before
                if ratio >= nov_r:
                    rt = 3
                elif ratio >= ins_r:
                    rt = 2
                else:
                    rt = 1
                nov = min(1.0, max(0.0, (ratio - 1.0) / (nov_r - 1.0)))
                fa_u = min(max_fa, fa + gain * nov)
                sa_u = min(max_sa, sa * (1.0 + 4.0 * nov))
                for j in range(dim):
                    fast_state[j] += fa_u * (latent[j] - fast_state[j])
                    slow_state[j] += sa_u * (latent[j] - slow_state[j])
                cur_scale = max(
                    min_scale,
                    math.sqrt((1.0 - err_a) * (cur_scale * cur_scale) + err_a * (residual * residual)),
                )
                stable_steps = (stable_steps + 1) if ratio <= set_r else 0
                seq += 1

            w_key = struct.unpack_from("<Q", win, 0)[0] if (mod in (0, 6) and n >= 8) else fnv
            if seq <= 1:
                law_f = 0
            elif w_key == prev_key:
                law_f = 1
            else:
                d_key = (w_key - prev_key) & mask64
                if seq >= 3 and d_key == prev_delta and d_key != 0:
                    law_f = 2
                elif rt == 1 and 0.0 <= residual < 0.05:
                    law_f = 3
                else:
                    law_f = 0
            if seq >= 2:
                prev_delta = (w_key - prev_key) & mask64
            prev_key = w_key
            if law_f != 0:
                law_hits += 1

            total_bytes += n
            if rt == 0:
                warmup_cnt += 1
            elif rt == 1:
                routine_cnt += 1
            elif rt == 2:
                inspect_cnt += 1
            else:
                novel_cnt += 1

            out_routes[w_idx] = rt
            out_mods[w_idx] = mod
            out_laws[w_idx] = law_f
            out_res[w_idx] = residual
            out_surp[w_idx] = ratio

        cfg_state[11] = cur_scale
        meta_state[0] = seq
        meta_state[1] = stable_steps
        meta_state[2] = total_bytes
        meta_state[3] = routine_cnt
        meta_state[4] = inspect_cnt
        meta_state[5] = novel_cnt
        meta_state[6] = warmup_cnt
        meta_state[7] = law_hits
        meta_state[8] = prev_key
        meta_state[9] = prev_delta

        return {
            "backend": "python-ref",
            "last_window_sha256": hashlib.sha256(last_slice).hexdigest(),
            "law_flags": out_laws,
            "modalities": out_mods,
            "residuals": out_res,
            "routes": out_routes,
            "surprises": out_surp,
            "windows_written": n_win,
        }

    def active_observer_batch_f64(
        self,
        vectors: Any,
        *,
        fast_state: array,
        slow_state: array,
        cfg_state: array,
        meta_state: array,
        force_python: bool = False,
    ) -> tuple[bytearray, array, array]:
        """Batch native Rust two-timescale `ActiveStreamObserver` over `[n_steps, dim]` float64 rows."""
        dim = len(fast_state)
        if not (1 <= dim <= 4096) or len(slow_state) != dim or len(cfg_state) != 12 or len(meta_state) != 2:
            raise ValueError("Invalid state buffer dimensions for active_observer_batch_f64.")
        if isinstance(vectors, array) and vectors.typecode == "d":
            flat = vectors
            if len(flat) % dim != 0:
                raise ValueError("Flat vector length not divisible by dim.")
            n_steps = len(flat) // dim
            v_ptr_raw = ctypes.addressof((ctypes.c_double * len(flat)).from_buffer(flat)) if len(flat) > 0 else 0
        else:
            import numpy as np

            arr = np.ascontiguousarray(vectors, dtype=np.float64)
            if arr.ndim != 2 or int(arr.shape[1]) != dim:
                raise ValueError("vectors must be 2D [n_steps, dim].")
            n_steps = int(arr.shape[0])
            flat = arr
            v_ptr_raw = int(arr.ctypes.data) if n_steps > 0 else 0

        out_routes = bytearray(n_steps)
        out_res = array("d", [0.0]) * n_steps
        out_surp = array("d", [0.0]) * n_steps
        if n_steps == 0:
            return out_routes, out_res, out_surp

        if not force_python and self._lib is not None and hasattr(self._lib, "vl_active_observer_batch_f64"):
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            c_f64_p = ctypes.POINTER(ctypes.c_double)
            c_u64_p = ctypes.POINTER(ctypes.c_uint64)
            rc = self._lib.vl_active_observer_batch_f64(
                ctypes.cast(v_ptr_raw, c_f64_p),
                n_steps,
                dim,
                ctypes.cast(ctypes.addressof((ctypes.c_double * dim).from_buffer(fast_state)), c_f64_p),
                ctypes.cast(ctypes.addressof((ctypes.c_double * dim).from_buffer(slow_state)), c_f64_p),
                ctypes.cast(ctypes.addressof((ctypes.c_double * 12).from_buffer(cfg_state)), c_f64_p),
                ctypes.cast(ctypes.addressof((ctypes.c_uint64 * 2).from_buffer(meta_state)), c_u64_p),
                ctypes.cast(ctypes.addressof((ctypes.c_uint8 * n_steps).from_buffer(out_routes)), c_u8_p),
                ctypes.cast(ctypes.addressof((ctypes.c_double * n_steps).from_buffer(out_res)), c_f64_p),
                ctypes.cast(ctypes.addressof((ctypes.c_double * n_steps).from_buffer(out_surp)), c_f64_p),
            )
            if rc != 0:
                raise ValueError(f"vl_active_observer_batch_f64 failed (rc={rc}).")
            return out_routes, out_res, out_surp

        seq = int(meta_state[0])
        fw, fa, sa, gain, max_fa, max_sa, err_a, min_scale, ins_r, nov_r, set_r, cur_scale = (
            self._validate_stream_cfg_py(cfg_state, fast_state, slow_state, seq)
        )
        stable = int(meta_state[1])
        rows = [flat[i * dim : (i + 1) * dim] for i in range(n_steps)] if isinstance(flat, array) else flat
        for i in range(n_steps):
            row = [float(v) for v in rows[i]]
            if not all(math.isfinite(v) for v in row):
                raise ValueError("Non-finite float in active_observer_batch_f64.")
            if seq == 0:
                for j in range(dim):
                    fast_state[j] = row[j]
                    slow_state[j] = row[j]
                cur_scale = max(cur_scale, min_scale)
                seq = 1
                stable = 0
                out_routes[i] = 0
                out_res[i] = -1.0
                out_surp[i] = -1.0
            else:
                sq = 0.0
                for j in range(dim):
                    pred = fw * fast_state[j] + (1.0 - fw) * slow_state[j]
                    d = row[j] - pred
                    sq += d * d
                res = math.sqrt(sq / dim)
                sb = max(cur_scale, min_scale)
                rat = res / sb
                rt = 3 if rat >= nov_r else (2 if rat >= ins_r else 1)
                nov = min(1.0, max(0.0, (rat - 1.0) / (nov_r - 1.0)))
                fa_u = min(max_fa, fa + gain * nov)
                sa_u = min(max_sa, sa * (1.0 + 4.0 * nov))
                for j in range(dim):
                    fast_state[j] += fa_u * (row[j] - fast_state[j])
                    slow_state[j] += sa_u * (row[j] - slow_state[j])
                cur_scale = max(
                    min_scale,
                    math.sqrt((1.0 - err_a) * (cur_scale * cur_scale) + err_a * (res * res)),
                )
                stable = (stable + 1) if rat <= set_r else 0
                seq += 1
                out_routes[i] = rt
                out_res[i] = res
                out_surp[i] = rat
        cfg_state[11] = cur_scale
        meta_state[0] = seq
        meta_state[1] = stable
        return out_routes, out_res, out_surp


BRIDGE = NativeCoreBridge()
