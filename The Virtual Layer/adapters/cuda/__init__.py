r"""Optional `nvcc` CUDA 12.4 Kernel Substrate (`adapters/cuda`).

Compiles `vl_cuda_kernels.cu` into `target/cuda/vl_cuda.{dll,so}` when `nvcc` + a host CUDA GPU
are present, exposing zero-copy `numpy.ndarray` bindings for:
  1. `cuda_tiled_matmul_f32` (`16x16` shared-memory tiled SGEMM)
  2. `cuda_rms_norm_f32` (FP64-accumulated parallel row RMSNorm)
  3. `cuda_online_flash_reduce_f32` (tile-streamed associative Online Flash-Stream Monoid)
Gracefully reports `available = False` on CPU-only / non-CUDA hosts.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

FP4_E2M1_LUT: np.ndarray = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_FP4_MIDPOINTS: np.ndarray = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def quantize_i4_grouped(
    weight_nk: np.ndarray, *, group_size: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Group-wise symmetric INT4 quantization (`[-7..+7]` packed two nibbles/byte with `+8` bias).

    Returns `(packed_u8[N, ceil(K/2)], scales_f32[N, num_groups], dequant_f32[N, K], frob_err, row_l2_err)`.
    """
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer.")
    w_arr = np.ascontiguousarray(weight_nk, dtype=np.float32)
    if w_arr.ndim != 2 or w_arr.shape[0] == 0 or w_arr.shape[1] == 0:
        raise ValueError("weight_nk must be non-empty 2D float32 array [N, K].")
    if not np.isfinite(w_arr).all():
        raise ValueError("Non-finite weight in quantize_i4_grouped.")
    n_out, k_in = int(w_arr.shape[0]), int(w_arr.shape[1])
    num_groups = (k_in + group_size - 1) // group_size
    k_pad = num_groups * group_size
    if k_pad > k_in:
        w_pad = np.zeros((n_out, k_pad), dtype=np.float32)
        w_pad[:, :k_in] = w_arr
    else:
        w_pad = w_arr
    w_grp = w_pad.reshape(n_out, num_groups, group_size)
    max_abs = np.max(np.abs(w_grp), axis=2).astype(np.float32)
    raw_scales = (max_abs / np.float32(7.0)).astype(np.float32)
    scales = np.where(raw_scales > 0.0, raw_scales, np.float32(1.0)).astype(np.float32)
    q_signed = np.clip(np.rint(w_grp / scales[:, :, None]), -7, 7).astype(np.int16)
    deq_grp = q_signed.astype(np.float64) * scales[:, :, None].astype(np.float64)
    deq_f64 = deq_grp.reshape(n_out, k_pad)[:, :k_in]
    diff = w_arr.astype(np.float64) - deq_f64
    row_l2_err = np.linalg.norm(diff, axis=1)
    frob_err = float(np.linalg.norm(row_l2_err))

    q_u8 = (q_signed.reshape(n_out, k_pad)[:, :k_in] + 8).astype(np.uint8)
    k_packed = (k_in + 1) // 2
    packed = np.zeros((n_out, k_packed), dtype=np.uint8)
    packed[:, : (k_in + 1) // 2] = q_u8[:, 0::2] & np.uint8(0x0F)
    if k_in > 1:
        hi = q_u8[:, 1::2]
        packed[:, : hi.shape[1]] |= (hi & np.uint8(0x0F)) << np.uint8(4)
    return (
        np.ascontiguousarray(packed, dtype=np.uint8),
        np.ascontiguousarray(scales, dtype=np.float32),
        np.ascontiguousarray(deq_f64.astype(np.float32), dtype=np.float32),
        frob_err,
        row_l2_err,
    )


def quantize_fp4_e2m1_grouped(
    weight_nk: np.ndarray, *, group_size: int = 16
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Native OCP/NVIDIA FP4 (`E2M1`) group quantization (`group_size=16` NVFP4, `32` MXFP4).

    Returns `(packed_u8[N, ceil(K/2)], scales_f32[N, num_groups], dequant_f32[N, K], frob_err, row_l2_err)`.
    """
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer.")
    w_arr = np.ascontiguousarray(weight_nk, dtype=np.float32)
    if w_arr.ndim != 2 or w_arr.shape[0] == 0 or w_arr.shape[1] == 0:
        raise ValueError("weight_nk must be non-empty 2D float32 array [N, K].")
    if not np.isfinite(w_arr).all():
        raise ValueError("Non-finite weight in quantize_fp4_e2m1_grouped.")
    n_out, k_in = int(w_arr.shape[0]), int(w_arr.shape[1])
    num_groups = (k_in + group_size - 1) // group_size
    k_pad = num_groups * group_size
    if k_pad > k_in:
        w_pad = np.zeros((n_out, k_pad), dtype=np.float32)
        w_pad[:, :k_in] = w_arr
    else:
        w_pad = w_arr
    w_grp = w_pad.reshape(n_out, num_groups, group_size)
    max_abs = np.max(np.abs(w_grp), axis=2).astype(np.float32)
    raw_scales = (max_abs / np.float32(6.0)).astype(np.float32)
    scales = np.where(raw_scales > 0.0, raw_scales, np.float32(1.0)).astype(np.float32)
    normed = w_grp / scales[:, :, None]
    signs = (normed < 0.0).astype(np.uint8) << np.uint8(3)
    abs_norm = np.abs(normed)
    # Nearest neighbor into positive E2M1 grid {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} via O(1) midpoint search
    idx = np.searchsorted(_FP4_MIDPOINTS, abs_norm, side="right").astype(np.uint8)
    nibs = (signs | idx).reshape(n_out, k_pad)[:, :k_in]
    deq_vals = FP4_E2M1_LUT[nibs].astype(np.float64)
    grp_idx = np.arange(k_in) // group_size
    deq_f64 = deq_vals * scales[:, grp_idx].astype(np.float64)
    diff = w_arr.astype(np.float64) - deq_f64
    row_l2_err = np.linalg.norm(diff, axis=1)
    frob_err = float(np.linalg.norm(row_l2_err))

    k_packed = (k_in + 1) // 2
    packed = np.zeros((n_out, k_packed), dtype=np.uint8)
    packed[:, : (k_in + 1) // 2] = nibs[:, 0::2] & np.uint8(0x0F)
    if k_in > 1:
        hi = nibs[:, 1::2]
        packed[:, : hi.shape[1]] |= (hi & np.uint8(0x0F)) << np.uint8(4)
    return (
        np.ascontiguousarray(packed, dtype=np.uint8),
        np.ascontiguousarray(scales, dtype=np.float32),
        np.ascontiguousarray(deq_f64.astype(np.float32), dtype=np.float32),
        frob_err,
        row_l2_err,
    )


def dequantize_fp4_e2m1_grouped(
    packed_u8: np.ndarray, scales_f32: np.ndarray, *, k_in: int, group_size: int = 16
) -> np.ndarray:
    """Decode packed OCP/NVIDIA FP4 `E2M1` nibbles + group scales into contiguous FP32 `[N, K]`."""
    if isinstance(k_in, bool) or not isinstance(k_in, int) or k_in < 1:
        raise ValueError("k_in must be a positive integer.")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer.")
    p_arr = np.ascontiguousarray(packed_u8, dtype=np.uint8)
    s_arr = np.ascontiguousarray(scales_f32, dtype=np.float32)
    if p_arr.ndim != 2 or s_arr.ndim != 2 or p_arr.shape[0] == 0 or p_arr.shape[0] != s_arr.shape[0]:
        raise ValueError("Invalid 2D shapes for dequantize_fp4_e2m1_grouped.")
    if p_arr.shape[1] != (k_in + 1) // 2 or s_arr.shape[1] != (k_in + group_size - 1) // group_size:
        raise ValueError("Packed width or group scale count mismatch in dequantize_fp4_e2m1_grouped.")
    if not np.isfinite(s_arr).all():
        raise ValueError("Non-finite scales in dequantize_fp4_e2m1_grouped.")
    n_out = int(p_arr.shape[0])
    lo = p_arr & np.uint8(0x0F)
    hi = (p_arr >> np.uint8(4)) & np.uint8(0x0F)
    interleaved = np.empty((n_out, p_arr.shape[1] * 2), dtype=np.uint8)
    interleaved[:, 0::2] = lo
    interleaved[:, 1::2] = hi
    nibs = interleaved[:, :k_in]
    grp_idx = np.arange(k_in) // group_size
    return np.ascontiguousarray(FP4_E2M1_LUT[nibs] * s_arr[:, grp_idx], dtype=np.float32)

_ADAPTER_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _ADAPTER_DIR.parents[1]
_CU_SRC = _ADAPTER_DIR / "vl_cuda_kernels.cu"
_BUILD_DIR = _WORKSPACE_ROOT / "target" / "cuda"


def _find_vcvars64() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _ensure_cuda_cdll() -> ctypes.CDLL | None:
    lib_name = "vl_cuda.dll" if sys.platform == "win32" else "libvl_cuda.so"
    out_lib = _BUILD_DIR / lib_name

    # Add CUDA runtime bin directory on Windows so cudart64_*.dll resolves cleanly
    nvcc_exe = shutil.which("nvcc")
    if nvcc_exe is None and sys.platform == "win32":
        default_nvcc = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe")
        if default_nvcc.is_file():
            nvcc_exe = str(default_nvcc)

    if nvcc_exe and sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        bin_dir = Path(nvcc_exe).resolve().parent
        if bin_dir.is_dir():
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass

    need_build = not out_lib.is_file() or out_lib.stat().st_mtime < _CU_SRC.stat().st_mtime
    if need_build:
        if not nvcc_exe:
            return None
        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            vcvars = _find_vcvars64()
            if vcvars is not None and shutil.which("cl") is None:
                bat_file = _BUILD_DIR / "build_vl_cuda.bat"
                bat_file.write_text(
                    f'@echo off\r\ncall "{vcvars}" >nul 2>&1\r\n'
                    f'"{nvcc_exe}" --allow-unsupported-compiler -O3 --shared "{_CU_SRC}" -o "{out_lib}"\r\n',
                    encoding="utf-8",
                )
                res = subprocess.run(
                    [str(bat_file)], check=False, capture_output=True, text=True, timeout=90, cwd=str(_BUILD_DIR)
                )
            else:
                res = subprocess.run(
                    [nvcc_exe, "--allow-unsupported-compiler", "-O3", "--shared", str(_CU_SRC), "-o", str(out_lib)],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=90,
                    cwd=str(_BUILD_DIR),
                )
        else:
            res = subprocess.run(
                [nvcc_exe, "--allow-unsupported-compiler", "-O3", "--shared", "-Xcompiler", "-fPIC", str(_CU_SRC), "-o", str(out_lib)],
                check=False,
                capture_output=True,
                text=True,
                timeout=90,
                cwd=str(_BUILD_DIR),
            )
        if res.returncode != 0 or not out_lib.is_file():
            return None

    try:
        return ctypes.CDLL(str(out_lib))
    except OSError:
        return None


class CudaKernelBridge:
    """Zero-copy raw-pointer wrapper for `vl_cuda` GPU kernels."""

    def __init__(self) -> None:
        self._lib = _ensure_cuda_cdll()
        self._device_info: dict[str, Any] = {"available": False}
        if self._lib is not None:
            self._bind(self._lib)
            self._device_info = self._query_device()

    @staticmethod
    def _bind(lib: ctypes.CDLL) -> None:
        lib.vl_cuda_device_info.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.vl_cuda_device_info.restype = ctypes.c_int32

        lib.vl_cuda_tiled_matmul_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.vl_cuda_tiled_matmul_f32.restype = ctypes.c_int32

        lib.vl_cuda_rms_norm_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
        ]
        lib.vl_cuda_rms_norm_f32.restype = ctypes.c_int32

        lib.vl_cuda_online_flash_reduce_f32.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.vl_cuda_online_flash_reduce_f32.restype = ctypes.c_int32

        lib.vl_cuda_release_arena.argtypes = []
        lib.vl_cuda_release_arena.restype = ctypes.c_int32

        lib.vl_cuda_stream_pool_size.argtypes = []
        lib.vl_cuda_stream_pool_size.restype = ctypes.c_int32

        if hasattr(lib, "vl_cuda_weight_upload_f32"):
            lib.vl_cuda_weight_upload_f32.argtypes = [
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.vl_cuda_weight_upload_f32.restype = ctypes.c_int32

            lib.vl_cuda_weight_upload_i8.argtypes = [
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.vl_cuda_weight_upload_i8.restype = ctypes.c_int32

            lib.vl_cuda_weight_free.argtypes = [ctypes.c_uint64]
            lib.vl_cuda_weight_free.restype = ctypes.c_int32

            lib.vl_cuda_weight_free_all.argtypes = []
            lib.vl_cuda_weight_free_all.restype = ctypes.c_int32

            lib.vl_cuda_linear_resident.argtypes = [
                ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.vl_cuda_linear_resident.restype = ctypes.c_int32

        if hasattr(lib, "vl_cuda_weight_upload_i4_g128"):
            lib.vl_cuda_weight_upload_i4_g128.argtypes = [
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.vl_cuda_weight_upload_i4_g128.restype = ctypes.c_int32

            lib.vl_cuda_weight_upload_fp4.argtypes = [
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.vl_cuda_weight_upload_fp4.restype = ctypes.c_int32

            lib.vl_cuda_vram_usage_bytes.argtypes = []
            lib.vl_cuda_vram_usage_bytes.restype = ctypes.c_size_t

    def _query_device(self) -> dict[str, Any]:
        assert self._lib is not None
        name_buf = ctypes.create_string_buffer(128)
        maj = ctypes.c_int32(0)
        min_v = ctypes.c_int32(0)
        vram = ctypes.c_size_t(0)
        cnt = self._lib.vl_cuda_device_info(
            name_buf, 128, ctypes.byref(maj), ctypes.byref(min_v), ctypes.byref(vram)
        )
        if cnt <= 0:
            return {"available": False}
        pool_sz = int(self._lib.vl_cuda_stream_pool_size())
        return {
            "available": True,
            "compute_capability": f"{maj.value}.{min_v.value}",
            "device_count": int(cnt),
            "device_name": name_buf.value.decode("utf-8", errors="replace"),
            "stream_pool_size": pool_sz,
            "vram_mib": int(vram.value // (1024 * 1024)),
        }

    @property
    def available(self) -> bool:
        return bool(self._device_info.get("available", False))

    @property
    def device_info(self) -> dict[str, Any]:
        return dict(self._device_info)

    def tiled_matmul_f32(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if not self.available or self._lib is None:
            raise RuntimeError("CUDA GPU substrate unavailable.")
        a_arr = np.ascontiguousarray(a, dtype=np.float32)
        b_arr = np.ascontiguousarray(b, dtype=np.float32)
        if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape[1] != b_arr.shape[0]:
            raise ValueError("Invalid matrix shapes for tiled_matmul_f32.")
        m, k = int(a_arr.shape[0]), int(a_arr.shape[1])
        n = int(b_arr.shape[1])
        if m == 0 or k == 0 or n == 0:
            raise ValueError("Zero-sized matrix dimension rejected in tiled_matmul_f32.")
        out = np.empty((m, n), dtype=np.float32)
        rc = self._lib.vl_cuda_tiled_matmul_f32(m, k, n, a_arr.ctypes.data, b_arr.ctypes.data, out.ctypes.data)
        if rc != 0:
            raise ValueError(f"vl_cuda_tiled_matmul_f32 failed (rc={rc}).")
        return out

    def rms_norm_f32(self, x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        if not self.available or self._lib is None:
            raise RuntimeError("CUDA GPU substrate unavailable.")
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        w_arr = np.ascontiguousarray(weight, dtype=np.float32)
        if x_arr.ndim < 1 or x_arr.size == 0 or int(x_arr.shape[-1]) == 0:
            raise ValueError("x must be >=1D non-empty float32 array in cuda rms_norm_f32.")
        cols = int(x_arr.shape[-1])
        rows = int(x_arr.size // cols)
        if w_arr.ndim != 1 or int(w_arr.shape[0]) != cols:
            raise ValueError("Weight length mismatch in cuda rms_norm_f32.")
        out = np.empty_like(x_arr)
        rc = self._lib.vl_cuda_rms_norm_f32(rows, cols, x_arr.ctypes.data, w_arr.ctypes.data, eps, out.ctypes.data)
        if rc != 0:
            raise ValueError(f"vl_cuda_rms_norm_f32 failed (rc={rc}).")
        return out

    def online_flash_reduce_f32(self, scores: np.ndarray, values: np.ndarray) -> np.ndarray:
        if not self.available or self._lib is None:
            raise RuntimeError("CUDA GPU substrate unavailable.")
        sc_arr = np.ascontiguousarray(scores, dtype=np.float32)
        v_arr = np.ascontiguousarray(values, dtype=np.float32)
        if sc_arr.ndim != 2 or v_arr.ndim != 2 or sc_arr.shape[1] != v_arr.shape[0]:
            raise ValueError("Invalid shapes for online_flash_reduce_f32.")
        q, k_len = int(sc_arr.shape[0]), int(sc_arr.shape[1])
        d_dim = int(v_arr.shape[1])
        if q == 0 or k_len == 0 or d_dim == 0:
            raise ValueError("Zero-sized dimension rejected in online_flash_reduce_f32.")
        out = np.empty((q, d_dim), dtype=np.float32)
        rc = self._lib.vl_cuda_online_flash_reduce_f32(
            q, k_len, d_dim, sc_arr.ctypes.data, v_arr.ctypes.data, out.ctypes.data
        )
        if rc != 0:
            raise ValueError(f"vl_cuda_online_flash_reduce_f32 failed (rc={rc}).")
        return out

    def release_arena(self) -> None:
        if self.available and self._lib is not None:
            rc = self._lib.vl_cuda_release_arena()
            if rc != 0:
                raise RuntimeError(f"vl_cuda_release_arena failed (rc={rc}).")

    @property
    def supports_resident_weights(self) -> bool:
        return bool(self.available and self._lib is not None and hasattr(self._lib, "vl_cuda_weight_upload_f32"))

    def upload_weight_f32(self, weight_nk: np.ndarray) -> tuple[int, int, int]:
        """Upload `[N, K]` float32 weight matrix once into RTX VRAM. Returns `(handle, N, K)`."""
        if not self.supports_resident_weights or self._lib is None:
            raise RuntimeError("CUDA resident weight substrate unavailable.")
        w_arr = np.ascontiguousarray(weight_nk, dtype=np.float32)
        if w_arr.ndim != 2 or w_arr.shape[0] == 0 or w_arr.shape[1] == 0:
            raise ValueError("weight_nk must be non-empty 2D float32 array [N, K].")
        n_out, k_in = int(w_arr.shape[0]), int(w_arr.shape[1])
        h = ctypes.c_uint64(0)
        rc = self._lib.vl_cuda_weight_upload_f32(n_out, k_in, w_arr.ctypes.data, ctypes.byref(h))
        if rc != 0:
            raise ValueError(f"vl_cuda_weight_upload_f32 failed (rc={rc}).")
        return int(h.value), n_out, k_in

    def upload_weight_i8(self, weight_nk: np.ndarray) -> tuple[int, int, int, float, np.ndarray]:
        """Per-row symmetric INT8 quantize `[N, K]` weight and upload into VRAM.
        Returns `(handle, N, K, frobenius_quant_err, per_row_l2_err)` for exact ErrorEnclosureCertificate bounds!
        """
        if not self.supports_resident_weights or self._lib is None:
            raise RuntimeError("CUDA resident weight substrate unavailable.")
        w_arr = np.ascontiguousarray(weight_nk, dtype=np.float32)
        if w_arr.ndim != 2 or w_arr.shape[0] == 0 or w_arr.shape[1] == 0:
            raise ValueError("weight_nk must be non-empty 2D float32 array [N, K].")
        if not np.isfinite(w_arr).all():
            raise ValueError("Non-finite weight in upload_weight_i8.")
        n_out, k_in = int(w_arr.shape[0]), int(w_arr.shape[1])
        max_abs = np.max(np.abs(w_arr), axis=1).astype(np.float32)
        raw_scales = (max_abs / np.float32(127.0)).astype(np.float32)
        scales = np.where(raw_scales > 0.0, raw_scales, np.float32(1.0)).astype(np.float32)
        q_i8 = np.clip(np.rint(w_arr / scales[:, None]), -127, 127).astype(np.int8)
        w_deq = q_i8.astype(np.float64) * scales[:, None].astype(np.float64)
        diff = w_arr.astype(np.float64) - w_deq
        row_l2_err = np.linalg.norm(diff, axis=1)
        frob_err = float(np.linalg.norm(row_l2_err))
        q_c = np.ascontiguousarray(q_i8, dtype=np.int8)
        s_c = np.ascontiguousarray(scales, dtype=np.float32)
        h = ctypes.c_uint64(0)
        rc = self._lib.vl_cuda_weight_upload_i8(n_out, k_in, q_c.ctypes.data, s_c.ctypes.data, ctypes.byref(h))
        if rc != 0:
            raise ValueError(f"vl_cuda_weight_upload_i8 failed (rc={rc}).")
        return int(h.value), n_out, k_in, frob_err, row_l2_err

    def linear_resident(self, handle: int, n_out: int, x_mk: np.ndarray) -> np.ndarray:
        """Compute `Y[M, N] = X[M, K] @ W[N, K]^T` using VRAM-resident weight handle `handle`."""
        if not self.supports_resident_weights or self._lib is None:
            raise RuntimeError("CUDA resident weight substrate unavailable.")
        x_arr = np.ascontiguousarray(x_mk, dtype=np.float32)
        if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0 or int(n_out) <= 0:
            raise ValueError("x_mk must be non-empty 2D float32 array [M, K] and n_out must be > 0.")
        m_rows, k_in = int(x_arr.shape[0]), int(x_arr.shape[1])
        n_dim = int(n_out)
        out = np.empty((m_rows, n_dim), dtype=np.float32)
        rc = self._lib.vl_cuda_linear_resident(
            ctypes.c_uint64(handle), m_rows, k_in, n_dim, x_arr.ctypes.data, out.ctypes.data
        )
        if rc != 0:
            raise ValueError(f"vl_cuda_linear_resident failed (rc={rc}).")
        return out

    @property
    def supports_resident_4bit(self) -> bool:
        return bool(self.available and self._lib is not None and hasattr(self._lib, "vl_cuda_weight_upload_i4_g128"))

    def vram_usage_bytes(self) -> int:
        if self.supports_resident_4bit and self._lib is not None:
            return int(self._lib.vl_cuda_vram_usage_bytes())
        return 0

    def upload_weight_i4_g128(
        self, weight_nk: np.ndarray, *, group_size: int = 128
    ) -> tuple[int, int, int, int, float, np.ndarray]:
        """Group-128 symmetric INT4 quantize `[N, K]` weight and upload into VRAM.
        Returns `(handle, N, K, vram_bytes, frob_err, row_l2_err)`.
        """
        if not self.supports_resident_4bit or self._lib is None:
            raise RuntimeError("CUDA 4-bit resident weight substrate unavailable.")
        packed, scales, deq, frob_err, row_l2_err = quantize_i4_grouped(weight_nk, group_size=group_size)
        n_out, k_in = int(deq.shape[0]), int(deq.shape[1])
        h = ctypes.c_uint64(0)
        rc = self._lib.vl_cuda_weight_upload_i4_g128(
            n_out, k_in, group_size, packed.ctypes.data, scales.ctypes.data, ctypes.byref(h)
        )
        if rc != 0:
            raise ValueError(f"vl_cuda_weight_upload_i4_g128 failed (rc={rc}).")
        vram_bytes = int(packed.nbytes + scales.nbytes)
        return int(h.value), n_out, k_in, vram_bytes, frob_err, row_l2_err

    def upload_weight_fp4(
        self, weight_nk: np.ndarray, *, group_size: int = 16
    ) -> tuple[int, int, int, int, float, np.ndarray]:
        """Quantize `[N, K]` weight to OCP/NVIDIA FP4 `E2M1` (`group_size=16|32`) and upload into VRAM."""
        if not self.supports_resident_4bit or self._lib is None:
            raise RuntimeError("CUDA 4-bit resident weight substrate unavailable.")
        packed, scales, deq, frob_err, row_l2_err = quantize_fp4_e2m1_grouped(weight_nk, group_size=group_size)
        n_out, k_in = int(deq.shape[0]), int(deq.shape[1])
        h = ctypes.c_uint64(0)
        rc = self._lib.vl_cuda_weight_upload_fp4(
            n_out, k_in, group_size, packed.ctypes.data, scales.ctypes.data, ctypes.byref(h)
        )
        if rc != 0:
            raise ValueError(f"vl_cuda_weight_upload_fp4 failed (rc={rc}).")
        vram_bytes = int(packed.nbytes + scales.nbytes)
        return int(h.value), n_out, k_in, vram_bytes, frob_err, row_l2_err

    def upload_weight_fp4_raw(
        self, packed_u8: np.ndarray, scales_f32: np.ndarray, *, k_in: int, group_size: int = 16
    ) -> tuple[int, int, int, int]:
        """Upload pre-packed wire `NVFP4`/`MXFP4` bytes directly into VRAM with ZERO host FP32 expansion!"""
        if not self.supports_resident_4bit or self._lib is None:
            raise RuntimeError("CUDA 4-bit resident weight substrate unavailable.")
        if isinstance(k_in, bool) or not isinstance(k_in, int) or k_in < 1:
            raise ValueError("k_in must be a positive integer.")
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
            raise ValueError("group_size must be a positive integer.")
        p_arr = np.ascontiguousarray(packed_u8, dtype=np.uint8)
        s_arr = np.ascontiguousarray(scales_f32, dtype=np.float32)
        if p_arr.ndim != 2 or s_arr.ndim != 2 or p_arr.shape[0] == 0 or p_arr.shape[0] != s_arr.shape[0]:
            raise ValueError("Invalid shapes for upload_weight_fp4_raw.")
        if not np.isfinite(s_arr).all():
            raise ValueError("Non-finite scales in upload_weight_fp4_raw.")
        n_out = int(p_arr.shape[0])
        if p_arr.shape[1] != (k_in + 1) // 2 or s_arr.shape[1] != (k_in + group_size - 1) // group_size:
            raise ValueError("Packed width or group scale count mismatch in upload_weight_fp4_raw.")
        h = ctypes.c_uint64(0)
        rc = self._lib.vl_cuda_weight_upload_fp4(
            n_out, k_in, group_size, p_arr.ctypes.data, s_arr.ctypes.data, ctypes.byref(h)
        )
        if rc != 0:
            raise ValueError(f"vl_cuda_weight_upload_fp4 failed (rc={rc}).")
        return int(h.value), n_out, k_in, int(p_arr.nbytes + s_arr.nbytes)

    def free_weight(self, handle: int) -> None:
        if self.supports_resident_weights and self._lib is not None:
            self._lib.vl_cuda_weight_free(ctypes.c_uint64(handle))

    def free_all_weights(self) -> None:
        if self.supports_resident_weights and self._lib is not None:
            self._lib.vl_cuda_weight_free_all()


@dataclass
class _PoolEntry:
    key: str
    quant_mode: str
    group_size: int
    n_out: int
    k_in: int
    vram_bytes: int
    pinned: bool
    cuda_handle: int | None
    cpu_weight: np.ndarray | None
    row_l2_err: np.ndarray | None
    frob_err: float
    in_flight: int = 0


def _normalize_quant_spec(quant_mode: str, group_size: int | None) -> tuple[str, int]:
    qmode = str(quant_mode).strip().lower()
    if qmode in ("fp32", "int8"):
        return qmode, 0
    if qmode in ("int4", "i4_g128"):
        gs = 128 if group_size is None else group_size
        if isinstance(gs, bool) or not isinstance(gs, int) or gs < 1:
            raise ValueError("group_size must be a positive integer.")
        return "int4", int(gs)
    if qmode in ("fp4", "nvfp4", "mxfp4"):
        gs = (32 if qmode == "mxfp4" else 16) if group_size is None else group_size
        if isinstance(gs, bool) or not isinstance(gs, int) or gs < 1:
            raise ValueError("group_size must be a positive integer.")
        return "fp4", int(gs)
    raise ValueError(f"Unsupported quant_mode {quant_mode!r}.")


class VramResidentPool:
    r"""Thread-safe byte-budgeted LRU VRAM pool for Stage 5 thin-weight streaming (`M5.1`).

    Supports `fp32`, `int8`, `int4` (group-128), and `fp4` (OCP `E2M1` group-16/32) resident
    handles on RTX CUDA with seamless CPU fallback on non-CUDA hosts. Pins shared weights
    when requested and LRU-evicts cold unpinned `(layer, expert)` handles strictly within
    `max_vram_bytes`, coordinating safely around `in_flight` handles without leaks or recursion.
    """

    def __init__(
        self,
        *,
        max_vram_bytes: int = int(5.5 * (1024**3)),
        use_cuda: bool = True,
        bridge: CudaKernelBridge | None = None,
        wait_timeout_seconds: float = 10.0,
    ) -> None:
        if isinstance(max_vram_bytes, bool) or not isinstance(max_vram_bytes, int) or max_vram_bytes < 1:
            raise ValueError("max_vram_bytes must be a positive integer.")
        self.max_vram_bytes = int(max_vram_bytes)
        self._wait_timeout_seconds = float(wait_timeout_seconds)
        self._bridge = bridge if bridge is not None else CUDA_BRIDGE
        self._use_cuda = bool(use_cuda and self._bridge.supports_resident_weights)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._entries: OrderedDict[str, _PoolEntry] = OrderedDict()
        self.vram_used_bytes: int = 0
        self.vram_peak_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    @property
    def on_gpu(self) -> bool:
        return self._use_cuda

    def _evict_for(
        self,
        needed_bytes: int,
        *,
        reuse_spec: tuple[str, str, int] | None = None,
    ) -> _PoolEntry | None:
        if needed_bytes > self.max_vram_bytes:
            raise MemoryError(
                f"Weight requires {needed_bytes} bytes, exceeding pool budget {self.max_vram_bytes}."
            )
        deadline = time.monotonic() + self._wait_timeout_seconds
        while self.vram_used_bytes + needed_bytes > self.max_vram_bytes:
            if reuse_spec is not None:
                rk, rq, rg = reuse_spec
                ex = self._entries.get(rk)
                if ex is not None and ex.quant_mode == rq and ex.group_size == rg:
                    return ex
            victim_key: str | None = None
            has_unpinned_in_flight = False
            pinned_bytes = 0
            for k, entry in self._entries.items():
                if entry.pinned:
                    pinned_bytes += entry.vram_bytes
                    continue
                if entry.in_flight == 0:
                    victim_key = k
                    break
                has_unpinned_in_flight = True
            if victim_key is not None:
                self._remove_locked(victim_key, count_eviction=True)
                continue
            if pinned_bytes + needed_bytes > self.max_vram_bytes or not has_unpinned_in_flight:
                raise MemoryError(
                    f"All resident weights are pinned or un-evictable ({self.vram_used_bytes}/{self.max_vram_bytes} bytes); "
                    f"cannot admit {needed_bytes} bytes."
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise MemoryError(
                    f"Timed out waiting for in-flight VRAM slots ({self.vram_used_bytes}/{self.max_vram_bytes} bytes) "
                    f"to admit {needed_bytes} bytes."
                )
            self._cond.wait(timeout=remaining)
        return None

    def _remove_locked(self, key: str, *, count_eviction: bool) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        if entry.cuda_handle is not None:
            self._bridge.free_weight(entry.cuda_handle)
        self.vram_used_bytes = max(0, self.vram_used_bytes - entry.vram_bytes)
        if count_eviction:
            self.evictions += 1
        self._cond.notify_all()

    def _put_or_get_internal(
        self,
        key: str,
        weight_loader: Any,
        *,
        quant_mode: str = "int4",
        group_size: int | None = None,
        pinned: bool = False,
        acquire_in_flight: bool = False,
        replace: bool = False,
    ) -> _PoolEntry:
        qmode, gs = _normalize_quant_spec(quant_mode, group_size)
        with self._lock:
            existing = self._entries.get(key)
            if not replace and existing is not None and existing.quant_mode == qmode and existing.group_size == gs:
                self._entries.move_to_end(key)
                if pinned:
                    existing.pinned = True
                if acquire_in_flight:
                    existing.in_flight += 1
                self.hits += 1
                return existing
            self.misses += 1

        w_nk = np.ascontiguousarray(weight_loader() if callable(weight_loader) else weight_loader, dtype=np.float32)
        if w_nk.ndim != 2 or w_nk.shape[0] == 0 or w_nk.shape[1] == 0:
            raise ValueError("Weight matrix must be non-empty 2D [N, K].")
        if not np.isfinite(w_nk).all():
            raise ValueError("Non-finite weight in VramResidentPool.put_or_get.")
        n_out, k_in = int(w_nk.shape[0]), int(w_nk.shape[1])

        # Perform quantization outside lock so concurrent threads aren't serialized on CPU work
        row_l2_err: np.ndarray | None = None
        frob_err = 0.0
        packed: np.ndarray | None = None
        scales: np.ndarray | None = None
        q_i8: np.ndarray | None = None
        deq_cpu: np.ndarray | None = None

        if qmode == "fp32":
            est_bytes = int(w_nk.nbytes)
            deq_cpu = w_nk
        elif qmode == "int8":
            max_abs = np.max(np.abs(w_nk), axis=1).astype(np.float32)
            raw_scales = (max_abs / np.float32(127.0)).astype(np.float32)
            scales = np.where(raw_scales > 0.0, raw_scales, np.float32(1.0)).astype(np.float32)
            q_i8 = np.ascontiguousarray(np.clip(np.rint(w_nk / scales[:, None]), -127, 127), dtype=np.int8)
            deq64 = q_i8.astype(np.float64) * scales[:, None].astype(np.float64)
            row_l2_err = np.linalg.norm(w_nk.astype(np.float64) - deq64, axis=1)
            frob_err = float(np.linalg.norm(row_l2_err))
            deq_cpu = deq64.astype(np.float32)
            est_bytes = n_out * k_in + n_out * 4
        elif qmode == "int4":
            packed, scales, deq_cpu, frob_err, row_l2_err = quantize_i4_grouped(w_nk, group_size=gs)
            est_bytes = int(packed.nbytes + scales.nbytes)
        else:
            packed, scales, deq_cpu, frob_err, row_l2_err = quantize_fp4_e2m1_grouped(w_nk, group_size=gs)
            est_bytes = int(packed.nbytes + scales.nbytes)

        with self._lock:
            # Double-check after reacquiring lock: reuse if a concurrent thread already admitted identical (key, qmode, gs),
            # unless `replace=True` explicitly requests replacing stale weights after in-flight kernels finish!
            replace_deadline = time.monotonic() + self._wait_timeout_seconds
            while True:
                existing = self._entries.get(key)
                if existing is None:
                    break
                if not replace and existing.quant_mode == qmode and existing.group_size == gs:
                    self._entries.move_to_end(key)
                    if pinned:
                        existing.pinned = True
                    if acquire_in_flight:
                        existing.in_flight += 1
                    return existing
                if existing.in_flight == 0:
                    self._remove_locked(key, count_eviction=False)
                    break
                rem_rep = replace_deadline - time.monotonic()
                if rem_rep <= 0.0:
                    raise MemoryError(f"Timed out waiting for in-flight entry {key!r} to finish before replacement.")
                self._cond.wait(timeout=rem_rep)

            reused = self._evict_for(est_bytes, reuse_spec=(None if replace else (key, qmode, gs)))
            if reused is not None:
                self._entries.move_to_end(key)
                if pinned:
                    reused.pinned = True
                if acquire_in_flight:
                    reused.in_flight += 1
                return reused

            # Re-verify no concurrent waiter inserted `key` while we waited inside `_evict_for`
            existing = self._entries.get(key)
            if not replace and existing is not None and existing.quant_mode == qmode and existing.group_size == gs:
                self._entries.move_to_end(key)
                if pinned:
                    existing.pinned = True
                if acquire_in_flight:
                    existing.in_flight += 1
                return existing
            if existing is not None:
                if existing.in_flight > 0:
                    raise MemoryError(f"Concurrent in-flight entry {key!r} cannot be replaced safely.")
                self._remove_locked(key, count_eviction=False)

            cuda_handle: int | None = None
            cpu_weight: np.ndarray | None = None
            if qmode == "fp32":
                if self._use_cuda:
                    cuda_handle, _, _ = self._bridge.upload_weight_f32(w_nk)
                else:
                    cpu_weight = deq_cpu
            elif qmode == "int8":
                if self._use_cuda:
                    assert q_i8 is not None and scales is not None and self._bridge._lib is not None
                    h = ctypes.c_uint64(0)
                    rc = self._bridge._lib.vl_cuda_weight_upload_i8(
                        n_out, k_in, q_i8.ctypes.data, scales.ctypes.data, ctypes.byref(h)
                    )
                    if rc != 0:
                        raise ValueError(f"vl_cuda_weight_upload_i8 failed (rc={rc}).")
                    cuda_handle = int(h.value)
                else:
                    cpu_weight = deq_cpu
            elif qmode == "int4":
                assert packed is not None and scales is not None
                if self._use_cuda and self._bridge.supports_resident_4bit:
                    h = ctypes.c_uint64(0)
                    assert self._bridge._lib is not None
                    rc = self._bridge._lib.vl_cuda_weight_upload_i4_g128(
                        n_out, k_in, gs, packed.ctypes.data, scales.ctypes.data, ctypes.byref(h)
                    )
                    if rc != 0:
                        raise ValueError(f"vl_cuda_weight_upload_i4_g128 failed (rc={rc}).")
                    cuda_handle = int(h.value)
                else:
                    cpu_weight = deq_cpu
            else:
                assert packed is not None and scales is not None
                if self._use_cuda and self._bridge.supports_resident_4bit:
                    cuda_handle, _, _, _ = self._bridge.upload_weight_fp4_raw(
                        packed, scales, k_in=k_in, group_size=gs
                    )
                else:
                    cpu_weight = deq_cpu

            entry = _PoolEntry(
                key=key,
                quant_mode=qmode,
                group_size=gs,
                n_out=n_out,
                k_in=k_in,
                vram_bytes=est_bytes,
                pinned=pinned,
                cuda_handle=cuda_handle,
                cpu_weight=cpu_weight,
                row_l2_err=row_l2_err,
                frob_err=frob_err,
                in_flight=1 if acquire_in_flight else 0,
            )
            self._entries[key] = entry
            self.vram_used_bytes += est_bytes
            self.vram_peak_bytes = max(self.vram_peak_bytes, self.vram_used_bytes)
            return entry

    def put_or_get(
        self,
        key: str,
        weight_loader: Any,
        *,
        quant_mode: str = "int4",
        group_size: int | None = None,
        pinned: bool = False,
        replace: bool = False,
    ) -> _PoolEntry:
        """Fetch resident entry by `key`, or quantize/upload via `weight_loader()` on miss (or when `replace=True`)."""
        return self._put_or_get_internal(
            key,
            weight_loader,
            quant_mode=quant_mode,
            group_size=group_size,
            pinned=pinned,
            acquire_in_flight=False,
            replace=replace,
        )

    def linear(
        self,
        key: str,
        x_mk: np.ndarray,
        weight_loader: Any = None,
        *,
        quant_mode: str = "int4",
        group_size: int | None = None,
        pinned: bool = False,
    ) -> np.ndarray:
        """Compute `Y[M, N] = X[M, K] @ W[N, K]^T` from resident pool (loading lazily if needed)."""
        qmode, gs = _normalize_quant_spec(quant_mode, group_size)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and (
                weight_loader is None or (entry.quant_mode == qmode and entry.group_size == gs)
            ):
                self._entries.move_to_end(key)
                self.hits += 1
                entry.in_flight += 1
            else:
                entry = None
        if entry is None:
            if weight_loader is None:
                raise KeyError(f"Weight key {key!r} not resident in VramResidentPool.")
            entry = self._put_or_get_internal(
                key,
                weight_loader,
                quant_mode=quant_mode,
                group_size=group_size,
                pinned=pinned,
                acquire_in_flight=True,
            )
        try:
            x_arr = np.ascontiguousarray(x_mk, dtype=np.float32)
            if entry.cuda_handle is not None:
                return self._bridge.linear_resident(entry.cuda_handle, entry.n_out, x_arr)
            assert entry.cpu_weight is not None
            return np.ascontiguousarray(x_arr @ entry.cpu_weight.T, dtype=np.float32)
        finally:
            with self._lock:
                entry.in_flight = max(0, entry.in_flight - 1)
                self._cond.notify_all()

    def evict(self, key: str) -> None:
        with self._lock:
            self._remove_locked(key, count_eviction=False)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cuda_vram_reported_bytes": self._bridge.vram_usage_bytes() if self._use_cuda else 0,
                "evictions": self.evictions,
                "hits": self.hits,
                "max_vram_bytes": self.max_vram_bytes,
                "misses": self.misses,
                "on_gpu": self._use_cuda,
                "resident_count": len(self._entries),
                "vram_peak_bytes": self.vram_peak_bytes,
                "vram_used_bytes": self.vram_used_bytes,
            }

    def close(self) -> None:
        with self._lock:
            keys = list(self._entries.keys())
            for k in keys:
                self._remove_locked(k, count_eviction=False)
            self._cond.notify_all()

    def __enter__(self) -> VramResidentPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


CUDA_BRIDGE = CudaKernelBridge()
