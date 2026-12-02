r"""Stage 5 Universal `WeightProvider`, All-Format Wire Codecs (`FP8`/`NVFP4`/`MXFP4`/`AWQ`/`BF16`),
Fused-3D MoE Slicing, 5-Axis 2026 Frontier Architecture Registry, Composable Primitives
(`GDN`, `ShortConv`, `mHC`), and `ProceduralGroundWeightProvider` (`adapters/intelligence/weight_store.py`).

Governing Factorization:
$$\mathcal{M} = \text{Container} \times \text{WireQuant} \times \text{TokenMixer} \times \text{Residual} \times \text{FFN}$$
$$\mathcal{W}: (\text{tensor\_name},\; \text{slice\_spec},\; \text{precision\_mode}) \longrightarrow \texttt{ResidentWeightHandle} \cup \texttt{Refusal}.$$
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Protocol

import numpy as np

from adapters.cuda import VramResidentPool, dequantize_fp4_e2m1_grouped
from adapters.intelligence import IntelligenceError, SafetensorsRangeReader
from adapters.intelligence.inference import ShardedSafetensorsRangeMemory
from vl.accel import BRIDGE
from vl.canonical import domain_digest, sha256_hex
from vl.perception import ActiveStreamObserver, ModelGroundContract, StreamRoute

# Precomputed 256-entry OCP FP8 E4M3 lookup table (exact IEEE/OCP semantics; 0x7F/0xFF -> NaN)
def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for u in range(256):
        if u in (0x7F, 0xFF):
            lut[u] = np.float32("nan")
            continue
        sign = -1.0 if (u & 0x80) else 1.0
        exp = (u >> 3) & 0x0F
        mant = u & 0x07
        if exp == 0:
            lut[u] = np.float32(sign * (2.0**-6) * (mant / 8.0))
        else:
            lut[u] = np.float32(sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0))
    return lut


FP8_E4M3_LUT: np.ndarray = _build_fp8_e4m3_lut()
RTX4060_SAFE_VRAM_CAP_BYTES: int = int(6.80 * (1024**3))


# ============================================================================
# 1. Unified `WeightProvider` Protocol
# ============================================================================


class WeightProvider(Protocol):
    """Source-agnostic weight acquisition contract shared by HTTP streaming and procedural Grounds."""

    def fetch_weight(self, name: str) -> tuple[np.ndarray, dict[str, Any]]: ...

    def fetch_rows(self, name: str, row_indices: Sequence[int]) -> tuple[np.ndarray, dict[str, Any]]: ...

    def fetch_expert_slice(self, name: str, expert_idx: int) -> tuple[np.ndarray, dict[str, Any]]: ...

    def inspect_architecture(self) -> dict[str, Any]: ...

    def stats(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


# ============================================================================
# 2. All-Format Wire Decoders (`BF16`, `F16`, `FP8`, `NVFP4`/`MXFP4`, `AWQ`/`GPTQ`)
# ============================================================================


def dequant_ue8m0_bytes(scale_bytes: np.ndarray) -> np.ndarray:
    """Decode OCP `UE8M0` exponent bytes (`2^(u - 127)`, `0xFF -> NaN`) into float32."""
    u = np.asarray(scale_bytes, dtype=np.uint8)
    out = np.ldexp(np.ones(u.shape, dtype=np.float32), u.astype(np.int32) - 127)
    out = np.where(u == np.uint8(0xFF), np.float32("nan"), out)
    return np.ascontiguousarray(out, dtype=np.float32)


def decode_fp8_e4m3_block(
    q_bytes: bytes | memoryview | np.ndarray,
    shape: tuple[int, ...],
    *,
    scales: np.ndarray | None = None,
    scale_dtype: str = "F32",
    block_rows: int = 128,
    block_cols: int = 128,
) -> np.ndarray:
    """Decode OCP `F8_E4M3` tensor with optional block-wise FP32 (`weight_scale_inv`) or `UE8M0` scales."""
    if (
        isinstance(block_rows, bool)
        or not isinstance(block_rows, int)
        or block_rows < 1
        or isinstance(block_cols, bool)
        or not isinstance(block_cols, int)
        or block_cols < 1
    ):
        raise IntelligenceError("block_rows and block_cols must be positive integers.")
    try:
        raw_u8 = (
            np.asarray(q_bytes, dtype=np.uint8).reshape(shape)
            if isinstance(q_bytes, np.ndarray)
            else np.frombuffer(q_bytes, dtype=np.uint8).reshape(shape)
        )
    except ValueError as exc:
        raise IntelligenceError(f"FP8 E4M3 byte length mismatch for shape {shape}: {exc}") from exc
    if scales is not None and scale_dtype == "UE8M0" and len(shape) == 2:
        # Fast native Rust `vl-core` block decoder for any 2D UE8M0 block grid!
        s_u8 = np.ascontiguousarray(scales, dtype=np.uint8)
        try:
            return np.ascontiguousarray(
                BRIDGE.dequant_f8_e4m3_ue8m0_f32(raw_u8, s_u8, block_rows, block_cols),
                dtype=np.float32,
            )
        except ValueError as exc:
            raise IntelligenceError(str(exc)) from exc
    vals = FP8_E4M3_LUT[raw_u8]
    if not np.isfinite(vals).all():
        raise IntelligenceError("Non-finite FP8 E4M3 byte encountered during wire decode.")
    if scales is None:
        return np.ascontiguousarray(vals, dtype=np.float32)
    sc = dequant_ue8m0_bytes(scales) if scale_dtype == "UE8M0" else np.asarray(scales, dtype=np.float32)
    if not np.isfinite(sc).all():
        raise IntelligenceError("Non-finite FP8 block scale encountered.")
    if sc.ndim == 0 or sc.size == 1:
        return np.ascontiguousarray(vals * float(sc.reshape(-1)[0]), dtype=np.float32)
    if vals.ndim != 2 or sc.ndim != 2:
        raise IntelligenceError("Block-scaled FP8 decoding requires 2D weights and 2D scales.")
    rows, cols = vals.shape
    if rows == 0 or cols == 0:
        return np.ascontiguousarray(vals, dtype=np.float32)
    br = np.arange(rows) // block_rows
    bc = np.arange(cols) // block_cols
    if br[-1] >= sc.shape[0] or bc[-1] >= sc.shape[1]:
        raise IntelligenceError("FP8 block scale tensor is smaller than weight block grid.")
    return np.ascontiguousarray(vals * sc[np.ix_(br, bc)], dtype=np.float32)


def decode_packed_int4_awq_gptq(
    qweight_i32: np.ndarray,
    scales_f32: np.ndarray,
    *,
    qzeros_i32: np.ndarray | None = None,
    group_size: int = 128,
    zero_point_default: float = 8.0,
) -> np.ndarray:
    """Decode packed `AWQ`/`GPTQ` INT4 (`int32` holding 8 4-bit unsigned nibbles along K) -> `[N, K]` FP32.

    Convention: `qweight_i32` has shape `[N, K // 8]` (8 contiguous 4-bit nibbles per uint32 word,
    LSB first), `scales_f32` has shape `[N, ceil(K / group_size)]`, optional `qzeros_i32` has shape
    `[N, ceil(num_groups / 8)]` or unpacked `[N, num_groups]`.
    """
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise IntelligenceError("group_size must be a positive integer.")
    if not math.isfinite(float(zero_point_default)):
        raise IntelligenceError("zero_point_default must be finite.")
    qw_raw = np.ascontiguousarray(qweight_i32)
    if qw_raw.dtype not in (np.int32, np.uint32):
        raise IntelligenceError(f"qweight_i32 must have int32 or uint32 dtype, got {qw_raw.dtype}.")
    qw = qw_raw.view(np.uint32)
    sc = np.ascontiguousarray(scales_f32, dtype=np.float32)
    if qw.ndim != 2 or sc.ndim != 2 or qw.shape[0] == 0 or qw.shape[0] != sc.shape[0]:
        raise IntelligenceError("Invalid shapes for packed AWQ/GPTQ INT4 decode.")
    if not np.isfinite(sc).all():
        raise IntelligenceError("Non-finite scales in packed AWQ/GPTQ INT4 decode.")
    n_out, packed_k = int(qw.shape[0]), int(qw.shape[1])
    k_in = packed_k * 8
    shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
    unpacked = ((qw[:, :, None] >> shifts[None, None, :]) & np.uint32(0x0F)).reshape(n_out, k_in).astype(np.float32)

    num_groups = (k_in + group_size - 1) // group_size
    if sc.shape[1] != num_groups:
        raise IntelligenceError(f"Expected {num_groups} scale groups for K={k_in}, got {sc.shape[1]}.")
    grp_idx = np.arange(k_in) // group_size
    if qzeros_i32 is None:
        zeros = np.full((n_out, num_groups), float(zero_point_default), dtype=np.float32)
    else:
        qz = np.asarray(qzeros_i32)
        if qz.shape == (n_out, num_groups):
            zeros = qz.astype(np.float32)
            if not np.isfinite(zeros).all():
                raise IntelligenceError("Non-finite qzeros in packed AWQ/GPTQ INT4 decode.")
        else:
            if qz.ndim != 2 or qz.shape[0] != n_out or qz.dtype not in (np.int32, np.uint32):
                raise IntelligenceError("Packed qzeros_i32 must be 2D int32/uint32 with matching row count.")
            qz_u32 = np.ascontiguousarray(qz).view(np.uint32)
            qz_unp = ((qz_u32[:, :, None] >> shifts[None, None, :]) & np.uint32(0x0F)).reshape(n_out, -1)
            if qz_unp.shape[1] < num_groups:
                raise IntelligenceError("Packed qzeros_i32 has fewer zero-point groups than required.")
            zeros = qz_unp[:, :num_groups].astype(np.float32)
    return np.ascontiguousarray((unpacked - zeros[:, grp_idx]) * sc[:, grp_idx], dtype=np.float32)


def decode_wire_tensor(
    raw: bytes | memoryview,
    dtype: str,
    shape: tuple[int, ...],
    *,
    scales: np.ndarray | None = None,
    scale_dtype: str = "F32",
    qzeros: np.ndarray | None = None,
    group_size: int | None = None,
    block_rows: int = 128,
    block_cols: int = 128,
) -> np.ndarray:
    """Universal Stage 5 wire decoder covering standard, FP8, NVFP4, MXFP4, and AWQ/GPTQ tensors."""
    dt = dtype.upper()
    if dt in ("F32", "F64", "F16", "BF16", "U8", "I32", "I64"):
        return SafetensorsRangeReader.decode_tensor_bytes(raw, dt, shape)
    if dt in ("F8_E4M3", "FP8_E4M3", "FP8"):
        return decode_fp8_e4m3_block(
            raw, shape, scales=scales, scale_dtype=scale_dtype, block_rows=block_rows, block_cols=block_cols
        )
    if dt in ("NVFP4", "MXFP4", "F4", "FP4_E2M1"):
        if len(shape) != 2 or int(shape[0]) < 1 or int(shape[1]) < 1:
            raise IntelligenceError(f"{dt} decode requires non-empty 2D logical shape [N, K].")
        n_out, k_in = int(shape[0]), int(shape[1])
        gs = (32 if dt == "MXFP4" else 16) if group_size is None else group_size
        if isinstance(gs, bool) or not isinstance(gs, int) or gs < 1:
            raise IntelligenceError("group_size must be a positive integer.")
        k_packed = (k_in + 1) // 2
        try:
            packed = np.frombuffer(raw, dtype=np.uint8).reshape(n_out, k_packed)
        except ValueError as exc:
            raise IntelligenceError(f"{dt} raw byte length mismatch for shape {shape}: {exc}") from exc
        if scales is None:
            num_groups = (k_in + gs - 1) // gs
            sc = np.ones((n_out, num_groups), dtype=np.float32)
        elif scale_dtype == "UE8M0":
            sc = dequant_ue8m0_bytes(scales)
        elif scale_dtype in ("F8_E4M3", "FP8_E4M3"):
            sc = FP8_E4M3_LUT[np.asarray(scales, dtype=np.uint8)]
        else:
            sc = np.asarray(scales, dtype=np.float32)
        if not np.isfinite(sc).all():
            raise IntelligenceError(f"Non-finite block scale encountered in {dt} wire decode.")
        try:
            return dequantize_fp4_e2m1_grouped(packed, sc, k_in=k_in, group_size=gs)
        except ValueError as exc:
            raise IntelligenceError(str(exc)) from exc
    if dt in ("AWQ_INT4", "GPTQ_INT4"):
        if len(shape) != 2 or scales is None or int(shape[0]) < 1 or int(shape[1]) < 1:
            raise IntelligenceError(f"{dt} decode requires non-empty [N, K] shape and group scales.")
        n_out, k_in = int(shape[0]), int(shape[1])
        if k_in % 8 != 0:
            raise IntelligenceError(f"{dt} K dimension must be divisible by 8, got {k_in}.")
        try:
            qw = np.frombuffer(raw, dtype="<i4").reshape(n_out, k_in // 8)
        except ValueError as exc:
            raise IntelligenceError(f"{dt} raw byte length mismatch for shape {shape}: {exc}") from exc
        return decode_packed_int4_awq_gptq(
            qw, scales, qzeros_i32=qzeros, group_size=128 if group_size is None else group_size
        )
    raise IntelligenceError(f"Unsupported wire tensor dtype {dtype!r}.")


def slice_fused_3d_expert_offsets(
    tensor_meta: Mapping[str, Any], expert_idx: int
) -> tuple[int, int, tuple[int, int], str]:
    """Compute exact byte-range `[rel_lo, rel_hi)` of expert `expert_idx` inside a fused 3D MoE tensor `[E, D_out, D_in]`."""
    shape = tuple(int(s) for s in tensor_meta["shape"])
    if len(shape) != 3:
        raise IntelligenceError(f"Expected 3D fused MoE tensor [E, D_out, D_in], got shape {shape}.")
    num_experts, d_out, d_in = shape
    if isinstance(expert_idx, bool) or not isinstance(expert_idx, int) or not (0 <= expert_idx < num_experts):
        raise IntelligenceError(f"expert_idx {expert_idx} out of bounds for num_experts={num_experts}.")
    lo, hi = int(tensor_meta["offsets"][0]), int(tensor_meta["offsets"][1])
    total_bytes = hi - lo
    if total_bytes % num_experts != 0:
        raise IntelligenceError("Fused 3D MoE tensor byte length is not divisible by num_experts.")
    expert_bytes = total_bytes // num_experts
    e_lo = lo + expert_idx * expert_bytes
    e_hi = e_lo + expert_bytes
    return e_lo, e_hi, (d_out, d_in), str(tensor_meta["dtype"])


# ============================================================================
# 3. 5-Axis Composable 2026 Frontier Architecture Registry & 8 GB VRAM Budgeter
# ============================================================================


def unwrap_text_config(config: Mapping[str, Any]) -> tuple[dict[str, Any], bool, str]:
    """Unwrap VLM `text_config` wrapper (Qwen3.5/3.8, GLM-5.3, DeepSeek-V4.1, Gemma 3/4) cleanly."""
    if isinstance(config.get("text_config"), Mapping):
        inner = dict(config["text_config"])
        if "model_type" not in inner and "model_type" in config:
            inner["model_type"] = config["model_type"]
        if "quantization_config" not in inner and "quantization_config" in config:
            inner["quantization_config"] = config["quantization_config"]
        return inner, True, "model.language_model."
    return dict(config), False, "model."


def inspect_model_architecture(
    config: Mapping[str, Any],
    *,
    tensor_names: Sequence[str] | None = None,
    total_model_bytes: int | None = None,
    vram_cap_bytes: int = RTX4060_SAFE_VRAM_CAP_BYTES,
) -> dict[str, Any]:
    """Classify ANY 2024-2026 open model along the 5 orthogonal axes + compute 8 GB RTX 4060 VRAM budget."""
    if isinstance(vram_cap_bytes, bool) or not isinstance(vram_cap_bytes, int) or vram_cap_bytes < 1:
        raise IntelligenceError("vram_cap_bytes must be a positive integer.")
    if tensor_names is not None and isinstance(tensor_names, (str, bytes)):
        raise IntelligenceError("tensor_names must be a sequence of tensor name strings, not str/bytes.")
    text_cfg, is_multimodal, default_prefix = unwrap_text_config(config)
    model_type = str(text_cfg.get("model_type") or config.get("model_type") or "unknown").lower()

    # Axis 1: Container
    container = "multimodal_text_config" if is_multimodal else "standard_text"

    # Axis 2: WireQuant
    qcfg = text_cfg.get("quantization_config") or config.get("quantization_config") or {}
    qmethod = str(qcfg.get("quant_method") or qcfg.get("quant_algo") or "").lower()
    dtype_str = str(text_cfg.get("torch_dtype") or config.get("torch_dtype") or "bfloat16").lower()
    if "nvfp4" in qmethod or "fp4" in qmethod:
        wire_quant = "nvfp4"
    elif "mxfp4" in qmethod:
        wire_quant = "mxfp4"
    elif "fp8" in qmethod or "f8_e4m3" in dtype_str:
        wire_quant = "fp8_block"
    elif "awq" in qmethod:
        wire_quant = "awq_int4"
    elif "gptq" in qmethod:
        wire_quant = "gptq_int4"
    elif "bfloat16" in dtype_str or dtype_str == "bf16":
        wire_quant = "bf16"
    elif "float16" in dtype_str or dtype_str == "f16":
        wire_quant = "f16"
    elif "float32" in dtype_str or dtype_str == "f32":
        wire_quant = "f32"
    else:
        wire_quant = "bf16"

    # Axis 3: TokenMixer
    layer_types = text_cfg.get("layer_types") or []
    layer_types_l = (
        [str(lt).lower() for lt in layer_types]
        if isinstance(layer_types, Sequence) and not isinstance(layer_types, (str, bytes))
        else []
    )
    has_gdn = any("linear_attention" in lt or "deltanet" in lt or "gdn" in lt for lt in layer_types_l) or (
        "linear_num_key_heads" in text_cfg
        or "linear_conv_kernel_dim" in text_cfg
        or model_type.startswith(("qwen4_exp", "qwen3_5"))
    )
    has_mla = (
        text_cfg.get("kv_lora_rank") is not None
        or text_cfg.get("q_lora_rank") is not None
        or model_type.startswith(("deepseek_v41", "deepseek_v3", "glm5_next", "ernie5_5_moe"))
    )
    has_shortconv = any("conv" in lt or "ssm" in lt for lt in layer_types_l) or model_type in ("lfm3", "lfm2")
    n_heads = int(text_cfg.get("num_attention_heads") or 16)
    n_kv_heads = int(text_cfg.get("num_key_value_heads") or n_heads)
    if has_gdn and has_mla:
        token_mixer = "hybrid_gdn_mla"
    elif has_gdn:
        token_mixer = "hybrid_gdn_gqa"
    elif has_mla:
        token_mixer = "mla"
    elif has_shortconv:
        token_mixer = "hybrid_shortconv_gqa"
    elif n_kv_heads == 1:
        token_mixer = "mqa"
    else:
        token_mixer = "gqa"

    # Axis 4: Residual Connector (`mHC` Birkhoff vs standard)
    has_mhc = bool(
        text_cfg.get("use_mhc")
        or text_cfg.get("mhc")
        or text_cfg.get("mhc_streams")
        or text_cfg.get("hc_count")
        or text_cfg.get("hc_lowrank")
        or text_cfg.get("hc_mult")
        or text_cfg.get("hc_sinkhorn_iters")
        or text_cfg.get("hyper_connection_streams")
        or (
            tensor_names is not None
            and any(
                "mhc" in n.lower() or "hyper_conn" in n.lower() or "hyper_connection" in n.lower()
                for n in tensor_names
            )
        )
        or model_type.startswith("glm5_next")
    )
    residual = "mhc_birkhoff" if has_mhc else "standard"

    # Axis 5: FFN / MoE
    num_experts = int(
        text_cfg.get("num_experts")
        or text_cfg.get("num_local_experts")
        or text_cfg.get("n_routed_experts")
        or 0
    )
    top_k = int(text_cfg.get("num_experts_per_tok") or text_cfg.get("top_k") or (1 if num_experts == 0 else 2))
    shared_inter = int(
        text_cfg.get("shared_expert_intermediate_size")
        or text_cfg.get("moe_shared_expert_intermediate_size")
        or 0
    )
    n_shared_experts = int(text_cfg.get("n_shared_experts") or (1 if shared_inter > 0 else 0))
    has_shared_expert = bool(shared_inter > 0 or n_shared_experts > 0)
    if num_experts >= 128 and (top_k / float(num_experts)) <= 0.05:
        ffn = "ultra_sparse_moe"
    elif num_experts > 0:
        ffn = "sparse_moe"
    else:
        ffn = "dense_swiglu"

    # 8 GB RTX 4060 VRAM Feasibility Equation
    n_layers = int(text_cfg.get("num_hidden_layers") or 24)
    hidden = int(text_cfg.get("hidden_size") or 2048)
    vocab = int(text_cfg.get("vocab_size") or 32768)
    head_dim = int(text_cfg.get("head_dim") or (hidden // max(1, n_heads)))
    inter = int(
        text_cfg.get("moe_intermediate_size")
        or text_cfg.get("intermediate_size")
        or (hidden * 4)
    )
    bytes_per_param_i4 = 0.5625  # 0.5 B packed nibble + 4 B / 128 group scale
    bytes_per_param_fp4 = 0.75   # 0.5 B packed E2M1 + 4 B / 16 NVFP4 scale

    # Shared non-expert attention/router/shared-expert/head parameters
    shared_exp_width = shared_inter if shared_inter > 0 else inter
    shared_exp_params_per_layer = (3 * hidden * shared_exp_width * n_shared_experts) if (num_experts > 0 and has_shared_expert) else 0
    attn_params_per_layer = (
        hidden * (n_heads * head_dim)
        + 2 * hidden * (n_kv_heads * head_dim)
        + (n_heads * head_dim) * hidden
        + (hidden * num_experts + shared_exp_params_per_layer if num_experts > 0 else 3 * hidden * inter)
    )
    lm_head_params = vocab * hidden
    shared_params = n_layers * attn_params_per_layer + lm_head_params
    shared_bytes_i4 = int(shared_params * bytes_per_param_i4)
    kv_state_reserve = 256 * 1024 * 1024  # 256 MiB working KV/GDN/scratch reserve

    one_expert_params = 3 * hidden * inter if num_experts > 0 else 0
    one_expert_bytes_i4 = int(one_expert_params * bytes_per_param_i4) if one_expert_params else 0
    one_expert_bytes_fp4 = int(one_expert_params * bytes_per_param_fp4) if one_expert_params else 0

    headroom_bytes = max(0, vram_cap_bytes - shared_bytes_i4 - kv_state_reserve)
    resident_experts_i4 = (headroom_bytes // one_expert_bytes_i4) if one_expert_bytes_i4 > 0 else 0
    resident_experts_fp4 = (headroom_bytes // one_expert_bytes_fp4) if one_expert_bytes_fp4 > 0 else 0
    total_experts_all_layers = num_experts * n_layers
    active_pct = round(100.0 * top_k / float(num_experts), 3) if num_experts > 0 else 100.0

    # Detect fused 3D expert naming if tensor_names supplied
    fused_3d_experts = bool(
        tensor_names is not None
        and any("experts.gate_up_proj" in n or "experts.w1" in n for n in tensor_names)
    )

    return {
        "active_expert_pct": active_pct,
        "axes": {
            "container": container,
            "ffn": ffn,
            "residual": residual,
            "token_mixer": token_mixer,
            "wire_quant": wire_quant,
        },
        "default_tensor_prefix": default_prefix,
        "fused_3d_experts": fused_3d_experts,
        "has_shared_expert": has_shared_expert,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "is_multimodal_wrapper": is_multimodal,
        "kv_lora_rank": text_cfg.get("kv_lora_rank"),
        "model_type": model_type,
        "num_attention_heads": n_heads,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "num_hidden_layers": n_layers,
        "num_key_value_heads": n_kv_heads,
        "total_model_bytes": total_model_bytes,
        "vram_budget_8gb": {
            "fits_shared_in_8gb_int4": (shared_bytes_i4 + kv_state_reserve) <= vram_cap_bytes,
            "one_expert_mib_fp4": round(one_expert_bytes_fp4 / (1024**2), 3),
            "one_expert_mib_int4": round(one_expert_bytes_i4 / (1024**2), 3),
            "resident_experts_fp4": int(resident_experts_fp4),
            "resident_experts_int4": int(resident_experts_i4),
            "resident_fraction_int4": (
                round(min(1.0, resident_experts_i4 / float(total_experts_all_layers)), 4)
                if total_experts_all_layers > 0
                else (1.0 if (shared_bytes_i4 + kv_state_reserve) <= vram_cap_bytes else 0.0)
            ),
            "safe_cap_gib": round(vram_cap_bytes / (1024**3), 2),
            "shared_weights_mib_int4": round(shared_bytes_i4 / (1024**2), 2),
        },
    }


# ============================================================================
# 4. Composable 2026 Frontier Primitives (`GDN`, `ShortConv`, `mHC` Birkhoff)
# ============================================================================


def realize_causal_conv1d_step(
    x_t: np.ndarray,
    weight_ck: np.ndarray,
    history_prev: np.ndarray,
    *,
    bias_c: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-step causal depthwise conv1d (`[C]` + history `[K-1, C]` -> `(y_t[C], history_next[K-1, C])`)."""
    x64 = np.asarray(x_t, dtype=np.float64).ravel()
    w64 = np.asarray(weight_ck, dtype=np.float64)
    h64 = np.asarray(history_prev, dtype=np.float64)
    if w64.ndim != 2 or w64.shape[0] < 1 or w64.shape[1] < 1:
        raise IntelligenceError("weight_ck must have non-empty shape [C, K] with K >= 1.")
    c_dim, k_len = int(w64.shape[0]), int(w64.shape[1])
    if x64.shape != (c_dim,) or h64.shape != (k_len - 1, c_dim):
        raise IntelligenceError("Shape mismatch in realize_causal_conv1d_step.")
    if not (np.isfinite(x64).all() and np.isfinite(w64).all() and np.isfinite(h64).all()):
        raise IntelligenceError("Non-finite value in realize_causal_conv1d_step.")
    window = np.vstack([h64, x64[None, :]]) if k_len > 1 else x64[None, :]
    # window is [K, C], w64 is [C, K] -> elementwise dot along K per channel
    y = np.sum(window.T * w64, axis=1)
    if bias_c is not None:
        b64 = np.asarray(bias_c, dtype=np.float64).ravel()
        if b64.shape != (c_dim,) or not np.isfinite(b64).all():
            raise IntelligenceError("Invalid or non-finite bias_c in realize_causal_conv1d_step.")
        y = y + b64
    next_hist = window[1:, :].copy() if k_len > 1 else np.empty((0, c_dim), dtype=np.float64)
    return y.astype(np.float32), next_hist.astype(np.float32)


def realize_gated_deltanet_step(
    q_t: np.ndarray,
    k_t: np.ndarray,
    v_t: np.ndarray,
    alpha_t: np.ndarray,
    beta_t: np.ndarray,
    state_prev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Exact Gated DeltaNet (`GDN`) linear-attention recurrence (Qwen3.5 / Qwen3.8):
    $$S_t = \alpha_t\, S_{t-1}\bigl(I - \beta_t\, k_t k_t^\top\bigr) + \beta_t\, v_t k_t^\top,
      \qquad y_t = S_t\, q_t.$$
    Shapes: `q_t, k_t`: `[H, d_k]`; `v_t`: `[H, d_v]`; `alpha_t, beta_t`: `[H]`;
    `state_prev`: `[H, d_v, d_k]`. Constant $O(H d_k d_v)$ state!
    """
    q64 = np.asarray(q_t, dtype=np.float64)
    k64 = np.asarray(k_t, dtype=np.float64)
    v64 = np.asarray(v_t, dtype=np.float64)
    a64 = np.asarray(alpha_t, dtype=np.float64).ravel()
    b64 = np.asarray(beta_t, dtype=np.float64).ravel()
    s64 = np.asarray(state_prev, dtype=np.float64)
    if s64.ndim != 3:
        raise IntelligenceError("GDN state_prev must have shape [H, d_v, d_k].")
    n_heads, d_v, d_k = s64.shape
    if (
        q64.shape != (n_heads, d_k)
        or k64.shape != (n_heads, d_k)
        or v64.shape != (n_heads, d_v)
        or a64.shape != (n_heads,)
        or b64.shape != (n_heads,)
    ):
        raise IntelligenceError("Shape mismatch in realize_gated_deltanet_step.")
    if not (
        np.isfinite(q64).all()
        and np.isfinite(k64).all()
        and np.isfinite(v64).all()
        and np.isfinite(a64).all()
        and np.isfinite(b64).all()
        and np.isfinite(s64).all()
    ):
        raise IntelligenceError("Non-finite value in realize_gated_deltanet_step.")
    # Decay previous state: S_dec = alpha_t * S_{t-1}
    s_dec = a64[:, None, None] * s64
    # Delta error: v_pred = S_dec @ k_t  -> shape [H, d_v]
    v_pred = np.einsum("hvk,hk->hv", s_dec, k64)
    # Rank-1 delta update: S_t = S_dec + beta_t * (v_t - v_pred) outer k_t
    delta_v = b64[:, None] * (v64 - v_pred)
    s_next = s_dec + np.einsum("hv,hk->hvk", delta_v, k64)
    # Readout: y_t = S_t @ q_t -> shape [H, d_v]
    y_t = np.einsum("hvk,hk->hv", s_next, q64)
    return y_t.astype(np.float32), s_next.astype(np.float32)


def realize_shortconv_step(
    x_t: np.ndarray,
    w_in: np.ndarray,
    conv_w: np.ndarray,
    w_out: np.ndarray,
    history_prev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """LiquidAI LFM3-style gated causal ShortConv token mixer step."""
    x64 = np.asarray(x_t, dtype=np.float64).ravel()
    win64 = np.asarray(w_in, dtype=np.float64)
    wout64 = np.asarray(w_out, dtype=np.float64)
    d = int(x64.shape[0])
    if win64.ndim != 2 or win64.shape != (3 * d, d) or wout64.ndim != 2 or wout64.shape != (d, d):
        raise IntelligenceError("w_in must be [3*d, d] and w_out must be [d, d] in realize_shortconv_step.")
    if not (np.isfinite(x64).all() and np.isfinite(win64).all() and np.isfinite(wout64).all()):
        raise IntelligenceError("Non-finite value in realize_shortconv_step.")
    proj = x64 @ win64.T
    b_gate, c_gate, x_in = proj[:d], proj[d : 2 * d], proj[2 * d :]
    conv_in = (b_gate * x_in).astype(np.float32)
    conv_out, next_hist = realize_causal_conv1d_step(conv_in, conv_w, history_prev)
    gated = c_gate * conv_out.astype(np.float64)
    y = gated @ wout64.T
    return y.astype(np.float32), next_hist


def realize_mhc_residual(
    streams_sd: np.ndarray,
    h_pre_s: np.ndarray,
    h_post_s: np.ndarray,
    h_res_logits_ss: np.ndarray,
    branch_fn: Callable[[np.ndarray], np.ndarray],
    *,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Manifold-Constrained Hyper-Connections (`mHC` Birkhoff residual, GLM-5.3 / DeepSeek-V4.1):
    $$h_{\text{pre}} = \sigma(\tilde{h}_{\text{pre}}) + \epsilon,\quad
      h_{\text{post}} = 2\sigma(\tilde{h}_{\text{post}}),\quad
      H_{\text{res}} = \operatorname{Sinkhorn}(\exp(\tilde{H}_{\text{res}})) \in \mathcal{B}_S,$$
    $$X_{\text{next}} = H_{\text{res}} X + h_{\text{post}} \otimes f(h_{\text{pre}}^\top X).$$
    Backed directly by native `vl-core` `sinkhorn_birkhoff_f32`!
    """
    x = np.asarray(streams_sd, dtype=np.float32)
    hp = np.asarray(h_pre_s, dtype=np.float32).ravel()
    hq = np.asarray(h_post_s, dtype=np.float32).ravel()
    logits = np.ascontiguousarray(h_res_logits_ss, dtype=np.float32)
    if x.ndim != 2 or logits.ndim != 2 or logits.shape[0] != logits.shape[1] or logits.shape[0] != x.shape[0]:
        raise IntelligenceError("Invalid mHC stream/matrix shapes.")
    hc = int(x.shape[0])
    if hp.shape != (hc,) or hq.shape != (hc,):
        raise IntelligenceError("h_pre_s and h_post_s must match stream count S.")
    if not (np.isfinite(x).all() and np.isfinite(hp).all() and np.isfinite(hq).all() and np.isfinite(logits).all()):
        raise IntelligenceError("Non-finite value in realize_mhc_residual.")
    mixes = np.concatenate([hp, hq, logits.ravel()]).astype(np.float32)[None, :]
    scale = np.ones(3, dtype=np.float32)
    base = np.zeros((2 + hc) * hc, dtype=np.float32)
    try:
        pre_out, post_out, comb_out = BRIDGE.sinkhorn_birkhoff_f32(
            mixes, scale, base, hc, sinkhorn_iters=sinkhorn_iters, eps=eps
        )
    except ValueError as exc:
        raise IntelligenceError(str(exc)) from exc
    h_pre = np.asarray(pre_out[0], dtype=np.float64)
    h_post = np.asarray(post_out[0], dtype=np.float64)
    h_res = np.asarray(comb_out[0], dtype=np.float32)
    branch_in = h_pre @ x.astype(np.float64)
    branch_out = np.asarray(branch_fn(branch_in.astype(np.float32)), dtype=np.float64).ravel()
    if branch_out.shape != (x.shape[1],) or not np.isfinite(branch_out).all():
        raise IntelligenceError("branch_fn must return a finite vector matching stream width D.")
    mixed = h_res.astype(np.float64) @ x.astype(np.float64) + np.outer(h_post, branch_out)
    return mixed.astype(np.float32), h_res


# ============================================================================
# 5. `UniversalHttpWeightProvider` (Active-Perception Streaming Over HTTP `Range:`)
# ============================================================================


class UniversalHttpWeightProvider:
    """Stage 5 `WeightProvider` coupling `ShardedSafetensorsRangeMemory`, all wire codecs,
    fused-3D MoE slicing, 4-identity `ModelGroundContract`, and `ActiveStreamObserver`!
    """

    def __init__(
        self,
        mem: ShardedSafetensorsRangeMemory,
        *,
        vram_pool: VramResidentPool | None = None,
        active_observer: ActiveStreamObserver | None = None,
    ) -> None:
        self.mem = mem
        self.vram_pool = vram_pool
        self.active_observer = active_observer if active_observer is not None else ActiveStreamObserver(
            dimension=32, stream_id=f"weights:{mem.repo_id}"
        )
        self.arch = inspect_model_architecture(
            mem.config,
            tensor_names=list(mem.weight_map.keys()),
            total_model_bytes=mem.total_model_bytes,
        )
        weight_map_digest = domain_digest(
            "vl.weight-map-index.v1",
            {"entries": [[k, mem.weight_map[k]] for k in sorted(mem.weight_map.keys())]},
        )
        self.contract = ModelGroundContract(
            model_id=mem.repo_id,
            revision=mem.revision,
            architecture=self.arch,
            tensor_descriptors={
                "weight_map_index": {
                    "digest": weight_map_digest,
                    "tensor_count": len(mem.weight_map),
                }
            },
            evidence_scope="OBSERVED_RANGE",
        )
        self.active_routes: dict[str, int] = {"WARMUP": 0, "ROUTINE": 0, "INSPECT": 0, "NOVEL": 0}

    def observe_activation_step(self, hidden_vec: Sequence[float], *, unit_id: str) -> StreamRoute:
        """Feed live hidden/router state into two-timescale `ActiveStreamObserver` to direct prefetch/precision."""
        step = self.active_observer.observe_vector(hidden_vec, unit_id=unit_id)
        self.active_routes[step.route.value] = self.active_routes.get(step.route.value, 0) + 1
        return step.route

    def has_tensor(self, name: str) -> bool:
        return self.mem.has_tensor(name)

    def prefetch_tensors(self, names: Sequence[str], *, max_workers: int = 4) -> None:
        expanded: list[str] = []
        seen: set[str] = set()
        for n in names:
            if n not in seen:
                expanded.append(n)
                seen.add(n)
            sc = self._find_scale_tensor_name(n)
            if sc is not None and sc not in seen:
                expanded.append(sc)
                seen.add(sc)
        self.mem.prefetch_tensors(expanded, max_workers=max_workers)

    def _find_scale_tensor_name(self, name: str) -> str | None:
        candidates = [f"{name}_scale_inv", f"{name}_scale"]
        if name.endswith(".weight"):
            stem = name[: -len(".weight")]
            candidates.extend(
                [f"{stem}.weight_scale_inv", f"{stem}.weight_scale", f"{stem}.scale_inv", f"{stem}.scales"]
            )
        for cand in candidates:
            if self.mem.has_tensor(cand):
                return cand
        return None

    def _resolve_fp8_block_dims(self, shape: tuple[int, ...], scales: np.ndarray | None) -> tuple[int, int]:
        text_cfg, _, _ = unwrap_text_config(self.mem.config)
        qcfg = text_cfg.get("quantization_config") or self.mem.config.get("quantization_config") or {}
        wbs = qcfg.get("weight_block_size")
        if isinstance(wbs, Sequence) and not isinstance(wbs, (str, bytes)) and len(wbs) == 2:
            br, bc = int(wbs[0]), int(wbs[1])
            if br >= 1 and bc >= 1:
                return br, bc
        if scales is not None and scales.ndim == 2 and len(shape) == 2 and scales.shape[0] > 0 and scales.shape[1] > 0:
            br = max(1, (int(shape[0]) + int(scales.shape[0]) - 1) // int(scales.shape[0]))
            bc = max(1, (int(shape[1]) + int(scales.shape[1]) - 1) // int(scales.shape[1]))
            return br, bc
        return 128, 128

    def _resolve_fp4_group_size(self, dt_eff: str) -> int:
        text_cfg, _, _ = unwrap_text_config(self.mem.config)
        qcfg = text_cfg.get("quantization_config") or self.mem.config.get("quantization_config") or {}
        gs = qcfg.get("group_size")
        if isinstance(gs, int) and not isinstance(gs, bool) and gs >= 1:
            return gs
        return 32 if dt_eff == "MXFP4" else 16

    def _decode_provider_tensor(
        self,
        name: str,
        raw: bytes,
        dt: str,
        shape: tuple[int, ...],
        *,
        expert_idx: int | None = None,
    ) -> np.ndarray:
        dt_up = dt.upper()
        scales: np.ndarray | None = None
        scale_dtype = "F32"
        eff_dt = dt
        eff_shape = shape
        wire_q = self.arch["axes"]["wire_quant"]
        if dt_up == "U8" and len(shape) == 2 and wire_q in ("nvfp4", "mxfp4"):
            scale_name = self._find_scale_tensor_name(name)
            if scale_name is not None:
                scales, scale_dtype = self._fetch_scale_tensor(scale_name, expert_idx=expert_idx)
                eff_dt = "NVFP4" if wire_q == "nvfp4" else "MXFP4"
                eff_shape = (int(shape[0]), int(shape[1]) * 2)
                return decode_wire_tensor(
                    raw,
                    eff_dt,
                    eff_shape,
                    scales=scales,
                    scale_dtype=scale_dtype,
                    group_size=self._resolve_fp4_group_size(eff_dt),
                )
        if dt_up in ("F8_E4M3", "FP8_E4M3", "FP8"):
            scale_name = self._find_scale_tensor_name(name)
            if scale_name is not None:
                scales, scale_dtype = self._fetch_scale_tensor(scale_name, expert_idx=expert_idx)
            br, bc = self._resolve_fp8_block_dims(eff_shape, scales)
            return decode_wire_tensor(
                raw, eff_dt, eff_shape, scales=scales, scale_dtype=scale_dtype, block_rows=br, block_cols=bc
            )
        if dt_up in ("NVFP4", "MXFP4", "F4", "FP4_E2M1"):
            scale_name = self._find_scale_tensor_name(name)
            if scale_name is not None:
                scales, scale_dtype = self._fetch_scale_tensor(scale_name, expert_idx=expert_idx)
            return decode_wire_tensor(
                raw,
                eff_dt,
                eff_shape,
                scales=scales,
                scale_dtype=scale_dtype,
                group_size=self._resolve_fp4_group_size(dt_up),
            )
        return decode_wire_tensor(raw, eff_dt, eff_shape)

    def _fetch_scale_tensor(
        self, scale_name: str, *, expert_idx: int | None = None
    ) -> tuple[np.ndarray, str]:
        shard = self.mem.weight_map[scale_name]
        data_base, tensors = self.mem._ensure_shard_header(shard)
        s_meta = tensors[scale_name]
        s_dt = str(s_meta["dtype"]).upper()
        s_shape = tuple(int(s) for s in s_meta["shape"])
        wire_scale_dtype = "UE8M0" if s_dt == "U8" else s_dt
        if expert_idx is not None and len(s_shape) == 3:
            e_lo, e_hi, sub_shape, _ = slice_fused_3d_expert_offsets(s_meta, expert_idx)
            raw_s, _ = self.mem._fetch_shard_span(shard, data_base + e_lo, data_base + e_hi)
            if wire_scale_dtype == "UE8M0":
                return np.frombuffer(raw_s, dtype=np.uint8).reshape(sub_shape).copy(), "UE8M0"
            return SafetensorsRangeReader.decode_tensor_bytes(raw_s, s_dt, sub_shape), wire_scale_dtype
        lo, hi = s_meta["offsets"]
        raw_s, _ = self.mem._fetch_shard_span(shard, data_base + lo, data_base + hi)
        if wire_scale_dtype == "UE8M0":
            arr = np.frombuffer(raw_s, dtype=np.uint8).reshape(s_shape).copy()
        else:
            arr = SafetensorsRangeReader.decode_tensor_bytes(raw_s, s_dt, s_shape)
        if expert_idx is not None and arr.ndim >= 1 and arr.shape[0] > expert_idx:
            arr = arr[expert_idx]
        return arr, wire_scale_dtype

    def fetch_weight(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        if name not in self.mem.weight_map:
            raise KeyError(f"Tensor {name!r} not in model weight_map.")
        shard = self.mem.weight_map[name]
        data_base, tensors = self.mem._ensure_shard_header(shard)
        meta = tensors[name]
        lo, hi = meta["offsets"]
        raw, prov = self.mem._fetch_shard_span(shard, data_base + lo, data_base + hi)
        dt = str(meta["dtype"])
        shape = tuple(int(s) for s in meta["shape"])
        arr = self._decode_provider_tensor(name, raw, dt, shape)
        return arr, {
            "bytes": hi - lo,
            "dtype": dt,
            "evidence_scope": "OBSERVED_RANGE",
            "model_ground_digest": self.contract.ground_digest,
            "name": name,
            "provenance": prov,
            "shape": list(arr.shape),
        }

    def fetch_rows(self, name: str, row_indices: Sequence[int]) -> tuple[np.ndarray, dict[str, Any]]:
        return self.mem.fetch_tensor_rows(name, row_indices)

    def fetch_expert_slice(self, name: str, expert_idx: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Fetch ONLY expert `expert_idx` bytes (and paired block scales if FP8/FP4) from fused 3D MoE tensor `[E, D_out, D_in]`."""
        if name not in self.mem.weight_map:
            raise KeyError(f"Tensor {name!r} not in model weight_map.")
        shard = self.mem.weight_map[name]
        data_base, tensors = self.mem._ensure_shard_header(shard)
        meta = tensors[name]
        e_lo, e_hi, sub_shape, dt = slice_fused_3d_expert_offsets(meta, expert_idx)
        raw, prov = self.mem._fetch_shard_span(shard, data_base + e_lo, data_base + e_hi)
        arr = self._decode_provider_tensor(name, raw, dt, sub_shape, expert_idx=expert_idx)
        return arr, {
            "bytes": e_hi - e_lo,
            "dtype": dt,
            "evidence_scope": "OBSERVED_RANGE",
            "expert_idx": expert_idx,
            "full_tensor_bytes": int(meta["offsets"][1]) - int(meta["offsets"][0]),
            "name": name,
            "provenance": prov,
            "shape": list(arr.shape),
        }

    def inspect_architecture(self) -> dict[str, Any]:
        return dict(self.arch)

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "active_routes": dict(self.active_routes),
            "architecture": self.arch["axes"],
            "model_ground_digest": self.contract.ground_digest,
            "range_memory": self.mem.stats(),
        }
        if self.vram_pool is not None:
            out["vram_pool"] = self.vram_pool.stats()
        return out

    def close(self) -> None:
        self.mem.close()
        if self.vram_pool is not None:
            self.vram_pool.close()


# ============================================================================
# 6. `StructuralLinearOperator` & `ProceduralGroundWeightProvider` (Stage 5 M5.6)
# ============================================================================


@dataclass(frozen=True)
class StructuralLinearOperator:
    r"""Exact sufficient-statistic operator from `VL-64`:
    $$y_i = (\alpha + \beta i)\sum_j x_j + (\gamma + \delta i)\sum_j j x_j
      + \sum_{q=0}^{P-1} c_{(q - s i)\bmod P}\tilde{x}_q + U_i(V^\top x) + (\Delta x)_i.$$
    Evaluates in $O(M + N + M P + R(M + N) + |\operatorname{supp}(\Delta)|)$ WITHOUT materializing $W \in \mathbb{R}^{M \times N}$!
    """

    rows: int
    cols: int
    alpha: float = 0.0
    beta: float = 0.0
    gamma: float = 0.0
    delta: float = 0.0
    orbit: tuple[float, ...] = ()
    stride: int = 1
    u_mat: np.ndarray | None = None  # [rows, rank]
    v_mat: np.ndarray | None = None  # [cols, rank]
    sparse_delta: tuple[tuple[int, int, float], ...] = ()
    diag_vec: np.ndarray | None = None  # optional [min(rows, cols)] exact diagonal

    def __post_init__(self) -> None:
        if (
            isinstance(self.rows, bool)
            or not isinstance(self.rows, int)
            or self.rows < 1
            or isinstance(self.cols, bool)
            or not isinstance(self.cols, int)
            or self.cols < 1
        ):
            raise IntelligenceError("StructuralLinearOperator requires positive integer rows and cols.")
        for pname, pval in (
            ("alpha", self.alpha),
            ("beta", self.beta),
            ("gamma", self.gamma),
            ("delta", self.delta),
        ):
            if not math.isfinite(float(pval)):
                raise IntelligenceError(f"Non-finite {pname} in StructuralLinearOperator.")
        if any(not math.isfinite(float(v)) for v in self.orbit):
            raise IntelligenceError("Non-finite orbit entry in StructuralLinearOperator.")
        if (self.u_mat is None) != (self.v_mat is None):
            raise IntelligenceError("u_mat and v_mat must either both be provided or both None.")
        if self.u_mat is not None and self.v_mat is not None:
            u = np.ascontiguousarray(self.u_mat, dtype=np.float32).copy()
            v = np.ascontiguousarray(self.v_mat, dtype=np.float32).copy()
            if u.ndim != 2 or v.ndim != 2 or u.shape[0] != self.rows or v.shape[0] != self.cols or u.shape[1] != v.shape[1]:
                raise IntelligenceError("Invalid low-rank (U, V) shapes in StructuralLinearOperator.")
            if not (np.isfinite(u).all() and np.isfinite(v).all()):
                raise IntelligenceError("Non-finite entry in (U, V) of StructuralLinearOperator.")
            u.setflags(write=False)
            v.setflags(write=False)
            object.__setattr__(self, "u_mat", u)
            object.__setattr__(self, "v_mat", v)
        if self.diag_vec is not None:
            dv = np.ascontiguousarray(self.diag_vec, dtype=np.float32).copy()
            exp_len = min(self.rows, self.cols)
            if dv.ndim != 1 or dv.shape[0] != exp_len or not np.isfinite(dv).all():
                raise IntelligenceError(f"diag_vec must be finite 1D length {exp_len}.")
            dv.setflags(write=False)
            object.__setattr__(self, "diag_vec", dv)
        clean_delta: list[tuple[int, int, float]] = []
        for r, c, val in self.sparse_delta:
            if (
                isinstance(r, bool)
                or not isinstance(r, int)
                or isinstance(c, bool)
                or not isinstance(c, int)
                or not (0 <= r < self.rows and 0 <= c < self.cols)
            ):
                raise IntelligenceError(f"Out-of-bounds sparse_delta index ({r}, {c}) for ({self.rows}, {self.cols}).")
            fv = float(val)
            if not math.isfinite(fv):
                raise IntelligenceError("Non-finite sparse_delta value in StructuralLinearOperator.")
            clean_delta.append((r, c, fv))
        object.__setattr__(self, "sparse_delta", tuple(clean_delta))

    @property
    def rank(self) -> int:
        return int(self.u_mat.shape[1]) if self.u_mat is not None else 0

    @property
    def procedural_bytes(self) -> int:
        diag_b = (4 * min(self.rows, self.cols)) if self.diag_vec is not None else 0
        orbit_b = 4 * len(self.orbit)
        lr_b = 4 * self.rank * (self.rows + self.cols)
        sp_b = 12 * len(self.sparse_delta)
        return diag_b + orbit_b + lr_b + sp_b

    @property
    def ground_digest(self) -> str:
        u_sha = sha256_hex(np.where(self.u_mat == 0.0, np.float32(0.0), self.u_mat).tobytes()) if self.u_mat is not None else None
        v_sha = sha256_hex(np.where(self.v_mat == 0.0, np.float32(0.0), self.v_mat).tobytes()) if self.v_mat is not None else None
        body: dict[str, Any] = {
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "cols": self.cols,
            "delta": float(self.delta),
            "gamma": float(self.gamma),
            "orbit": [float(x) for x in self.orbit],
            "rank": self.rank,
            "rows": self.rows,
            "sparse_delta": [[r, c, float(v)] for r, c, v in sorted(self.sparse_delta)],
            "stride": self.stride,
            "u_mat_sha256": u_sha,
            "v_mat_sha256": v_sha,
        }
        if self.diag_vec is not None:
            body["diag_sha256"] = sha256_hex(np.where(self.diag_vec == 0.0, np.float32(0.0), self.diag_vec).tobytes())
        return domain_digest("vl.structural-linear-operator.v1", body)

    def matvec(self, x_mk: np.ndarray) -> np.ndarray:
        """Evaluate `Y = X @ W^T` purely via sufficient statistics in sub-quadratic time."""
        x = np.asarray(x_mk, dtype=np.float64)
        single = x.ndim == 1
        x2 = x[None, :] if single else x
        if x2.ndim != 2 or x2.shape[1] != self.cols:
            raise IntelligenceError(f"Expected input width {self.cols}, got shape {x.shape}.")
        m_batch = x2.shape[0]
        j_idx = np.arange(self.cols, dtype=np.float64)
        i_idx = np.arange(self.rows, dtype=np.float64)
        s0 = np.sum(x2, axis=1, keepdims=True)                      # [M, 1]
        s1 = np.sum(x2 * j_idx[None, :], axis=1, keepdims=True)     # [M, 1]
        out = s0 * (self.alpha + self.beta * i_idx)[None, :] + s1 * (self.gamma + self.delta * i_idx)[None, :]

        if self.diag_vec is not None:
            m_diag = min(self.rows, self.cols)
            out[:, :m_diag] += x2[:, :m_diag] * self.diag_vec.astype(np.float64)[None, :]

        period = len(self.orbit)
        if period > 0:
            orb = np.asarray(self.orbit, dtype=np.float64)
            folded = np.zeros((m_batch, period), dtype=np.float64)
            for q in range(period):
                folded[:, q] = np.sum(x2[:, q::period], axis=1)
            shifts = (self.stride * np.arange(self.rows, dtype=np.int64)) % period
            q_grid = np.arange(period, dtype=np.int64)[None, :]
            orb_mat = orb[(q_grid - shifts[:, None]) % period]  # [rows, P]
            out = out + folded @ orb_mat.T

        if self.u_mat is not None and self.v_mat is not None:
            z_rank = x2 @ self.v_mat.astype(np.float64)
            out = out + z_rank @ self.u_mat.astype(np.float64).T

        for r, c, val in self.sparse_delta:
            if 0 <= r < self.rows and 0 <= c < self.cols:
                out[:, r] += float(val) * x2[:, c]

        res = out.astype(np.float32)
        return res[0] if single else res

    def materialize_dense(self) -> np.ndarray:
        """Synthesize explicit `[rows, cols]` FP32 matrix (for GPU upload / parity verification)."""
        i_idx = np.arange(self.rows, dtype=np.float64)[:, None]
        j_idx = np.arange(self.cols, dtype=np.float64)[None, :]
        w = (self.alpha + self.beta * i_idx) + (self.gamma + self.delta * i_idx) * j_idx
        if self.diag_vec is not None:
            m_diag = min(self.rows, self.cols)
            d_idx = np.arange(m_diag, dtype=np.int64)
            w[d_idx, d_idx] += self.diag_vec.astype(np.float64)
        period = len(self.orbit)
        if period > 0:
            orb = np.asarray(self.orbit, dtype=np.float64)
            idx = (np.arange(self.cols, dtype=np.int64)[None, :] - (self.stride * np.arange(self.rows, dtype=np.int64))[:, None]) % period
            w = w + orb[idx]
        if self.u_mat is not None and self.v_mat is not None:
            w = w + self.u_mat.astype(np.float64) @ self.v_mat.astype(np.float64).T
        for r, c, val in self.sparse_delta:
            if 0 <= r < self.rows and 0 <= c < self.cols:
                w[r, c] += float(val)
        return np.ascontiguousarray(w, dtype=np.float32)


class ProceduralGroundWeightProvider:
    """Stage 5 M5.6 `WeightProvider` synthesizing weights purely from `StructuralLinearOperator` Grounds.

    Zero network bytes, zero static checkpoint storage — plugs directly into `VramResidentPool`
    and `ErrorEnclosureCertificate` with bit-exact parity against direct sufficient-statistic matvec!
    """

    def __init__(
        self,
        operators: Mapping[str, StructuralLinearOperator],
        *,
        vectors: Mapping[str, np.ndarray] | None = None,
        config: Mapping[str, Any] | None = None,
        model_id: str = "vl-procedural/ground-model",
        revision: str = "1",
    ) -> None:
        self.model_id = model_id
        self.repo_id = model_id
        self.revision = revision
        self.config: dict[str, Any] = dict(config or {})
        self._ops: dict[str, StructuralLinearOperator] = dict(operators)
        self._vectors: dict[str, np.ndarray] = {
            str(k): np.ascontiguousarray(v, dtype=np.float32).copy()
            for k, v in (vectors or {}).items()
        }
        self.synthesized_calls: int = 0
        self.structural_eval_calls: int = 0
        descriptors: dict[str, dict[str, Any]] = {
            k: {"ground_digest": op.ground_digest, "shape": [op.rows, op.cols]}
            for k, op in sorted(self._ops.items())
        }
        for k, arr in sorted(self._vectors.items()):
            norm_arr = np.where(arr == 0.0, np.float32(0.0), arr)
            descriptors[k] = {"sha256": sha256_hex(norm_arr.tobytes()), "shape": list(arr.shape)}
        self.contract = ModelGroundContract(
            model_id=self.model_id,
            revision=self.revision,
            architecture=self.inspect_architecture(),
            tensor_descriptors=descriptors,
            evidence_scope="SYNTHETIC",
        )

    def has_tensor(self, name: str) -> bool:
        return name in self._ops or name in self._vectors

    def has_structural_op(self, name: str) -> bool:
        return name in self._ops

    def prefetch_tensors(self, names: Sequence[str], *, max_workers: int = 4) -> None:
        return None

    def eval_structural(self, name: str, x_mk: np.ndarray) -> np.ndarray:
        """Zero-materialization pure Virtual-Layer operator evaluation."""
        self.structural_eval_calls += 1
        return self._ops[name].matvec(x_mk)

    def fetch_weight(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        if name in self._vectors:
            w = self._vectors[name].copy()
            return w, {
                "bytes": int(w.nbytes),
                "dtype": "F32",
                "evidence_scope": "SYNTHETIC",
                "name": name,
                "provenance": "PROCEDURAL_GROUND_SYNTHESIS",
                "shape": list(w.shape),
            }
        if name not in self._ops:
            raise KeyError(f"Unknown procedural operator {name!r}.")
        self.synthesized_calls += 1
        op = self._ops[name]
        w = op.materialize_dense()
        return w, {
            "bytes": int(w.nbytes),
            "dtype": "F32",
            "evidence_scope": "SYNTHETIC",
            "ground_digest": op.ground_digest,
            "name": name,
            "provenance": "PROCEDURAL_GROUND_SYNTHESIS",
            "shape": [op.rows, op.cols],
        }

    def fetch_rows(self, name: str, row_indices: Sequence[int]) -> tuple[np.ndarray, dict[str, Any]]:
        w, meta = self.fetch_weight(name)
        idx = [int(i) for i in row_indices]
        return np.ascontiguousarray(w[idx], dtype=np.float32), {
            **meta,
            "rows_requested": len(idx),
        }

    def fetch_expert_slice(self, name: str, expert_idx: int) -> tuple[np.ndarray, dict[str, Any]]:
        key = f"{name}.expert.{expert_idx}"
        if key in self._ops:
            return self.fetch_weight(key)
        return self.fetch_weight(name)

    def inspect_architecture(self) -> dict[str, Any]:
        return {
            "axes": {
                "container": "procedural_ground",
                "ffn": "structural_operator",
                "residual": "standard",
                "token_mixer": "procedural",
                "wire_quant": "procedural_exact",
            },
            "model_id": self.model_id,
            "operator_count": len(self._ops),
            "revision": self.revision,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "network_bytes_fetched": 0,
            "operator_count": len(self._ops),
            "structural_eval_calls": self.structural_eval_calls,
            "synthesized_calls": self.synthesized_calls,
        }

    def close(self) -> None:
        return None


# ============================================================================
# 7. Stage 7: `ProceduralModelGenome` (`vl.procedural-model-genome.v1`)
#    Teacher-to-Procedural-Ground Compiler & Seed-Driven Hybrid Synthesizer
# ============================================================================


def _rational_upper_bound(val: float, *, scale: int = 1_000_000_000) -> tuple[int, int]:
    """Return compact exact rational `(num, den)` with `Fraction(num, den) >= Fraction.from_float(val)`
    computed purely in exact integer arithmetic (never suffers binary64 rounding under-approximation!)."""
    v = float(val)
    if not math.isfinite(v) or v < 0.0:
        raise IntelligenceError(f"Error bound must be finite and >= 0, got {val!r}.")
    if v == 0.0:
        return 0, 1
    q = Fraction.from_float(v)
    num = (q.numerator * scale + q.denominator - 1) // q.denominator
    if num == 0:
        num = 1
    g = math.gcd(num, scale)
    return num // g, scale // g


def compute_activation_weighted_error(
    matrix: np.ndarray,
    op: StructuralLinearOperator,
    activation_cov: np.ndarray,
) -> float:
    r"""Compute exact relative output error over an activation second-moment matrix $\Sigma_X = \mathbb{E}[x x^\top]$:
    $$\varepsilon_{\text{act}} = \frac{\|(W - \hat{W})\Sigma_X^{1/2}\|_F}{\max(\|W \Sigma_X^{1/2}\|_F, 10^{-12})}
      = \sqrt{\frac{\operatorname{tr}\bigl((W - \hat{W})\Sigma_X (W - \hat{W})^\top\bigr)}{\max(\operatorname{tr}(W \Sigma_X W^\top), 10^{-24})}}.$$
    """
    w64 = np.asarray(matrix, dtype=np.float64)
    cov64 = np.asarray(activation_cov, dtype=np.float64)
    if w64.ndim != 2 or cov64.shape != (w64.shape[1], w64.shape[1]):
        raise IntelligenceError("activation_cov must have shape [cols, cols] matching matrix.")
    if not (np.isfinite(w64).all() and np.isfinite(cov64).all()):
        raise IntelligenceError("Non-finite input to compute_activation_weighted_error.")
    cov_sym = 0.5 * (cov64 + cov64.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    rt = np.sqrt(np.maximum(eigvals, 0.0))
    l0 = (eigvecs * rt[None, :]) @ eigvecs.T
    w_hat = op.materialize_dense().astype(np.float64)
    num = float(np.linalg.norm((w64 - w_hat) @ l0, ord="fro"))
    den = float(np.linalg.norm(w64 @ l0, ord="fro"))
    return num / max(den, 1e-12)


def compile_structural_operator_from_matrix(
    matrix: np.ndarray,
    *,
    max_rank: int = 16,
    max_sparse_outliers: int = 64,
    include_diag: bool = True,
    activation_cov: np.ndarray | None = None,
    ridge: float = 1e-4,
) -> tuple[StructuralLinearOperator, float, float]:
    r"""Compile a dense 2D matrix $W \in \mathbb{R}^{M \times N}$ into a certified `StructuralLinearOperator`:
    $$\hat{W} = \operatorname{diag}(d) + U V^\top + \Delta, \qquad
      \varepsilon_{\text{Frob}} = \|W - \hat{W}\|_F, \quad
      \varepsilon_{\text{rel}} = \frac{\varepsilon_{\text{Frob}}}{\max(\|W\|_F, 10^{-12})}.$$
    When `activation_cov` ($\Sigma_X = \frac{1}{T}\sum_t x_t x_t^\top \succeq 0$) is provided, performs
    **activation-weighted optimal SVD** ($R L \approx U_k S_k V_k^\top$ with $L = (\Sigma_X + \delta I)^{1/2}$),
    minimizing $\mathbb{E}[\|(W - \hat{W}) x\|_2^2]$ directly on the model's activation manifold while STILL
    certifying the exact worst-case Frobenius bound `(frob_err, rel_frob_err)`!
    """
    w64 = np.asarray(matrix, dtype=np.float64)
    if w64.ndim != 2 or w64.shape[0] < 1 or w64.shape[1] < 1:
        raise IntelligenceError(f"Expected non-empty 2D matrix, got shape {w64.shape}.")
    if not np.isfinite(w64).all():
        raise IntelligenceError("Non-finite matrix passed to compile_structural_operator_from_matrix.")
    if isinstance(max_rank, bool) or not isinstance(max_rank, int) or max_rank < 0:
        raise IntelligenceError("max_rank must be an integer >= 0.")
    if isinstance(max_sparse_outliers, bool) or not isinstance(max_sparse_outliers, int) or max_sparse_outliers < 0:
        raise IntelligenceError("max_sparse_outliers must be an integer >= 0.")
    if not math.isfinite(float(ridge)) or float(ridge) < 0.0:
        raise IntelligenceError("ridge must be finite and >= 0.")

    rows, cols = int(w64.shape[0]), int(w64.shape[1])
    l_mat: np.ndarray | None = None
    l_inv: np.ndarray | None = None
    if activation_cov is not None:
        cov64 = np.asarray(activation_cov, dtype=np.float64)
        if cov64.shape != (cols, cols) or not np.isfinite(cov64).all():
            raise IntelligenceError(f"activation_cov must be finite shape ({cols}, {cols}), got {cov64.shape}.")
        cov_sym = 0.5 * (cov64 + cov64.T)
        eigvals, eigvecs = np.linalg.eigh(cov_sym)
        pos_eigs = np.maximum(eigvals, 0.0)
        mean_var = float(np.mean(pos_eigs))
        delta = max(float(ridge) * max(mean_var, 1e-12), 1e-12)
        rt = np.sqrt(pos_eigs + delta)
        l_mat = (eigvecs * rt[None, :]) @ eigvecs.T
        l_inv = (eigvecs * (1.0 / rt)[None, :]) @ eigvecs.T

    rem = w64.copy()
    diag_f32: np.ndarray | None = None
    if include_diag:
        m_diag = min(rows, cols)
        d_idx = np.arange(m_diag, dtype=np.int64)
        diag_f32 = rem[d_idx, d_idx].astype(np.float32)
        rem[d_idx, d_idx] -= diag_f32.astype(np.float64)

    u_mat: np.ndarray | None = None
    v_mat: np.ndarray | None = None
    eff_max_rank = min(max_rank, rows, cols)
    if eff_max_rank > 0:
        if l_mat is not None and l_inv is not None:
            u_svd, s_svd, vt_svd = np.linalg.svd(rem @ l_mat, full_matrices=False)
            keep = int(np.sum(s_svd[:eff_max_rank] > 1e-12))
            if keep > 0:
                rt_s = np.sqrt(s_svd[:keep])
                u_mat = np.ascontiguousarray((u_svd[:, :keep] * rt_s[None, :]).astype(np.float32))
                v_weighted = l_inv @ (vt_svd[:keep, :].T * rt_s[None, :])
                v_mat = np.ascontiguousarray(v_weighted.astype(np.float32))
                rem = rem - (u_mat.astype(np.float64) @ v_mat.astype(np.float64).T)
        else:
            u_svd, s_svd, vt_svd = np.linalg.svd(rem, full_matrices=False)
            keep = int(np.sum(s_svd[:eff_max_rank] > 1e-12))
            if keep > 0:
                rt_s = np.sqrt(s_svd[:keep])
                u_mat = np.ascontiguousarray((u_svd[:, :keep] * rt_s[None, :]).astype(np.float32))
                v_mat = np.ascontiguousarray((vt_svd[:keep, :].T * rt_s[None, :]).astype(np.float32))
                rem = rem - (u_mat.astype(np.float64) @ v_mat.astype(np.float64).T)

    sparse_delta: list[tuple[int, int, float]] = []
    eff_sparse = min(max_sparse_outliers, rows * cols)
    if eff_sparse > 0:
        if activation_cov is not None and l_mat is not None:
            # Exact greedy coordinate descent in the Sigma_X metric:
            # Delta_ij* = (E @ Sigma_X)_ij / Sigma_X_jj strictly minimizes ||(E - Delta) L||_F^2
            # and NEVER destroys orthogonality when E @ Sigma_X ~ 0!
            cov_reg = l_mat @ l_mat.T
            diag_cov = np.maximum(np.diag(cov_reg), 1e-12)
            e_cov = rem @ cov_reg  # [rows, cols]
            chosen: dict[tuple[int, int], float] = {}
            base_energy = float(np.sum(e_cov * rem))
            tol_gain = 1e-12 * max(base_energy, 1.0)
            for _ in range(eff_sparse):
                gains = (e_cov * e_cov) / diag_cov[None, :]
                best_flat = int(np.argmax(gains))
                best_gain = float(gains.ravel()[best_flat])
                if best_gain <= tol_gain:
                    break
                r_i, c_j = divmod(best_flat, cols)
                step_val = float(np.float32(e_cov[r_i, c_j] / diag_cov[c_j]))
                if abs(step_val) <= 1e-9:
                    break
                rem[r_i, c_j] -= step_val
                e_cov[r_i, :] -= step_val * cov_reg[c_j, :]
                chosen[(r_i, c_j)] = chosen.get((r_i, c_j), 0.0) + step_val
            for (r_i, c_j), val in sorted(chosen.items()):
                v32 = float(np.float32(val))
                if abs(v32) > 1e-9:
                    sparse_delta.append((r_i, c_j, v32))
        else:
            flat_abs = np.abs(rem).ravel()
            if float(np.max(flat_abs)) > 1e-9:
                if eff_sparse < flat_abs.size:
                    top_idx = np.argpartition(-flat_abs, eff_sparse - 1)[:eff_sparse]
                    top_idx = top_idx[np.argsort(-flat_abs[top_idx])]
                else:
                    top_idx = np.argsort(-flat_abs)
                for idx_flat in top_idx:
                    r_i, c_j = divmod(int(idx_flat), cols)
                    val = float(np.float32(rem[r_i, c_j]))
                    if abs(val) > 1e-9:
                        sparse_delta.append((r_i, c_j, val))

    op = StructuralLinearOperator(
        rows=rows,
        cols=cols,
        u_mat=u_mat,
        v_mat=v_mat,
        sparse_delta=tuple(sparse_delta),
        diag_vec=diag_f32,
    )
    w_hat = op.materialize_dense().astype(np.float64)
    frob_err = float(np.linalg.norm(w64 - w_hat, ord="fro"))
    w_norm = float(np.linalg.norm(w64, ord="fro"))
    rel_frob_err = frob_err / max(w_norm, 1e-12)
    return op, frob_err, rel_frob_err


@dataclass(frozen=True)
class ProceduralTensorRecord:
    """Auditable per-tensor entry inside `vl.procedural-model-genome.v1`."""

    name: str
    kind: str  # "structural_2d" | "dense_vector"
    shape: tuple[int, ...]
    has_diag: bool
    orbit_len: int
    rank: int
    sparse_nnz: int
    dense_bytes: int
    procedural_bytes: int
    frob_err_num: int
    frob_err_den: int
    rel_frob_err_num: int
    rel_frob_err_den: int
    factor_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dense_bytes": self.dense_bytes,
            "factor_digest": self.factor_digest,
            "frob_err_den": self.frob_err_den,
            "frob_err_num": self.frob_err_num,
            "has_diag": self.has_diag,
            "kind": self.kind,
            "name": self.name,
            "orbit_len": self.orbit_len,
            "procedural_bytes": self.procedural_bytes,
            "rank": self.rank,
            "rel_frob_err_den": self.rel_frob_err_den,
            "rel_frob_err_num": self.rel_frob_err_num,
            "shape": list(self.shape),
            "sparse_nnz": self.sparse_nnz,
        }


def _canonicalize_arch_no_floats(obj: Any) -> Any:
    """Convert nested config values to float-free canonical JSON (exact Python/JS/Rust digest parity)."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise IntelligenceError(f"Non-finite float {obj!r} in procedural genome architecture.")
        if obj.is_integer():
            return int(obj)
        return f"{obj:.12g}"
    if isinstance(obj, Mapping):
        return {str(k): _canonicalize_arch_no_floats(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        return [_canonicalize_arch_no_floats(v) for v in obj]
    return str(obj)


@dataclass(frozen=True)
class ProceduralModelGenome:
    r"""Cryptographically certified Virtual Layer Model Genome (`vl.procedural-model-genome.v1`).

    Represents an entire neural model (or compiled layer slice of a real streamed teacher) purely via
    `StructuralLinearOperator` Grounds + compact 1D vectors, with exact rational Frobenius error
    enclosures and byte-exact compression ratios verifiable by both `audit.py` and `audit.mjs`.
    """

    model_id: str
    synthesis_mode: str  # "compiled_from_teacher" | "procedural_seed"
    seed_digest: str | None
    config: Mapping[str, Any]
    operators: Mapping[str, StructuralLinearOperator]
    vectors: Mapping[str, np.ndarray]
    records: tuple[ProceduralTensorRecord, ...]
    genome_digest: str

    @property
    def dense_bytes_total(self) -> int:
        return sum(r.dense_bytes for r in self.records)

    @property
    def procedural_bytes_total(self) -> int:
        return sum(r.procedural_bytes for r in self.records)

    @property
    def compression_ratio(self) -> float:
        return float(self.dense_bytes_total) / float(max(1, self.procedural_bytes_total))

    @property
    def max_rel_frob_error(self) -> Fraction:
        if not self.records:
            return Fraction(0)
        return max(Fraction(r.rel_frob_err_num, r.rel_frob_err_den) for r in self.records)

    def to_certificate(self) -> dict[str, Any]:
        """Emit standalone JSON bundle (`vl.procedural-model-genome.v1`) for `audit.py` & `audit.mjs`."""
        max_rel = self.max_rel_frob_error
        dense_tot = self.dense_bytes_total
        proc_tot = self.procedural_bytes_total
        body = {
            "architecture": _canonicalize_arch_no_floats(self.config),
            "compression_ratio_den": proc_tot,
            "compression_ratio_num": dense_tot,
            "dense_bytes_total": dense_tot,
            "max_rel_frob_error_den": int(max_rel.denominator),
            "max_rel_frob_error_num": int(max_rel.numerator),
            "model_id": self.model_id,
            "procedural_bytes_total": proc_tot,
            "schema": "vl.procedural-model-genome.v1",
            "seed_digest": self.seed_digest,
            "synthesis_mode": self.synthesis_mode,
            "tensors": [r.to_dict() for r in self.records],
        }
        return {**body, "genome_digest": self.genome_digest}

    def to_provider(self, *, revision: str = "procedural-v1") -> ProceduralGroundWeightProvider:
        """Mount this genome directly as a zero-download `ProceduralGroundWeightProvider`."""
        return ProceduralGroundWeightProvider(
            self.operators,
            vectors=self.vectors,
            config=self.config,
            model_id=self.model_id,
            revision=revision,
        )


def _finalize_procedural_genome(
    *,
    model_id: str,
    synthesis_mode: str,
    seed_digest: str | None,
    config: Mapping[str, Any],
    operators: Mapping[str, StructuralLinearOperator],
    vectors: Mapping[str, np.ndarray],
    records: Sequence[ProceduralTensorRecord],
) -> ProceduralModelGenome:
    if synthesis_mode not in ("compiled_from_teacher", "procedural_seed"):
        raise IntelligenceError(f"Unsupported synthesis_mode {synthesis_mode!r}.")
    sorted_recs = tuple(sorted(records, key=lambda r: r.name))
    if not sorted_recs:
        raise IntelligenceError("ProceduralModelGenome requires at least one tensor record.")
    dense_tot = sum(r.dense_bytes for r in sorted_recs)
    proc_tot = sum(r.procedural_bytes for r in sorted_recs)
    if proc_tot <= 0:
        raise IntelligenceError("ProceduralModelGenome procedural_bytes_total must be > 0.")
    max_rel = max(Fraction(r.rel_frob_err_num, r.rel_frob_err_den) for r in sorted_recs)
    body = {
        "architecture": _canonicalize_arch_no_floats(config),
        "compression_ratio_den": proc_tot,
        "compression_ratio_num": dense_tot,
        "dense_bytes_total": dense_tot,
        "max_rel_frob_error_den": int(max_rel.denominator),
        "max_rel_frob_error_num": int(max_rel.numerator),
        "model_id": model_id,
        "procedural_bytes_total": proc_tot,
        "schema": "vl.procedural-model-genome.v1",
        "seed_digest": seed_digest,
        "synthesis_mode": synthesis_mode,
        "tensors": [r.to_dict() for r in sorted_recs],
    }
    dg = domain_digest("vl.procedural-model-genome.v1", body)
    return ProceduralModelGenome(
        model_id=model_id,
        synthesis_mode=synthesis_mode,
        seed_digest=seed_digest,
        config=dict(config),
        operators=dict(operators),
        vectors={k: np.ascontiguousarray(v, dtype=np.float32).copy() for k, v in vectors.items()},
        records=sorted_recs,
        genome_digest=dg,
    )


def compile_procedural_genome_from_weights(
    model_id: str,
    config: Mapping[str, Any],
    weights_map: Mapping[str, np.ndarray],
    *,
    max_rank: int = 16,
    max_sparse_outliers: int = 64,
    include_diag: bool = True,
    max_rel_frob_error: float | None = None,
    keep_dense_names: Sequence[str] = (),
    activation_covs: Mapping[str, np.ndarray] | None = None,
    ridge: float = 1e-4,
) -> ProceduralModelGenome:
    """Compile any model weight dictionary (including live streamed teacher weights!) into a certified
    `ProceduralModelGenome` (`vl.procedural-model-genome.v1`).

    When `activation_covs` maps tensor names to observed activation second-moment matrices $\\Sigma_X$,
    compiles optimal activation-weighted low-rank factors while STILL certifying the exact worst-case
    Frobenius error enclosure for cross-language `audit.py` & `audit.mjs` verification!

    Refuses honestly (`IntelligenceError`) if `max_rel_frob_error` is specified and cannot be met
    within the declared `(max_rank, max_sparse_outliers)` budget!
    """
    if not weights_map:
        raise IntelligenceError("compile_procedural_genome_from_weights requires non-empty weights_map.")
    keep_set = set(keep_dense_names)
    cov_map = activation_covs or {}
    operators: dict[str, StructuralLinearOperator] = {}
    vectors: dict[str, np.ndarray] = {}
    records: list[ProceduralTensorRecord] = []

    for name in sorted(weights_map.keys()):
        arr = np.ascontiguousarray(weights_map[name], dtype=np.float32)
        if not np.isfinite(arr).all():
            raise IntelligenceError(f"Non-finite weight tensor {name!r}.")
        dense_b = 4 * int(arr.size)
        if arr.ndim == 2 and name not in keep_set and min(arr.shape) > 1:
            op, frob_err, rel_err = compile_structural_operator_from_matrix(
                arr,
                max_rank=max_rank,
                max_sparse_outliers=max_sparse_outliers,
                include_diag=include_diag,
                activation_cov=cov_map.get(name),
                ridge=ridge,
            )
            if max_rel_frob_error is not None and rel_err > float(max_rel_frob_error):
                raise IntelligenceError(
                    f"Procedural compilation refused for {name!r}: rel_frob_err={rel_err:.6g} "
                    f"> max_rel_frob_error={max_rel_frob_error:.6g} at rank={max_rank}, sparse={max_sparse_outliers}."
                )
            f_num, f_den = _rational_upper_bound(frob_err)
            r_num, r_den = _rational_upper_bound(rel_err)
            operators[name] = op
            records.append(
                ProceduralTensorRecord(
                    name=name,
                    kind="structural_2d",
                    shape=(int(arr.shape[0]), int(arr.shape[1])),
                    has_diag=(op.diag_vec is not None),
                    orbit_len=len(op.orbit),
                    rank=op.rank,
                    sparse_nnz=len(op.sparse_delta),
                    dense_bytes=dense_b,
                    procedural_bytes=op.procedural_bytes,
                    frob_err_num=f_num,
                    frob_err_den=f_den,
                    rel_frob_err_num=r_num,
                    rel_frob_err_den=r_den,
                    factor_digest=op.ground_digest,
                )
            )
        else:
            norm_arr = np.where(arr == 0.0, np.float32(0.0), arr)
            vectors[name] = arr
            records.append(
                ProceduralTensorRecord(
                    name=name,
                    kind="dense_vector",
                    shape=tuple(int(s) for s in arr.shape),
                    has_diag=False,
                    orbit_len=0,
                    rank=0,
                    sparse_nnz=0,
                    dense_bytes=dense_b,
                    procedural_bytes=dense_b,
                    frob_err_num=0,
                    frob_err_den=1,
                    rel_frob_err_num=0,
                    rel_frob_err_den=1,
                    factor_digest=sha256_hex(norm_arr.tobytes()),
                )
            )

    return _finalize_procedural_genome(
        model_id=model_id,
        synthesis_mode="compiled_from_teacher",
        seed_digest=None,
        config=config,
        operators=operators,
        vectors=vectors,
        records=records,
    )


def _deterministic_seed_rng(seed_digest: str, tensor_name: str) -> np.random.Generator:
    """Derive a cross-platform reproducible PCG64 stream from `(seed_digest, tensor_name)`."""
    h = sha256_hex(f"{seed_digest}:{tensor_name}".encode())
    seed_int = int.from_bytes(bytes.fromhex(h[:16]), "little")
    return np.random.default_rng(seed_int)


def _synth_structural_op(
    seed_digest: str,
    name: str,
    rows: int,
    cols: int,
    *,
    rank: int,
    orbit_len: int = 4,
    sparse_nnz: int = 8,
    scale: float = 0.08,
) -> StructuralLinearOperator:
    rng = _deterministic_seed_rng(seed_digest, name)
    eff_r = max(1, min(int(rank), rows, cols))
    u = (rng.standard_normal((rows, eff_r)) * math.sqrt(scale / eff_r)).astype(np.float32)
    v = (rng.standard_normal((cols, eff_r)) * math.sqrt(scale / eff_r)).astype(np.float32)
    m_diag = min(rows, cols)
    diag = (rng.standard_normal(m_diag) * (scale * 0.25)).astype(np.float32)
    eff_orb = max(0, int(orbit_len))
    orbit = tuple(float(np.float32(x)) for x in (rng.standard_normal(eff_orb) * (scale * 0.1))) if eff_orb > 0 else ()
    eff_sp = max(0, min(int(sparse_nnz), rows * cols))
    used_rc: set[tuple[int, int]] = set()
    delta: list[tuple[int, int, float]] = []
    for _ in range(eff_sp):
        r_i = int(rng.integers(0, rows))
        c_j = int(rng.integers(0, cols))
        if (r_i, c_j) in used_rc:
            continue
        used_rc.add((r_i, c_j))
        delta.append((r_i, c_j, float(np.float32(rng.standard_normal() * (scale * 0.5)))))
    return StructuralLinearOperator(
        rows=rows,
        cols=cols,
        orbit=orbit,
        stride=1,
        u_mat=u,
        v_mat=v,
        sparse_delta=tuple(delta),
        diag_vec=diag,
    )


def synthesize_procedural_model_genome(
    model_id: str,
    *,
    seed: int | str = "vl-procedural-2026",
    n_layers: int = 3,
    hidden_size: int = 64,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    intermediate_size: int = 128,
    vocab_size: int = 256,
    layer_types: Sequence[str] | None = None,
    use_mhc: bool = False,
    mhc_streams: int = 4,
    rank: int = 6,
    orbit_len: int = 4,
    sparse_nnz: int = 8,
) -> ProceduralModelGenome:
    """Zero-download procedural model synthesizer generating a runnable multi-layer hybrid
    (`gqa` / `gdn` / `shortconv` / `mla` + optional `mHC` Birkhoff) model purely from a SHA-256 seed!

    Every 2D projection is synthesized directly as a compact `StructuralLinearOperator` Ground with
    exact `0` approximation error (`procedural_seed` is exact by construction) and mounts straight into
    `StreamingTransformerEngine` via `genome.to_provider()`!
    """
    for pname, pval, lo in (
        ("n_layers", n_layers, 1),
        ("hidden_size", hidden_size, 4),
        ("n_heads", n_heads, 1),
        ("n_kv_heads", n_kv_heads, 1),
        ("intermediate_size", intermediate_size, 1),
        ("vocab_size", vocab_size, 2),
        ("rank", rank, 1),
        ("orbit_len", orbit_len, 0),
        ("sparse_nnz", sparse_nnz, 0),
    ):
        if isinstance(pval, bool) or not isinstance(pval, int) or pval < lo:
            raise IntelligenceError(f"Invalid procedural model parameter {pname}={pval!r} (expected int >= {lo}).")
    if use_mhc and (isinstance(mhc_streams, bool) or not isinstance(mhc_streams, int) or mhc_streams < 1):
        raise IntelligenceError(f"Invalid mhc_streams={mhc_streams!r} when use_mhc=True.")
    if hidden_size % n_heads != 0 or n_heads % n_kv_heads != 0:
        raise IntelligenceError("Invalid procedural model dimensions: hidden_size % n_heads and n_heads % n_kv_heads must be 0.")
    head_dim = hidden_size // n_heads
    if head_dim < 2 or head_dim % 2 != 0:
        raise IntelligenceError(f"Procedural model head_dim={head_dim} must be an even integer >= 2 for RoPE compatibility.")
    if layer_types is None:
        raw_lt = [("shortconv" if i % 3 == 0 else ("gdn" if i % 3 == 1 else "full_attention")) for i in range(n_layers)]
    else:
        if len(layer_types) != n_layers:
            raise IntelligenceError("len(layer_types) must equal n_layers.")
        raw_lt = [str(lt) for lt in layer_types]

    seed_dg = domain_digest(
        "vl.procedural-seed.v1",
        {
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "layer_types": raw_lt,
            "mhc_streams": mhc_streams if use_mhc else 0,
            "model_id": model_id,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "n_layers": n_layers,
            "orbit_len": orbit_len,
            "rank": rank,
            "seed": str(seed),
            "sparse_nnz": sparse_nnz,
            "use_mhc": bool(use_mhc),
            "vocab_size": vocab_size,
        },
    )
    kv_lora_rank = max(4, hidden_size // 4)
    # RoPE dimension MUST be an even integer <= head_dim (e.g. head_dim=6 -> qk_rope_dim=2, NOT 3!)
    qk_rope_dim = max(2, (head_dim // 2) & ~1) if head_dim >= 4 else 2
    qk_nope_dim = head_dim - qk_rope_dim

    cfg: dict[str, Any] = {
        "head_dim": head_dim,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "kv_lora_rank": kv_lora_rank,
        "layer_types": raw_lt,
        "mhc_streams": mhc_streams if use_mhc else 0,
        "model_type": "vl_procedural_hybrid",
        "num_attention_heads": n_heads,
        "num_hidden_layers": n_layers,
        "num_key_value_heads": n_kv_heads,
        "qk_rope_head_dim": qk_rope_dim,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "use_mhc": bool(use_mhc),
        "vocab_size": vocab_size,
    }

    operators: dict[str, StructuralLinearOperator] = {}
    vectors: dict[str, np.ndarray] = {}
    records: list[ProceduralTensorRecord] = []

    def _add_op(name: str, r_dim: int, c_dim: int, *, sc: float = 0.08) -> None:
        op = _synth_structural_op(
            seed_dg,
            name,
            r_dim,
            c_dim,
            rank=rank,
            orbit_len=orbit_len,
            sparse_nnz=sparse_nnz,
            scale=sc,
        )
        operators[name] = op
        records.append(
            ProceduralTensorRecord(
                name=name,
                kind="structural_2d",
                shape=(r_dim, c_dim),
                has_diag=(op.diag_vec is not None),
                orbit_len=len(op.orbit),
                rank=op.rank,
                sparse_nnz=len(op.sparse_delta),
                dense_bytes=4 * r_dim * c_dim,
                procedural_bytes=op.procedural_bytes,
                frob_err_num=0,
                frob_err_den=1,
                rel_frob_err_num=0,
                rel_frob_err_den=1,
                factor_digest=op.ground_digest,
            )
        )

    def _add_vec(name: str, arr: np.ndarray) -> None:
        a32 = np.ascontiguousarray(arr, dtype=np.float32)
        norm_a = np.where(a32 == 0.0, np.float32(0.0), a32)
        vectors[name] = a32
        b = 4 * int(a32.size)
        records.append(
            ProceduralTensorRecord(
                name=name,
                kind="dense_vector",
                shape=tuple(int(s) for s in a32.shape),
                has_diag=False,
                orbit_len=0,
                rank=0,
                sparse_nnz=0,
                dense_bytes=b,
                procedural_bytes=b,
                frob_err_num=0,
                frob_err_den=1,
                rel_frob_err_num=0,
                rel_frob_err_den=1,
                factor_digest=sha256_hex(norm_a.tobytes()),
            )
        )

    _add_op("model.embed_tokens.weight", vocab_size, hidden_size, sc=0.12)
    _add_vec("model.norm.weight", np.ones(hidden_size, dtype=np.float32))

    for i, lt_raw in enumerate(raw_lt):
        pfx = f"model.layers.{i}"
        lt = lt_raw.lower()
        _add_vec(f"{pfx}.input_layernorm.weight", np.ones(hidden_size, dtype=np.float32))
        _add_vec(f"{pfx}.post_attention_layernorm.weight", np.ones(hidden_size, dtype=np.float32))
        _add_op(f"{pfx}.mlp.gate_proj.weight", intermediate_size, hidden_size)
        _add_op(f"{pfx}.mlp.up_proj.weight", intermediate_size, hidden_size)
        _add_op(f"{pfx}.mlp.down_proj.weight", hidden_size, intermediate_size)

        if "linear" in lt or "gdn" in lt or "deltanet" in lt:
            _add_op(f"{pfx}.linear_attn.q_proj.weight", hidden_size, hidden_size)
            _add_op(f"{pfx}.linear_attn.k_proj.weight", hidden_size, hidden_size)
            _add_op(f"{pfx}.linear_attn.v_proj.weight", hidden_size, hidden_size)
            _add_op(f"{pfx}.linear_attn.a_proj.weight", n_heads, hidden_size)
            _add_op(f"{pfx}.linear_attn.b_proj.weight", n_heads, hidden_size)
            _add_op(f"{pfx}.linear_attn.o_proj.weight", hidden_size, hidden_size)
            rng_c = _deterministic_seed_rng(seed_dg, f"{pfx}.linear_attn.conv1d.weight")
            _add_vec(
                f"{pfx}.linear_attn.conv1d.weight",
                (rng_c.standard_normal((hidden_size, 1, 4)) * 0.1).astype(np.float32),
            )
        elif "conv" in lt or "ssm" in lt:
            _add_op(f"{pfx}.conv.in_proj.weight", 3 * hidden_size, hidden_size)
            _add_op(f"{pfx}.conv.out_proj.weight", hidden_size, hidden_size)
            rng_c = _deterministic_seed_rng(seed_dg, f"{pfx}.conv.conv.weight")
            _add_vec(
                f"{pfx}.conv.conv.weight",
                (rng_c.standard_normal((hidden_size, 1, 4)) * 0.1).astype(np.float32),
            )
        elif "mla" in lt or "latent" in lt:
            _add_op(f"{pfx}.self_attn.q_proj.weight", n_heads * (qk_nope_dim + qk_rope_dim), hidden_size)
            _add_op(f"{pfx}.self_attn.kv_a_proj_with_mqa.weight", kv_lora_rank + qk_rope_dim, hidden_size)
            _add_vec(f"{pfx}.self_attn.kv_a_layernorm.weight", np.ones(kv_lora_rank, dtype=np.float32))
            _add_op(f"{pfx}.self_attn.kv_b_proj.weight", n_heads * (qk_nope_dim + head_dim), kv_lora_rank)
            _add_op(f"{pfx}.self_attn.o_proj.weight", hidden_size, n_heads * head_dim)
        else:
            _add_op(f"{pfx}.self_attn.q_proj.weight", n_heads * head_dim, hidden_size)
            _add_op(f"{pfx}.self_attn.k_proj.weight", n_kv_heads * head_dim, hidden_size)
            _add_op(f"{pfx}.self_attn.v_proj.weight", n_kv_heads * head_dim, hidden_size)
            _add_op(f"{pfx}.self_attn.o_proj.weight", hidden_size, n_heads * head_dim)

        if use_mhc:
            for branch in ("mhc_attn", "mhc_ffn"):
                rng_m = _deterministic_seed_rng(seed_dg, f"{pfx}.{branch}")
                _add_vec(f"{pfx}.{branch}.h_pre", (rng_m.standard_normal(mhc_streams) * 0.1).astype(np.float32))
                _add_vec(f"{pfx}.{branch}.h_post", (rng_m.standard_normal(mhc_streams) * 0.1).astype(np.float32))
                _add_vec(
                    f"{pfx}.{branch}.h_res_logits",
                    (np.eye(mhc_streams, dtype=np.float32) * 3.0 + rng_m.standard_normal((mhc_streams, mhc_streams)) * 0.1).astype(np.float32),
                )

    return _finalize_procedural_genome(
        model_id=model_id,
        synthesis_mode="procedural_seed",
        seed_digest=seed_dg,
        config=cfg,
        operators=operators,
        vectors=vectors,
        records=records,
    )
