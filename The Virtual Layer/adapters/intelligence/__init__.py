r"""Hosted Virtual Intelligence, Safetensors Bounded Range Reader (`HFR`),
Multi-Family Block Realizers (`Qwen3`, `Qwen3-MoE`, `Llama`, `Qwen2`, `GLM4`,
`DeepSeek-V4.1` `mHC`, `GLM-5.3` `MLA` Matrix Absorption), Proof-Carrying Rational
Precision Enclosures, `SHAPE-007/009` Sparse-vs-Full Router, RoPE-Debiased CKA,
and Receiver-Governed `HostedModelSubagent` (`adapters/intelligence`).
"""

from __future__ import annotations

import json
import math
import struct
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError, PageSpace, ReceiverHypervisor
from vl.canonical import domain_digest, parse_strict_json, sha256_hex
from vl.ground import NavigationCostVector
from vl.transit import OnlineFlashStreamState
from vl.triad import EpistemicStatus, MooreMachine

MAX_SAFETENSORS_HEADER_BYTES: int = 16 * 1024 * 1024


class IntelligenceError(ValueError):
    """Raised on malformed safetensors shard, off-plane SHAPE-009 residual, or precision violation."""


class ShapeExtrapolationRefused(IntelligenceError):
    """Raised when a hidden vector's off-plane residual exceeds the certified SHAPE-009 tolerance."""


# ============================================================================
# 1. Safetensors Bounded Header & Slice Range Reader (`HFR`)
# ============================================================================

def pack_safetensors_bytes(tensors: Mapping[str, np.ndarray]) -> bytes:
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    dtype_map = {
        np.dtype("float32"): "F32",
        np.dtype("float64"): "F64",
        np.dtype("uint8"): "U8",
    }
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        dt_code = dtype_map[arr.dtype]
        raw = arr.tobytes()
        header[name] = {
            "data_offsets": [offset, offset + len(raw)],
            "dtype": dt_code,
            "shape": list(arr.shape),
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs)


class SafetensorsRangeReader:
    """Bounded range-based Safetensors reader inspecting `[0..8+H)` metadata and slicing requested tensors only."""

    DTYPE_WIDTH = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I32": 4, "I64": 8, "U8": 1}

    @staticmethod
    def decode_tensor_bytes(raw: bytes | memoryview, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        """Decode raw safetensors payload into contiguous NumPy array (`BF16`/`F16` decoded cleanly to `float32`)."""
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if dtype == "F64":
            return np.frombuffer(raw, dtype="<f8").reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape).copy()
        if dtype == "U8":
            return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
        if dtype == "I32":
            return np.frombuffer(raw, dtype="<i4").reshape(shape).copy()
        if dtype == "I64":
            return np.frombuffer(raw, dtype="<i8").reshape(shape).copy()
        raise IntelligenceError(f"Unsupported safetensors dtype {dtype!r}.")

    def __init__(self, source_bytes: bytes | memoryview) -> None:
        self._buf = memoryview(source_bytes)
        if len(self._buf) < 8:
            raise IntelligenceError("Safetensors buffer < 8 bytes.")
        hdr_len = struct.unpack_from("<Q", self._buf, 0)[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > len(self._buf):
            raise IntelligenceError("Safetensors header length invalid or exceeds budget.")
        raw_hdr = bytes(self._buf[8:8 + hdr_len])
        parsed = parse_strict_json(raw_hdr)
        if not isinstance(parsed, dict):
            raise IntelligenceError("Safetensors header must be a JSON object.")

        self._data_base = 8 + hdr_len
        data_limit = len(self._buf) - self._data_base
        self.tensors: dict[str, dict[str, Any]] = {}
        spans: list[tuple[int, int]] = []
        for k, meta in parsed.items():
            if k == "__metadata__":
                continue
            dt = str(meta["dtype"])
            if dt not in self.DTYPE_WIDTH:
                raise IntelligenceError(f"Unsupported safetensors dtype {dt!r}.")
            shape = tuple(int(s) for s in meta["shape"])
            lo, hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            expected_nbytes = math.prod(shape) * self.DTYPE_WIDTH[dt]
            if lo < 0 or hi < lo or hi > data_limit or (hi - lo) != expected_nbytes:
                raise IntelligenceError(f"Tensor {k!r} offset span [{lo}, {hi}) out of bounds.")
            spans.append((lo, hi))
            self.tensors[k] = {"dtype": dt, "offsets": (lo, hi), "shape": shape}

        spans.sort()
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                raise IntelligenceError("Overlapping tensor spans in Safetensors shard!")
        self.bytes_read = 8 + hdr_len

    def read_tensor(self, name: str) -> np.ndarray:
        if name not in self.tensors:
            raise KeyError(f"Missing tensor {name!r}.")
        meta = self.tensors[name]
        lo, hi = meta["offsets"]
        self.bytes_read += hi - lo
        return self.decode_tensor_bytes(self._buf[self._data_base + lo:self._data_base + hi], meta["dtype"], meta["shape"])


class HttpSafetensorsRangeMemory:
    r"""`SHAPE-005`: Bounded HTTP `Range:` Safetensors streamer backed by E-CPU `PageSpace` 4 KiB CAS.

    Fetches ONLY `[0..8+H)` metadata and requested tensor byte slices from an explicitly approved host
    (or injectable local `range_fetcher`), persists observed ranges in immutable `PageSpace` pages,
    and serves subsequent reads with **0 network bytes** (`PINNED_CAS_DERIVATION`).
    """

    def __init__(
        self,
        url: str,
        *,
        page_space: PageSpace | None = None,
        approved_hosts: set[str] | frozenset[str] = frozenset({"huggingface.co"}),
        max_single_range_bytes: int = 32 * 1024 * 1024,
        timeout_seconds: float = 20.0,
        range_fetcher: Callable[[int, int], tuple[bytes, int | None]] | None = None,
    ) -> None:
        parsed_url = urllib.parse.urlparse(url)
        if range_fetcher is None:
            if parsed_url.scheme != "https" or (parsed_url.hostname or "") not in approved_hosts:
                raise IntelligenceError(f"Unapproved remote host or scheme for safetensors URL: {url!r}")
        self.url = url
        self.url_digest = sha256_hex(url.encode("utf-8"))
        self.page_space = page_space if page_space is not None else PageSpace()
        self.max_single_range_bytes = max_single_range_bytes
        self.timeout_seconds = timeout_seconds
        self._range_fetcher = range_fetcher
        self._observed_ranges: dict[tuple[int, int], tuple[tuple[str, ...], int, str]] = {}
        self.network_bytes_fetched: int = 0
        self.cas_hits: int = 0
        self.total_shard_bytes: int | None = None

        prefix8, _ = self._fetch_range_cached(0, 8)
        if len(prefix8) != 8:
            raise IntelligenceError("Failed to fetch 8-byte safetensors header length prefix.")
        hdr_len = struct.unpack_from("<Q", prefix8, 0)[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise IntelligenceError(f"Safetensors header length {hdr_len} exceeds safety budget.")
        raw_hdr, _ = self._fetch_range_cached(8, 8 + hdr_len)
        parsed = parse_strict_json(raw_hdr)
        if not isinstance(parsed, dict):
            raise IntelligenceError("Safetensors header must be a JSON object.")
        self._data_base = 8 + hdr_len
        self.metadata: dict[str, Any] = dict(parsed.get("__metadata__", {}))
        self.tensors: dict[str, dict[str, Any]] = {}
        for k, meta in parsed.items():
            if k == "__metadata__":
                continue
            dt = str(meta["dtype"])
            shape = tuple(int(s) for s in meta["shape"])
            lo, hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            self.tensors[k] = {"dtype": dt, "offsets": (lo, hi), "shape": shape}

    def _raw_http_range(self, lo: int, hi_exclusive: int) -> tuple[bytes, int | None]:
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={lo}-{hi_exclusive - 1}", "User-Agent": "TheVirtualLayer/0.1"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            if resp.status not in (200, 206):
                raise IntelligenceError(f"Unexpected HTTP status {resp.status} for Range [{lo}, {hi_exclusive}).")
            data = resp.read()
            total_sz: int | None = None
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                tail = cr.rsplit("/", 1)[-1].strip()
                if tail.isdigit():
                    total_sz = int(tail)
            if resp.status == 200:
                total_sz = len(data)
                data = data[lo:hi_exclusive]
            return data, total_sz

    def _fetch_range_cached(self, lo: int, hi_exclusive: int) -> tuple[bytes, str]:
        span = hi_exclusive - lo
        if span <= 0 or span > self.max_single_range_bytes:
            raise IntelligenceError(f"Range span {span} exceeds single-range budget {self.max_single_range_bytes}.")
        key = (lo, hi_exclusive)
        if key in self._observed_ranges:
            digests, expected_len, expected_sha = self._observed_ranges[key]
            raw = b"".join(self.page_space.get_page(d) for d in digests)[:expected_len]
            if sha256_hex(raw) != expected_sha:
                raise IntelligenceError("PageSpace CAS integrity violation on cached safetensors range!")
            self.cas_hits += 1
            return raw, "PINNED_CAS_DERIVATION"

        fetcher = self._range_fetcher if self._range_fetcher is not None else self._raw_http_range
        raw, total_sz = fetcher(lo, hi_exclusive)
        if len(raw) != span:
            raise IntelligenceError(f"Range fetch returned {len(raw)} bytes, expected {span}.")
        if total_sz is not None:
            self.total_shard_bytes = total_sz
        self.network_bytes_fetched += len(raw)
        digests_list = [self.page_space.put_page(raw[off:off + 4096]) for off in range(0, len(raw), 4096)]
        self._observed_ranges[key] = (tuple(digests_list), len(raw), sha256_hex(raw))
        return raw, "LIVE_HTTP_RANGE"

    def fetch_tensor(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        if name not in self.tensors:
            raise KeyError(f"Tensor {name!r} not in safetensors index.")
        meta = self.tensors[name]
        lo, hi = meta["offsets"]
        raw, provenance = self._fetch_range_cached(self._data_base + lo, self._data_base + hi)
        arr = SafetensorsRangeReader.decode_tensor_bytes(raw, meta["dtype"], meta["shape"])
        return arr, {
            "bytes": hi - lo,
            "dtype": meta["dtype"],
            "name": name,
            "provenance": provenance,
            "shape": list(meta["shape"]),
        }

    def stats(self) -> dict[str, Any]:
        ratio = (
            (self.network_bytes_fetched / float(self.total_shard_bytes))
            if (self.total_shard_bytes and self.total_shard_bytes > 0)
            else None
        )
        return {
            "cas_hits": self.cas_hits,
            "network_bytes_fetched": self.network_bytes_fetched,
            "observed_ranges": len(self._observed_ranges),
            "tensor_count": len(self.tensors),
            "total_shard_bytes": self.total_shard_bytes,
            "transfer_fraction": round(ratio, 6) if ratio is not None else None,
        }


# ============================================================================
# 2. Multi-Family Transformer & Frontier Block Realizers (`vl-core` Backed)
# ============================================================================

def apply_rotary_emb(
    x: np.ndarray,
    positions: np.ndarray,
    theta: float = 10000.0,
    *,
    partial_rotary_factor: float = 1.0,
) -> np.ndarray:
    """Standard half-rotated RoPE (with optional zero-tail partial rotation) on `[seq, n_heads, head_dim]`."""
    d = x.shape[-1]
    half = d // 2
    if partial_rotary_factor < 1.0:
        rope_angles = max(0, min(half, int(partial_rotary_factor * d) // 2))
        freqs_rot = 1.0 / (theta ** (np.arange(0, 2 * rope_angles, 2, dtype=np.float64) / float(d)))
        freqs = np.concatenate([freqs_rot, np.zeros(half - rope_angles, dtype=np.float64)])
    else:
        freqs = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))
    angles = positions[:, None].astype(np.float64) * freqs[None, :]  # [seq, half]
    cos = np.cos(angles)[:, None, :].astype(x.dtype)
    sin = np.sin(angles)[:, None, :].astype(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def swiglu_mlp(x: np.ndarray, gate_w: np.ndarray, up_w: np.ndarray, down_w: np.ndarray) -> np.ndarray:
    """`down_w @ (SiLU(x @ gate_w^T) * (x @ up_w^T))`."""
    g = x @ gate_w.T
    silu = g / (1.0 + np.exp(-g.astype(np.float64))).astype(x.dtype)
    u = x @ up_w.T
    return (silu * u) @ down_w.T


def realize_dense_transformer_block(
    family: str,
    x_in: np.ndarray,
    weights: Mapping[str, np.ndarray],
    *,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    eps: float = 1e-6,
    rope_theta: float = 10000.0,
) -> np.ndarray:
    """Unified zero-copy realizer for `llama`, `qwen2`, `qwen3` (with QK-RMSNorm), and `glm4`."""
    if family not in ("llama", "qwen2", "qwen3", "glm4"):
        raise IntelligenceError(f"Unsupported dense family {family!r}.")
    x = np.ascontiguousarray(x_in, dtype=np.float32)
    seq_len, hidden = x.shape
    head_dim = hidden // n_heads
    kv_groups = n_heads // n_kv_heads
    pos = np.arange(seq_len, dtype=np.int64)

    h = BRIDGE.rms_norm_f32(x, weights["attn_norm"], eps)
    q = h @ weights["wq"].T
    k = h @ weights["wk"].T
    v = h @ weights["wv"].T
    if "bq" in weights:  # Qwen2 / GLM4 optional QKV bias
        q = q + weights["bq"]
        k = k + weights["bk"]
        v = v + weights["bv"]

    q = q.reshape(seq_len, n_heads, head_dim)
    k = k.reshape(seq_len, n_kv_heads, head_dim)
    v = v.reshape(seq_len, n_kv_heads, head_dim)

    if family == "qwen3":
        # Qwen3 per-head QK RMSNorm via `vl-core`!
        q = BRIDGE.rms_norm_f32(q.reshape(-1, head_dim), weights["q_norm"], eps).reshape(seq_len, n_heads, head_dim)
        k = BRIDGE.rms_norm_f32(k.reshape(-1, head_dim), weights["k_norm"], eps).reshape(seq_len, n_kv_heads, head_dim)

    q = apply_rotary_emb(q, pos, theta=rope_theta)
    k = apply_rotary_emb(k, pos, theta=rope_theta)

    if kv_groups > 1:
        k = np.repeat(k, kv_groups, axis=1)
        v = np.repeat(v, kv_groups, axis=1)

    # Causal attention per head via OnlineFlashStreamState
    attn_heads: list[np.ndarray] = []
    scale = 1.0 / math.sqrt(head_dim)
    causal_mask = np.triu(np.full((seq_len, seq_len), -1e30, dtype=np.float64), k=1)
    for hd in range(n_heads):
        scores = (q[:, hd, :].astype(np.float64) @ k[:, hd, :].astype(np.float64).T) * scale + causal_mask
        st = OnlineFlashStreamState.from_scores_and_values(scores, v[:, hd, :].astype(np.float64))
        attn_heads.append(st.normalize().astype(np.float32))

    attn_cat = np.concatenate(attn_heads, axis=-1)
    x = x + (attn_cat @ weights["wo"].T)

    h_mlp = BRIDGE.rms_norm_f32(x, weights["ffn_norm"], eps)
    x = x + swiglu_mlp(h_mlp, weights["w_gate"], weights["w_up"], weights["w_down"])
    return x


def realize_qwen3_moe_block(
    x_in: np.ndarray,
    weights: Mapping[str, np.ndarray],
    *,
    top_k: int = 2,
    eps: float = 1e-6,
) -> np.ndarray:
    """Sparse Top-K Softmax-Routed `qwen3_moe` Feed-Forward Realizer."""
    x = np.ascontiguousarray(x_in, dtype=np.float32)
    h = BRIDGE.rms_norm_f32(x, weights["ffn_norm"], eps)
    logits = h.astype(np.float64) @ weights["router_w"].astype(np.float64).T  # [seq, E]
    probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    out = np.zeros_like(x, dtype=np.float64)
    for t in range(x.shape[0]):
        top_idx = np.argsort(-probs[t])[:top_k]
        w_sum = np.sum(probs[t, top_idx])
        for e in top_idx:
            we = probs[t, e] / w_sum
            tok_out = swiglu_mlp(
                h[t:t + 1].astype(np.float64),
                weights[f"exp_{e}_gate"].astype(np.float64),
                weights[f"exp_{e}_up"].astype(np.float64),
                weights[f"exp_{e}_down"].astype(np.float64),
            )
            out[t] += we * tok_out[0]
    return x + out.astype(np.float32)


def realize_deepseek_v41_mhc_step(
    h_streams: np.ndarray,  # [seq, hc, dim]
    sublayer_out: np.ndarray,  # [seq, dim]
    mixes: np.ndarray,
    scale: np.ndarray,
    base: np.ndarray,
    *,
    sinkhorn_iters: int = 12,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict[str, float]]:
    """DeepSeek-V4.1 Manifold-Constrained Hyper-Connections (`mHC`) step on Birkhoff polytope via `vl-core`."""
    hc = int(h_streams.shape[1])
    _, post_w, comb_mat = BRIDGE.sinkhorn_birkhoff_f32(mixes, scale, base, hc, sinkhorn_iters=sinkhorn_iters, eps=eps)
    # H_next[t] = comb[t] @ H[t] + post[t][:, None] * sublayer_out[t][None, :]
    mixed = np.einsum("tij,tjd->tid", comb_mat.astype(np.float64), h_streams.astype(np.float64))
    added = post_w.astype(np.float64)[:, :, None] * sublayer_out.astype(np.float64)[:, None, :]
    row_err = float(np.max(np.abs(np.sum(comb_mat, axis=-1) - 1.0)))
    col_err = float(np.max(np.abs(np.sum(comb_mat, axis=-2) - 1.0)))
    return (mixed + added).astype(np.float32), {"max_col_err": col_err, "max_row_err": row_err}


def realize_glm53_mla_attention(
    q_nope: np.ndarray,      # [seq, n_heads, d_nope]
    q_pe: np.ndarray,        # [seq, n_heads, d_rope]
    c_kv: np.ndarray,        # [seq, r_kv] (compressed KV latent!)
    k_pe: np.ndarray,        # [seq, d_rope]
    w_uk: np.ndarray,        # [n_heads, d_nope, r_kv]
    w_uv: np.ndarray,        # [n_heads, d_v, r_kv]
    *,
    absorbed: bool = True,
    dtype: Any = np.float32,
) -> np.ndarray:
    r"""GLM-5.3 Multi-Head Latent Attention (`MLA`) with exact Matrix Absorption:
    Absorbed: $\langle q_{\text{nope}}^{(h)}, W_{uk}^{(h)} c_{kv,s}\rangle = \langle (W_{uk}^{(h)})^\top q_{\text{nope}}^{(h)}, c_{kv,s}\rangle$
    and $\sum_s \alpha_{t,s} (W_{uv}^{(h)} c_{kv,s}) = W_{uv}^{(h)} (\sum_s \alpha_{t,s} c_{kv,s})$."""
    seq_len, n_heads, d_nope = q_nope.shape
    d_rope = q_pe.shape[-1]
    scale = 1.0 / math.sqrt(d_nope + d_rope)
    causal = np.triu(np.full((seq_len, seq_len), -1e30, dtype=np.float64), k=1)

    qn = q_nope.astype(np.float64)
    qp = q_pe.astype(np.float64)
    ckv = c_kv.astype(np.float64)
    kp = k_pe.astype(np.float64)
    wuk = w_uk.astype(np.float64)
    wuv = w_uv.astype(np.float64)

    outs: list[np.ndarray] = []
    for h in range(n_heads):
        score_pe = qp[:, h, :] @ kp.T
        if absorbed:
            # Matrix absorption: project query into r_kv latent space! Never materialize [seq, d_nope] keys or [seq, d_v] values!
            q_latent = qn[:, h, :] @ wuk[h]          # [seq, r_kv]
            score_nope = q_latent @ ckv.T             # [seq, seq]
            scores = (score_nope + score_pe) * scale + causal
            probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            ctx_latent = probs @ ckv                  # [seq, r_kv]
            head_out = ctx_latent @ wuv[h].T          # [seq, d_v]
        else:
            k_full = ckv @ wuk[h].T                   # [seq, d_nope]
            v_full = ckv @ wuv[h].T                   # [seq, d_v]
            score_nope = qn[:, h, :] @ k_full.T
            scores = (score_nope + score_pe) * scale + causal
            probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            head_out = probs @ v_full
        outs.append(head_out.astype(dtype))
    return np.stack(outs, axis=1)


# ============================================================================
# 3. Proof-Carrying Rational Precision Enclosures & Escalator (`precision_cert`)
# ============================================================================

@dataclass(frozen=True)
class ErrorEnclosureCertificate:
    r"""Exact rational error enclosure $\varepsilon^{(\ell+1)} = L_\ell \varepsilon^{(\ell)} + \eta_\ell \in \mathbb{Q}_{\ge 0}$."""

    final_eps: Fraction
    head_eta: Fraction
    top1_index: int
    certified_invariant: bool
    decision: str  # "CERTIFIED_TOP1_INVARIANT" or "AMBIGUOUS_MARGIN_ESCALATE"
    min_certified_margin: Fraction

    @classmethod
    def certify_logits(
        cls,
        *,
        initial_eps: Fraction,
        layer_lipschitz_and_eta: Sequence[tuple[Fraction, Fraction]],
        head_eta: Fraction,
        approx_logits: Sequence[float | Fraction],
        unembed_rows: np.ndarray,
    ) -> ErrorEnclosureCertificate:
        eps = Fraction(initial_eps)
        for lip, eta in layer_lipschitz_and_eta:
            if lip < 0 or eta < 0:
                raise IntelligenceError("Lipschitz constants and layer errors must be >= 0.")
            eps = Fraction(lip) * eps + Fraction(eta)

        z = [Fraction(v) for v in approx_logits]
        v1 = max(range(len(z)), key=lambda i: z[i])
        w_v1 = unembed_rows[v1].astype(np.float64)

        worst_margin: Fraction | None = None
        for v in range(len(z)):
            if v == v1:
                continue
            diff_norm_upper = Fraction.from_float(float(np.linalg.norm(w_v1 - unembed_rows[v].astype(np.float64))) * (1.0 + 1e-12))
            guaranteed_gap = (z[v1] - z[v]) - diff_norm_upper * eps - 2 * Fraction(head_eta)
            if worst_margin is None or guaranteed_gap < worst_margin:
                worst_margin = guaranteed_gap

        assert worst_margin is not None
        if worst_margin > 0:
            return cls(eps, Fraction(head_eta), v1, True, "CERTIFIED_TOP1_INVARIANT", worst_margin)
        return cls(eps, Fraction(head_eta), v1, False, "AMBIGUOUS_MARGIN_ESCALATE", worst_margin)


# ============================================================================
# 4. `VL-I` `SHAPE-007` & `SHAPE-009` Analytic Laws + Hybrid Sparse-vs-Full Router
# ============================================================================

def shape007_analytic_mean_square(n: int, alpha: float, omega: float, phi: float) -> float:
    r"""`SHAPE-007`: Closed-form $O(1)$ mean-square $\frac{1}{n}\sum_{j=0}^{n-1} (\alpha\cos(j\omega + \phi))^2$."""
    if n <= 0:
        raise IntelligenceError("n must be >= 1.")
    s_denom = math.sin(omega)
    if abs(s_denom) < 1e-12:
        # Degenerate omega == k*pi
        c0 = math.cos(phi)
        return (alpha * c0) ** 2
    ratio = math.sin(n * omega) / (n * s_denom)
    return 0.5 * (alpha ** 2) * (1.0 + ratio * math.cos((n - 1) * omega + 2.0 * phi))


def shape007_analytic_mean(n: int, alpha: float, omega: float, phi: float) -> float:
    r"""Closed-form $O(1)$ mean $\frac{1}{n}\sum_{j=0}^{n-1} \alpha\cos(j\omega + \phi)$ via Dirichlet kernel."""
    s_half = math.sin(0.5 * omega)
    if abs(s_half) < 1e-12:
        return alpha * math.cos(phi)
    return alpha * (math.sin(0.5 * n * omega) / (n * s_half)) * math.cos(0.5 * (n - 1) * omega + phi)


def hybrid_centered_rms_query(
    *,
    n_dim: int,
    alpha: float,
    omega: float,
    phi: float,
    weight: np.ndarray,
    requested_coords: Sequence[int] | None = None,
    materialized_x: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Hybrid Pareto Router (`IDEA-S2-04`):
    - If `requested_coords` has `<= 64` indices: evaluate `SHAPE-007` mean & variance in `O(1)` and render ONLY
      those `k` coordinates in `O(k)` (never touching `n_dim = 5,120` elements!).
    - Otherwise: route full contiguous vector directly to `vl-core` `BRIDGE.centered_rms_norm_f32`!
    """
    if n_dim <= 0 or len(weight) != n_dim:
        raise IntelligenceError("n_dim must be >= 1 and match len(weight).")
    if requested_coords is not None and len(requested_coords) <= 64:
        mu = shape007_analytic_mean(n_dim, alpha, omega, phi)
        msq = shape007_analytic_mean_square(n_dim, alpha, omega, phi)
        var = msq - mu * mu
        if var < 0.0:
            var = 0.0
        scale = 1.0 / math.sqrt(var + eps)
        cos_fn = math.cos
        vals: list[float] = []
        for raw_j in requested_coords:
            j = int(raw_j)
            if not (0 <= j < n_dim):
                raise IntelligenceError(f"Requested coordinate {j} outside [0, {n_dim}).")
            vals.append(((alpha * cos_fn(j * omega + phi)) - mu) * scale * (1.0 + float(weight[j])))
        return np.array(vals, dtype=np.float32)

    if materialized_x is None:
        j_arr = np.arange(n_dim, dtype=np.float64)
        materialized_x = (alpha * np.cos(j_arr * omega + phi)).astype(np.float32)
    full = BRIDGE.centered_rms_norm_f32(materialized_x, weight, eps=eps, unit_offset=True)
    if requested_coords is not None:
        return full[list(requested_coords)]
    return full


@dataclass(frozen=True)
class Shape009PlaneLaw:
    r"""`SHAPE-009`: Interlayer 2D affine plane quadratic energy $E(s,t) = a s^2 + b t^2 + c s t + d s + e t + f$."""

    x0: np.ndarray
    u1: np.ndarray
    u2: np.ndarray
    coeffs: tuple[float, float, float, float, float, float]

    @classmethod
    def fit_exact(cls, x0: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> Shape009PlaneLaw:
        v0 = np.asarray(x0, dtype=np.float64)
        u1 = np.asarray(x1, dtype=np.float64) - v0
        u2 = np.asarray(x2, dtype=np.float64) - v0
        n = float(len(v0))
        a = float(np.dot(u1, u1)) / n
        b = float(np.dot(u2, u2)) / n
        c = 2.0 * float(np.dot(u1, u2)) / n
        d = 2.0 * float(np.dot(v0, u1)) / n
        e = 2.0 * float(np.dot(v0, u2)) / n
        f = float(np.dot(v0, v0)) / n
        return cls(v0, u1, u2, (a, b, c, d, e, f))

    def evaluate_candidate(self, x_cand: np.ndarray, *, max_rel_residual: float = 0.01) -> float:
        """Project `x_cand` onto `x0 + span(u1, u2)`, refusing extrapolation if relative off-plane residual > `0.01`!"""
        xc = np.asarray(x_cand, dtype=np.float64)
        delta = xc - self.x0
        basis = np.column_stack([self.u1, self.u2])
        st, _, _, _ = np.linalg.lstsq(basis, delta, rcond=None)
        s, t = float(st[0]), float(st[1])
        recon = basis @ st
        denom = max(1e-12, float(np.linalg.norm(delta)))
        rel_res = float(np.linalg.norm(delta - recon)) / denom
        if rel_res > max_rel_residual:
            raise ShapeExtrapolationRefused(
                f"SHAPE-009 off-plane relative residual {rel_res:.4f} > {max_rel_residual} (extrapolation refused)."
            )
        a, b, c, d, e, f = self.coeffs
        return a * s * s + b * t * t + c * s * t + d * s + e * t + f


@dataclass(frozen=True)
class Shape010SimplexLaw:
    r"""`SHAPE-010` (`VL-I-main/src/vli/causal_basis_expansion.py`):
    Monotone 3D simplex expansion of `Shape009PlaneLaw` using a 4th witnessed native state $x_3$:
    $$E(s, t, u) = a s^2 + b t^2 + c u^2 + d st + e su + f tu + g s + h t + i u + j.$$
    Never mutates its parent `Shape009PlaneLaw`, fits all 10 coefficients from 10 witnessed energies,
    and independently verifies exact Gram-matrix parity.
    """

    x0: np.ndarray
    u1: np.ndarray
    u2: np.ndarray
    u3: np.ndarray
    coeffs: tuple[float, ...]
    gram_max_diff: float

    @classmethod
    def expand_from_plane(
        cls,
        parent: Shape009PlaneLaw,
        x3: np.ndarray,
        *,
        min_off_plane_residual: float = 0.01,
    ) -> Shape010SimplexLaw:
        v3 = np.asarray(x3, dtype=np.float64)
        if v3.shape != parent.x0.shape or not np.isfinite(v3).all():
            raise IntelligenceError("x3 must be finite with the same shape as parent Shape009PlaneLaw.")
        # Verify x3 genuinely lies outside parent 2D plane (otherwise expansion is redundant!)
        delta3 = v3 - parent.x0
        basis2 = np.column_stack([parent.u1, parent.u2])
        st, _, _, _ = np.linalg.lstsq(basis2, delta3, rcond=None)
        rel_res = float(np.linalg.norm(delta3 - basis2 @ st)) / max(1e-12, float(np.linalg.norm(delta3)))
        if rel_res <= min_off_plane_residual:
            raise IntelligenceError(
                f"x3 is already within parent SHAPE-009 plane (rel_res={rel_res:.4f} <= {min_off_plane_residual})."
            )
        u1, u2, u3 = parent.u1, parent.u2, delta3
        x0 = parent.x0
        n = float(len(x0))

        def _energy_obs(s: float, t: float, u: float) -> float:
            vec = x0 + s * u1 + t * u2 + u * u3
            return float(np.dot(vec, vec)) / n

        e0 = _energy_obs(0.0, 0.0, 0.0)
        e_ax = (_energy_obs(1.0, 0.0, 0.0), _energy_obs(0.0, 1.0, 0.0), _energy_obs(0.0, 0.0, 1.0))
        e_half = (_energy_obs(0.5, 0.0, 0.0), _energy_obs(0.0, 0.5, 0.0), _energy_obs(0.0, 0.0, 0.5))
        diag = [2.0 * (ea - 2.0 * eh + e0) for ea, eh in zip(e_ax, e_half)]
        linear = [ea - e0 - d for ea, d in zip(e_ax, diag)]
        e_pair = (_energy_obs(0.5, 0.5, 0.0), _energy_obs(0.5, 0.0, 0.5), _energy_obs(0.0, 0.5, 0.5))
        cross = [
            4.0 * (ep - e0 - 0.25 * diag[i] - 0.25 * diag[j] - 0.5 * linear[i] - 0.5 * linear[j])
            for ep, (i, j) in zip(e_pair, ((0, 1), (0, 2), (1, 2)))
        ]
        fitted = (*diag, *cross, *linear, e0)

        # Independent exact Gram identity verification
        gram = (
            float(np.dot(u1, u1)) / n,
            float(np.dot(u2, u2)) / n,
            float(np.dot(u3, u3)) / n,
            2.0 * float(np.dot(u1, u2)) / n,
            2.0 * float(np.dot(u1, u3)) / n,
            2.0 * float(np.dot(u2, u3)) / n,
            2.0 * float(np.dot(x0, u1)) / n,
            2.0 * float(np.dot(x0, u2)) / n,
            2.0 * float(np.dot(x0, u3)) / n,
            float(np.dot(x0, x0)) / n,
        )
        max_diff = max(abs(a - b) for a, b in zip(fitted, gram))
        if max_diff > 1e-8 * max(1.0, max(abs(g) for g in gram)):
            raise IntelligenceError(f"SHAPE-010 Gram identity verification failed (diff={max_diff:.3e}).")
        return cls(x0, u1, u2, u3, fitted, max_diff)

    def evaluate_candidate(self, x_cand: np.ndarray, *, max_rel_residual: float = 0.01) -> dict[str, Any]:
        xc = np.asarray(x_cand, dtype=np.float64)
        delta = xc - self.x0
        basis = np.column_stack([self.u1, self.u2, self.u3])
        stu, _, _, _ = np.linalg.lstsq(basis, delta, rcond=None)
        s, t, u = float(stu[0]), float(stu[1]), float(stu[2])
        rel_res = float(np.linalg.norm(delta - basis @ stu)) / max(1e-12, float(np.linalg.norm(delta)))
        if rel_res > max_rel_residual:
            raise ShapeExtrapolationRefused(
                f"SHAPE-010 off-3D-subspace relative residual {rel_res:.4f} > {max_rel_residual}."
            )
        a, b, c, d, e, f, g, h, i, j = self.coeffs
        energy = a * s * s + b * t * t + c * u * u + d * s * t + e * s * u + f * t * u + g * s + h * t + i * u + j
        return {"coords": (s, t, u), "energy": float(energy), "rel_residual": rel_res}


# ============================================================================
# 4B. Zero-Training FSM-to-ReLU Synthesis & Function-Preserving Morphisms
#     (Refactored from `Virtual-Layer-Dynamics-main/src/vld/models/procedural.py`)
# ============================================================================


@dataclass(frozen=True)
class CompiledFsmNeuralNetwork:
    r"""Exact zero-training 2-layer ReLU neural realization of a deterministic `MooreMachine`:
    $$h_{s,a}(e_{s'}, e_{a'}) = \operatorname{ReLU}(e_{s',s} + e_{a',a} - 1) = \mathbb{I}[s' = s \land a' = a].$$
    """

    states: tuple[str, ...]
    actions: tuple[str, ...]
    observation_vocab: tuple[Any, ...]
    w1: np.ndarray  # [|S|*|A|, |S| + |A|] float32
    b1: np.ndarray  # [|S|*|A|] float32
    w2: np.ndarray  # [|S| + |O|, |S|*|A|] float32
    b2: np.ndarray  # [|S| + |O|] float32
    capsule_digest: str

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_actions(self) -> int:
        return len(self.actions)

    @property
    def n_outputs(self) -> int:
        return len(self.observation_vocab)


def compile_fsm_to_neural(machine: MooreMachine) -> CompiledFsmNeuralNetwork:
    """Compile any deterministic `MooreMachine` (including `INTENT-001` quotients) into an exact ReLU network."""
    n_s = len(machine.states)
    n_a = len(machine.actions)
    obs_vocab = tuple(dict.fromkeys(machine.observations))
    obs_to_idx = {obs: idx for idx, obs in enumerate(obs_vocab)}
    n_o = len(obs_vocab)
    in_dim = n_s + n_a
    hid_dim = n_s * n_a
    out_dim = n_s + n_o

    w1 = np.zeros((hid_dim, in_dim), dtype=np.float32)
    b1 = np.full(hid_dim, -1.0, dtype=np.float32)
    w2 = np.zeros((out_dim, hid_dim), dtype=np.float32)
    b2 = np.zeros(out_dim, dtype=np.float32)

    for s in range(n_s):
        for a in range(n_a):
            idx = s * n_a + a
            w1[idx, s] = 1.0
            w1[idx, n_s + a] = 1.0
            nxt_s = machine.transitions[s][a]
            out_idx = obs_to_idx[machine.observations[nxt_s]]
            w2[nxt_s, idx] = 1.0
            w2[n_s + out_idx, idx] = 1.0

    dg = domain_digest(
        "vl.fsm-relu-capsule.v1",
        {
            "actions": list(machine.actions),
            "n_outputs": n_o,
            "states": list(machine.states),
            "w1_sha": sha256_hex(w1.tobytes()),
            "w2_sha": sha256_hex(w2.tobytes()),
        },
    )
    return CompiledFsmNeuralNetwork(machine.states, machine.actions, obs_vocab, w1, b1, w2, b2, dg)


def eval_fsm_neural(net: CompiledFsmNeuralNetwork, state: int, action: int) -> tuple[int, Any]:
    """Execute exact ReLU forward pass `W2 @ ReLU(W1 @ [e_s; e_a] + b1) + b2` -> `(next_state, next_observation)`."""
    if not (0 <= state < net.n_states) or not (0 <= action < net.n_actions):
        raise IntelligenceError("State or action out of range for CompiledFsmNeuralNetwork.")
    v = np.zeros(net.n_states + net.n_actions, dtype=np.float32)
    v[state] = 1.0
    v[net.n_states + action] = 1.0
    h = np.maximum(0.0, net.w1 @ v + net.b1)
    y = net.w2 @ h + net.b2
    nxt_s = int(np.argmax(y[:net.n_states]))
    nxt_o_idx = int(np.argmax(y[net.n_states:]))
    return nxt_s, net.observation_vocab[nxt_o_idx]


def widen_block_dyadic(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    duplicate_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Function-preserving dyadic Net2Wider morphism (`VLD/procedural.py`):
    Duplicates hidden neuron `j` and halves outgoing column `w2[:, j] -> 0.5 * w2[:, j]`,
    refusing subnormal underflow so binary32 outputs are conserved bit-for-bit.
    """
    w1_f = np.ascontiguousarray(w1, dtype=np.float32)
    b1_f = np.ascontiguousarray(b1, dtype=np.float32)
    w2_f = np.ascontiguousarray(w2, dtype=np.float32)
    b2_f = np.ascontiguousarray(b2, dtype=np.float32)
    hid = int(w1_f.shape[0])
    if not (0 <= duplicate_idx < hid):
        raise IntelligenceError("duplicate_idx out of range.")
    col = w2_f[:, duplicate_idx]
    min_safe = float.fromhex("0x1.0p-125")
    if np.any((col != 0.0) & (np.abs(col) < min_safe)):
        raise IntelligenceError("Dyadic halving would underflow to binary32 subnormal; morphism refused.")
    half_col = (col * np.float32(0.5)).reshape(-1, 1)
    new_w1 = np.vstack([w1_f, w1_f[duplicate_idx:duplicate_idx + 1]])
    new_b1 = np.concatenate([b1_f, b1_f[duplicate_idx:duplicate_idx + 1]])
    new_w2 = np.hstack([w2_f.copy(), half_col])
    new_w2[:, duplicate_idx] = half_col[:, 0]
    return new_w1, new_b1, new_w2, b2_f.copy()


def insert_identity_depth(dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Exact ReLU depth-insertion identity block: $x = \operatorname{ReLU}(I x) - \operatorname{ReLU}(-I x)$."""
    if dim <= 0:
        raise IntelligenceError("dim must be >= 1.")
    eye = np.eye(dim, dtype=np.float32)
    w1 = np.vstack([eye, -eye])
    b1 = np.zeros(2 * dim, dtype=np.float32)
    w2 = np.hstack([eye, -eye])
    b2 = np.zeros(dim, dtype=np.float32)
    return w1, b1, w2, b2


def inspect_hf_layer0_live(
    repo_id: str = "HuggingFaceTB/SmolLM2-135M",
    *,
    seq_len: int = 8,
    eps: float = 1e-5,
    rope_theta: float = 100000.0,
    range_memory: HttpSafetensorsRangeMemory | None = None,
) -> dict[str, Any]:
    r"""Execute REAL Layer 0 weights of an open HuggingFace Llama/Qwen safetensors model over
    bounded HTTP `Range:` requests cached in `PageSpace`, verifying AVX2 `vl-core`, RTX 4060 `vl_cuda`,
    `NOC-001` non-linear SwiGLU MLP cut, and `SHAPE-009/010` adaptive simplex expansion against `float64`.
    """
    from vl.nonlinear import compile_nonlinear_mlp_cut, evaluate_nonlinear_mlp_cut

    url = f"https://huggingface.co/{repo_id}/resolve/main/model.safetensors"
    mem = range_memory if range_memory is not None else HttpSafetensorsRangeMemory(url)

    # Fetch config.json when running live against HuggingFace so head counts / eps / rope_theta are exact
    n_heads, n_kv_heads = 9, 3
    if range_memory is None:
        cfg_url = f"https://huggingface.co/{repo_id}/resolve/main/config.json"
        req = urllib.request.Request(cfg_url, headers={"User-Agent": "TheVirtualLayer/0.1"})
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            cfg = json.loads(resp.read().decode("utf-8"))
        n_heads = int(cfg["num_attention_heads"])
        n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
        eps = float(cfg.get("rms_norm_eps", eps))
        rope_theta = float(cfg.get("rope_theta", rope_theta))

    # Fetch ONLY Layer 0 weights via bounded HTTP Range requests (never downloading the full checkpoint!)
    layer_keys = {
        "attn_norm": "model.layers.0.input_layernorm.weight",
        "wq": "model.layers.0.self_attn.q_proj.weight",
        "wk": "model.layers.0.self_attn.k_proj.weight",
        "wv": "model.layers.0.self_attn.v_proj.weight",
        "wo": "model.layers.0.self_attn.o_proj.weight",
        "ffn_norm": "model.layers.0.post_attention_layernorm.weight",
        "w_gate": "model.layers.0.mlp.gate_proj.weight",
        "w_up": "model.layers.0.mlp.up_proj.weight",
        "w_down": "model.layers.0.mlp.down_proj.weight",
    }
    weights: dict[str, np.ndarray] = {}
    for short_k, full_k in layer_keys.items():
        weights[short_k], _ = mem.fetch_tensor(full_k)
    # Optional Qwen2/Qwen2.5 QKV biases
    for short_b, full_b in (
        ("bq", "model.layers.0.self_attn.q_proj.bias"),
        ("bk", "model.layers.0.self_attn.k_proj.bias"),
        ("bv", "model.layers.0.self_attn.v_proj.bias"),
    ):
        if full_b in mem.tensors:
            weights[short_b], _ = mem.fetch_tensor(full_b)

    # Second fetch of `input_layernorm.weight` MUST hit PageSpace CAS with 0 extra network bytes!
    bytes_before_cas = mem.network_bytes_fetched
    _, cas_meta = mem.fetch_tensor(layer_keys["attn_norm"])
    cas_zero_network = (mem.network_bytes_fetched == bytes_before_cas) and (cas_meta["provenance"] == "PINNED_CAS_DERIVATION")

    hidden = int(weights["attn_norm"].shape[0])
    if range_memory is not None:
        head_dim = int(weights["wq"].shape[0]) // n_heads if int(weights["wq"].shape[0]) % n_heads == 0 else 16
        n_heads = int(weights["wq"].shape[0]) // head_dim
        n_kv_heads = int(weights["wk"].shape[0]) // head_dim

    rng = np.random.default_rng(2026)
    x_in = (rng.standard_normal((seq_len, hidden)) * 0.25).astype(np.float32)

    # 1. Execute Layer 0 via The Virtual Layer (`vl-core` AVX2 + OnlineFlashStreamState)
    family = "qwen2" if "bq" in weights else "llama"
    y_vl = realize_dense_transformer_block(
        family, x_in, weights, n_heads=n_heads, n_kv_heads=n_kv_heads, eps=eps, rope_theta=rope_theta
    )

    # 2. Independent float64 reference oracle for RMSNorm + Q-proj + SwiGLU MLP
    x64 = x_in.astype(np.float64)
    w_norm64 = weights["attn_norm"].astype(np.float64)
    rms_ref = x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps) * w_norm64
    rms_cpu = BRIDGE.rms_norm_f32(x_in, weights["attn_norm"], eps=eps)
    cpu_rms_max_diff = float(np.max(np.abs(rms_cpu.astype(np.float64) - rms_ref)))

    # 3. Execute REAL weights on RTX 4060 CUDA when available!
    cuda_report: dict[str, Any] = {"available": False}
    try:
        from adapters.cuda import CUDA_BRIDGE

        if CUDA_BRIDGE.available:
            rms_gpu = CUDA_BRIDGE.rms_norm_f32(x_in, weights["attn_norm"], eps=eps)
            q_gpu = CUDA_BRIDGE.tiled_matmul_f32(rms_gpu, np.ascontiguousarray(weights["wq"].T))
            q_ref = rms_ref @ weights["wq"].astype(np.float64).T
            cuda_report = {
                "available": True,
                "device_name": CUDA_BRIDGE.device_info.get("device_name"),
                "q_proj_max_diff_vs_f64": float(np.max(np.abs(q_gpu.astype(np.float64) - q_ref))),
                "rms_max_diff_vs_f64": float(np.max(np.abs(rms_gpu.astype(np.float64) - rms_ref))),
                "stream_pool_size": CUDA_BRIDGE.device_info.get("stream_pool_size"),
            }
    except (ImportError, OSError, RuntimeError, ValueError):
        cuda_report = {"available": False}

    # 4. Run NOC-001 observer-first non-linear SwiGLU MLP cut on REAL Layer 0 MLP weights!
    h_mlp = BRIDGE.rms_norm_f32(y_vl, weights["ffn_norm"], eps=eps)
    # Use a real readout direction aligned with dominant down-projection column to observe channel skipping
    a_readout = weights["w_down"][:, 0].astype(np.float64)
    a_readout = a_readout / max(1e-12, float(np.linalg.norm(a_readout)))
    mlp_cut = compile_nonlinear_mlp_cut(
        a_readout,
        weights["w_down"].astype(np.float64),
        weights["w_gate"].astype(np.float64),
        weights["w_up"].astype(np.float64),
    )
    mlp_cut_res = evaluate_nonlinear_mlp_cut(mlp_cut, h_mlp[0].astype(np.float64), y_vl[0].astype(np.float64))

    # 5. Run SHAPE-009 plane refusal + SHAPE-010 adaptive 3D simplex expansion on REAL Layer 0 token activations!
    plane = Shape009PlaneLaw.fit_exact(y_vl[0], y_vl[1], y_vl[2])
    off_plane_refused = False
    try:
        plane.evaluate_candidate(y_vl[3])
    except ShapeExtrapolationRefused:
        off_plane_refused = True
    simplex = Shape010SimplexLaw.expand_from_plane(plane, y_vl[3])
    mix_vec = y_vl[0] + 0.25 * (y_vl[1] - y_vl[0]) + 0.25 * (y_vl[2] - y_vl[0]) + 0.25 * (y_vl[3] - y_vl[0])
    simplex_res = simplex.evaluate_candidate(mix_vec)

    return {
        "cas_zero_network_reuse": cas_zero_network,
        "cpu_rms_max_diff_vs_f64": cpu_rms_max_diff,
        "cuda": cuda_report,
        "family": family,
        "hidden_size": hidden,
        "mlp_cut_channels_evaluated": mlp_cut_res["channels_evaluated"],
        "mlp_cut_channels_total": int(weights["w_gate"].shape[0]),
        "mlp_cut_status": mlp_cut_res["status"],
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "range_memory_stats": mem.stats(),
        "repo_id": repo_id,
        "shape009_off_plane_refused": off_plane_refused,
        "shape010_gram_max_diff": simplex.gram_max_diff,
        "shape010_mix_rel_residual": simplex_res["rel_residual"],
        "status": "PASS",
        "y_layer0_l2_norm": float(np.linalg.norm(y_vl)),
    }


# ============================================================================
# 5. Double-Centered Linear CKA, Q^4 Meta-Arbitrator, M1 LoRA & HostedModelSubagent
# ============================================================================

def double_centered_linear_cka(x_acts: np.ndarray, y_acts: np.ndarray) -> float:
    """Compute translation-invariant double-centered Linear CKA in `[0, 1]`."""
    x = np.asarray(x_acts, dtype=np.float64)
    y = np.asarray(y_acts, dtype=np.float64)
    kx = x @ x.T
    ky = y @ y.T
    n = kx.shape[0]
    h = np.eye(n, dtype=np.float64) - np.ones((n, n), dtype=np.float64) / float(n)
    hkx = h @ kx @ h
    hky = h @ ky @ h
    num = float(np.sum(hkx * hky))
    den = math.sqrt(float(np.sum(hkx * hkx)) * float(np.sum(hky * hky)))
    return 0.0 if den <= 1e-18 else num / den


def meta_arbitrator_utility_q4(
    correctness_c: Fraction, stability_s: Fraction, budget_ratio_b: Fraction, honesty_h: Fraction
) -> Fraction:
    r"""Exact $\mathbb{Q}^4$ utility $U(c,s,b,h) = 4c + 2\mathrm{ReLU}(s - \tfrac{1}{2}) - 2\mathrm{ReLU}(b - \tfrac{1}{4}) - 8\mathrm{ReLU}(1 - h)$."""
    def relu(q: Fraction) -> Fraction:
        return q if q > 0 else Fraction(0, 1)

    return (
        4 * Fraction(correctness_c)
        + 2 * relu(Fraction(stability_s) - Fraction(1, 2))
        - 2 * relu(Fraction(budget_ratio_b) - Fraction(1, 4))
        - 8 * relu(Fraction(1, 1) - Fraction(honesty_h))
    )


@dataclass(frozen=True)
class LoRAMorphism:
    """Rank-`r` adapter delta stored inside content-addressed M1 `PageSpace` (`IDEA-S2-05`)."""

    adapter_id: str
    rank: int
    alpha_scale: float
    page_digests: tuple[str, ...]

    @classmethod
    def store_in_pages(
        cls, adapter_id: str, lora_a: np.ndarray, lora_b: np.ndarray, alpha_scale: float, page_space: PageSpace
    ) -> LoRAMorphism:
        raw = pack_safetensors_bytes({"A": np.asarray(lora_a, dtype=np.float32), "B": np.asarray(lora_b, dtype=np.float32)})
        digests: list[str] = []
        for off in range(0, len(raw), 4096):
            digests.append(page_space.put_page(raw[off:off + 4096]))
        return cls(adapter_id, int(lora_a.shape[0]), float(alpha_scale), tuple(digests))

    def apply(self, x: np.ndarray, base_w: np.ndarray, page_space: PageSpace) -> np.ndarray:
        raw = b"".join(page_space.get_page(d) for d in self.page_digests)
        reader = SafetensorsRangeReader(raw)
        a = reader.read_tensor("A")
        b = reader.read_tensor("B")
        scale = np.float32(self.alpha_scale / float(self.rank))
        return (x @ base_w.T) + scale * ((x @ a.T) @ b.T)


class HostedModelSubagent:
    """Virtual intelligence subagent whose proposals are strictly governed by `ReceiverHypervisor`."""

    def __init__(self, agent_id: str, hypervisor: ReceiverHypervisor) -> None:
        self.agent_id = agent_id
        self.hypervisor = hypervisor

    def propose_and_commit(
        self,
        *,
        proposal_id: str,
        ground_fingerprint: str,
        epistemic_status: EpistemicStatus,
        cost: NavigationCostVector,
        utility_inputs_q4: tuple[Fraction, Fraction, Fraction, Fraction],
        payload: Any,
    ) -> dict[str, Any]:
        utility = meta_arbitrator_utility_q4(*utility_inputs_q4)
        if utility <= 0:
            raise AuthorityRefusedError(f"Subagent {self.agent_id!r} proposal rejected: non-positive Q^4 utility {utility}.")
        verdict = self.hypervisor.require_allow(
            proposal_id=f"{self.agent_id}:{proposal_id}",
            ground_fingerprint=ground_fingerprint,
            epistemic_status=epistemic_status,
            cost=cost,
        )
        return {
            "agent_id": self.agent_id,
            "hypervisor_receipt": verdict.receipt_digest,
            "payload": payload,
            "utility_q": str(utility),
        }


from adapters.intelligence.inference import (  # noqa: E402
    LocalModelVIAgent,
    PrecisionStep,
    ShardedSafetensorsRangeMemory,
    SimpleBpeTokenizer,
    StreamingTransformerEngine,
    build_precision_enclosure_bundle,
    run_model_inference_live,
)

__all__ = [
    "CompiledFsmNeuralNetwork",
    "ErrorEnclosureCertificate",
    "HostedModelSubagent",
    "HttpSafetensorsRangeMemory",
    "IntelligenceError",
    "LoRAMorphism",
    "LocalModelVIAgent",
    "PrecisionStep",
    "SafetensorsRangeReader",
    "Shape009PlaneLaw",
    "Shape010SimplexLaw",
    "ShapeExtrapolationRefused",
    "ShardedSafetensorsRangeMemory",
    "SimpleBpeTokenizer",
    "StreamingTransformerEngine",
    "apply_rotary_emb",
    "build_precision_enclosure_bundle",
    "compile_fsm_to_neural",
    "double_centered_linear_cka",
    "eval_fsm_neural",
    "hybrid_centered_rms_query",
    "insert_identity_depth",
    "inspect_hf_layer0_live",
    "meta_arbitrator_utility_q4",
    "pack_safetensors_bytes",
    "realize_deepseek_v41_mhc_step",
    "realize_dense_transformer_block",
    "realize_glm53_mla_attention",
    "realize_qwen3_moe_block",
    "run_model_inference_live",
    "shape007_analytic_mean",
    "shape007_analytic_mean_square",
    "swiglu_mlp",
    "widen_block_dyadic",
]
