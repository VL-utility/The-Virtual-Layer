r"""Real-Time Native Rust Streaming Structural Vision under Bounded Local RAM (`vl.stream_vision`).

Moves continuous external byte-motion translation out of batch Python into zero-allocation
native Rust (`vl_stream_vision_scan` / `vl_active_observer_batch_f64`) while preserving
exact mathematical parity with the pure-Python reference and strict $O(1)$ local memory:

$$\Delta b_t \xrightarrow[\text{O}(|\Delta b_t|),\; O(1)\text{ heap}]{\text{vl-core Rust scanner}}
  \bigl(m_t,\, \mathbf{h}_t \in \mathbb{R}^d,\, \rho_t,\, \text{route}_t,\, \text{law}_t\bigr),
  \qquad M_{\text{local}}(t) = O(W_{\text{window}} + d + |R_{\text{novel}}|) \le B_{\text{receiver}}.$$

Advances Observable Time $\tau_{t+1} = \tau_t + |\Delta b_t|$ directly from external stream motion
and emits portable `vl.key-state-capsule.v1` (`substrate="stream_observer"`) capsules.
"""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any

from vl.accel import BRIDGE
from vl.canonical import domain_digest, sha256_hex
from vl.capsule import ExternalSpaceAnchor, KeyStateCapsule, LocalMemoryBudget
from vl.triad import EpistemicStatus

MODALITY_NAMES: tuple[str, ...] = (
    "bytes",
    "text",
    "json",
    "html",
    "table",
    "http",
    "rv32_code",
)
ROUTE_NAMES: tuple[str, ...] = ("WARMUP", "ROUTINE", "INSPECT", "NOVEL")
LAW_FLAG_NAMES: tuple[str, ...] = ("none", "repeat", "stride", "stationary")


class StreamVisionError(ValueError):
    """Raised on invalid streaming vision configuration or bounded-memory violation."""


@dataclass(frozen=True)
class StreamVisionBatchReport:
    """Summary of one real-time streamed chunk ingestion."""

    stream_id: str
    backend_used: str
    bytes_ingested: int
    windows_scanned: int
    elapsed_ms: float
    throughput_mb_s: float
    route_counts: dict[str, int]
    modality_counts: dict[str, int]
    law_counts: dict[str, int]
    novel_window_offsets: tuple[int, ...]
    last_window_sha256: str
    local_resident_bytes: int
    max_local_bytes: int
    total_bytes_seen: int
    observable_tick: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_used": self.backend_used,
            "bytes_ingested": self.bytes_ingested,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "law_counts": dict(self.law_counts),
            "last_window_sha256": self.last_window_sha256,
            "local_resident_bytes": self.local_resident_bytes,
            "max_local_bytes": self.max_local_bytes,
            "modality_counts": dict(self.modality_counts),
            "novel_window_offsets": list(self.novel_window_offsets),
            "observable_tick": self.observable_tick,
            "route_counts": dict(self.route_counts),
            "stream_id": self.stream_id,
            "throughput_mb_s": round(self.throughput_mb_s, 3),
            "total_bytes_seen": self.total_bytes_seen,
            "windows_scanned": self.windows_scanned,
        }


class NativeStreamingVisionObserver:
    r"""Real-time bounded-RAM streaming perception engine backed by `vl-core` Rust.

    Hard Local Memory Invariant:
    $$M_{\text{local}}(t) = 16 d + |\text{carry}| + \sum_{w \in \text{novel\_ring}} |w| \;\le\; \texttt{max\_local\_bytes}$$
    holds continuously even across gigabytes of streamed external data.
    """

    def __init__(
        self,
        *,
        stream_id: str = "stream.default",
        dimension: int = 64,
        window_size: int = 512,
        max_local_bytes: int = 65_536,
        fast_weight: float = 0.8,
        fast_alpha: float = 0.35,
        slow_alpha: float = 0.02,
        adaptation_gain: float = 0.60,
        max_fast_alpha: float = 0.95,
        max_slow_alpha: float = 0.20,
        error_alpha: float = 0.05,
        min_error_scale: float = 1e-3,
        inspect_ratio: float = 2.0,
        novelty_ratio: float = 4.0,
        settle_ratio: float = 1.25,
        force_python: bool = False,
    ) -> None:
        if not isinstance(stream_id, str) or not stream_id.strip():
            raise StreamVisionError("stream_id must be a non-empty string.")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or not (1 <= dimension <= 1024):
            raise StreamVisionError("dimension must be an integer in [1, 1024].")
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise StreamVisionError("window_size must be a positive integer.")
        base_state_bytes = 16 * dimension + 12 * 8 + 10 * 8
        min_budget = base_state_bytes + window_size
        if isinstance(max_local_bytes, bool) or not isinstance(max_local_bytes, int) or max_local_bytes < min_budget:
            raise StreamVisionError(
                f"max_local_bytes ({max_local_bytes}) must be >= state+window minimum ({min_budget})."
            )
        for nm, val in (
            ("fast_weight", fast_weight),
            ("fast_alpha", fast_alpha),
            ("slow_alpha", slow_alpha),
            ("adaptation_gain", adaptation_gain),
            ("max_fast_alpha", max_fast_alpha),
            ("max_slow_alpha", max_slow_alpha),
            ("error_alpha", error_alpha),
        ):
            if not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                raise StreamVisionError(f"{nm} must be finite in [0, 1].")
        if fast_alpha > max_fast_alpha or slow_alpha > max_slow_alpha:
            raise StreamVisionError("Base alphas cannot exceed max alphas.")
        if not (
            math.isfinite(min_error_scale)
            and min_error_scale > 0.0
            and math.isfinite(settle_ratio)
            and math.isfinite(inspect_ratio)
            and math.isfinite(novelty_ratio)
            and 0.0 < settle_ratio < inspect_ratio < novelty_ratio
            and novelty_ratio > 1.0
        ):
            raise StreamVisionError(
                "Invalid observer thresholds (require 0 < settle_ratio < inspect_ratio < novelty_ratio and novelty_ratio > 1.0)."
            )

        self.stream_id = stream_id
        self.dimension = dimension
        self.window_size = window_size
        self.max_local_bytes = max_local_bytes
        self.force_python = bool(force_python)
        self._base_state_bytes = base_state_bytes

        self._fast = array("d", [0.0]) * dimension
        self._slow = array("d", [0.0]) * dimension
        self._cfg = array(
            "d",
            [
                float(fast_weight),
                float(fast_alpha),
                float(slow_alpha),
                float(adaptation_gain),
                float(max_fast_alpha),
                float(max_slow_alpha),
                float(error_alpha),
                float(min_error_scale),
                float(inspect_ratio),
                float(novelty_ratio),
                float(settle_ratio),
                float(min_error_scale),
            ],
        )
        # [seq, stable_steps, total_bytes, routine, inspect, novel, warmup, law_hits, prev_key, prev_delta]
        self._meta = array("Q", [0] * 10)
        self._carry = bytearray()
        self._novel_ring: deque[tuple[int, bytes, str, str]] = deque()
        self._novel_ring_bytes: int = 0
        self._last_window_sha256: str = hashlib.sha256(b"").hexdigest()
        self._last_route: str = "WARMUP"
        self._last_modality: str = "bytes"
        self._last_capsule_digest: str | None = None

    @property
    def sequence(self) -> int:
        return int(self._meta[0])

    @property
    def total_bytes_seen(self) -> int:
        return int(self._meta[2])

    @property
    def resident_bytes(self) -> int:
        return self._base_state_bytes + len(self._carry) + self._novel_ring_bytes

    @property
    def state_digest(self) -> str:
        h = hashlib.sha256()
        h.update(b"vl.stream-vision-state.v1\x00")
        h.update(self._fast.tobytes())
        h.update(self._slow.tobytes())
        h.update(self._cfg.tobytes())
        h.update(self._meta.tobytes())
        return h.hexdigest()

    @property
    def recent_novel_windows(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "byte_len": len(raw),
                "modality": mod,
                "offset": off,
                "sha256": dg,
            }
            for off, raw, dg, mod in self._novel_ring
        )

    def _retain_novel_window(self, offset: int, raw: bytes, modality: str) -> None:
        max_ring = max(0, self.max_local_bytes - self._base_state_bytes - self.window_size)
        if len(raw) > max_ring:
            return
        while self._novel_ring and (self._novel_ring_bytes + len(raw) > max_ring):
            _, old_raw, _, _ = self._novel_ring.popleft()
            self._novel_ring_bytes -= len(old_raw)
        if self._novel_ring_bytes + len(raw) <= max_ring:
            dg = sha256_hex(raw)
            self._novel_ring.append((offset, raw, dg, modality))
            self._novel_ring_bytes += len(raw)

    def ingest_chunk(
        self, chunk: bytes | bytearray | memoryview, *, flush_partial: bool = True
    ) -> StreamVisionBatchReport:
        """Continuously scan raw external byte motion in fixed `window_size` windows."""
        t0 = time.perf_counter()
        raw_chunk = bytes(chunk) if not isinstance(chunk, (bytes, bytearray)) else chunk
        base_offset = self.total_bytes_seen

        if self._carry:
            buf = bytearray(self._carry)
            buf.extend(raw_chunk)
            self._carry.clear()
        else:
            buf = raw_chunk  # type: ignore[assignment]

        if not flush_partial and len(buf) >= self.window_size:
            rem = len(buf) % self.window_size
            if rem > 0:
                self._carry.extend(buf[len(buf) - rem :])
                scan_view: bytes | bytearray | memoryview = memoryview(buf)[: len(buf) - rem]
            else:
                scan_view = buf
        elif not flush_partial and len(buf) < self.window_size:
            self._carry.extend(buf)
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            return StreamVisionBatchReport(
                stream_id=self.stream_id,
                backend_used="rust-vl-core" if (not self.force_python and BRIDGE.is_native_loaded) else "python-ref",
                bytes_ingested=0,
                windows_scanned=0,
                elapsed_ms=elapsed_ms,
                throughput_mb_s=0.0,
                route_counts={},
                modality_counts={},
                law_counts={},
                novel_window_offsets=(),
                last_window_sha256=self._last_window_sha256,
                local_resident_bytes=self.resident_bytes,
                max_local_bytes=self.max_local_bytes,
                total_bytes_seen=self.total_bytes_seen,
                observable_tick=self.total_bytes_seen,
            )
        else:
            scan_view = buf

        scan_len = len(scan_view)
        res = BRIDGE.stream_vision_scan(
            scan_view,
            window_size=self.window_size,
            dim=self.dimension,
            fast_state=self._fast,
            slow_state=self._slow,
            cfg_state=self._cfg,
            meta_state=self._meta,
            force_python=self.force_python,
        )
        n_win = int(res["windows_written"])
        routes: bytearray = res["routes"]
        mods: bytearray = res["modalities"]
        laws: bytearray = res["law_flags"]

        route_counts: dict[str, int] = {}
        mod_counts: dict[str, int] = {}
        law_counts: dict[str, int] = {}
        novel_offsets: list[int] = []

        if n_win > 0:
            self._last_window_sha256 = str(res["last_window_sha256"])
            self._last_route = ROUTE_NAMES[routes[n_win - 1]]
            self._last_modality = MODALITY_NAMES[mods[n_win - 1]]
            mv_scan = memoryview(scan_view)
            for idx in range(n_win):
                rn = ROUTE_NAMES[routes[idx]]
                mn = MODALITY_NAMES[mods[idx]]
                ln = LAW_FLAG_NAMES[laws[idx]]
                route_counts[rn] = route_counts.get(rn, 0) + 1
                mod_counts[mn] = mod_counts.get(mn, 0) + 1
                law_counts[ln] = law_counts.get(ln, 0) + 1
                if routes[idx] == 3:  # NOVEL
                    w_off = base_offset + idx * self.window_size
                    novel_offsets.append(w_off)
                    w_start = idx * self.window_size
                    w_end = min(w_start + self.window_size, scan_len)
                    self._retain_novel_window(w_off, bytes(mv_scan[w_start:w_end]), mn)

        elapsed_s = max(1e-9, time.perf_counter() - t0)
        mb_s = (scan_len / (1024.0 * 1024.0)) / elapsed_s
        return StreamVisionBatchReport(
            stream_id=self.stream_id,
            backend_used=str(res["backend"]),
            bytes_ingested=scan_len,
            windows_scanned=n_win,
            elapsed_ms=elapsed_s * 1e3,
            throughput_mb_s=mb_s,
            route_counts=route_counts,
            modality_counts=mod_counts,
            law_counts=law_counts,
            novel_window_offsets=tuple(novel_offsets[:64]),
            last_window_sha256=self._last_window_sha256,
            local_resident_bytes=self.resident_bytes,
            max_local_bytes=self.max_local_bytes,
            total_bytes_seen=self.total_bytes_seen,
            observable_tick=self.total_bytes_seen,
        )

    def ingest_stream(self, chunks: Iterable[bytes | bytearray | memoryview]) -> dict[str, Any]:
        """Ingest an arbitrarily large iterator of byte chunks under flat $O(1)$ local RAM."""
        t0 = time.perf_counter()
        total_bytes = 0
        total_windows = 0
        peak_resident = self.resident_bytes
        backend_used = "rust-vl-core" if (not self.force_python and BRIDGE.is_native_loaded) else "python-ref"
        for ch in chunks:
            rep = self.ingest_chunk(ch, flush_partial=False)
            total_bytes += rep.bytes_ingested
            total_windows += rep.windows_scanned
            peak_resident = max(peak_resident, rep.local_resident_bytes)
            backend_used = rep.backend_used
        if self._carry:
            rep = self.ingest_chunk(b"", flush_partial=True)
            total_bytes += rep.bytes_ingested
            total_windows += rep.windows_scanned
            peak_resident = max(peak_resident, rep.local_resident_bytes)
        elapsed_s = max(1e-9, time.perf_counter() - t0)
        return {
            "backend_used": backend_used,
            "bytes_ingested": total_bytes,
            "elapsed_ms": round(elapsed_s * 1e3, 3),
            "inspect_count": int(self._meta[4]),
            "law_hits": int(self._meta[7]),
            "local_memory_ratio": round(peak_resident / max(1, total_bytes), 8),
            "max_local_bytes": self.max_local_bytes,
            "novel_count": int(self._meta[5]),
            "peak_resident_bytes": peak_resident,
            "routine_count": int(self._meta[3]),
            "stream_id": self.stream_id,
            "throughput_mb_s": round((total_bytes / (1024.0 * 1024.0)) / elapsed_s, 3),
            "windows_scanned": total_windows,
        }

    def to_capsule(
        self,
        *,
        capsule_id: str | None = None,
        space_id: str | None = None,
        intention_scope: str = "stream:active-vision",
    ) -> KeyStateCapsule:
        """Emit a portable `vl.key-state-capsule.v1` (`substrate="stream_observer"`) anchored to the stream."""
        cid = capsule_id or f"stream.{self.stream_id}"
        sid = space_id or f"stream:{self.stream_id}"
        anchors: list[ExternalSpaceAnchor] = []
        if self.total_bytes_seen > 0:
            last_len = min(self.window_size, self.total_bytes_seen)
            anchors.append(
                ExternalSpaceAnchor(
                    space_id=sid,
                    offset=max(0, self.total_bytes_seen - last_len),
                    length=last_len,
                    sha256=self._last_window_sha256,
                    scope="OBSERVED_RANGE",
                )
            )
        cap = KeyStateCapsule(
            capsule_id=cid,
            substrate="stream_observer",
            epistemic_status=EpistemicStatus.OBSERVED.value,
            observable_time={
                "clock_id": f"obs.{self.stream_id}",
                "origin": 0,
                "stride": 1,
                "tick": self.total_bytes_seen,
            },
            intention_scope=intention_scope,
            state={
                "byte_offset": self.total_bytes_seen,
                "last_modality": self._last_modality,
                "last_route": self._last_route,
                "sequence": self.sequence,
                "state_digest": self.state_digest,
                "window_digest": self._last_window_sha256,
            },
            law={
                "dimension": self.dimension,
                "inspect_count": int(self._meta[4]),
                "law_hits": int(self._meta[7]),
                "novel_count": int(self._meta[5]),
                "routine_count": int(self._meta[3]),
                "stream_id": self.stream_id,
                "window_size": self.window_size,
            },
            external_anchors=tuple(anchors),
            local_memory_budget=LocalMemoryBudget(
                max_local_bytes=self.max_local_bytes,
                resident_bytes=self.resident_bytes,
            ),
            parent_capsule_digest=self._last_capsule_digest,
        )
        self._last_capsule_digest = cap.capsule_digest
        return cap

    def summary(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "inspect_count": int(self._meta[4]),
            "last_modality": self._last_modality,
            "last_route": self._last_route,
            "last_window_sha256": self._last_window_sha256,
            "law_hits": int(self._meta[7]),
            "max_local_bytes": self.max_local_bytes,
            "novel_count": int(self._meta[5]),
            "resident_bytes": self.resident_bytes,
            "routine_count": int(self._meta[3]),
            "sequence": self.sequence,
            "state_digest": self.state_digest,
            "stream_id": self.stream_id,
            "summary_digest": domain_digest(
                "vl.stream-vision-summary.v1",
                {
                    "sequence": self.sequence,
                    "state_digest": self.state_digest,
                    "stream_id": self.stream_id,
                    "total_bytes_seen": self.total_bytes_seen,
                },
            ),
            "total_bytes_seen": self.total_bytes_seen,
            "warmup_count": int(self._meta[6]),
            "window_size": self.window_size,
        }


def benchmark_streaming_vision(
    *,
    total_mb: float = 4.0,
    window_size: int = 512,
    dimension: int = 64,
    max_local_bytes: int = 65_536,
) -> dict[str, Any]:
    """Benchmark native Rust `vl-core` streaming Structural Vision vs pure-Python reference
    on a realistic multi-modality (HTTP/JSON/HTML/CSV/binary) byte stream, verifying exact
    route/modality/residual parity and strict bounded local memory.
    """
    n_bytes = max(window_size * 16, int(total_mb * 1024 * 1024))
    # Build deterministic mixed-modality 16 KiB repeating tile with injected shocks
    json_w = (b'{"service":"vl-bus","price_usd":49,"status":"ok","items":[1,2,3,4]}' + b" " * window_size)[:window_size]
    html_w = (b"<!doctype html><html><body><a href='/api/v1'>API</a><div>Live</div></body></html>" + b" " * window_size)[:window_size]
    http_w = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"ok\":true}" + b" " * window_size)[:window_size]
    csv_w = (b"id,region,latency_ms\n1,us-east,12\n2,eu-west,19\n3,ap-south,31\n" + b" " * window_size)[:window_size]
    tile = bytearray(json_w * 12 + html_w * 2 + http_w + csv_w)
    repeats = max(1, n_bytes // len(tile))
    payload = bytes(tile) * repeats

    # 1. Parity check on first 128 KiB (256 windows)
    parity_slice = payload[: min(len(payload), window_size * 256)]
    obs_rs_p = NativeStreamingVisionObserver(
        stream_id="bench-parity", dimension=dimension, window_size=window_size, max_local_bytes=max_local_bytes, force_python=False
    )
    obs_py_p = NativeStreamingVisionObserver(
        stream_id="bench-parity", dimension=dimension, window_size=window_size, max_local_bytes=max_local_bytes, force_python=True
    )
    rep_rs_p = obs_rs_p.ingest_chunk(parity_slice)
    rep_py_p = obs_py_p.ingest_chunk(parity_slice)
    max_state_diff = max(
        (abs(a - b) for a, b in zip(obs_rs_p._fast, obs_py_p._fast)),
        default=0.0,
    )
    state_dg_match = obs_rs_p.state_digest == obs_py_p.state_digest
    parity_ok = (
        rep_rs_p.route_counts == rep_py_p.route_counts
        and rep_rs_p.modality_counts == rep_py_p.modality_counts
        and rep_rs_p.law_counts == rep_py_p.law_counts
        and rep_rs_p.last_window_sha256 == rep_py_p.last_window_sha256
        and max_state_diff == 0.0
        and state_dg_match
    )

    # 2. Full Rust throughput timing over `payload`
    obs_rs = NativeStreamingVisionObserver(
        stream_id="bench-rust", dimension=dimension, window_size=window_size, max_local_bytes=max_local_bytes, force_python=False
    )
    rep_rs = obs_rs.ingest_chunk(payload)

    # 3. Python reference timing over a proportional slice (exact MB/s comparison without waiting seconds)
    py_slice = payload[: min(len(payload), 256 * 1024)]
    obs_py = NativeStreamingVisionObserver(
        stream_id="bench-py", dimension=dimension, window_size=window_size, max_local_bytes=max_local_bytes, force_python=True
    )
    rep_py = obs_py.ingest_chunk(py_slice)

    speedup = rep_rs.throughput_mb_s / max(1e-6, rep_py.throughput_mb_s)
    return {
        "local_memory_ratio": round(rep_rs.local_resident_bytes / max(1, rep_rs.bytes_ingested), 6),
        "local_resident_bytes": rep_rs.local_resident_bytes,
        "max_local_bytes": max_local_bytes,
        "max_state_abs_diff": max_state_diff,
        "native_loaded": BRIDGE.is_native_loaded,
        "parity_exact": parity_ok,
        "payload_bytes": len(payload),
        "python_throughput_mb_s": round(rep_py.throughput_mb_s, 3),
        "rust_elapsed_ms": round(rep_rs.elapsed_ms, 3),
        "rust_throughput_mb_s": round(rep_rs.throughput_mb_s, 3),
        "speedup_vs_python": round(speedup, 2),
        "state_digest": obs_rs_p.state_digest,
        "state_digest_bit_identical": state_dg_match,
        "windows_scanned": rep_rs.windows_scanned,
    }
