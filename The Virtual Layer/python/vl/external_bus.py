r"""Universal External Memory Bus & Active Path-Compute Fabric (`vl.external_bus`).

Unifies **external-space memory** (*"the Internet is the hard drive"*) and **path-encoded
computation** (`E-CPU` + `VL-K`) into one zero-dependency Ring-2 control-plane bus:

1. **Bounded Local Memory Invariant (Universal `ExternalMemoryBus`):**
   $$M_{\text{local}}(t) = \sum_{w \in \mathcal{C}_{\text{LRU}}} |w| \;\le\; B_{\text{local}} \;\ll\; \sum_{i} |\mathcal{E}_i|$$
   Mounts remote HTTP `Range:` endpoints, remote `VL-Daemon` peers, local/remote files, live OS/RV32
   memory address spaces, and procedural virtual spaces behind ONE uniform `read_window(space_id, offset, length)`
   interface with strict byte-budgeted LRU eviction and SHA-256 window receipts.

2. **Active Path-Compute Composition (`ActivePathComputeFabric`):**
   $$F_\pi(x) = \bigl(T_{h_{k-1}} \circ \cdots \circ T_{h_0}\bigr)(x), \qquad
     \rho_{\text{local}} = \frac{B_{\text{local\_rx}}}{\max(1, B_{\text{ext\_scanned}})} \ll 1$$
   Executes verified associative reductions (`stream_vision_reduce`, `flash_stream_reduce`,
   `vmm_pullback`, `word_xor_checksum`, `sheaf_vote_aggregate`, `capsule_step`, plus Linux
   kernel `FAB-008` cBPF, `PATH-GROUND-002` connected-UDP decimation, and `PATH-GROUND-004`
   multi-hop network-namespace L3 TTL hops) **in transit across the path**, emitting a
   cryptographically chained `vl.path-compute-receipt.v1` bundle verified by zero-import auditors.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import http.client
import json
import math
from pathlib import Path
import re
import secrets
import ssl
import struct
import sys
import threading
import time
import uuid
from typing import Any, Protocol
import urllib.parse

from vl.authority import AuthorityRefusedError
from vl.attestation import (
    AttestationReplayStore,
    TransportAttestationError,
    build_remote_hop_receipt,
    build_signed_remote_hop_execution_claim,
    build_signed_transport_execution_attestation,
    transport_observation_from_response,
    verify_remote_hop_receipt,
    verify_transport_execution_attestation,
)
from vl.canonical import GENESIS_DIGEST, MAX_SAFE_INTEGER, canonical_bytes, domain_digest, sha256_hex
from vl.capsule import KeyStateCapsule
from vl.net_guard import pinned_http_request, resolve_and_pin_url
from vl.sheaf import CellularSheaf
from vl.stream_vision import NativeStreamingVisionObserver
from vl.transit import OnlineFlashStreamState, VirtualMemoryMovementView

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PATH_RECEIPT_SCHEMA: str = "vl.path-compute-receipt.v1"
ATTESTED_PATH_RECEIPT_SCHEMA: str = "vl.attested-path-compute-receipt.v1"
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")
_VALID_HOP_ROLES: frozenset[str] = frozenset({"l2_carrier", "l3_transform", "relay_compute"})
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_CONTENT_RANGE_RE = re.compile(r"\Abytes\s+(\d+)-(\d+)/(\d+|\*)\Z")


class ExternalBusError(ValueError):
    """Raised on invalid mount bounds, unsupported path stage ops, or malformed peer responses."""


def _req_non_bool_int(val: Any, label: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ExternalBusError(f"{label} must be an integer (not bool).")
    if lo is not None and val < lo:
        raise ExternalBusError(f"{label} must be >= {lo}.")
    if hi is not None and val > hi:
        raise ExternalBusError(f"{label} must be <= {hi}.")
    return val


def _req_auth_safe_int(val: Any, label: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or abs(val) > MAX_SAFE_INTEGER:
        raise AuthorityRefusedError(f"{label} must be a safe integer (not bool).")
    if lo is not None and val < lo:
        raise AuthorityRefusedError(f"{label} must be >= {lo}.")
    if hi is not None and val > hi:
        raise AuthorityRefusedError(f"{label} must be <= {hi}.")
    return val


def _req_auth_hex64(val: Any, label: str) -> str:
    if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
        raise AuthorityRefusedError(f"{label} must be a 64-character lowercase hex SHA-256 digest.")
    return val


def _ensure_workspace_root() -> None:
    ws = str(WORKSPACE_ROOT)
    if ws not in sys.path:
        sys.path.insert(0, ws)


def _validate_http_url(
    url: str,
    allowed_hosts: Sequence[str],
    *,
    resolver: Callable[..., list[Any]] | None = None,
    allow_private_dns_ips: bool = False,
) -> urllib.parse.ParseResult:
    # Enforce full URL + post-DNS IP admissibility check via `vl.net_guard.resolve_and_pin_url`.
    resolve_and_pin_url(
        url,
        allowed_hosts=allowed_hosts,
        resolver=resolver,
        allow_private_dns_ips=allow_private_dns_ips,
    )
    return urllib.parse.urlparse(url)


# ============================================================================
# 1. Universal `ExternalSpaceMount` Protocol & Concrete Mounts
# ============================================================================


class ExternalSpaceMount(Protocol):
    """Uniform zero-local-ownership external byte-space contract."""

    @property
    def space_id(self) -> str: ...

    @property
    def locator(self) -> str: ...

    @property
    def total_bytes(self) -> int: ...

    def read_raw_window(self, offset: int, length: int) -> bytes: ...


class FileRangeSpaceMount:
    """Mount any file on disk via bounded `seek`+`read` without loading the whole file."""

    def __init__(self, space_id: str, path: Path | str) -> None:
        p = Path(path)
        if not p.is_file():
            raise ExternalBusError(f"FileRangeSpaceMount target not found: {p}")
        self._space_id = space_id
        self._path = p.resolve()
        self._size = int(self._path.stat().st_size)

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def locator(self) -> str:
        return f"file://{self._path.as_posix()}"

    @property
    def total_bytes(self) -> int:
        return self._size

    def read_raw_window(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self._size:
            raise ExternalBusError(
                f"Range [{offset}, {offset + length}) exceeds file size {self._size}."
            )
        if length == 0:
            return b""
        with self._path.open("rb") as fh:
            fh.seek(offset)
            data = fh.read(length)
        if len(data) != length:
            raise ExternalBusError(f"Short read from {self._path}: expected {length}, got {len(data)}.")
        return data


class MemoryMapSpaceMount:
    """Mount a live external byte-addressable substrate (e.g. RV32 guest RAM or callback view)."""

    def __init__(
        self,
        space_id: str,
        *,
        total_bytes: int,
        reader: Callable[[int, int], bytes],
        locator: str | None = None,
    ) -> None:
        if total_bytes < 0:
            raise ExternalBusError("total_bytes must be >= 0.")
        self._space_id = space_id
        self._total_bytes = int(total_bytes)
        self._reader = reader
        self._locator = locator or f"mem://{space_id}"

    @classmethod
    def from_buffer(
        cls, space_id: str, buf: bytes | bytearray | memoryview, *, locator: str | None = None
    ) -> MemoryMapSpaceMount:
        view = memoryview(buf)
        return cls(
            space_id=space_id,
            total_bytes=len(view),
            reader=lambda off, ln: bytes(view[off : off + ln]),
            locator=locator or f"mem://{space_id}",
        )

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def locator(self) -> str:
        return self._locator

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def read_raw_window(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self._total_bytes:
            raise ExternalBusError(
                f"Range [{offset}, {offset + length}) exceeds space {self._space_id!r} ({self._total_bytes} B)."
            )
        if length == 0:
            return b""
        out = bytes(self._reader(offset, length))
        if len(out) != length:
            raise ExternalBusError(
                f"External memory reader returned {len(out)} bytes, expected {length}."
            )
        return out


class ProceduralExternalSpaceMount:
    r"""Deterministic virtual external space of arbitrary size (e.g. 16 MiB .. 1 GiB) with $O(1)$
    storage, synthesizing exact requested byte windows on demand for bounded-RAM verification."""

    def __init__(
        self,
        space_id: str,
        *,
        total_bytes: int,
        tile: bytes | None = None,
        stride_header: bool = False,
        stride_step: int = 37,
        block_size: int = 512,
    ) -> None:
        if total_bytes < 1 or block_size < 8:
            raise ExternalBusError("ProceduralExternalSpaceMount requires total_bytes >= 1 and block_size >= 8.")
        self._space_id = space_id
        self._total_bytes = int(total_bytes)
        self._block_size = int(block_size)
        self._stride_header = bool(stride_header)
        self._stride_step = int(stride_step)
        base_tile = (
            tile
            if tile
            else (
                b'{"space":"virtual-layer","tier":"external","status":"ok","seq":0}'
                + b" " * block_size
            )[:block_size]
        )
        self._tile = bytes(base_tile)

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def locator(self) -> str:
        return f"proc://{self._space_id}/{self._total_bytes}"

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def read_raw_window(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self._total_bytes:
            raise ExternalBusError(
                f"Range [{offset}, {offset + length}) exceeds procedural space ({self._total_bytes} B)."
            )
        if length == 0:
            return b""
        if not self._stride_header:
            tlen = len(self._tile)
            start_mod = offset % tlen
            reps = (start_mod + length + tlen - 1) // tlen
            repeated = self._tile * reps
            return repeated[start_mod : start_mod + length]

        # Block-indexed stride-law stream (first 8 bytes of each block = 1000 + block_idx * stride_step)
        out = bytearray()
        pos = offset
        end = offset + length
        bsz = self._block_size
        tail_pad = (self._tile * ((bsz // len(self._tile)) + 2))[8:bsz]
        while pos < end:
            blk_idx = pos // bsz
            blk_off = pos % bsz
            take = min(bsz - blk_off, end - pos)
            blk = struct.pack("<Q", (1000 + blk_idx * self._stride_step) & 0xFFFF_FFFF_FFFF_FFFF) + tail_pad
            out.extend(blk[blk_off : blk_off + take])
            pos += take
        return bytes(out)


class HttpRangeSpaceMount:
    """Mount ANY remote HTTP/HTTPS byte-range endpoint via post-DNS IP-pinned transport without downloading the full resource."""

    def __init__(
        self,
        space_id: str,
        url: str,
        *,
        allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
        total_bytes: int | None = None,
        timeout_seconds: float = 15.0,
        headers: Mapping[str, str] | None = None,
        ca_file: str | Path | None = None,
        ssl_context: ssl.SSLContext | None = None,
        client_certfile: str | Path | None = None,
        client_keyfile: str | Path | None = None,
        resolver: Callable[..., list[Any]] | None = None,
        allow_private_dns_ips: bool = False,
    ) -> None:
        self._allowed_hosts = tuple(allowed_hosts)
        self._resolver = resolver
        self._allow_private_dns_ips = bool(allow_private_dns_ips)
        self._parsed = _validate_http_url(
            url,
            self._allowed_hosts,
            resolver=self._resolver,
            allow_private_dns_ips=self._allow_private_dns_ips,
        )
        self._space_id = space_id
        self._url = url
        self._timeout = float(timeout_seconds)
        self._headers = dict(headers or {})
        self._ca_file = ca_file
        self._ssl_context = ssl_context
        self._client_certfile = client_certfile
        self._client_keyfile = client_keyfile
        self._total_bytes = (
            _req_non_bool_int(total_bytes, "HttpRangeSpaceMount.total_bytes", lo=0)
            if total_bytes is not None
            else self._probe_length()
        )

    def _pinned_request(
        self,
        method: str,
        *,
        headers: Mapping[str, str] | None = None,
        max_response_bytes: int | None = None,
    ) -> Any:
        return pinned_http_request(
            self._url,
            method=method,
            headers=headers,
            allowed_hosts=self._allowed_hosts,
            timeout_seconds=self._timeout,
            max_response_bytes=max_response_bytes,
            refuse_redirects=True,
            ca_file=self._ca_file,
            ssl_context=self._ssl_context,
            client_certfile=self._client_certfile,
            client_keyfile=self._client_keyfile,
            resolver=self._resolver,
            allow_private_dns_ips=self._allow_private_dns_ips,
        )

    def _probe_length(self) -> int:
        try:
            resp = self._pinned_request("HEAD", headers=self._headers, max_response_bytes=0)
            if 200 <= resp.status < 300:
                cl = resp.headers.get("content-length")
                if cl is not None and cl.strip().isdigit():
                    return int(cl.strip())
            elif resp.status in (401, 403):
                raise AuthorityRefusedError(f"HEAD probe refused for {self._url}: HTTP {resp.status}")
            elif resp.status not in (405, 501):
                raise ExternalBusError(f"HEAD probe failed for {self._url}: HTTP {resp.status}")
        except AuthorityRefusedError:
            raise
        except (http.client.HTTPException, OSError) as exc:
            raise ExternalBusError(f"HEAD probe failed for {self._url}: {exc}") from exc

        # Fallback: single-byte Range probe (`Content-Range: bytes 0-0/<total>`)
        hdrs = dict(self._headers)
        hdrs["Range"] = "bytes=0-0"
        try:
            resp2 = self._pinned_request("GET", headers=hdrs, max_response_bytes=16)
            if resp2.status in (401, 403):
                raise AuthorityRefusedError(f"Range probe refused for {self._url}: HTTP {resp2.status}")
            if resp2.status not in (200, 206):
                raise ExternalBusError(f"Range length probe failed for {self._url}: HTTP {resp2.status}")
            cr = resp2.headers.get("content-range", "")
            if "/" in cr:
                tail = cr.rsplit("/", 1)[1].strip()
                if tail.isdigit():
                    return int(tail)
            cl = resp2.headers.get("content-length")
            if cl is not None and cl.strip().isdigit():
                return int(cl.strip())
        except AuthorityRefusedError:
            raise
        except (http.client.HTTPException, OSError) as exc:
            raise ExternalBusError(f"Range length probe failed for {self._url}: {exc}") from exc
        raise ExternalBusError(f"Could not determine total_bytes for {self._url}.")

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def locator(self) -> str:
        return self._url

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def read_raw_window(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self._total_bytes:
            raise ExternalBusError(
                f"HTTP range [{offset}, {offset + length}) exceeds total_bytes={self._total_bytes}."
            )
        if length == 0:
            return b""
        hdrs = dict(self._headers)
        end_inclusive = offset + length - 1
        hdrs["Range"] = f"bytes={offset}-{end_inclusive}"
        try:
            resp = self._pinned_request("GET", headers=hdrs, max_response_bytes=length)
            if resp.status == 206:
                cr_raw = (resp.headers.get("content-range") or "").strip()
                m = _CONTENT_RANGE_RE.fullmatch(cr_raw)
                if m is None:
                    raise AuthorityRefusedError(
                        f"Remote endpoint {self._url} returned HTTP 206 with missing/malformed Content-Range {cr_raw!r}."
                    )
                r_start = int(m.group(1), 10)
                r_end = int(m.group(2), 10)
                r_tot = m.group(3)
                if r_start != offset or r_end != end_inclusive:
                    raise AuthorityRefusedError(
                        f"HTTP 206 Content-Range mismatch for {self._url}: requested {offset}-{end_inclusive}, got {r_start}-{r_end}."
                    )
                if r_tot != "*" and int(r_tot, 10) != self._total_bytes:
                    raise AuthorityRefusedError(
                        f"HTTP 206 Content-Range total mismatch for {self._url}: expected {self._total_bytes}, got {r_tot}."
                    )
                data = resp.body
            elif resp.status == 200 and offset == 0 and length == self._total_bytes:
                data = resp.body
            else:
                raise AuthorityRefusedError(
                    f"Remote endpoint {self._url} did not honor HTTP 206 Range request (status={resp.status})."
                )
        except AuthorityRefusedError:
            raise
        except (http.client.HTTPException, OSError) as exc:
            raise ExternalBusError(f"HTTP Range fetch failed for {self._url}: {exc}") from exc
        if len(data) != length:
            raise AuthorityRefusedError(
                f"HTTP Range length mismatch for {self._url}: expected {length}, got {len(data)}."
            )
        return data


class PeerDaemonSpaceMount:
    """Mount an external space hosted by a remote `VL-Daemon` peer via post-DNS IP-pinned `/v1/ext/window`."""

    def __init__(
        self,
        space_id: str,
        daemon_url: str,
        remote_space_id: str,
        *,
        allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
        auth_token: str | None = None,
        timeout_seconds: float = 15.0,
        ca_file: str | Path | None = None,
        ssl_context: ssl.SSLContext | None = None,
        client_certfile: str | Path | None = None,
        client_keyfile: str | Path | None = None,
        resolver: Callable[..., list[Any]] | None = None,
        allow_private_dns_ips: bool = False,
    ) -> None:
        self._base_url = daemon_url.rstrip("/")
        self._allowed_hosts = tuple(allowed_hosts)
        self._resolver = resolver
        self._allow_private_dns_ips = bool(allow_private_dns_ips)
        _validate_http_url(
            self._base_url,
            self._allowed_hosts,
            resolver=self._resolver,
            allow_private_dns_ips=self._allow_private_dns_ips,
        )
        self._space_id = space_id
        self._remote_space_id = remote_space_id
        self._auth_token = auth_token
        self._timeout = float(timeout_seconds)
        self._ca_file = ca_file
        self._ssl_context = ssl_context
        self._client_certfile = client_certfile
        self._client_keyfile = client_keyfile
        self._total_bytes = self._probe_remote_size()

    def _get_json(self, path: str) -> dict[str, Any]:
        headers = {"User-Agent": "VLExternalBus/0.1"}
        if self._auth_token:
            headers["Authorization"] = f"Bearer {self._auth_token}"
        try:
            resp = pinned_http_request(
                f"{self._base_url}{path}",
                method="GET",
                headers=headers,
                allowed_hosts=self._allowed_hosts,
                timeout_seconds=self._timeout,
                refuse_redirects=True,
                ca_file=self._ca_file,
                ssl_context=self._ssl_context,
                client_certfile=self._client_certfile,
                client_keyfile=self._client_keyfile,
                resolver=self._resolver,
                allow_private_dns_ips=self._allow_private_dns_ips,
            )
        except AuthorityRefusedError:
            raise
        except (http.client.HTTPException, OSError) as exc:
            raise ExternalBusError(f"PeerDaemonSpaceMount request failed for {self._base_url}{path}: {exc}") from exc
        if resp.status in (401, 403):
            raise AuthorityRefusedError(
                f"PeerDaemonSpaceMount refused by {self._base_url}: HTTP {resp.status} "
                f"{resp.body.decode('utf-8', errors='replace')}"
            )
        if not (200 <= resp.status < 300):
            raise ExternalBusError(
                f"PeerDaemonSpaceMount error from {self._base_url}: HTTP {resp.status} "
                f"{resp.body.decode('utf-8', errors='replace')}"
            )
        return json.loads(resp.body.decode("utf-8"))

    def _probe_remote_size(self) -> int:
        doc = self._get_json("/v1/ext/spaces")
        for sp in doc.get("spaces", []):
            if sp.get("space_id") == self._remote_space_id:
                return int(sp["total_bytes"])
        raise ExternalBusError(
            f"Remote peer {self._base_url} does not expose external space {self._remote_space_id!r}."
        )

    @property
    def space_id(self) -> str:
        return self._space_id

    @property
    def locator(self) -> str:
        return f"{self._base_url}/v1/ext/window?space_id={self._remote_space_id}"

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def read_raw_window(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self._total_bytes:
            raise ExternalBusError("PeerDaemonSpaceMount range out of bounds.")
        if length == 0:
            return b""
        q = urllib.parse.urlencode(
            {"length": length, "offset": offset, "space_id": self._remote_space_id}
        )
        doc = self._get_json(f"/v1/ext/window?{q}")
        raw = base64.b64decode(str(doc["data_b64"]).encode("ascii"), validate=True)
        if len(raw) != length or sha256_hex(raw) != str(doc["sha256"]):
            raise AuthorityRefusedError("PeerDaemonSpaceMount SHA-256 or length verification failed!")
        return raw


# ============================================================================
# 2. Strict Bounded-RAM `ExternalMemoryBus`
# ============================================================================


@dataclass(frozen=True)
class ExternalWindowReceipt:
    """Content-addressed receipt proving a bounded window read from an external space."""

    space_id: str
    locator: str
    offset: int
    length: int
    total_external_bytes: int
    sha256: str
    scope: str
    cache_hit: bool
    observable_tick: int
    local_resident_bytes: int
    max_local_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_hit": self.cache_hit,
            "length": self.length,
            "local_resident_bytes": self.local_resident_bytes,
            "locator": self.locator,
            "max_local_bytes": self.max_local_bytes,
            "observable_tick": self.observable_tick,
            "offset": self.offset,
            "scope": self.scope,
            "sha256": self.sha256,
            "space_id": self.space_id,
            "total_external_bytes": self.total_external_bytes,
        }

    def to_capsule(self, *, parent_capsule_digest: str | None = None) -> KeyStateCapsule:
        return KeyStateCapsule.from_external_window(
            capsule_id=f"ext.{self.space_id}.{self.offset}",
            space_id=self.space_id,
            locator=self.locator,
            offset=self.offset,
            length=self.length,
            total_external_bytes=self.total_external_bytes,
            window_sha256=self.sha256,
            tick=self.observable_tick,
            max_local_bytes=self.max_local_bytes,
            resident_bytes=self.local_resident_bytes,
            scope=self.scope,
            parent_capsule_digest=parent_capsule_digest,
        )


class ExternalMemoryBus:
    r"""Universal zero-local-ownership External Memory Bus with strict global RAM cap.

    Invariant:
    $$\forall t:\quad \texttt{resident\_bytes}(t) \le \texttt{peak\_resident\_bytes}(t) \le \texttt{max\_local\_bytes}.$$
    Any window read with `length > max_local_bytes` is refused fail-closed (`AuthorityRefusedError`).
    """

    def __init__(self, *, max_local_bytes: int = 65_536) -> None:
        if isinstance(max_local_bytes, bool) or not isinstance(max_local_bytes, int) or max_local_bytes < 1:
            raise ExternalBusError("ExternalMemoryBus max_local_bytes must be a positive integer.")
        self.max_local_bytes = int(max_local_bytes)
        self._lock = threading.RLock()
        self._mounts: dict[str, ExternalSpaceMount] = {}
        self._mount_gen: dict[str, int] = {}
        self._next_gen: int = 1
        self._cache: OrderedDict[tuple[str, int, int], tuple[bytes, str]] = OrderedDict()
        self._resident_bytes: int = 0
        self._peak_resident_bytes: int = 0
        self._evictions: int = 0
        self._cache_hits: int = 0
        self._external_reads: int = 0
        self._external_bytes_fetched: int = 0
        self._observable_tick: int = 0

    def mount(self, space: ExternalSpaceMount, *, replace: bool = True) -> dict[str, Any]:
        with self._lock:
            sid = space.space_id
            if not sid or not isinstance(sid, str):
                raise ExternalBusError("Mounted space must have non-empty string space_id.")
            if not replace and sid in self._mounts:
                raise ExternalBusError(f"External space {sid!r} is already mounted.")
            # Evict stale cached windows if replacing an existing space_id
            if sid in self._mounts:
                stale = [k for k in self._cache if k[0] == sid]
                for k in stale:
                    raw, _ = self._cache.pop(k)
                    self._resident_bytes -= len(raw)
            self._mounts[sid] = space
            self._mount_gen[sid] = self._next_gen
            self._next_gen += 1
            return {
                "locator": space.locator,
                "space_id": sid,
                "total_bytes": space.total_bytes,
            }

    def unmount(self, space_id: str) -> None:
        with self._lock:
            self._mounts.pop(space_id, None)
            self._mount_gen.pop(space_id, None)
            stale = [k for k in self._cache if k[0] == space_id]
            for k in stale:
                raw, _ = self._cache.pop(k)
                self._resident_bytes -= len(raw)

    def get_mount(self, space_id: str) -> ExternalSpaceMount:
        with self._lock:
            if space_id not in self._mounts:
                raise ExternalBusError(f"External space {space_id!r} is not mounted.")
            return self._mounts[space_id]

    def list_spaces(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "locator": m.locator,
                    "space_id": m.space_id,
                    "total_bytes": m.total_bytes,
                }
                for _, m in sorted(self._mounts.items())
            ]

    @property
    def resident_bytes(self) -> int:
        with self._lock:
            return self._resident_bytes

    @property
    def peak_resident_bytes(self) -> int:
        with self._lock:
            return self._peak_resident_bytes

    @property
    def total_external_bytes(self) -> int:
        with self._lock:
            return sum(m.total_bytes for m in self._mounts.values())

    def read_window(
        self, space_id: str, offset: int, length: int, *, bypass_cache: bool = False
    ) -> tuple[bytes, ExternalWindowReceipt]:
        """Read bounded `[offset, offset + length)` slice strictly honoring `max_local_bytes`."""
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ExternalBusError("offset must be a non-negative integer.")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ExternalBusError("length must be a non-negative integer.")
        if length > self.max_local_bytes:
            raise AuthorityRefusedError(
                f"Window length {length} exceeds ExternalMemoryBus max_local_bytes={self.max_local_bytes}."
            )
        with self._lock:
            mount = self.get_mount(space_id)
            mount_gen = self._mount_gen.get(space_id)
            if offset + length > mount.total_bytes:
                raise ExternalBusError(
                    f"Window [{offset}, {offset + length}) exceeds space {space_id!r} ({mount.total_bytes} B)."
                )
            key = (space_id, offset, length)
            if not bypass_cache and key in self._cache:
                raw, dg = self._cache[key]
                self._cache.move_to_end(key)
                self._cache_hits += 1
                self._observable_tick += length
                return raw, ExternalWindowReceipt(
                    space_id=space_id,
                    locator=mount.locator,
                    offset=offset,
                    length=length,
                    total_external_bytes=mount.total_bytes,
                    sha256=dg,
                    scope="VERIFIED_RANGE" if (offset == 0 and length == mount.total_bytes) else "OBSERVED_RANGE",
                    cache_hit=True,
                    observable_tick=self._observable_tick,
                    local_resident_bytes=self._resident_bytes,
                    max_local_bytes=self.max_local_bytes,
                )

        # Fetch from external space outside lock so concurrent readers don't stall
        raw = mount.read_raw_window(offset, length)
        if len(raw) != length:
            raise AuthorityRefusedError(
                f"External mount {space_id!r} returned {len(raw)} bytes, expected {length}."
            )
        dg = sha256_hex(raw)

        with self._lock:
            still_current = (
                self._mounts.get(space_id) is mount
                and self._mount_gen.get(space_id) == mount_gen
            )
            if not bypass_cache and still_current:
                # Evict LRU entries strictly BEFORE inserting to guarantee peak_resident <= max_local_bytes
                if key in self._cache:
                    old_raw, _ = self._cache.pop(key)
                    self._resident_bytes -= len(old_raw)
                while self._cache and (self._resident_bytes + length > self.max_local_bytes):
                    _, (ev_raw, _) = self._cache.popitem(last=False)
                    self._resident_bytes -= len(ev_raw)
                    self._evictions += 1
                if length > 0:
                    self._cache[key] = (raw, dg)
                    self._resident_bytes += length
                    self._peak_resident_bytes = max(self._peak_resident_bytes, self._resident_bytes)
            elif bypass_cache and length > 0:
                while self._cache and (self._resident_bytes + length > self.max_local_bytes):
                    _, (ev_raw, _) = self._cache.popitem(last=False)
                    self._resident_bytes -= len(ev_raw)
                    self._evictions += 1
                self._peak_resident_bytes = max(self._peak_resident_bytes, self._resident_bytes + length)
            self._external_reads += 1
            self._external_bytes_fetched += length
            self._observable_tick += length
            return raw, ExternalWindowReceipt(
                space_id=space_id,
                locator=mount.locator,
                offset=offset,
                length=length,
                total_external_bytes=mount.total_bytes,
                sha256=dg,
                scope="VERIFIED_RANGE" if (offset == 0 and length == mount.total_bytes) else "OBSERVED_RANGE",
                cache_hit=False,
                observable_tick=self._observable_tick,
                local_resident_bytes=self._resident_bytes,
                max_local_bytes=self.max_local_bytes,
            )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            tot_ext = sum(m.total_bytes for m in self._mounts.values())
            return {
                "cache_entries": len(self._cache),
                "cache_hits": self._cache_hits,
                "evictions": self._evictions,
                "external_bytes_fetched": self._external_bytes_fetched,
                "external_reads": self._external_reads,
                "local_memory_ratio": round(self._peak_resident_bytes / max(1, tot_ext), 8),
                "max_local_bytes": self.max_local_bytes,
                "mounted_spaces": len(self._mounts),
                "observable_tick": self._observable_tick,
                "peak_resident_bytes": self._peak_resident_bytes,
                "resident_bytes": self._resident_bytes,
                "total_external_bytes": tot_ext,
            }


# ============================================================================
# 3. Active Path-Compute Stage Executor & Cryptographic Hop-Chain Fabric
# ============================================================================


def _compute_hop_digest(hop_body: Mapping[str, Any]) -> str:
    return domain_digest("vl.path-hop.v1", hop_body)


def execute_local_path_stage(
    stage: Mapping[str, Any],
    *,
    external_bus: ExternalMemoryBus,
    incoming_payload: Mapping[str, Any] | None = None,
    hop_id: str = "hop.local",
) -> dict[str, Any]:
    r"""Execute ONE active path-compute stage (`T_{h_i}`) at a host/relay/kernel hop.

    Returns `{output, external_bytes_scanned, emitted_bytes, role, delta_ttl, hop_id, op}` so
    multi-hop `VLDaemon` peers and `VLRouter` compose verified path transforms seamlessly.
    """
    op = str(stage.get("op", "")).strip()
    role = str(stage.get("role", "relay_compute")).strip()
    if role not in _VALID_HOP_ROLES:
        raise ExternalBusError(f"Unsupported path hop role {role!r}.")

    ext_bytes_scanned = 0
    delta_ttl: int | None = None
    out: dict[str, Any]

    if op == "stream_vision_reduce":
        space_id = str(stage["space_id"])
        offset = _req_non_bool_int(stage.get("offset", 0), "stream_vision_reduce.offset", lo=0)
        mount = external_bus.get_mount(space_id)
        length = _req_non_bool_int(
            stage.get("length", mount.total_bytes - offset), "stream_vision_reduce.length", lo=0
        )
        if offset + length > mount.total_bytes:
            raise ExternalBusError(
                f"stream_vision_reduce range [{offset}, {offset + length}) exceeds space {space_id!r} ({mount.total_bytes} B)."
            )
        win_sz = _req_non_bool_int(stage.get("window_size", 512), "stream_vision_reduce.window_size", lo=1)
        dim = _req_non_bool_int(stage.get("dimension", 64), "stream_vision_reduce.dimension", lo=1, hi=1024)
        req_chunk = _req_non_bool_int(stage.get("chunk_bytes", 16_384), "stream_vision_reduce.chunk_bytes", lo=1)
        chunk_sz = min(external_bus.max_local_bytes, max(win_sz, req_chunk))
        obs = NativeStreamingVisionObserver(
            stream_id=f"{hop_id}:{space_id}",
            dimension=dim,
            window_size=win_sz,
            max_local_bytes=max(external_bus.max_local_bytes, 16 * dim + win_sz + 1024),
        )
        pos = offset
        end = offset + length
        while pos < end:
            take = min(chunk_sz, end - pos)
            raw, _ = external_bus.read_window(space_id, pos, take)
            obs.ingest_chunk(raw, flush_partial=(pos + take >= end))
            pos += take
            ext_bytes_scanned += take
        summ = obs.summary()
        # Merge with incoming peer vision counts if chained across multiple shards/hops
        if incoming_payload and incoming_payload.get("kind") == "stream_vision_summary":
            summ["total_bytes_seen"] = int(summ["total_bytes_seen"]) + int(incoming_payload["total_bytes_seen"])
            summ["sequence"] = int(summ["sequence"]) + int(incoming_payload["sequence"])
            summ["warmup_count"] = int(summ["warmup_count"]) + int(incoming_payload.get("warmup_count", 0))
            summ["routine_count"] = int(summ["routine_count"]) + int(incoming_payload["routine_count"])
            summ["inspect_count"] = int(summ["inspect_count"]) + int(incoming_payload["inspect_count"])
            summ["novel_count"] = int(summ["novel_count"]) + int(incoming_payload["novel_count"])
            summ["law_hits"] = int(summ["law_hits"]) + int(incoming_payload["law_hits"])
            summ["merged_hops"] = int(incoming_payload.get("merged_hops", 1)) + 1
            summ["state_digest"] = domain_digest(
                "vl.stream-vision-merge.v1",
                {
                    "local_state_digest": str(summ["state_digest"]),
                    "prev_state_digest": str(incoming_payload.get("state_digest", "")),
                },
            )
            summ["summary_digest"] = domain_digest(
                "vl.stream-vision-summary.v1",
                {
                    "sequence": summ["sequence"],
                    "state_digest": summ["state_digest"],
                    "stream_id": summ["stream_id"],
                    "total_bytes_seen": summ["total_bytes_seen"],
                },
            )
        else:
            summ["merged_hops"] = 1
        out = {"kind": "stream_vision_summary", **summ}

    elif op == "word_xor_checksum":
        space_id = str(stage["space_id"])
        offset = _req_non_bool_int(stage.get("offset", 0), "word_xor_checksum.offset", lo=0)
        mount = external_bus.get_mount(space_id)
        length = _req_non_bool_int(
            stage.get("length", mount.total_bytes - offset), "word_xor_checksum.length", lo=0
        )
        if offset + length > mount.total_bytes:
            raise ExternalBusError(
                f"word_xor_checksum range [{offset}, {offset + length}) exceeds space {space_id!r} ({mount.total_bytes} B)."
            )
        req_chunk = _req_non_bool_int(stage.get("chunk_bytes", 16_384), "word_xor_checksum.chunk_bytes", lo=1)
        chunk_sz = min(external_bus.max_local_bytes, max(64, req_chunk))
        xor_acc = int(incoming_payload.get("xor_u64", 0)) if incoming_payload else 0
        byte_sum = int(incoming_payload.get("byte_sum_mod64", 0)) if incoming_payload else 0
        total_scanned = int(incoming_payload.get("bytes_folded", 0)) if incoming_payload else 0
        pos = offset
        end = offset + length
        mask64 = 0xFFFF_FFFF_FFFF_FFFF
        carry = bytearray()
        while pos < end:
            take = min(chunk_sz, end - pos)
            raw, _ = external_bus.read_window(space_id, pos, take)
            byte_sum = (byte_sum + sum(raw)) & mask64
            if carry:
                work = bytes(carry) + raw
                carry.clear()
            else:
                work = raw
            n_full = (len(work) // 8) * 8
            for off8 in range(0, n_full, 8):
                xor_acc ^= struct.unpack_from("<Q", work, off8)[0]
            if n_full < len(work):
                carry.extend(work[n_full:])
            ext_bytes_scanned += take
            total_scanned += take
            pos += take
        if carry:
            tail = bytes(carry) + b"\x00" * (8 - len(carry))
            xor_acc ^= struct.unpack("<Q", tail)[0]
        out = {
            "bytes_folded": total_scanned,
            "byte_sum_mod64": byte_sum,
            "kind": "word_xor_checksum",
            "xor_u64": xor_acc,
        }

    elif op == "flash_stream_reduce":
        import numpy as np

        scores = [float(v) for v in stage.get("scores", [])]
        values = [[float(x) for x in row] for row in stage.get("values", [])]
        if len(scores) != len(values):
            raise ExternalBusError("flash_stream_reduce requires len(scores) == len(values).")
        local_st = (
            OnlineFlashStreamState.from_scores_and_values([scores], values) if scores else None
        )
        ext_bytes_scanned = 8 * len(scores) + 8 * sum(len(r) for r in values)
        prev_st = None
        if incoming_payload and incoming_payload.get("kind") == "flash_stream_state":
            m_prev = -math.inf if incoming_payload["m"] is None else float(incoming_payload["m"])
            prev_st = OnlineFlashStreamState(
                np.asarray([m_prev], dtype=np.float64),
                np.asarray([float(incoming_payload["l"])], dtype=np.float64),
                np.asarray([list(incoming_payload["o"])], dtype=np.float64),
            )
        if prev_st is not None and local_st is not None:
            merged = prev_st.merge(local_st)
        elif local_st is not None:
            merged = local_st
        elif prev_st is not None:
            merged = prev_st
        else:
            raise ExternalBusError("flash_stream_reduce received empty state and empty chunk.")
        m0 = float(merged.m[0])
        l0 = float(merged.l[0])
        o0 = [float(v) for v in merged.o[0]]
        norm0 = [float(v) for v in merged.normalize()[0]]
        out = {
            "kind": "flash_stream_state",
            "l": l0,
            "m": None if math.isinf(m0) else m0,
            "normalized": norm0,
            "o": o0,
        }

    elif op == "vmm_pullback":
        backing = [int(v) for v in stage["backing"]]
        indices = [int(i) for i in stage["indices"]]
        view = VirtualMemoryMovementView.wrap(backing)
        for step in stage.get("transforms", []):
            tk = str(step["kind"])
            if tk == "slice":
                view = view.slice_step(
                    int(step.get("start", 0)),
                    (None if step.get("stop") is None else int(step["stop"])),
                    int(step.get("step", 1)),
                )
            elif tk == "reverse":
                view = view.reverse()
            else:
                raise ExternalBusError(f"Unsupported vmm_pullback transform {tk!r}.")
        ext_bytes_scanned = 8 * len(backing)
        vals = [view.read_at(i) for i in indices]
        out = {
            "descriptor_bytes": view.descriptor_bytes,
            "indices": indices,
            "kind": "vmm_pullback",
            "values": vals,
            "view_length": view.length,
        }

    elif op == "sheaf_vote_aggregate":
        nodes = [str(n) for n in stage["nodes"]]
        edges_raw = stage["edges"]
        weighted_edges: list[tuple[str, str, str, Fraction, Fraction]] = []
        discrepancies: dict[str, Fraction] = {}
        for idx, e in enumerate(edges_raw):
            eid = str(e.get("edge_id", f"e{idx}"))
            weighted_edges.append(
                (
                    eid,
                    str(e["src"]),
                    str(e["dst"]),
                    Fraction(str(e.get("r_src", "1"))),
                    Fraction(str(e.get("r_dst", "1"))),
                )
            )
            discrepancies[eid] = Fraction(str(e.get("offset", "0")))
        sheaf = CellularSheaf.scalar_graph(nodes, weighted_edges)
        res = sheaf.resolve(discrepancies)
        ext_bytes_scanned = len(canonical_bytes(stage))
        out = {
            "consistent": res.consistent,
            "global_section": (
                {
                    st_name: str(res.global_section[i])
                    for i, st_name in enumerate(sheaf.stalk_order)
                }
                if res.global_section is not None
                else None
            ),
            "inconsistent_edge_ids": list(res.inconsistent_edge_ids),
            "kind": "sheaf_vote_aggregate",
        }

    elif op == "capsule_step":
        cap_dict = (
            incoming_payload["capsule"]
            if (incoming_payload and incoming_payload.get("kind") == "capsule_state" and "capsule" not in stage)
            else stage["capsule"]
        )
        cap = KeyStateCapsule.from_dict(cap_dict)
        delta_steps = int(stage["delta_steps"])
        interp = str(stage.get("interpreter", "auto"))
        nxt, nav = cap.navigate(delta_steps, interpreter=interp)
        ext_bytes_scanned = int(nav["wire_bytes"])
        out = {"capsule": nxt.to_dict(), "kind": "capsule_state", "navigation": nav}

    elif op == "kernel_cbpf_byte_add":
        _ensure_workspace_root()
        from adapters.linux_net import kernel_byte_add

        a = int(stage["a"])
        b = int(stage["b"])
        total = kernel_byte_add(a, b)
        role = "l2_carrier"
        delta_ttl = 0
        ext_bytes_scanned = 2
        out = {"a": a, "b": b, "kind": "kernel_cbpf_byte_add", "sum": total}

    elif op == "kernel_udp_decimation":
        _ensure_workspace_root()
        from adapters.linux_net import observe_connected_udp_decimation

        a = int(stage["a"])
        c = int(stage["c"])
        modulus = int(stage["modulus"])
        x0 = int(stage["x0"])
        total_packets = int(stage.get("total_packets", 24))
        law = observe_connected_udp_decimation(a, c, modulus, x0, total_packets=total_packets)
        role = "l2_carrier"
        delta_ttl = 0
        ext_bytes_scanned = 8 * total_packets
        out = {
            "epistemic_status": law.status.value,
            "kind": "kernel_udp_decimation",
            "law_family": law.family,
            "law_params": dict(law.params),
            "sample_at_100": law.evaluate_step(100),
        }

    elif op == "kernel_l3_ttl_hop":
        _ensure_workspace_root()
        from adapters.linux_net import run_unprivileged_l3_router_ttl_hop

        sent_ttl = int(stage.get("sent_ttl", 47))
        res = run_unprivileged_l3_router_ttl_hop(sent_ttl=sent_ttl)
        role = "l3_transform"
        delta_ttl = int(res["delta_ttl"])
        ext_bytes_scanned = int(res["payload_bytes"])
        out = {"kind": "kernel_l3_ttl_hop", **res}

    else:
        raise ExternalBusError(f"Unsupported active path-compute stage op {op!r}.")

    emitted_bytes = len(canonical_bytes(out))
    return {
        "delta_ttl": delta_ttl,
        "emitted_bytes": emitted_bytes,
        "external_bytes_scanned": ext_bytes_scanned,
        "hop_id": hop_id,
        "op": op,
        "output": out,
        "role": role,
    }


def _verify_hop_role_ttl(role: Any, delta_ttl: Any) -> int | None:
    if type(role) is not str or role not in _VALID_HOP_ROLES:
        raise AuthorityRefusedError(f"Unknown path hop role {role!r}.")
    d_ttl: int | None = None
    if delta_ttl is not None:
        d_ttl = _req_auth_safe_int(delta_ttl, "delta_ttl", lo=-255, hi=255)
    if role == "l2_carrier":
        if d_ttl != 0:
            raise AuthorityRefusedError(
                f"Hop claiming role='l2_carrier' MUST have delta_ttl == 0, got {delta_ttl!r}."
            )
    elif role == "l3_transform":
        if d_ttl is None or d_ttl >= 0:
            raise AuthorityRefusedError(
                f"Hop claiming role='l3_transform' MUST have delta_ttl < 0, got {delta_ttl!r}!"
            )
    elif role == "relay_compute":
        if d_ttl is not None and d_ttl > 0:
            raise AuthorityRefusedError(f"Invalid positive delta_ttl={d_ttl} on relay_compute hop.")
    return d_ttl


def verify_path_compute_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed receiver verification of a `vl.path-compute-receipt.v1` multi-hop receipt."""
    expected_top = {
        "external_bytes_total",
        "final_hop_digest",
        "final_output_digest",
        "hops",
        "local_bytes_received",
        "pipeline_id",
        "receipt_digest",
        "schema",
    }
    if not isinstance(receipt, Mapping) or set(receipt.keys()) != expected_top:
        raise AuthorityRefusedError("Malformed vl.path-compute-receipt.v1 top-level keys.")
    if receipt["schema"] != PATH_RECEIPT_SCHEMA:
        raise AuthorityRefusedError(f"Invalid path receipt schema {receipt['schema']!r}.")
    pid = receipt["pipeline_id"]
    if type(pid) is not str or not pid.strip():
        raise AuthorityRefusedError("Path compute receipt pipeline_id must be a non-empty string.")
    decl_rdg = _req_auth_hex64(receipt["receipt_digest"], "receipt_digest")
    decl_fhdg = _req_auth_hex64(receipt["final_hop_digest"], "final_hop_digest")
    decl_fodg = _req_auth_hex64(receipt["final_output_digest"], "final_output_digest")
    decl_ext = _req_auth_safe_int(receipt["external_bytes_total"], "external_bytes_total", lo=0)
    decl_rx = _req_auth_safe_int(receipt["local_bytes_received"], "local_bytes_received", lo=0)

    hops = receipt["hops"]
    if not isinstance(hops, list) or not hops:
        raise AuthorityRefusedError("Path compute receipt must contain >= 1 hop.")

    prev_hop_dg = GENESIS_DIGEST
    prev_out_dg: str | None = None
    sum_ext = 0
    for idx, hop in enumerate(hops):
        if not isinstance(hop, Mapping):
            raise AuthorityRefusedError(f"Hop {idx} must be an object.")
        req_hk = {
            "delta_ttl",
            "emitted_bytes",
            "external_bytes_scanned",
            "hop_digest",
            "hop_id",
            "hop_index",
            "input_digest",
            "op",
            "output_digest",
            "prev_hop_digest",
            "role",
        }
        if set(hop.keys()) != req_hk:
            raise AuthorityRefusedError(f"Hop {idx} missing or unexpected keys.")
        hidx = _req_auth_safe_int(hop["hop_index"], f"hops[{idx}].hop_index", lo=0)
        if hidx != idx:
            raise AuthorityRefusedError(f"Hop {idx} non-sequential hop_index={hidx}.")
        if type(hop["hop_id"]) is not str or not hop["hop_id"].strip():
            raise AuthorityRefusedError(f"Hop {idx} hop_id must be a non-empty string.")
        if type(hop["op"]) is not str or not hop["op"].strip():
            raise AuthorityRefusedError(f"Hop {idx} op must be a non-empty string.")
        _verify_hop_role_ttl(hop["role"], hop["delta_ttl"])
        ext_b = _req_auth_safe_int(hop["external_bytes_scanned"], f"hops[{idx}].external_bytes_scanned", lo=0)
        _req_auth_safe_int(hop["emitted_bytes"], f"hops[{idx}].emitted_bytes", lo=0)
        in_dg = _req_auth_hex64(hop["input_digest"], f"hops[{idx}].input_digest")
        out_dg = _req_auth_hex64(hop["output_digest"], f"hops[{idx}].output_digest")
        p_dg = _req_auth_hex64(hop["prev_hop_digest"], f"hops[{idx}].prev_hop_digest")
        h_dg = _req_auth_hex64(hop["hop_digest"], f"hops[{idx}].hop_digest")
        if p_dg != prev_hop_dg:
            raise AuthorityRefusedError(f"Hop {idx} broken prev_hop_digest chain!")
        if prev_out_dg is not None and in_dg != prev_out_dg:
            raise AuthorityRefusedError(f"Hop {idx} input_digest does not match predecessor output_digest!")
        hop_body = {k: v for k, v in hop.items() if k != "hop_digest"}
        exp_hdg = _compute_hop_digest(hop_body)
        if h_dg != exp_hdg:
            raise AuthorityRefusedError(f"Hop {idx} tampered hop_digest!")
        sum_ext += ext_b
        prev_hop_dg = exp_hdg
        prev_out_dg = out_dg

    if decl_ext != sum_ext:
        raise AuthorityRefusedError("external_bytes_total mismatch against hop sum.")
    if decl_rx != int(hops[-1]["emitted_bytes"]):
        raise AuthorityRefusedError("local_bytes_received mismatch against final hop emitted_bytes.")
    if decl_fhdg != prev_hop_dg or decl_fodg != prev_out_dg:
        raise AuthorityRefusedError("Final hop/output digest mismatch.")
    body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
    exp_rdg = domain_digest(PATH_RECEIPT_SCHEMA, body)
    if decl_rdg != exp_rdg:
        raise AuthorityRefusedError("Path compute receipt_digest mismatch!")
    return {
        "external_bytes_total": sum_ext,
        "hops_verified": len(hops),
        "local_bytes_received": decl_rx,
        "local_byte_ratio": round(decl_rx / max(1, sum_ext), 6),
        "receipt_digest": exp_rdg,
        "status": "PASS",
    }


def verify_attested_path_compute_receipt(
    bundle: Mapping[str, Any],
    *,
    trusted_reporters: Mapping[str, str],
    trusted_peers: Mapping[str, Mapping[str, Any]],
    expected_remote_hop_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Verify a legacy path receipt plus the signed transport evidence for each remote hop."""
    expected = {"schema", "path_receipt", "attestations", "remote_hop_indices", "receipt_digest"}
    if not isinstance(bundle, Mapping) or set(bundle.keys()) != expected:
        raise AuthorityRefusedError("Malformed attested path receipt top-level keys.")
    if bundle["schema"] != ATTESTED_PATH_RECEIPT_SCHEMA:
        raise AuthorityRefusedError("Invalid attested path receipt schema.")
    path_ver = verify_path_compute_receipt(bundle["path_receipt"])
    indices = bundle["remote_hop_indices"]
    if not isinstance(indices, list) or any(type(x) is not int or x < 0 for x in indices):
        raise AuthorityRefusedError("remote_hop_indices must be a list of non-negative integers.")
    if len(set(indices)) != len(indices) or indices != sorted(indices):
        raise AuthorityRefusedError("remote_hop_indices must be sorted and unique.")
    if expected_remote_hop_indices is not None and list(expected_remote_hop_indices) != indices:
        raise AuthorityRefusedError("Attested remote hop set does not match the requested remote hops.")
    records = bundle["attestations"]
    if not isinstance(records, list) or len(records) != len(indices):
        raise AuthorityRefusedError("Attestation record count does not match remote_hop_indices.")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    expected_digest = domain_digest(ATTESTED_PATH_RECEIPT_SCHEMA, body)
    if bundle["receipt_digest"] != expected_digest:
        raise AuthorityRefusedError("Attested path receipt digest mismatch.")

    hops = bundle["path_receipt"]["hops"]
    verified_attestations: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    for record in records:
        if not isinstance(record, Mapping) or set(record.keys()) != {"hop_index", "attestation"}:
            raise AuthorityRefusedError("Malformed attestation reference in attested path receipt.")
        idx = record["hop_index"]
        if type(idx) is not int or idx not in indices or idx in seen_indices or idx >= len(hops):
            raise AuthorityRefusedError("Attestation reference has invalid or duplicate hop_index.")
        seen_indices.add(idx)
        claim = record["attestation"]["peer_claim"]
        summary = verify_transport_execution_attestation(
            record["attestation"],
            trusted_reporters=trusted_reporters,
            trusted_peers=trusted_peers,
            expected_request_id=record["attestation"].get("request_id"),
            expected_path_receipt_digest=claim.get("path_receipt_digest"),
        )
        hop = hops[idx]
        if claim.get("schema") != "vl.transport-execution-claim.v2":
            raise AuthorityRefusedError("Attested path remote hops require execution-claim v2.")
        bindings = {
            "hop_index": idx,
            "hop_id": hop["hop_id"],
            "input_digest": hop["input_digest"],
            "output_digest": hop["output_digest"],
        }
        for key, expected_value in bindings.items():
            if claim.get(key) != expected_value:
                raise AuthorityRefusedError(f"Signed remote hop {key} does not match path receipt.")
        if summary["peer_id"] != claim["peer_id"]:
            raise AuthorityRefusedError("Attestation peer identity mismatch.")
        receipt = claim["hop_receipt"]
        if (
            receipt.get("input_digest") != hop["input_digest"]
            or receipt.get("output_digest") != hop["output_digest"]
            or receipt.get("hop_id") != hop["hop_id"]
            or receipt.get("op") != hop["op"]
            or receipt.get("role") != hop["role"]
            or receipt.get("delta_ttl") != hop["delta_ttl"]
            or receipt.get("external_bytes_scanned") != hop["external_bytes_scanned"]
            or receipt.get("emitted_bytes") != hop["emitted_bytes"]
        ):
            raise AuthorityRefusedError("Signed remote hop receipt does not match path receipt hop.")
        verified_attestations.append(summary)
    if seen_indices != set(indices):
        raise AuthorityRefusedError("Missing transport attestation for one or more declared remote hops.")
    return {
        "attestations_verified": len(verified_attestations),
        "attested_path_receipt_digest": expected_digest,
        "path_receipt_digest": path_ver["receipt_digest"],
        "remote_hop_indices": list(indices),
        "status": "PASS",
    }


class ActivePathComputeFabric:
    """Orchestrates multi-hop active path computation across local hops, Linux kernel paths,
    and remote TLS/auth-hardened `VL-Daemon` peer relays, enforcing fail-closed cryptographic hop-chain receipts."""

    def __init__(
        self,
        external_bus: ExternalMemoryBus,
        *,
        allowed_peer_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
        timeout_seconds: float = 30.0,
        ca_file: str | Path | None = None,
        ssl_context: ssl.SSLContext | None = None,
        client_certfile: str | Path | None = None,
        client_keyfile: str | Path | None = None,
        resolver: Callable[..., list[Any]] | None = None,
        allow_private_dns_ips: bool = False,
        transport_identity: Any | None = None,
        trusted_reporters: Mapping[str, str] | None = None,
        trusted_peers: Mapping[str, Mapping[str, Any]] | None = None,
        replay_store: AttestationReplayStore | None = None,
        require_remote_attestations: bool = False,
    ) -> None:
        self.external_bus = external_bus
        self.allowed_peer_hosts = tuple(allowed_peer_hosts)
        self.timeout_seconds = float(timeout_seconds)
        self.ca_file = ca_file
        self.ssl_context = ssl_context
        self.client_certfile = client_certfile
        self.client_keyfile = client_keyfile
        self.resolver = resolver
        self.allow_private_dns_ips = bool(allow_private_dns_ips)
        self.transport_identity = transport_identity
        self.trusted_reporters = dict(trusted_reporters or {})
        self.trusted_peers = {str(k): dict(v) for k, v in (trusted_peers or {}).items()}
        self.replay_store = replay_store
        if type(require_remote_attestations) is not bool:
            raise ExternalBusError("require_remote_attestations must be boolean.")
        self.require_remote_attestations = require_remote_attestations
        if self.transport_identity is not None:
            self.trusted_reporters.setdefault(
                self.transport_identity.peer_id, self.transport_identity.public_key_hex
            )

    def _call_remote_hop(
        self,
        peer_url: str,
        stage: Mapping[str, Any],
        incoming_payload: Mapping[str, Any] | None,
        hop_id: str,
        *,
        hop_index: int,
        auth_token: str | None = None,
        ca_file: str | Path | None = None,
        require_attestation: bool = False,
        peer_id: str | None = None,
        parent_capsule_digest: str | None = None,
        result_capsule_digest: str | None = None,
    ) -> dict[str, Any]:
        base = peer_url.rstrip("/")
        parsed = urllib.parse.urlparse(base)
        if not parsed.hostname:
            raise AuthorityRefusedError("Remote path peer URL has no hostname.")
        req_body: dict[str, Any] = {
            "hop_id": hop_id,
            "incoming_payload": dict(incoming_payload) if incoming_payload is not None else None,
            "stage": dict(stage),
        }
        request_id = ""
        nonce = ""
        stage_id = str(stage.get("stage_id", stage.get("op", ""))).strip()
        stage_digest = domain_digest("vl.path-stage.v1", dict(stage))
        input_digest = domain_digest(
            "vl.path-payload.v1", dict(incoming_payload) if incoming_payload is not None else {}
        )
        trusted_peer: Mapping[str, Any] | None = None

        if require_attestation:
            if parsed.scheme.lower() != "https":
                raise AuthorityRefusedError("Attested remote path execution requires HTTPS.")
            if self.transport_identity is None or self.replay_store is None:
                raise AuthorityRefusedError("Attested remote execution requires a persistent local transport identity and replay store.")
            if type(peer_id) is not str or not peer_id.strip():
                raise AuthorityRefusedError("Attested remote hop requires configured peer_id.")
            trusted_peer = self.trusted_peers.get(peer_id)
            if not isinstance(trusted_peer, Mapping):
                raise AuthorityRefusedError(f"Remote peer {peer_id!r} is not present in trusted_execution_peers.")
            peer_host = parsed.hostname.lower().strip("[]")
            try:
                peer_port = parsed.port or 443
            except ValueError as exc:
                raise AuthorityRefusedError("Malformed remote peer URL port.") from exc
            allowed_hosts = trusted_peer.get("allowed_hosts")
            allowed_ports = trusted_peer.get("allowed_ports")
            if not isinstance(allowed_hosts, (list, tuple, set)) or peer_host not in {
                str(x).lower().strip("[]") for x in allowed_hosts
            }:
                raise AuthorityRefusedError("Remote peer URL hostname is not covered by its trust policy.")
            if not isinstance(allowed_ports, (list, tuple, set)) or peer_port not in allowed_ports:
                raise AuthorityRefusedError("Remote peer URL port is not covered by its trust policy.")
            request_id = uuid.uuid4().hex
            nonce = secrets.token_hex(32)
            challenge = {
                "schema": "vl.remote-path-execution-challenge.v1",
                "request_id": request_id,
                "nonce": nonce,
                "hop_index": hop_index,
                "hop_id": hop_id,
                "stage_id": stage_id,
                "stage_digest": stage_digest,
                "input_digest": input_digest,
                "parent_capsule_digest": parent_capsule_digest,
                "result_capsule_digest": result_capsule_digest,
            }
            req_body["attestation_challenge"] = challenge

        raw = json.dumps(req_body, sort_keys=True, allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "VLPathFabric/0.3",
        }
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        eff_ca = ca_file if ca_file is not None else self.ca_file
        try:
            resp = pinned_http_request(
                f"{base}/v1/path/execute",
                method="POST",
                headers=headers,
                body=raw,
                allowed_hosts=self.allowed_peer_hosts,
                timeout_seconds=self.timeout_seconds,
                refuse_redirects=True,
                ca_file=eff_ca,
                ssl_context=(None if ca_file is not None else self.ssl_context),
                client_certfile=self.client_certfile,
                client_keyfile=self.client_keyfile,
                resolver=self.resolver,
                allow_private_dns_ips=self.allow_private_dns_ips,
            )
        except AuthorityRefusedError:
            raise
        except ssl.SSLError as exc:
            raise AuthorityRefusedError(f"Remote hop {peer_url} TLS verification failed: {exc}") from exc
        except (http.client.HTTPException, OSError) as exc:
            raise ExternalBusError(f"Remote hop {peer_url} transport failed: {exc}") from exc
        if resp.status in (401, 403):
            err_txt = resp.body.decode("utf-8", errors="replace")
            raise AuthorityRefusedError(f"Remote hop {peer_url} refused: HTTP {resp.status} {err_txt}")
        if not (200 <= resp.status < 300):
            err_txt = resp.body.decode("utf-8", errors="replace")
            raise ExternalBusError(f"Remote hop {peer_url} failed: HTTP {resp.status} {err_txt}")
        try:
            doc = json.loads(resp.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuthorityRefusedError("Remote path peer returned malformed JSON.") from exc
        if not isinstance(doc, dict):
            raise AuthorityRefusedError("Remote path peer response must be a JSON object.")

        if require_attestation:
            claim = doc.get("execution_claim")
            hop_receipt = doc.get("hop_receipt")
            if not isinstance(claim, Mapping) or not isinstance(hop_receipt, Mapping):
                raise AuthorityRefusedError("Strict remote hop omitted its signed execution claim or hop receipt.")
            if claim.get("peer_id") != peer_id:
                raise AuthorityRefusedError("Remote hop signed identity does not match the configured peer_id.")
            hop_receipt_digest = verify_remote_hop_receipt(hop_receipt)
            expected_claim_fields = {
                "request_id": request_id,
                "nonce": nonce,
                "hop_index": hop_index,
                "hop_id": hop_id,
                "stage_id": stage_id,
                "input_digest": input_digest,
                "output_digest": domain_digest("vl.path-payload.v1", doc.get("output")),
                "path_receipt_digest": hop_receipt_digest,
            }
            for field, expected_value in expected_claim_fields.items():
                if claim.get(field) != expected_value:
                    raise AuthorityRefusedError(f"Remote peer claim {field} mismatch.")
            if (
                hop_receipt.get("stage_digest") != stage_digest
                or hop_receipt.get("input_digest") != input_digest
                or hop_receipt.get("op") != stage.get("op")
                or hop_receipt.get("hop_id") != hop_id
                or hop_receipt.get("hop_index") != hop_index
            ):
                raise AuthorityRefusedError("Remote hop receipt does not bind the requested stage and input.")

            transport = transport_observation_from_response(resp)
            attestation = build_signed_transport_execution_attestation(
                issuer_id=self.transport_identity.peer_id,
                keypair=self.transport_identity.keypair,
                request_id=request_id,
                nonce=nonce,
                sequence=self.transport_identity.next_sequence(),
                transport=transport,
                peer_claim=claim,
            )
            verified = self.replay_store.accept(
                attestation,
                trusted_reporters=self.trusted_reporters,
                trusted_peers=self.trusted_peers,
                expected_nonce=nonce,
                expected_request_id=request_id,
                expected_path_receipt_digest=hop_receipt_digest,
            )
            doc["_transport_attestation"] = attestation
            doc["_transport_verification"] = verified
            doc["_remote_hop_receipt"] = dict(hop_receipt)

        return doc

    def execute_pipeline(
        self,
        hops_spec: Sequence[Mapping[str, Any]],
        *,
        pipeline_id: str = "path.default",
        initial_input: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a multi-hop active path pipeline, returning `{output, receipt, verification}`."""
        if not hops_spec:
            raise ExternalBusError("Active path pipeline requires >= 1 hop.")
        t0 = time.perf_counter()
        cur_payload: dict[str, Any] | None = dict(initial_input) if initial_input is not None else None
        cur_input_dg = domain_digest("vl.path-payload.v1", cur_payload if cur_payload is not None else {})
        prev_hop_dg = GENESIS_DIGEST
        hop_records: list[dict[str, Any]] = []
        remote_attestations: list[dict[str, Any]] = []
        remote_hop_indices: list[int] = []
        ext_total = 0

        for idx, spec in enumerate(hops_spec):
            hop_id = str(spec.get("hop_id", f"hop-{idx}"))
            peer_url = spec.get("peer_url")
            auth_tok = spec.get("auth_token")
            hop_ca = spec.get("ca_file")
            stage = spec.get("stage", spec)
            expected_op = str(stage.get("op", "")).strip()
            if not expected_op:
                raise ExternalBusError(f"Hop {hop_id!r} missing stage.op.")
            if expected_op == "kernel_l3_ttl_hop":
                expected_role = "l3_transform"
            elif expected_op in ("kernel_cbpf_byte_add", "kernel_udp_decimation"):
                expected_role = "l2_carrier"
            else:
                expected_role = str(stage.get("role", "relay_compute")).strip()
            if peer_url:
                require_attestation = self.require_remote_attestations or spec.get("require_attestation", False)
                if type(require_attestation) is not bool:
                    raise ExternalBusError(f"Hop {hop_id!r} require_attestation must be boolean.")
                res = self._call_remote_hop(
                    str(peer_url),
                    stage,
                    cur_payload,
                    hop_id,
                    hop_index=idx,
                    auth_token=(str(auth_tok) if auth_tok else None),
                    ca_file=(str(hop_ca) if hop_ca else None),
                    require_attestation=require_attestation,
                    peer_id=(str(spec.get("peer_id")) if spec.get("peer_id") is not None else None),
                    parent_capsule_digest=spec.get("parent_capsule_digest"),
                    result_capsule_digest=spec.get("result_capsule_digest"),
                )
                if "_transport_attestation" in res:
                    attestation = res.pop("_transport_attestation")
                    res.pop("_transport_verification", None)
                    res.pop("_remote_hop_receipt", None)
                    remote_attestations.append({"hop_index": idx, "attestation": attestation})
                    remote_hop_indices.append(idx)
            else:
                res = execute_local_path_stage(
                    stage,
                    external_bus=self.external_bus,
                    incoming_payload=cur_payload,
                    hop_id=hop_id,
                )

            if not isinstance(res, Mapping) or "output" not in res or "op" not in res or "role" not in res:
                raise AuthorityRefusedError(f"Hop {hop_id!r} returned malformed stage response.")
            resp_op = res["op"]
            if type(resp_op) is not str or resp_op != expected_op:
                raise AuthorityRefusedError(
                    f"Hop {hop_id!r} spoofed op {resp_op!r} (requested {expected_op!r})."
                )
            out_obj = res["output"]
            out_dg = domain_digest("vl.path-payload.v1", out_obj)
            # Fail closed if a peer returns a declared output_digest disagreeing with actual output bytes!
            if "output_digest" in res and str(res["output_digest"]) != out_dg:
                raise AuthorityRefusedError(f"Hop {hop_id!r} tampered output_digest detected by receiver!")
            role = res["role"]
            if type(role) is not str or role != expected_role:
                raise AuthorityRefusedError(
                    f"Hop {hop_id!r} spoofed role {role!r} (expected {expected_role!r} for op {expected_op!r})."
                )
            d_ttl = _verify_hop_role_ttl(role, res.get("delta_ttl"))
            ext_scanned = _req_auth_safe_int(
                res.get("external_bytes_scanned"), f"hop[{hop_id}].external_bytes_scanned", lo=0
            )
            emitted = len(canonical_bytes(out_obj))
            if "emitted_bytes" in res:
                decl_emit = _req_auth_safe_int(res["emitted_bytes"], f"hop[{hop_id}].emitted_bytes", lo=0)
                if decl_emit != emitted:
                    raise AuthorityRefusedError(f"Hop {hop_id!r} forged emitted_bytes count!")

            hop_body = {
                "delta_ttl": d_ttl,
                "emitted_bytes": emitted,
                "external_bytes_scanned": ext_scanned,
                "hop_id": hop_id,
                "hop_index": idx,
                "input_digest": cur_input_dg,
                "op": resp_op,
                "output_digest": out_dg,
                "prev_hop_digest": prev_hop_dg,
                "role": role,
            }
            hdg = _compute_hop_digest(hop_body)
            hop_rec = {**hop_body, "hop_digest": hdg}
            hop_records.append(hop_rec)

            ext_total += ext_scanned
            prev_hop_dg = hdg
            cur_payload = out_obj
            cur_input_dg = out_dg

        local_rx = int(hop_records[-1]["emitted_bytes"])
        receipt_body = {
            "external_bytes_total": ext_total,
            "final_hop_digest": prev_hop_dg,
            "final_output_digest": cur_input_dg,
            "hops": hop_records,
            "local_bytes_received": local_rx,
            "pipeline_id": pipeline_id,
            "schema": PATH_RECEIPT_SCHEMA,
        }
        receipt = {
            **receipt_body,
            "receipt_digest": domain_digest(PATH_RECEIPT_SCHEMA, receipt_body),
        }
        ver = verify_path_compute_receipt(receipt)
        response: dict[str, Any] = {
            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 3),
            "output": cur_payload,
            "receipt": receipt,
            "verification": ver,
        }
        if remote_attestations:
            attested_body = {
                "schema": ATTESTED_PATH_RECEIPT_SCHEMA,
                "path_receipt": receipt,
                "attestations": remote_attestations,
                "remote_hop_indices": remote_hop_indices,
            }
            attested_receipt = {
                **attested_body,
                "receipt_digest": domain_digest(ATTESTED_PATH_RECEIPT_SCHEMA, attested_body),
            }
            attested_verification = verify_attested_path_compute_receipt(
                attested_receipt,
                trusted_reporters=self.trusted_reporters,
                trusted_peers=self.trusted_peers,
                expected_remote_hop_indices=remote_hop_indices,
            )
            response["attested_receipt"] = attested_receipt
            response["attested_verification"] = attested_verification
        return response
