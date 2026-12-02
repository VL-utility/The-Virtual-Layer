r"""Active Structural Perception, Raw-Format Face-Value Modality Adapters,
Four-Identity Causal Model-State Memory, & Fiber/Action Sufficiency (`vl.perception`).

Synthesizes `Structural-Vision` (`v0.0.11`) directly into The Virtual Layer's
zero-dependency Ring-2 control plane.

Governing Equations:
1. **Two-Timescale Predict-Before-Fetch Active Observer:**
   $$\hat{z}_t = \omega z_{t-1}^{\text{fast}} + (1 - \omega) z_{t-1}^{\text{slow}}, \qquad
     e_t = \sqrt{\frac{1}{d}\sum_{j=0}^{d-1}(z_{t,j} - \hat{z}_{t,j})^2}, \qquad
     \rho_t = \frac{e_t}{\max(s_{t-1}, \epsilon)}.$$
2. **Active Attention Priority:**
   $$p_i = 0.75\,\frac{e_i}{\max_j e_j} + 0.25\,u_i, \qquad u_i = 1 - \frac{|N(i)|}{|N(i)| + 2}.$$
3. **Fiber Factorization & Action Sufficiency (`VLObserver` Lean Theorems):**
   $$\exists g:\, f = g \circ q \iff \forall s_1, s_2:\; q(s_1) = q(s_2) \implies f(s_1) = f(s_2),$$
   $$\exists \pi:\, \forall s,\; \operatorname{valid}(s, \pi(q(s))) \iff
     \forall o \in \operatorname{Im}(q),\; \bigcap_{s \in q^{-1}(o)} \operatorname{Valid}(s) \neq \emptyset.$$
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
import csv
from dataclasses import dataclass
from enum import StrEnum
import hashlib
from html.parser import HTMLParser
import io
import math
import os
from pathlib import Path
import re
import threading
from time import perf_counter_ns
from typing import Any

from vl.authority import PAGE_SIZE_BYTES, AuthorityRefusedError, PageSpace, advisory_file_lock
from vl.canonical import CanonicalError, canonical_bytes, domain_digest, parse_strict_json, sha256_hex
from vl.data_ground import MAX_WINDOW

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _expected_page_count(byte_length: int) -> int:
    if byte_length == 0:
        return 1
    return (byte_length + PAGE_SIZE_BYTES - 1) // PAGE_SIZE_BYTES


def _expected_page_len(byte_length: int, page_idx: int, page_count: int) -> int:
    if byte_length == 0:
        return 0
    if page_idx == page_count - 1:
        return byte_length - page_idx * PAGE_SIZE_BYTES
    return PAGE_SIZE_BYTES


def _pagespace_put_blob(page_space: PageSpace, raw: bytes) -> tuple[str, ...]:
    if not raw:
        return (page_space.put_page(b""),)
    return tuple(
        page_space.put_page(raw[off : off + PAGE_SIZE_BYTES])
        for off in range(0, len(raw), PAGE_SIZE_BYTES)
    )

_VALID_SCOPES: frozenset[str] = frozenset(
    {"COMPLETE", "PARTIAL_CAPTURE", "OBSERVED_RANGE", "VERIFIED_RANGE", "SYNTHETIC"}
)
_VOID_HTML_TAGS: frozenset[str] = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
_INTERACTIVE_HTML_TAGS: frozenset[str] = frozenset(
    {"a", "button", "form", "input", "select", "textarea"}
)
_VALID_STATE_KINDS: frozenset[str] = frozenset(
    {"recurrent", "kv-cache", "attention-cache", "convolution", "hidden-intermediate", "custom"}
)
_DTYPE_BITS: dict[str, int] = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "F4": 4,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "I64": 64,
    "U64": 64,
    "F64": 64,
}


class PerceptionError(ValueError):
    """Raised on malformed observation payload, invalid observer config, or state-contract violation."""


class ModelStateRefusedError(AuthorityRefusedError):
    """Raised when a causal model-state snapshot violates lineage, CAS head, or page integrity."""


class StreamRoute(StrEnum):
    WARMUP = "WARMUP"
    ROUTINE = "ROUTINE"
    INSPECT = "INSPECT"
    NOVEL = "NOVEL"


# ============================================================================
# 1. Source-Linked Observation Contracts
# ============================================================================


@dataclass(frozen=True)
class SourceEvidenceRef:
    """Immutable provenance binding observed bytes/slices to their exact evidence scope."""

    source_id: str
    revision: str
    digest: str
    scope: str
    locator: str
    adapter: str
    byte_start: int | None = None
    byte_end: int | None = None

    def __post_init__(self) -> None:
        if not self.source_id or not self.revision:
            raise PerceptionError("SourceEvidenceRef requires non-empty source_id and revision.")
        if self.scope not in _VALID_SCOPES:
            raise PerceptionError(f"Unsupported evidence scope {self.scope!r}.")
        if (self.byte_start is None) != (self.byte_end is None):
            raise PerceptionError("byte_start and byte_end must either both be set or both None.")
        if self.byte_start is not None and self.byte_end is not None:
            if self.byte_start < 0 or self.byte_end < self.byte_start:
                raise PerceptionError("Invalid byte range bounds on SourceEvidenceRef.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "byte_end": self.byte_end,
            "byte_start": self.byte_start,
            "digest": self.digest,
            "locator": self.locator,
            "revision": self.revision,
            "scope": self.scope,
            "source_id": self.source_id,
        }

    @property
    def ref_digest(self) -> str:
        return domain_digest("vl.source-ref.v1", self.to_dict())


@dataclass(frozen=True)
class ObservationUnit:
    """One inspectable structural region, DOM element, JSON node, table cell, HTTP header, or byte window."""

    unit_id: str
    modality: str
    kind: str
    features: Mapping[str, float]
    position: Mapping[str, float]
    provenance: SourceEvidenceRef
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.unit_id or not self.modality or not self.kind:
            raise PerceptionError("ObservationUnit requires non-empty unit_id, modality, and kind.")
        clean_feat: dict[str, float] = {}
        for k, v in self.features.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise PerceptionError(f"Non-finite feature {k!r} on unit {self.unit_id!r}.")
            clean_feat[str(k)] = fv
        clean_pos: dict[str, float] = {}
        for k, v in self.position.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise PerceptionError(f"Non-finite position {k!r} on unit {self.unit_id!r}.")
            clean_pos[str(k)] = fv
        object.__setattr__(self, "features", clean_feat)
        object.__setattr__(self, "position", clean_pos)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": dict(self.features),
            "kind": self.kind,
            "metadata": dict(self.metadata),
            "modality": self.modality,
            "position": dict(self.position),
            "provenance": self.provenance.to_dict(),
            "unit_id": self.unit_id,
        }


@dataclass(frozen=True)
class ObservationEdge:
    """Directed typed structural relationship between two ObservationUnits."""

    source_unit_id: str
    target_unit_id: str
    relation: str

    def to_dict(self) -> dict[str, str]:
        return {
            "relation": self.relation,
            "source_unit_id": self.source_unit_id,
            "target_unit_id": self.target_unit_id,
        }


@dataclass(frozen=True)
class StructuralObservation:
    """Complete modality-neutral structural evidence graph preserving raw source provenance."""

    source_ref: SourceEvidenceRef
    modality: str
    units: tuple[ObservationUnit, ...]
    edges: tuple[ObservationEdge, ...]
    metadata: Mapping[str, Any]

    @property
    def observation_digest(self) -> str:
        return domain_digest(
            "vl.structural-observation.v1",
            {
                "edge_count": len(self.edges),
                "edges": [
                    [e.source_unit_id, e.target_unit_id, e.relation] for e in self.edges
                ],
                "modality": self.modality,
                "source_ref": self.source_ref.to_dict(),
                "unit_digests": [
                    [u.unit_id, u.kind, u.provenance.digest] for u in self.units
                ],
                "unit_ids": [u.unit_id for u in self.units],
            },
        )

    def unit_by_id(self, unit_id: str) -> ObservationUnit:
        for u in self.units:
            if u.unit_id == unit_id:
                return u
        raise KeyError(f"Unknown unit_id {unit_id!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "edges": [e.to_dict() for e in self.edges],
            "metadata": dict(self.metadata),
            "modality": self.modality,
            "observation_digest": self.observation_digest,
            "source_ref": self.source_ref.to_dict(),
            "units": [u.to_dict() for u in self.units],
        }


# ============================================================================
# 2. Raw-Format Face-Value Modality Adapters (`bytes`, `text`, `html`, `json`, `table`, `http`)
# ============================================================================


def _shannon_entropy_bytes(chunk: bytes) -> float:
    size = len(chunk)
    if size == 0:
        return 0.0
    counts = [0] * 256
    for b in chunk:
        counts[b] += 1
    return -math.fsum((c / size) * math.log2(c / size) for c in counts if c)


def _text_features(text: str) -> dict[str, float]:
    n = len(text)
    if n == 0:
        return {
            "text.alpha_ratio": 0.0,
            "text.digit_ratio": 0.0,
            "text.entropy": 0.0,
            "text.length": 0.0,
            "text.punct_ratio": 0.0,
            "text.upper_ratio": 0.0,
            "text.whitespace_ratio": 0.0,
        }
    alpha = sum(c.isalpha() for c in text)
    digit = sum(c.isdigit() for c in text)
    space = sum(c.isspace() for c in text)
    upper = sum(c.isupper() for c in text)
    punct = n - alpha - digit - space
    raw = text.encode("utf-8", errors="replace")
    return {
        "text.alpha_ratio": alpha / n,
        "text.digit_ratio": digit / n,
        "text.entropy": _shannon_entropy_bytes(raw),
        "text.length": float(n),
        "text.punct_ratio": max(0, punct) / n,
        "text.upper_ratio": upper / n,
        "text.whitespace_ratio": space / n,
    }


def _observe_bytes(
    data: bytes,
    *,
    source: str,
    revision: str,
    window_size: int = 512,
    max_bytes: int = 1_048_576,
    scope: str = "COMPLETE",
) -> StructuralObservation:
    if window_size < 1 or max_bytes < 1:
        raise PerceptionError("window_size and max_bytes must be >= 1.")
    orig_len = len(data)
    sliced = data[:max_bytes]
    eff_scope = "PARTIAL_CAPTURE" if orig_len > len(sliced) else scope
    src_ref = SourceEvidenceRef(
        source_id=source,
        revision=revision,
        digest=sha256_hex(sliced),
        scope=eff_scope,
        locator=f"bytes[0:{len(sliced)}]",
        adapter="vl.adapter.bytes.v1",
        byte_start=0,
        byte_end=len(sliced),
    )
    chunks = [sliced[i : i + window_size] for i in range(0, len(sliced), window_size)] or [b""]
    units: list[ObservationUnit] = []
    edges: list[ObservationEdge] = []
    for idx, chunk in enumerate(chunks):
        start = idx * window_size
        size = len(chunk)
        counts = [0] * 256
        for v in chunk:
            counts[v] += 1
        mean = sum(chunk) / size if size else 0.0
        var = sum((v - mean) ** 2 for v in chunk) / size if size else 0.0
        adj = (
            sum(abs(b - a) for a, b in zip(chunk, chunk[1:])) / (255.0 * (size - 1))
            if size > 1
            else 0.0
        )
        feats: dict[str, float] = {
            "byte.adjacent_delta": adj,
            "byte.count": float(size),
            "byte.entropy": _shannon_entropy_bytes(chunk),
            "byte.mean": mean / 255.0,
            "byte.printable_ratio": (
                sum(32 <= v <= 126 or v in (9, 10, 13) for v in chunk) / size if size else 0.0
            ),
            "byte.std": math.sqrt(var) / 255.0,
            "byte.unique_ratio": sum(c > 0 for c in counts) / 256.0,
            "byte.zero_ratio": (counts[0] / size) if size else 0.0,
        }
        for bucket in range(16):
            feats[f"byte.hist.{bucket:02d}"] = (
                sum(counts[bucket * 16 : (bucket + 1) * 16]) / size if size else 0.0
            )
        uid = f"window:{idx}"
        u_ref = SourceEvidenceRef(
            source_id=source,
            revision=revision,
            digest=sha256_hex(chunk),
            scope="OBSERVED_RANGE" if len(chunks) > 1 else eff_scope,
            locator=f"bytes[{start}:{start + size}]",
            adapter="vl.adapter.bytes.v1",
            byte_start=start,
            byte_end=start + size,
        )
        units.append(
            ObservationUnit(
                unit_id=uid,
                modality="bytes",
                kind="byte_window",
                features=feats,
                position={
                    "normalized_offset": start / max(orig_len, 1),
                    "offset": float(start),
                    "order": float(idx),
                },
                provenance=u_ref,
                metadata={"byte_count": size},
            )
        )
        if idx > 0:
            edges.append(ObservationEdge(f"window:{idx - 1}", uid, "follows"))
    return StructuralObservation(
        source_ref=src_ref,
        modality="bytes",
        units=tuple(units),
        edges=tuple(edges),
        metadata={
            "observed_byte_count": len(sliced),
            "original_byte_count": orig_len,
            "truncated": orig_len > len(sliced),
            "window_size": window_size,
        },
    )


def _observe_text(
    data: bytes,
    *,
    source: str,
    revision: str,
    max_lines: int = 4096,
    bytes_truncated: bool = False,
) -> StructuralObservation:
    if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
        raise PerceptionError("max_lines must be a positive integer.")
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    truncated = bytes_truncated or (len(lines) > max_lines)
    kept = lines[:max_lines] or [""]
    src_ref = SourceEvidenceRef(
        source_id=source,
        revision=revision,
        digest=sha256_hex(data),
        scope="PARTIAL_CAPTURE" if truncated else "COMPLETE",
        locator="text:document",
        adapter="vl.adapter.text.v1",
        byte_start=0,
        byte_end=len(data),
    )
    units: list[ObservationUnit] = []
    edges: list[ObservationEdge] = []
    for idx, line in enumerate(kept):
        indent = len(line) - len(line.lstrip(" \t"))
        feats = {
            **_text_features(line),
            "text.indent": float(indent),
            "text.is_blank": float(not line.strip()),
        }
        uid = f"line:{idx}"
        units.append(
            ObservationUnit(
                unit_id=uid,
                modality="text",
                kind="text_line",
                features=feats,
                position={"line": float(idx), "order": float(idx)},
                provenance=SourceEvidenceRef(
                    source_id=source,
                    revision=revision,
                    digest=sha256_hex(line.encode("utf-8")),
                    scope="OBSERVED_RANGE",
                    locator=f"line:{idx}",
                    adapter="vl.adapter.text.v1",
                ),
                metadata={"preview": line[:120]},
            )
        )
        if idx > 0:
            edges.append(ObservationEdge(f"line:{idx - 1}", uid, "follows"))
    return StructuralObservation(
        source_ref=src_ref,
        modality="text",
        units=tuple(units),
        edges=tuple(edges),
        metadata={"line_count": len(kept), "truncated": truncated},
    )


class _InertHtmlTreeBuilder(HTMLParser):
    """Parses raw HTML as inert source evidence — zero script execution, zero remote fetches."""

    def __init__(self, max_nodes: int) -> None:
        super().__init__(convert_charrefs=True)
        # Reserve 1 unit slot for html:root so total units <= max_nodes
        self.max_elements = max(0, max_nodes - 1)
        self.elements: list[dict[str, Any]] = []
        self.edges: list[ObservationEdge] = []
        self.stack: list[str] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self.truncated = False
        root: dict[str, Any] = {
            "attrs": {},
            "depth": 0,
            "id": "html:root",
            "order": 0,
            "tag": "document",
            "text": [],
        }
        self.root = root
        self.by_id[root["id"]] = root

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.truncated or len(self.elements) >= self.max_elements:
            self.truncated = True
            return
        t = tag.lower()
        norm_attrs = {str(k).lower(): (v or "")[:256] for k, v in attrs}
        idx = len(self.elements)
        uid = f"element:{idx}"
        node: dict[str, Any] = {
            "attrs": norm_attrs,
            "depth": len(self.stack) + 1,
            "id": uid,
            "order": idx + 1,
            "tag": t,
            "text": [],
        }
        self.elements.append(node)
        self.by_id[uid] = node
        parent = self.stack[-1] if self.stack else self.root["id"]
        self.edges.append(ObservationEdge(parent, uid, "contains"))
        if t not in _VOID_HTML_TAGS:
            self.stack.append(uid)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.truncated or len(self.elements) >= self.max_elements:
            self.truncated = True
            return
        depth_before = len(self.stack)
        self.handle_starttag(tag, attrs)
        if not self.truncated and len(self.stack) > depth_before:
            self.stack.pop()

    def handle_endtag(self, tag: str) -> None:
        if self.truncated:
            return
        t = tag.lower()
        for i in range(len(self.stack) - 1, -1, -1):
            if self.by_id[self.stack[i]]["tag"] == t:
                del self.stack[i:]
                return

    def handle_data(self, data: str) -> None:
        if self.truncated:
            return
        target = self.by_id[self.stack[-1]] if self.stack else self.root
        if len(target["text"]) < 64:
            target["text"].append(data[:1024])


def _observe_html(
    data: bytes,
    *,
    source: str,
    revision: str,
    max_nodes: int = 4096,
    bytes_truncated: bool = False,
) -> StructuralObservation:
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1:
        raise PerceptionError("max_nodes must be a positive integer.")
    text = data.decode("utf-8", errors="replace")
    parser = _InertHtmlTreeBuilder(max_nodes=max_nodes)
    parser.feed(text)
    parser.close()

    truncated = bytes_truncated or parser.truncated
    src_ref = SourceEvidenceRef(
        source_id=source,
        revision=revision,
        digest=sha256_hex(data),
        scope="PARTIAL_CAPTURE" if truncated else "COMPLETE",
        locator="html:document",
        adapter="vl.adapter.html.v1",
        byte_start=0,
        byte_end=len(data),
    )
    units: list[ObservationUnit] = []
    all_nodes = [parser.root, *parser.elements]
    for node in all_nodes:
        el_text = "".join(node["text"]).strip()
        attrs: dict[str, str] = node["attrs"]
        tag = str(node["tag"])
        feats: dict[str, float] = {
            **_text_features(el_text),
            f"html.tag:{tag}": 1.0,
            "html.attr_count": float(len(attrs)),
            "html.depth": float(node["depth"]),
            "html.has_action": float("action" in attrs),
            "html.has_class": float("class" in attrs),
            "html.has_href": float("href" in attrs),
            "html.has_id": float("id" in attrs),
            "html.has_src": float("src" in attrs),
            "html.is_interactive": float(tag in _INTERACTIVE_HTML_TAGS),
            "html.is_script_inert": float(tag == "script"),
        }
        safe_meta: dict[str, Any] = {
            "attr_names": sorted(attrs.keys()),
            "tag": tag,
            "text_preview": el_text[:120],
        }
        for key in ("href", "action", "formaction", "src", "method", "name", "id", "type", "role"):
            if key in attrs:
                safe_meta[key] = attrs[key]
        if "value" in attrs and attrs.get("type", "").strip().lower() != "password":
            safe_meta["value"] = attrs["value"]
        units.append(
            ObservationUnit(
                unit_id=str(node["id"]),
                modality="html",
                kind="html_document" if node["id"] == "html:root" else "html_element",
                features=feats,
                position={"depth": float(node["depth"]), "order": float(node["order"])},
                provenance=SourceEvidenceRef(
                    source_id=source,
                    revision=revision,
                    digest=sha256_hex(f"{tag}:{el_text}:{sorted(attrs.items())}".encode()),
                    scope="OBSERVED_RANGE",
                    locator=str(node["id"]),
                    adapter="vl.adapter.html.v1",
                ),
                metadata=safe_meta,
            )
        )
    return StructuralObservation(
        source_ref=src_ref,
        modality="html",
        units=tuple(units),
        edges=tuple(parser.edges),
        metadata={
            "element_count": len(parser.elements),
            "resources_fetched": False,
            "scripts_executed": False,
            "truncated": truncated,
        },
    )


def _safe_log1p_number(val: int | float) -> float:
    if isinstance(val, int):
        a = abs(val)
        if a > 10**300:
            return float(a.bit_length()) * math.log(2.0)
        return math.log1p(float(a))
    fv = float(val)
    if not math.isfinite(fv):
        raise PerceptionError("Non-finite JSON number rejected.")
    return math.log1p(abs(fv))


def _observe_json(
    data: bytes,
    *,
    source: str,
    revision: str,
    max_nodes: int = 4096,
    bytes_truncated: bool = False,
) -> StructuralObservation:
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1:
        raise PerceptionError("max_nodes must be a positive integer.")
    if bytes_truncated:
        raise PerceptionError("JSON payload exceeds max_bytes limit; partial JSON is refused.")
    try:
        parsed = parse_strict_json(data)
    except CanonicalError as exc:
        raise PerceptionError(f"Strict JSON observation refused: {exc}") from exc

    units: list[ObservationUnit] = []
    edges: list[ObservationEdge] = []
    truncated = False

    # Iterative preorder DFS stack prevents any Python recursion limit hazard
    stack: list[tuple[Any, str, int, str | None]] = [(parsed, "$", 0, None)]
    while stack:
        val, path, depth, parent_id = stack.pop()
        if len(units) >= max_nodes:
            truncated = True
            break
        idx = len(units)
        uid = f"json:{idx}"
        if isinstance(val, dict):
            kind = "json_object"
            feats = {
                "json.depth": float(depth),
                "json.is_object": 1.0,
                "json.key_count": float(len(val)),
            }
            meta: dict[str, Any] = {"keys": sorted(str(k) for k in val.keys())[:32], "path": path}
        elif isinstance(val, list):
            kind = "json_array"
            feats = {
                "json.depth": float(depth),
                "json.is_array": 1.0,
                "json.item_count": float(len(val)),
            }
            meta = {"item_count": len(val), "path": path}
        elif isinstance(val, bool):
            kind = "json_bool"
            feats = {"json.bool_val": float(val), "json.depth": float(depth), "json.is_scalar": 1.0}
            meta = {"path": path, "value": val}
        elif isinstance(val, (int, float)):
            kind = "json_number"
            feats = {
                "json.depth": float(depth),
                "json.is_number": 1.0,
                "json.is_scalar": 1.0,
                "json.log_mag": _safe_log1p_number(val),
            }
            meta = {"path": path, "value": val if (isinstance(val, float) or abs(val) <= 10**30) else str(val)[:64]}
        elif isinstance(val, str):
            kind = "json_string"
            feats = {
                **_text_features(val),
                "json.depth": float(depth),
                "json.is_scalar": 1.0,
                "json.is_string": 1.0,
            }
            meta = {"path": path, "preview": val[:120]}
        else:
            kind = "json_null"
            feats = {"json.depth": float(depth), "json.is_null": 1.0, "json.is_scalar": 1.0}
            meta = {"path": path}

        units.append(
            ObservationUnit(
                unit_id=uid,
                modality="json",
                kind=kind,
                features=feats,
                position={"depth": float(depth), "order": float(idx)},
                provenance=SourceEvidenceRef(
                    source_id=source,
                    revision=revision,
                    digest=sha256_hex(f"{path}:{kind}".encode()),
                    scope="OBSERVED_RANGE",
                    locator=path,
                    adapter="vl.adapter.json.v1",
                ),
                metadata=meta,
            )
        )
        if parent_id is not None:
            edges.append(ObservationEdge(parent_id, uid, "contains"))
        if isinstance(val, dict):
            keys_sorted = sorted(val.keys())
            for k in reversed(keys_sorted):
                stack.append((val[k], f"{path}.{k}", depth + 1, uid))
        elif isinstance(val, list):
            for i in range(len(val) - 1, -1, -1):
                stack.append((val[i], f"{path}[{i}]", depth + 1, uid))

    src_ref = SourceEvidenceRef(
        source_id=source,
        revision=revision,
        digest=sha256_hex(data),
        scope="PARTIAL_CAPTURE" if truncated else "COMPLETE",
        locator="json:$",
        adapter="vl.adapter.json.v1",
        byte_start=0,
        byte_end=len(data),
    )
    return StructuralObservation(
        source_ref=src_ref,
        modality="json",
        units=tuple(units),
        edges=tuple(edges),
        metadata={"node_count": len(units), "truncated": truncated},
    )


def _observe_table(
    data: bytes,
    *,
    source: str,
    revision: str,
    delimiter: str | None = None,
    max_rows: int = 512,
    max_nodes: int = 4096,
    bytes_truncated: bool = False,
) -> StructuralObservation:
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1:
        raise PerceptionError("max_nodes must be a positive integer.")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise PerceptionError("max_rows must be a positive integer.")
    text = data.decode("utf-8", errors="replace")
    if delimiter is None:
        first_line = text.splitlines()[0] if text.splitlines() else ""
        delimiter = "\t" if first_line.count("\t") > first_line.count(",") else ","
    try:
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    except csv.Error as exc:
        raise PerceptionError(f"Table CSV observation refused: {exc}") from exc
    truncated = bytes_truncated or (len(rows) > max_rows)
    kept = rows[:max_rows]
    units: list[ObservationUnit] = []
    edges: list[ObservationEdge] = []
    order = 1
    rows_emitted = 0
    for r_idx, row in enumerate(kept):
        if len(units) + 1 >= max_nodes:
            truncated = True
            break
        rid = f"row:{r_idx}"
        units.append(
            ObservationUnit(
                unit_id=rid,
                modality="table",
                kind="table_header" if r_idx == 0 else "table_row",
                features={"table.cell_count": float(len(row)), "table.is_header": float(r_idx == 0)},
                position={"col": 0.0, "order": float(order), "row": float(r_idx)},
                provenance=SourceEvidenceRef(
                    source_id=source,
                    revision=revision,
                    digest=sha256_hex(delimiter.join(row).encode("utf-8")),
                    scope="OBSERVED_RANGE",
                    locator=f"table:row[{r_idx}]",
                    adapter="vl.adapter.table.v1",
                ),
                metadata={"row_index": r_idx},
            )
        )
        edges.append(ObservationEdge("table:root", rid, "contains"))
        order += 1
        rows_emitted += 1
        for c_idx, cell in enumerate(row):
            if len(units) + 1 >= max_nodes:
                truncated = True
                break
            cid = f"cell:{r_idx}:{c_idx}"
            is_num = 0.0
            num_mag = 0.0
            try:
                fv = float(cell.strip())
                if math.isfinite(fv):
                    is_num = 1.0
                    num_mag = math.log1p(abs(fv))
            except ValueError:
                pass
            feats = {
                **_text_features(cell),
                "table.cell_empty": float(not cell.strip()),
                "table.cell_is_numeric": is_num,
                "table.cell_log_mag": num_mag,
            }
            units.append(
                ObservationUnit(
                    unit_id=cid,
                    modality="table",
                    kind="table_cell",
                    features=feats,
                    position={"col": float(c_idx), "order": float(order), "row": float(r_idx)},
                    provenance=SourceEvidenceRef(
                        source_id=source,
                        revision=revision,
                        digest=sha256_hex(cell.encode("utf-8")),
                        scope="OBSERVED_RANGE",
                        locator=f"table:cell[{r_idx},{c_idx}]",
                        adapter="vl.adapter.table.v1",
                    ),
                    metadata={"col": c_idx, "preview": cell[:80], "row": r_idx},
                )
            )
            edges.append(ObservationEdge(rid, cid, "contains"))
            order += 1
        if len(units) + 1 >= max_nodes and r_idx + 1 < len(kept):
            truncated = True
            break

    src_ref = SourceEvidenceRef(
        source_id=source,
        revision=revision,
        digest=sha256_hex(data),
        scope="PARTIAL_CAPTURE" if truncated else "COMPLETE",
        locator="table:root",
        adapter="vl.adapter.table.v1",
        byte_start=0,
        byte_end=len(data),
    )
    root_unit = ObservationUnit(
        unit_id="table:root",
        modality="table",
        kind="table_root",
        features={
            "table.col_count": float(max((len(r) for r in kept), default=0)),
            "table.row_count": float(rows_emitted),
        },
        position={"col": 0.0, "order": 0.0, "row": 0.0},
        provenance=src_ref,
        metadata={"delimiter": delimiter, "headers": kept[0][:32] if kept else []},
    )
    return StructuralObservation(
        source_ref=src_ref,
        modality="table",
        units=(root_unit, *units),
        edges=tuple(edges),
        metadata={"delimiter": delimiter, "row_count": rows_emitted, "truncated": truncated},
    )


def _observe_http(
    data: bytes,
    *,
    source: str,
    revision: str,
    max_nodes: int = 4096,
    bytes_truncated: bool = False,
) -> StructuralObservation:
    """Observe a raw HTTP/1.x wire request or response at face value, recursively observing its body."""
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1:
        raise PerceptionError("max_nodes must be a positive integer.")
    sep = b"\r\n\r\n" if b"\r\n\r\n" in data else b"\n\n"
    if sep in data:
        head_raw, body_raw = data.split(sep, 1)
        body_offset = len(head_raw) + len(sep)
    else:
        head_raw, body_raw = data, b""
        body_offset = len(data)
    head_lines = head_raw.decode("iso-8859-1", errors="replace").splitlines()
    start_line = head_lines[0] if head_lines else ""
    parts = start_line.split(" ", 2)
    is_response = start_line.startswith("HTTP/")
    status_code = 0
    if is_response and len(parts) >= 2 and parts[1].isdigit():
        status_code = int(parts[1])

    headers: dict[str, str] = {}
    truncated = bytes_truncated
    units: list[ObservationUnit] = [
        ObservationUnit(
            unit_id="http:head",
            modality="http",
            kind="http_response" if is_response else "http_request",
            features={
                "http.body_bytes": float(len(body_raw)),
                "http.head_bytes": float(len(head_raw)),
                "http.header_count": float(max(0, len(head_lines) - 1)),
                "http.is_response": float(is_response),
                "http.status_code": float(status_code),
            },
            position={"depth": 0.0, "offset": 0.0, "order": 0.0},
            provenance=SourceEvidenceRef(
                source_id=source,
                revision=revision,
                digest=sha256_hex(head_raw),
                scope="OBSERVED_RANGE",
                locator=f"bytes[0:{len(head_raw)}]",
                adapter="vl.adapter.http.v1",
                byte_start=0,
                byte_end=len(head_raw),
            ),
            metadata={"start_line": start_line[:256]},
        )
    ]
    edges: list[ObservationEdge] = []
    for idx, line in enumerate(head_lines[1:], start=1):
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        kl, vs = k.strip().lower(), v.strip()
        headers[kl] = vs[:256]
        if len(units) >= max_nodes:
            truncated = True
            continue
        uid = f"http:header:{idx}"
        units.append(
            ObservationUnit(
                unit_id=uid,
                modality="http",
                kind="http_header",
                features={
                    **_text_features(vs),
                    f"http.hdr:{kl}": 1.0,
                    "http.header_len": float(len(line)),
                },
                position={"depth": 1.0, "order": float(idx)},
                provenance=SourceEvidenceRef(
                    source_id=source,
                    revision=revision,
                    digest=sha256_hex(line.encode("utf-8")),
                    scope="OBSERVED_RANGE",
                    locator=f"http:header:{kl}",
                    adapter="vl.adapter.http.v1",
                ),
                metadata={"name": kl, "value": vs[:160]},
            )
        )
        edges.append(ObservationEdge("http:head", uid, "has_header"))

    # Attach location header to http:head metadata when present (for redirect host security checks)
    if "location" in headers:
        units[0] = ObservationUnit(
            unit_id=units[0].unit_id,
            modality=units[0].modality,
            kind=units[0].kind,
            features=units[0].features,
            position=units[0].position,
            provenance=units[0].provenance,
            metadata={**dict(units[0].metadata), "location": headers["location"]},
        )

    body_modality = "none"
    if body_raw:
        remaining_nodes = max_nodes - len(units)
        if remaining_nodes <= 0:
            truncated = True
        else:
            ctype = headers.get("content-type", "").lower()
            if "json" in ctype:
                body_mod = "json"
            elif "html" in ctype:
                body_mod = "html"
            elif "csv" in ctype or "tab-separated" in ctype:
                body_mod = "table"
            elif "text/" in ctype:
                body_mod = "text"
            else:
                body_mod = "auto"
            try:
                body_obs = observe_raw_artifact(
                    body_raw,
                    source=f"{source}#body",
                    revision=revision,
                    modality=body_mod,
                    max_nodes=remaining_nodes,
                )
            except PerceptionError:
                body_obs = _observe_bytes(body_raw, source=f"{source}#body", revision=revision)
            if bool(body_obs.metadata.get("truncated")):
                truncated = True
            body_modality = body_obs.modality
            id_map: dict[str, str] = {}
            for b_unit in body_obs.units:
                if len(units) >= max_nodes:
                    truncated = True
                    break
                prefixed = f"body/{b_unit.unit_id}"
                id_map[b_unit.unit_id] = prefixed
                units.append(
                    ObservationUnit(
                        unit_id=prefixed,
                        modality=b_unit.modality,
                        kind=b_unit.kind,
                        features=b_unit.features,
                        position={
                            **b_unit.position,
                            "depth": b_unit.position.get("depth", 0.0) + 1.0,
                            "order": float(len(units)),
                        },
                        provenance=b_unit.provenance,
                        metadata=b_unit.metadata,
                    )
                )
            if body_obs.units and body_obs.units[0].unit_id in id_map:
                edges.append(ObservationEdge("http:head", id_map[body_obs.units[0].unit_id], "has_body"))
            for b_edge in body_obs.edges:
                if b_edge.source_unit_id in id_map and b_edge.target_unit_id in id_map:
                    edges.append(
                        ObservationEdge(
                            id_map[b_edge.source_unit_id],
                            id_map[b_edge.target_unit_id],
                            b_edge.relation,
                        )
                    )

    src_ref = SourceEvidenceRef(
        source_id=source,
        revision=revision,
        digest=sha256_hex(data),
        scope="PARTIAL_CAPTURE" if truncated else "COMPLETE",
        locator=f"http[0:{len(data)}]",
        adapter="vl.adapter.http.v1",
        byte_start=0,
        byte_end=len(data),
    )
    return StructuralObservation(
        source_ref=src_ref,
        modality="http",
        units=tuple(units),
        edges=tuple(edges),
        metadata={
            "body_bytes": len(body_raw),
            "body_modality": body_modality,
            "body_offset": body_offset,
            "headers": headers,
            "is_response": is_response,
            "start_line": start_line[:256],
            "status_code": status_code,
            "truncated": truncated,
        },
    )


def detect_raw_modality(data: bytes) -> str:
    """Deterministic content-based modality classification without external dependencies."""
    if not data:
        return "bytes"
    head = data[:512]
    # Check raw HTTP wire prefix
    for prefix in (
        b"HTTP/1.",
        b"HTTP/2 ",
        b"HTTP/3 ",
        b"GET ",
        b"POST ",
        b"PUT ",
        b"DELETE ",
        b"HEAD ",
        b"PATCH ",
        b"OPTIONS ",
        b"CONNECT ",
    ):
        if head.startswith(prefix) and (b"\r\n" in head or b"\n" in head):
            return "http"
    stripped = data.lstrip()
    if stripped.startswith((b"{", b"[")):
        try:
            parse_strict_json(data)
            return "json"
        except CanonicalError:
            pass
    lower_head = stripped[:256].lower()
    if (
        lower_head.startswith(b"<!doctype html")
        or lower_head.startswith(b"<html")
        or (b"<body" in lower_head)
        or (b"<div" in lower_head and b"</" in data[:4096])
        or (b"<a " in lower_head and b"href=" in data[:4096].lower())
    ):
        return "html"
    # Check UTF-8 text / delimited table vs opaque binary
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return "bytes"
    if any(ord(c) < 9 or (13 < ord(c) < 32) for c in text[:2048]):
        return "bytes"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2:
        for delim in (",", "\t"):
            c0 = lines[0].count(delim)
            if c0 >= 1 and all(ln.count(delim) == c0 for ln in lines[1:min(len(lines), 6)]):
                return "table"
    return "text"


def observe_raw_artifact(
    payload: bytes | str,
    *,
    source: str = "memory",
    revision: str = "1",
    modality: str = "auto",
    window_size: int = 512,
    max_bytes: int = 1_048_576,
    max_nodes: int = 4096,
) -> StructuralObservation:
    """Observe ANY raw internet or application artifact at face value into a source-linked graph."""
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
        raise PerceptionError("window_size must be a positive integer.")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise PerceptionError("max_bytes must be a positive integer.")
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1:
        raise PerceptionError("max_nodes must be a positive integer.")
    data = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    bytes_truncated = len(data) > max_bytes
    sliced = data[:max_bytes]
    is_auto = modality == "auto"
    chosen = detect_raw_modality(sliced) if is_auto else modality.strip().lower()
    if chosen == "bytes":
        return _observe_bytes(
            data, source=source, revision=revision, window_size=window_size, max_bytes=max_bytes
        )
    if chosen == "text":
        return _observe_text(
            sliced, source=source, revision=revision, max_lines=max_nodes, bytes_truncated=bytes_truncated
        )
    if chosen == "html":
        return _observe_html(
            sliced, source=source, revision=revision, max_nodes=max_nodes, bytes_truncated=bytes_truncated
        )
    if chosen == "json":
        return _observe_json(
            sliced, source=source, revision=revision, max_nodes=max_nodes, bytes_truncated=bytes_truncated
        )
    if chosen == "table":
        try:
            return _observe_table(
                sliced,
                source=source,
                revision=revision,
                max_rows=max_nodes,
                max_nodes=max_nodes,
                bytes_truncated=bytes_truncated,
            )
        except PerceptionError:
            if is_auto:
                return _observe_text(
                    sliced, source=source, revision=revision, max_lines=max_nodes, bytes_truncated=bytes_truncated
                )
            raise
    if chosen == "http":
        return _observe_http(
            sliced, source=source, revision=revision, max_nodes=max_nodes, bytes_truncated=bytes_truncated
        )
    raise PerceptionError(f"Unsupported observation modality {modality!r}.")


# ============================================================================
# 3. Deterministic Feature Hasher, Latent Field, Contextual Prediction, & Active Attention
# ============================================================================


class DeterministicFeatureHasher:
    """Zero-dependency O(k) deterministic signed feature projection via BLAKE2s."""

    encoder_id: str = "vl.perception.blake2s-signhash.v1"

    def project(self, features: Mapping[str, float], dimension: int) -> tuple[float, ...]:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise PerceptionError("dimension must be a positive integer.")
        vec = [0.0] * dimension
        for key, raw_val in features.items():
            val = float(raw_val)
            if not math.isfinite(val):
                raise PerceptionError(f"Non-finite feature value for {key!r}.")
            if val == 0.0:
                continue
            scaled = math.copysign(math.log1p(abs(val)), val)
            digest = hashlib.blake2s(str(key).encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[slot] += sign * scaled
        norm = math.sqrt(math.fsum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return tuple(vec)

    def encode_unit(self, unit: ObservationUnit, dimension: int) -> tuple[float, ...]:
        feats = dict(unit.features)
        feats[f"modality:{unit.modality}"] = 1.0
        feats[f"kind:{unit.kind}"] = 1.0
        for name, val in unit.position.items():
            feats[f"pos:{name}"] = val
        return self.project(feats, dimension)


@dataclass(frozen=True)
class LatentNode:
    unit_id: str
    vector: tuple[float, ...]
    neighbor_ids: tuple[str, ...]


@dataclass(frozen=True)
class LatentField:
    dimension: int
    encoder_id: str
    nodes: tuple[LatentNode, ...]


@dataclass(frozen=True)
class StructuralPrediction:
    target_id: str
    vector: tuple[float, ...] | None
    context_ids: tuple[str, ...]
    confidence: float
    uncertainty: float
    residual: float | None


@dataclass(frozen=True)
class AttentionTarget:
    unit_id: str
    rank: int
    priority: float
    uncertainty: float
    anomaly_score: float | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "anomaly_score": self.anomaly_score,
            "priority": round(self.priority, 6),
            "rank": self.rank,
            "reason": self.reason,
            "uncertainty": round(self.uncertainty, 6),
            "unit_id": self.unit_id,
        }


@dataclass(frozen=True)
class AttentionPlan:
    targets: tuple[AttentionTarget, ...]
    budget: int
    candidate_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "candidate_count": self.candidate_count,
            "targets": [t.to_dict() for t in self.targets],
        }


def build_latent_field(
    observation: StructuralObservation,
    *,
    dimension: int = 64,
    neighbor_weight: float = 0.35,
) -> LatentField:
    if not (0.0 <= neighbor_weight <= 1.0):
        raise PerceptionError("neighbor_weight must lie in [0, 1].")
    hasher = DeterministicFeatureHasher()
    raw_vecs = {u.unit_id: hasher.encode_unit(u, dimension) for u in observation.units}
    adj: dict[str, list[str]] = {u.unit_id: [] for u in observation.units}
    for e in observation.edges:
        if e.source_unit_id in adj and e.target_unit_id in adj:
            adj[e.source_unit_id].append(e.target_unit_id)
            adj[e.target_unit_id].append(e.source_unit_id)

    nodes: list[LatentNode] = []
    for u in observation.units:
        nbrs = tuple(dict.fromkeys(adj[u.unit_id]))
        base = raw_vecs[u.unit_id]
        if nbrs and neighbor_weight > 0.0:
            inv_n = 1.0 / len(nbrs)
            ctx = [
                math.fsum(raw_vecs[n][j] for n in nbrs) * inv_n
                for j in range(dimension)
            ]
            mixed = tuple(
                (1.0 - neighbor_weight) * b + neighbor_weight * c
                for b, c in zip(base, ctx)
            )
            norm = math.sqrt(math.fsum(v * v for v in mixed))
            vec = tuple(v / norm for v in mixed) if norm > 0.0 else mixed
        else:
            vec = base
        nodes.append(LatentNode(unit_id=u.unit_id, vector=vec, neighbor_ids=nbrs))
    return LatentField(dimension=dimension, encoder_id=hasher.encoder_id, nodes=tuple(nodes))


def predict_contextual_residuals(field: LatentField) -> tuple[StructuralPrediction, ...]:
    vectors = {n.unit_id: n.vector for n in field.nodes}
    preds: list[StructuralPrediction] = []
    for node in field.nodes:
        ctx_ids = node.neighbor_ids or tuple(
            other.unit_id for other in field.nodes if other.unit_id != node.unit_id
        )
        if not ctx_ids:
            preds.append(
                StructuralPrediction(
                    target_id=node.unit_id,
                    vector=None,
                    context_ids=(),
                    confidence=0.0,
                    uncertainty=1.0,
                    residual=None,
                )
            )
            continue
        inv_c = 1.0 / len(ctx_ids)
        pred_vec = tuple(
            math.fsum(vectors[cid][j] for cid in ctx_ids) * inv_c for j in range(field.dimension)
        )
        residual = math.sqrt(
            math.fsum((a - b) ** 2 for a, b in zip(node.vector, pred_vec)) / field.dimension
        )
        conf = len(ctx_ids) / (len(ctx_ids) + 2.0)
        preds.append(
            StructuralPrediction(
                target_id=node.unit_id,
                vector=pred_vec,
                context_ids=ctx_ids,
                confidence=conf,
                uncertainty=1.0 - conf,
                residual=residual,
            )
        )
    return tuple(preds)


def select_attention_targets(
    predictions: Sequence[StructuralPrediction], *, top_k: int = 5
) -> AttentionPlan:
    if top_k < 0:
        raise PerceptionError("top_k must be >= 0.")
    residuals = [p.residual for p in predictions if p.residual is not None]
    max_res = max(residuals, default=0.0)
    scored: list[tuple[float, StructuralPrediction, float]] = []
    for p in predictions:
        norm_err = (p.residual / max_res) if (p.residual is not None and max_res > 0.0) else 0.0
        prio = (0.75 * norm_err + 0.25 * p.uncertainty) if p.residual is not None else p.uncertainty
        scored.append((prio, p, norm_err))
    scored.sort(key=lambda it: (it[0], it[1].residual if it[1].residual is not None else -1.0, it[1].target_id), reverse=True)
    targets: list[AttentionTarget] = []
    for rank, (prio, p, norm_err) in enumerate(scored[:top_k], start=1):
        if p.residual is None:
            reason = "insufficient_context"
        elif norm_err >= 0.8:
            reason = "high_structural_residual"
        elif p.uncertainty >= 0.5:
            reason = "limited_context"
        else:
            reason = "relative_structural_deviation"
        targets.append(
            AttentionTarget(
                unit_id=p.target_id,
                rank=rank,
                priority=prio,
                uncertainty=p.uncertainty,
                anomaly_score=p.residual,
                reason=reason,
            )
        )
    return AttentionPlan(targets=tuple(targets), budget=top_k, candidate_count=len(predictions))


def inspect_raw_artifact(
    payload: bytes | str,
    *,
    source: str = "memory",
    modality: str = "auto",
    dimension: int = 64,
    top_k: int = 5,
) -> dict[str, Any]:
    """End-to-end raw-format Structural Vision inspection returning a JSON-serializable report."""
    obs = observe_raw_artifact(payload, source=source, modality=modality)
    field = build_latent_field(obs, dimension=dimension)
    preds = predict_contextual_residuals(field)
    plan = select_attention_targets(preds, top_k=top_k)
    residuals = [p.residual for p in preds if p.residual is not None]
    return {
        "attention": plan.to_dict(),
        "edge_count": len(obs.edges),
        "latent_dim": dimension,
        "mean_residual": round(math.fsum(residuals) / len(residuals), 6) if residuals else None,
        "metadata": dict(obs.metadata),
        "modality": obs.modality,
        "observation_digest": obs.observation_digest,
        "source_ref": obs.source_ref.to_dict(),
        "unit_count": len(obs.units),
    }


# ============================================================================
# 4. Two-Timescale Predict-Before-Fetch Online Observer (`ActiveStreamObserver`)
# ============================================================================


@dataclass(frozen=True)
class StreamLatency:
    encode_ns: int
    predict_ns: int
    adapt_ns: int
    total_ns: int


@dataclass(frozen=True)
class ActiveStreamStep:
    stream_id: str
    sequence: int
    unit_id: str
    latent: tuple[float, ...]
    prediction: tuple[float, ...] | None
    residual: float | None
    residual_scale_before: float
    surprise_ratio: float | None
    route: StreamRoute
    settled: bool
    fast_alpha: float | None
    slow_alpha: float | None
    latency: StreamLatency

    def to_dict(self) -> dict[str, Any]:
        return {
            "fast_alpha": self.fast_alpha,
            "latency": {
                "adapt_ns": self.latency.adapt_ns,
                "encode_ns": self.latency.encode_ns,
                "predict_ns": self.latency.predict_ns,
                "total_ns": self.latency.total_ns,
            },
            "residual": self.residual,
            "residual_scale_before": self.residual_scale_before,
            "route": self.route.value,
            "sequence": self.sequence,
            "settled": self.settled,
            "slow_alpha": self.slow_alpha,
            "stream_id": self.stream_id,
            "surprise_ratio": self.surprise_ratio,
            "unit_id": self.unit_id,
        }


class ActiveStreamObserver:
    r"""$O(d)$ predict-before-update observer driving active perception & thin-weight prefetch.

    Accepts EITHER raw-format `ObservationUnit`s (`observe_unit`) OR arbitrary float
    hidden-state / router vectors (`observe_vector`) from streaming neural models!
    """

    STATE_VERSION: int = 1

    def __init__(
        self,
        dimension: int = 64,
        *,
        stream_id: str = "default",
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
        settle_after: int = 4,
        min_observations: int = 5,
    ) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise PerceptionError("dimension must be a positive integer.")
        if not isinstance(stream_id, str) or not stream_id.strip():
            raise PerceptionError("stream_id must be a non-empty string.")
        for name, val in (
            ("fast_weight", fast_weight),
            ("fast_alpha", fast_alpha),
            ("slow_alpha", slow_alpha),
            ("adaptation_gain", adaptation_gain),
            ("max_fast_alpha", max_fast_alpha),
            ("max_slow_alpha", max_slow_alpha),
            ("error_alpha", error_alpha),
        ):
            if not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                raise PerceptionError(f"{name} must be finite in [0, 1].")
        if fast_alpha > max_fast_alpha or slow_alpha > max_slow_alpha:
            raise PerceptionError("Base update alphas cannot exceed their configured maxima.")
        if not math.isfinite(min_error_scale) or min_error_scale <= 0.0:
            raise PerceptionError("min_error_scale must be finite and positive.")
        if not (
            math.isfinite(settle_ratio)
            and math.isfinite(inspect_ratio)
            and math.isfinite(novelty_ratio)
            and 0.0 < settle_ratio < inspect_ratio < novelty_ratio
            and novelty_ratio > 1.0
        ):
            raise PerceptionError(
                "Ratios must satisfy 0 < settle_ratio < inspect_ratio < novelty_ratio and novelty_ratio > 1.0."
            )
        if (
            isinstance(settle_after, bool)
            or not isinstance(settle_after, int)
            or settle_after < 1
            or isinstance(min_observations, bool)
            or not isinstance(min_observations, int)
            or min_observations < 1
        ):
            raise PerceptionError("settle_after and min_observations must be positive integers.")

        self.dimension = dimension
        self.stream_id = stream_id
        self.fast_weight = float(fast_weight)
        self.fast_alpha = float(fast_alpha)
        self.slow_alpha = float(slow_alpha)
        self.adaptation_gain = float(adaptation_gain)
        self.max_fast_alpha = float(max_fast_alpha)
        self.max_slow_alpha = float(max_slow_alpha)
        self.error_alpha = float(error_alpha)
        self.min_error_scale = float(min_error_scale)
        self.inspect_ratio = float(inspect_ratio)
        self.novelty_ratio = float(novelty_ratio)
        self.settle_ratio = float(settle_ratio)
        self.settle_after = int(settle_after)
        self.min_observations = int(min_observations)

        self._hasher = DeterministicFeatureHasher()
        self._fast_state: tuple[float, ...] | None = None
        self._slow_state: tuple[float, ...] | None = None
        self._residual_scale = self.min_error_scale
        self._sequence = 0
        self._stable_steps = 0

    @property
    def observations_seen(self) -> int:
        return self._sequence

    @property
    def settled(self) -> bool:
        return self._sequence >= self.min_observations and self._stable_steps >= self.settle_after

    def _step_latent(self, unit_id: str, latent: tuple[float, ...], encode_ns: int, t0: int) -> ActiveStreamStep:
        if len(latent) != self.dimension or not all(math.isfinite(v) for v in latent):
            raise PerceptionError("Latent vector must be finite and match observer dimension.")
        t_pred = perf_counter_ns()
        if self._fast_state is None or self._slow_state is None:
            prediction = None
            residual = None
            ratio = None
            scale_before = self._residual_scale
            route = StreamRoute.WARMUP
            novelty = 0.0
        else:
            prediction = tuple(
                self.fast_weight * f + (1.0 - self.fast_weight) * s
                for f, s in zip(self._fast_state, self._slow_state)
            )
            residual = math.sqrt(
                math.fsum((a - e) ** 2 for a, e in zip(latent, prediction)) / self.dimension
            )
            scale_before = max(self._residual_scale, self.min_error_scale)
            ratio = residual / scale_before
            if ratio >= self.novelty_ratio:
                route = StreamRoute.NOVEL
            elif ratio >= self.inspect_ratio:
                route = StreamRoute.INSPECT
            else:
                route = StreamRoute.ROUTINE
            novelty = min(1.0, max(0.0, (ratio - 1.0) / (self.novelty_ratio - 1.0)))
        predict_ns = perf_counter_ns() - t_pred

        t_adapt = perf_counter_ns()
        if self._fast_state is None or self._slow_state is None:
            self._fast_state = latent
            self._slow_state = latent
            fa_used = None
            sa_used = None
        else:
            fa_used = min(self.max_fast_alpha, self.fast_alpha + self.adaptation_gain * novelty)
            sa_used = min(self.max_slow_alpha, self.slow_alpha * (1.0 + 4.0 * novelty))
            self._fast_state = tuple(
                cur + fa_used * (obs - cur) for cur, obs in zip(self._fast_state, latent)
            )
            self._slow_state = tuple(
                cur + sa_used * (obs - cur) for cur, obs in zip(self._slow_state, latent)
            )
        if residual is not None:
            var = (1.0 - self.error_alpha) * (self._residual_scale**2) + self.error_alpha * (residual**2)
            self._residual_scale = max(self.min_error_scale, math.sqrt(var))
            self._stable_steps = (
                self._stable_steps + 1 if (ratio is not None and ratio <= self.settle_ratio) else 0
            )
        else:
            self._stable_steps = 0
        self._sequence += 1
        adapt_ns = perf_counter_ns() - t_adapt
        return ActiveStreamStep(
            stream_id=self.stream_id,
            sequence=self._sequence,
            unit_id=unit_id,
            latent=latent,
            prediction=prediction,
            residual=residual,
            residual_scale_before=scale_before,
            surprise_ratio=ratio,
            route=route,
            settled=self.settled,
            fast_alpha=fa_used,
            slow_alpha=sa_used,
            latency=StreamLatency(
                encode_ns=encode_ns,
                predict_ns=predict_ns,
                adapt_ns=adapt_ns,
                total_ns=perf_counter_ns() - t0,
            ),
        )

    def observe_unit(self, unit: ObservationUnit) -> ActiveStreamStep:
        t0 = perf_counter_ns()
        latent = self._hasher.encode_unit(unit, self.dimension)
        enc_ns = perf_counter_ns() - t0
        return self._step_latent(unit.unit_id, latent, enc_ns, t0)

    def observe_vector(self, values: Sequence[float], *, unit_id: str = "vec") -> ActiveStreamStep:
        """Observe a raw numeric hidden-state or router-logit vector directly (deterministic projection if len != d)."""
        t0 = perf_counter_ns()
        n = len(values)
        if n == 0:
            raise PerceptionError("Cannot observe empty numeric vector.")
        if n == self.dimension:
            raw = [float(v) for v in values]
            if not all(math.isfinite(v) for v in raw):
                raise PerceptionError("Non-finite entry in observed numeric vector.")
            norm = math.sqrt(math.fsum(v * v for v in raw))
            latent = tuple(v / norm for v in raw) if norm > 0.0 else tuple(raw)
        else:
            # Deterministic folded sign-projection preserving O(n) cost with fixed d state
            acc = [0.0] * self.dimension
            for i, rv in enumerate(values):
                fv = float(rv)
                if not math.isfinite(fv):
                    raise PerceptionError("Non-finite entry in observed numeric vector.")
                slot = (i * 2654435761) % self.dimension
                sign = 1.0 if ((i ^ (i >> 3)) & 1) == 0 else -1.0
                acc[slot] += sign * fv
            norm = math.sqrt(math.fsum(v * v for v in acc))
            latent = tuple(v / norm for v in acc) if norm > 0.0 else tuple(acc)
        enc_ns = perf_counter_ns() - t0
        return self._step_latent(unit_id, latent, enc_ns, t0)

    def state_dict(self) -> dict[str, Any]:
        return {
            "configuration": {
                "adaptation_gain": self.adaptation_gain,
                "error_alpha": self.error_alpha,
                "fast_alpha": self.fast_alpha,
                "fast_weight": self.fast_weight,
                "inspect_ratio": self.inspect_ratio,
                "max_fast_alpha": self.max_fast_alpha,
                "max_slow_alpha": self.max_slow_alpha,
                "min_error_scale": self.min_error_scale,
                "min_observations": self.min_observations,
                "novelty_ratio": self.novelty_ratio,
                "settle_after": self.settle_after,
                "settle_ratio": self.settle_ratio,
                "slow_alpha": self.slow_alpha,
            },
            "dimension": self.dimension,
            "encoder_id": self._hasher.encoder_id,
            "fast_state": None if self._fast_state is None else list(self._fast_state),
            "residual_scale": self._residual_scale,
            "sequence": self._sequence,
            "slow_state": None if self._slow_state is None else list(self._slow_state),
            "stable_steps": self._stable_steps,
            "stream_id": self.stream_id,
            "version": self.STATE_VERSION,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise PerceptionError("state must be a mapping.")
        if state.get("version") != self.STATE_VERSION:
            raise PerceptionError("Unsupported ActiveStreamObserver state version.")
        if state.get("encoder_id") != self._hasher.encoder_id:
            raise PerceptionError("State encoder_id mismatch.")
        if state.get("stream_id") != self.stream_id or state.get("dimension") != self.dimension:
            raise PerceptionError("State stream_id or dimension mismatch.")
        cfg = state.get("configuration")
        expected_cfg = self.state_dict()["configuration"]
        if (
            not isinstance(cfg, Mapping)
            or set(cfg.keys()) != set(expected_cfg.keys())
            or any(
                isinstance(cfg[k], bool) or cfg[k] != expected_cfg[k]
                for k in expected_cfg
            )
        ):
            raise PerceptionError("State configuration mismatch.")
        seq = state.get("sequence")
        stable = state.get("stable_steps")
        if (
            isinstance(seq, bool)
            or not isinstance(seq, int)
            or seq < 0
            or isinstance(stable, bool)
            or not isinstance(stable, int)
            or stable < 0
            or stable > max(0, seq - 1)
        ):
            raise PerceptionError("Invalid observer sequence counters.")

        def _parse_vec(name: str) -> tuple[float, ...] | None:
            raw = state.get(name)
            if raw is None:
                return None
            if not isinstance(raw, (list, tuple)) or len(raw) != self.dimension:
                raise PerceptionError(f"{name} must have length {self.dimension}.")
            vec = tuple(float(v) for v in raw)
            if not all(math.isfinite(v) for v in vec):
                raise PerceptionError(f"{name} contains non-finite values.")
            return vec

        fast_s = _parse_vec("fast_state")
        slow_s = _parse_vec("slow_state")
        res_scale = float(state.get("residual_scale", -1.0))
        if not math.isfinite(res_scale) or res_scale < self.min_error_scale:
            raise PerceptionError("Invalid residual_scale in observer state.")
        if seq == 0:
            if fast_s is not None or slow_s is not None:
                raise PerceptionError("Zero-sequence state must have null traces.")
        elif fast_s is None or slow_s is None:
            raise PerceptionError("Non-empty state requires both fast_state and slow_state.")
        self._sequence = seq
        self._stable_steps = stable
        self._residual_scale = res_scale
        self._fast_state = fast_s
        self._slow_state = slow_s


# ============================================================================
# 5. Four-Identity Model Ground & CAS-Backed Causal Model-State Memory (`v2`)
# ============================================================================


@dataclass(frozen=True)
class ModelGroundContract:
    """Separates Model, File/Header, Architecture, and Parameter Identities (`Structural-Vision` M6-A)."""

    model_id: str
    revision: str
    architecture: Mapping[str, Any]
    tensor_descriptors: Mapping[str, Mapping[str, Any]]
    evidence_scope: str = "OBSERVED_RANGE"

    def __post_init__(self) -> None:
        if not self.model_id or not self.revision:
            raise PerceptionError("ModelGroundContract requires non-empty model_id and revision.")
        if self.evidence_scope not in _VALID_SCOPES:
            raise PerceptionError(f"Invalid evidence_scope {self.evidence_scope!r}.")
        object.__setattr__(self, "architecture", dict(self.architecture))
        object.__setattr__(
            self,
            "tensor_descriptors",
            {str(k): dict(v) for k, v in sorted(self.tensor_descriptors.items())},
        )

    @property
    def ground_digest(self) -> str:
        return domain_digest(
            "vl.model-ground-contract.v2",
            {
                "architecture": self.architecture,
                "evidence_scope": self.evidence_scope,
                "model_id": self.model_id,
                "revision": self.revision,
                "tensor_descriptors": self.tensor_descriptors,
            },
        )


@dataclass(frozen=True)
class ModelStateTensorRef:
    """Page-backed descriptor for one causal state tensor (GDN recurrent matrix, conv1d, MLA/KV cache)."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    byte_length: int
    content_sha256: str
    page_digests: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ModelStateRefusedError("State tensor name must be a non-empty string.")
        if type(self.dtype) is not str or self.dtype not in _DTYPE_BITS:
            raise ModelStateRefusedError(f"Unsupported state tensor dtype {self.dtype!r}.")
        dims = tuple(self.shape)
        if any(type(d) is not int or d < 0 for d in dims):
            raise ModelStateRefusedError(
                f"State tensor {self.name!r} shape must contain non-negative integers, got {dims!r}."
            )
        object.__setattr__(self, "shape", dims)
        if type(self.byte_length) is not int or self.byte_length < 0:
            raise ModelStateRefusedError("State tensor byte_length must be a non-negative integer.")
        total_bits = math.prod(dims) * _DTYPE_BITS[self.dtype]
        if total_bits % 8 != 0 or (total_bits // 8) != self.byte_length:
            raise ModelStateRefusedError(
                f"State tensor {self.name!r} dtype/shape byte length mismatch: expected {total_bits // 8}, got {self.byte_length}."
            )
        if type(self.content_sha256) is not str or _HEX64_RE.fullmatch(self.content_sha256) is None:
            raise ModelStateRefusedError(f"State tensor {self.name!r} content_sha256 must be 64-char lowercase hex.")
        digs = tuple(self.page_digests)
        exp_pages = _expected_page_count(self.byte_length)
        if len(digs) != exp_pages or any(type(d) is not str or _HEX64_RE.fullmatch(d) is None for d in digs):
            raise ModelStateRefusedError(
                f"State tensor {self.name!r} page_digests must contain {exp_pages} valid 64-char hex digests."
            )
        object.__setattr__(self, "page_digests", digs)

    @classmethod
    def from_bytes(
        cls, name: str, dtype: str, shape: tuple[int, ...], raw: bytes, page_space: PageSpace
    ) -> ModelStateTensorRef:
        if type(raw) is not bytes:
            raise ModelStateRefusedError("State tensor payload must be immutable bytes.")
        if dtype not in _DTYPE_BITS:
            raise ModelStateRefusedError(f"Unsupported state tensor dtype {dtype!r}.")
        dims = tuple(shape)
        if any(type(d) is not int or d < 0 for d in dims):
            raise ModelStateRefusedError(
                f"State tensor {name!r} shape must contain non-negative integers, got {dims!r}."
            )
        expected_bits = math.prod(dims) * _DTYPE_BITS[dtype]
        if expected_bits % 8 != 0 or len(raw) != (expected_bits // 8):
            raise ModelStateRefusedError(f"Byte length mismatch for state tensor {name!r}.")
        page_digests = _pagespace_put_blob(page_space, raw)
        return cls(
            name=name,
            dtype=dtype,
            shape=dims,
            byte_length=len(raw),
            content_sha256=sha256_hex(raw),
            page_digests=page_digests,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "byte_length": self.byte_length,
            "content_sha256": self.content_sha256,
            "dtype": self.dtype,
            "name": self.name,
            "page_digests": list(self.page_digests),
            "shape": list(self.shape),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ModelStateTensorRef:
        expected = {"byte_length", "content_sha256", "dtype", "name", "page_digests", "shape"}
        if not isinstance(payload, Mapping) or set(payload.keys()) != expected:
            raise ModelStateRefusedError("Invalid ModelStateTensorRef record fields.")
        if not isinstance(payload["shape"], list) or not isinstance(payload["page_digests"], list):
            raise ModelStateRefusedError("Invalid shape or page_digests in ModelStateTensorRef record.")
        return cls(
            name=payload["name"],
            dtype=payload["dtype"],
            shape=tuple(payload["shape"]),
            byte_length=payload["byte_length"],
            content_sha256=payload["content_sha256"],
            page_digests=tuple(payload["page_digests"]),
        )


@dataclass(frozen=True)
class ModelStateSnapshotV2:
    """Immutable parent-linked causal model-state snapshot backed by 4 KiB CAS pages."""

    model_ground_digest: str
    sequence_id: str
    state_kind: str
    position: int
    input_prefix_digest: str
    realizer_id: str
    tensors: tuple[ModelStateTensorRef, ...]
    parent_snapshot_digest: str | None
    runtime_cursor: Mapping[str, Any]

    def __post_init__(self) -> None:
        if type(self.model_ground_digest) is not str or _HEX64_RE.fullmatch(self.model_ground_digest) is None:
            raise ModelStateRefusedError("model_ground_digest must be a 64-char lowercase hex digest.")
        if type(self.input_prefix_digest) is not str or _HEX64_RE.fullmatch(self.input_prefix_digest) is None:
            raise ModelStateRefusedError("input_prefix_digest must be a 64-char lowercase hex digest.")
        if type(self.sequence_id) is not str or not self.sequence_id.strip():
            raise ModelStateRefusedError("sequence_id must be a non-empty string.")
        if type(self.realizer_id) is not str or not self.realizer_id.strip():
            raise ModelStateRefusedError("realizer_id must be a non-empty string.")
        if type(self.state_kind) is not str or self.state_kind not in _VALID_STATE_KINDS:
            raise ModelStateRefusedError(f"Unsupported state_kind {self.state_kind!r}.")
        if type(self.position) is not int or self.position < 0:
            raise ModelStateRefusedError("position must be a non-negative integer.")
        if self.position == 0 and self.parent_snapshot_digest is not None:
            raise ModelStateRefusedError("Genesis snapshot (position=0) must have parent_snapshot_digest=None.")
        if self.position > 0:
            if (
                type(self.parent_snapshot_digest) is not str
                or _HEX64_RE.fullmatch(self.parent_snapshot_digest) is None
            ):
                raise ModelStateRefusedError("Non-genesis snapshot requires 64-char hex parent_snapshot_digest.")
        names = [t.name for t in self.tensors]
        if len(names) != len(set(names)):
            raise ModelStateRefusedError("Duplicate tensor names inside ModelStateSnapshotV2.")
        object.__setattr__(self, "runtime_cursor", dict(self.runtime_cursor))

    @property
    def payload_digest(self) -> str:
        return domain_digest(
            "vl.model-state-payload.v2",
            {"tensors": [t.to_dict() for t in sorted(self.tensors, key=lambda x: x.name)]},
        )

    @property
    def snapshot_digest(self) -> str:
        return domain_digest(
            "vl.model-state-snapshot.v2",
            {
                "input_prefix_digest": self.input_prefix_digest,
                "model_ground_digest": self.model_ground_digest,
                "parent_snapshot_digest": self.parent_snapshot_digest,
                "payload_digest": self.payload_digest,
                "position": self.position,
                "realizer_id": self.realizer_id,
                "runtime_cursor": self.runtime_cursor,
                "sequence_id": self.sequence_id,
                "state_kind": self.state_kind,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_prefix_digest": self.input_prefix_digest,
            "model_ground_digest": self.model_ground_digest,
            "parent_snapshot_digest": self.parent_snapshot_digest,
            "position": self.position,
            "realizer_id": self.realizer_id,
            "runtime_cursor": dict(self.runtime_cursor),
            "schema": "vl.model-state-snapshot.v2",
            "sequence_id": self.sequence_id,
            "snapshot_digest": self.snapshot_digest,
            "state_kind": self.state_kind,
            "tensors": [t.to_dict() for t in self.tensors],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ModelStateSnapshotV2:
        expected = {
            "input_prefix_digest",
            "model_ground_digest",
            "parent_snapshot_digest",
            "position",
            "realizer_id",
            "runtime_cursor",
            "schema",
            "sequence_id",
            "snapshot_digest",
            "state_kind",
            "tensors",
        }
        if not isinstance(payload, Mapping):
            raise ModelStateRefusedError("Invalid ModelStateSnapshotV2 journal record.")
        keys = set(payload.keys())
        if keys != expected:
            raise ModelStateRefusedError("Invalid ModelStateSnapshotV2 journal record fields.")
        if payload["schema"] != "vl.model-state-snapshot.v2":
            raise ModelStateRefusedError(f"Unsupported snapshot schema {payload['schema']!r}.")
        if not isinstance(payload["tensors"], list) or not isinstance(payload["runtime_cursor"], Mapping):
            raise ModelStateRefusedError("Malformed tensors or runtime_cursor in snapshot record.")
        if type(payload["snapshot_digest"]) is not str or _HEX64_RE.fullmatch(payload["snapshot_digest"]) is None:
            raise ModelStateRefusedError("Invalid snapshot_digest in ModelStateSnapshotV2 record.")
        snap = cls(
            model_ground_digest=payload["model_ground_digest"],
            sequence_id=payload["sequence_id"],
            state_kind=payload["state_kind"],
            position=payload["position"],
            input_prefix_digest=payload["input_prefix_digest"],
            realizer_id=payload["realizer_id"],
            tensors=tuple(ModelStateTensorRef.from_dict(t) for t in payload["tensors"]),
            parent_snapshot_digest=payload["parent_snapshot_digest"],
            runtime_cursor=payload["runtime_cursor"],
        )
        if snap.snapshot_digest != payload["snapshot_digest"]:
            raise ModelStateRefusedError("ModelStateSnapshotV2 digest mismatch in journal record.")
        return snap


class RestoredModelState:
    """Bounded, CAS-verified handle over a restored `ModelStateSnapshotV2`."""

    def __init__(self, snapshot: ModelStateSnapshotV2, page_space: PageSpace) -> None:
        self.snapshot = snapshot
        self._page_space = page_space
        self.tensors: dict[str, ModelStateTensorRef] = {t.name: t for t in snapshot.tensors}

    def _fetch_verified_page(self, ref: ModelStateTensorRef, page_idx: int, page_count: int) -> bytes:
        try:
            page = self._page_space.get_page(ref.page_digests[page_idx])
        except AuthorityRefusedError as exc:
            if isinstance(exc, ModelStateRefusedError):
                raise
            raise ModelStateRefusedError(
                f"CAS page integrity failure on state tensor {ref.name!r} page {page_idx}: {exc}"
            ) from exc
        exp_len = _expected_page_len(ref.byte_length, page_idx, page_count)
        if len(page) != exp_len:
            raise ModelStateRefusedError(
                f"CAS page length mismatch on state tensor {ref.name!r} page {page_idx}: expected {exp_len}, got {len(page)}."
            )
        return page

    def verify_tensor(self, name: str) -> str:
        ref = self.tensors[name]
        page_count = _expected_page_count(ref.byte_length)
        if len(ref.page_digests) != page_count:
            raise ModelStateRefusedError(
                f"CAS page count mismatch on state tensor {name!r}: expected {page_count}, got {len(ref.page_digests)}."
            )
        hasher = hashlib.sha256()
        total_seen = 0
        for p_idx in range(page_count):
            page = self._fetch_verified_page(ref, p_idx, page_count)
            hasher.update(page)
            total_seen += len(page)
        if total_seen != ref.byte_length or hasher.hexdigest() != ref.content_sha256:
            raise ModelStateRefusedError(f"CAS page integrity failure on state tensor {name!r}.")
        return ref.content_sha256

    def verify_all(self) -> dict[str, str]:
        return {name: self.verify_tensor(name) for name in sorted(self.tensors)}

    def read_tensor_range(self, name: str, offset: int, length: int) -> bytes:
        r"""True $O(\text{length})$ bounded CAS range read: fetches ONLY the 4 KiB pages overlapping
        `[offset, offset + length)` with per-page SHA-256 verification via `PageSpace.get_page`.
        """
        if (
            type(offset) is not int
            or type(length) is not int
            or length < 0
            or length > MAX_WINDOW
            or offset < 0
        ):
            raise ModelStateRefusedError(
                f"Bounded state read must satisfy 0 <= length <= {MAX_WINDOW} and offset >= 0."
            )
        ref = self.tensors[name]
        if offset + length > ref.byte_length:
            raise ModelStateRefusedError(f"Range [{offset}, {offset + length}) exceeds tensor {name!r} length.")
        page_count = _expected_page_count(ref.byte_length)
        if len(ref.page_digests) != page_count:
            raise ModelStateRefusedError(
                f"CAS page count mismatch on state tensor {name!r}: expected {page_count}, got {len(ref.page_digests)}."
            )
        if length == 0:
            if ref.byte_length == 0:
                _ = self._fetch_verified_page(ref, 0, page_count)
            return b""
        start_page = offset // PAGE_SIZE_BYTES
        end_page = (offset + length - 1) // PAGE_SIZE_BYTES
        parts: list[bytes] = []
        for p_idx in range(start_page, end_page + 1):
            page = self._fetch_verified_page(ref, p_idx, page_count)
            page_start = p_idx * PAGE_SIZE_BYTES
            slice_lo = max(0, offset - page_start)
            slice_hi = min(len(page), offset + length - page_start)
            parts.append(page[slice_lo:slice_hi])
        out = b"".join(parts)
        if len(out) != length:
            raise ModelStateRefusedError(f"Short bounded range read on state tensor {name!r}.")
        return out

    def iter_tensor_chunks(self, name: str, *, chunk_size: int = MAX_WINDOW) -> Iterator[bytes]:
        r"""Stream state tensor page-by-page in $O(\text{chunk\_size})$ RAM with running SHA-256 verification."""
        if type(chunk_size) is not int or chunk_size < 1 or chunk_size > MAX_WINDOW:
            raise ModelStateRefusedError(f"chunk_size must lie in [1, {MAX_WINDOW}].")
        ref = self.tensors[name]
        page_count = _expected_page_count(ref.byte_length)
        if len(ref.page_digests) != page_count:
            raise ModelStateRefusedError(
                f"CAS page count mismatch on state tensor {name!r}: expected {page_count}, got {len(ref.page_digests)}."
            )

        def _stream() -> Iterator[bytes]:
            hasher = hashlib.sha256()
            buf = bytearray()
            total_seen = 0
            for p_idx in range(page_count):
                page = self._fetch_verified_page(ref, p_idx, page_count)
                hasher.update(page)
                total_seen += len(page)
                buf.extend(page)
                if p_idx < page_count - 1:
                    while len(buf) >= chunk_size:
                        yield bytes(buf[:chunk_size])
                        del buf[:chunk_size]
                else:
                    if total_seen != ref.byte_length or hasher.hexdigest() != ref.content_sha256:
                        raise ModelStateRefusedError(
                            f"CAS content_sha256 mismatch while streaming state tensor {name!r}."
                        )
                    while buf:
                        take = min(chunk_size, len(buf))
                        yield bytes(buf[:take])
                        del buf[:take]

        return _stream()


class CausalModelStateJournal:
    """Compare-and-swap lineage journal for `ModelStateSnapshotV2` backed by `PageSpace`.

    When `journal_path` is provided, every committed snapshot is durably appended to a
    hash-chained JSONL journal (`advisory_file_lock` + `fsync`), surviving process restarts
    and failing closed on any journal tampering or page corruption!
    """

    def __init__(self, page_space: PageSpace, *, journal_path: Path | str | None = None) -> None:
        self.page_space = page_space
        self.journal_path: Path | None = Path(journal_path) if journal_path is not None else None
        self._lock = threading.RLock()
        self._lock_path: Path | None = (
            self.journal_path.with_name(f".{self.journal_path.name}.lock")
            if self.journal_path is not None
            else None
        )
        self._streams: dict[tuple[str, str, str], list[ModelStateSnapshotV2]] = {}
        self._by_digest: dict[str, ModelStateSnapshotV2] = {}
        self._chain_head_digest: str = sha256_hex(b"vl.model-state-journal.genesis.v2")
        self._synced_offset: int = 0
        if self.journal_path is not None:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)
            if self.journal_path.is_file():
                self._replay_from_disk()

    def _replay_from_disk(self) -> None:
        assert self.journal_path is not None and self._lock_path is not None
        with self._lock, advisory_file_lock(self._lock_path):
            self._sync_from_disk_locked()

    def _sync_from_disk_locked(self) -> None:
        if self.journal_path is None or not self.journal_path.is_file():
            return
        size = self.journal_path.stat().st_size
        if size == self._synced_offset:
            return
        if size < self._synced_offset:
            raise ModelStateRefusedError("CausalModelStateJournal file shrank unexpectedly (possible truncation/tamper).")
        with self.journal_path.open("rb") as fh:
            fh.seek(self._synced_offset)
            raw_chunk = fh.read()
            new_offset = fh.tell()
        if raw_chunk and not raw_chunk.endswith(b"\n"):
            raise ModelStateRefusedError("Incomplete trailing line in CausalModelStateJournal.")
        staged: list[tuple[tuple[str, str, str], ModelStateSnapshotV2]] = []
        staged_heads: dict[tuple[str, str, str], ModelStateSnapshotV2] = {
            k: v[-1] for k, v in self._streams.items() if v
        }
        cur_chain_head = self._chain_head_digest
        for raw_line in raw_chunk.split(b"\n")[:-1]:
            if not raw_line or b"\r" in raw_line:
                raise ModelStateRefusedError(
                    "Invalid blank or non-LF (CR) framing in CausalModelStateJournal."
                )
            try:
                rec = parse_strict_json(raw_line)
            except CanonicalError as exc:
                raise ModelStateRefusedError(f"Corrupted CausalModelStateJournal JSON record: {exc}") from exc
            if not isinstance(rec, Mapping) or rec.get("schema") != "vl.model-state-journal-entry.v2":
                raise ModelStateRefusedError("Unsupported CausalModelStateJournal entry schema.")
            if rec.get("prev_entry_digest") != cur_chain_head:
                raise ModelStateRefusedError("CausalModelStateJournal hash chain broken.")
            snap = ModelStateSnapshotV2.from_dict(rec["snapshot"])
            expected_entry_dg = domain_digest(
                "vl.model-state-journal-entry.v2",
                {"prev_entry_digest": cur_chain_head, "snapshot_digest": snap.snapshot_digest},
            )
            if rec.get("entry_digest") != expected_entry_dg:
                raise ModelStateRefusedError("CausalModelStateJournal entry digest mismatch.")
            key = (snap.model_ground_digest, snap.sequence_id, snap.state_kind)
            prev = staged_heads.get(key)
            if prev is None:
                if snap.position != 0 or snap.parent_snapshot_digest is not None:
                    raise ModelStateRefusedError("Corrupted genesis entry in CausalModelStateJournal.")
            else:
                if snap.position != prev.position + 1 or snap.parent_snapshot_digest != prev.snapshot_digest:
                    raise ModelStateRefusedError("Corrupted lineage in CausalModelStateJournal.")
            staged.append((key, snap))
            staged_heads[key] = snap
            cur_chain_head = expected_entry_dg
        for key, snap in staged:
            self._streams.setdefault(key, []).append(snap)
            self._by_digest[snap.snapshot_digest] = snap
        self._chain_head_digest = cur_chain_head
        self._synced_offset = new_offset

    def _put_snapshot_locked(self, snapshot: ModelStateSnapshotV2, *, expected_head_digest: str | None) -> str:
        self._sync_from_disk_locked()
        key = (snapshot.model_ground_digest, snapshot.sequence_id, snapshot.state_kind)
        chain = self._streams.setdefault(key, [])
        cur_head = chain[-1].snapshot_digest if chain else None
        if expected_head_digest != cur_head:
            raise ModelStateRefusedError(
                f"CAS conflict on model-state stream {key}: expected head {expected_head_digest!r}, actual {cur_head!r}."
            )
        if not chain:
            if snapshot.position != 0 or snapshot.parent_snapshot_digest is not None:
                raise ModelStateRefusedError("First snapshot on stream must be genesis (position=0, parent=None).")
        else:
            prev = chain[-1]
            if snapshot.position != prev.position + 1 or snapshot.parent_snapshot_digest != prev.snapshot_digest:
                raise ModelStateRefusedError(
                    "Snapshot must immediately follow parent position and parent_snapshot_digest."
                )
        # Verify all referenced CAS pages exist & match digest before committing
        restored = RestoredModelState(snapshot, self.page_space)
        restored.verify_all()
        dg = snapshot.snapshot_digest
        if self.journal_path is not None:
            entry_dg = domain_digest(
                "vl.model-state-journal-entry.v2",
                {"prev_entry_digest": self._chain_head_digest, "snapshot_digest": dg},
            )
            line = canonical_bytes(
                {
                    "entry_digest": entry_dg,
                    "prev_entry_digest": self._chain_head_digest,
                    "schema": "vl.model-state-journal-entry.v2",
                    "snapshot": snapshot.to_dict(),
                }
            ) + b"\n"
            with self.journal_path.open("ab") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
                self._synced_offset = fh.tell()
            self._chain_head_digest = entry_dg
        chain.append(snapshot)
        self._by_digest[dg] = snapshot
        return dg

    def put_snapshot(
        self,
        snapshot: ModelStateSnapshotV2,
        *,
        expected_head_digest: str | None,
    ) -> str:
        with self._lock:
            if self._lock_path is not None:
                with advisory_file_lock(self._lock_path):
                    return self._put_snapshot_locked(snapshot, expected_head_digest=expected_head_digest)
            return self._put_snapshot_locked(snapshot, expected_head_digest=expected_head_digest)

    def head_digest(self, model_ground_digest: str, sequence_id: str, state_kind: str) -> str | None:
        with self._lock:
            if self._lock_path is not None:
                with advisory_file_lock(self._lock_path):
                    self._sync_from_disk_locked()
            chain = self._streams.get((model_ground_digest, sequence_id, state_kind))
            return chain[-1].snapshot_digest if chain else None

    def restore(self, snapshot_digest: str, *, verify: bool = True) -> RestoredModelState:
        with self._lock:
            if self._lock_path is not None:
                with advisory_file_lock(self._lock_path):
                    self._sync_from_disk_locked()
            snap = self._by_digest.get(snapshot_digest)
            if snap is None:
                raise ModelStateRefusedError(f"Unknown snapshot_digest {snapshot_digest!r}.")
        restored = RestoredModelState(snap, self.page_space)
        if verify:
            restored.verify_all()
        return restored


# ============================================================================
# 6. Executable Counterparts of `VLObserver` Lean Theorems (`FiberFactorization`, `ActionSufficiency`)
# ============================================================================


def check_fiber_factorization(
    states: Sequence[Any],
    observe_fn: Callable[[Any], Hashable],
    target_fn: Callable[[Any], Any],
) -> dict[str, Any]:
    r"""Executable check of `VLObserver.fiber_factorization_iff`:
    $\exists g:\, f = g \circ q \iff \forall s_1, s_2:\; q(s_1) = q(s_2) \implies f(s_1) = f(s_2)$.

    Returns either an exact factored map `g` OR an explicit minimal fiber-collision witness `(s_a, s_b)`.
    """
    fibers: dict[Hashable, tuple[Any, Any]] = {}
    factored: dict[Hashable, Any] = {}
    for st in states:
        obs = observe_fn(st)
        tgt = target_fn(st)
        if obs not in fibers:
            fibers[obs] = (st, tgt)
            factored[obs] = tgt
        else:
            prev_st, prev_tgt = fibers[obs]
            if prev_tgt != tgt:
                return {
                    "counterexample": {
                        "observation": obs,
                        "state_a": prev_st,
                        "state_b": st,
                        "target_a": prev_tgt,
                        "target_b": tgt,
                    },
                    "fiber_count": len(fibers),
                    "sufficient": False,
                }
    return {
        "counterexample": None,
        "factored_map": factored,
        "fiber_count": len(fibers),
        "sufficient": True,
    }


def check_action_sufficiency(
    states: Sequence[Any],
    observe_fn: Callable[[Any], Hashable],
    valid_actions_fn: Callable[[Any], Sequence[Hashable]],
) -> dict[str, Any]:
    r"""Executable check of `VLObserver.action_sufficiency_iff_fiber_intersection`:
    $\exists \pi: \mathcal{O} \to \mathcal{A}$ valid on all states iff every non-empty fiber
    $q^{-1}(o)$ has a non-empty intersection of valid actions.
    """
    fiber_states: dict[Hashable, list[Any]] = {}
    fiber_common: dict[Hashable, list[Hashable]] = {}
    for st in states:
        obs = observe_fn(st)
        acts = list(dict.fromkeys(valid_actions_fn(st)))
        fiber_states.setdefault(obs, []).append(st)
        if obs not in fiber_common:
            fiber_common[obs] = acts
        else:
            act_set = set(acts)
            fiber_common[obs] = [a for a in fiber_common[obs] if a in act_set]
        if not fiber_common[obs]:
            return {
                "conflicting_states": tuple(fiber_states[obs]),
                "failing_observation": obs,
                "fiber_count": len(fiber_states),
                "policy": None,
                "sufficient": False,
            }
    policy = {obs: common[0] for obs, common in fiber_common.items()}
    return {
        "conflicting_states": (),
        "failing_observation": None,
        "fiber_count": len(fiber_states),
        "policy": policy,
        "sufficient": True,
    }
