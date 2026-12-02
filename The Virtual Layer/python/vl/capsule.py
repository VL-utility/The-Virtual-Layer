r"""Universal Shareable Key State Capsule (`vl.key-state-capsule.v1` & Binary `VLKC` v1) (`vl.capsule`).

Unifies all lifted substrates of **The Virtual Layer** — algebraic laws (`lcg_mod`,
`cubic_shear_u32`, `affine_z32`, `gf2_affine`), lifted OS/RV32IM machine-code basic blocks
(`rv32_block_z32`, `rv32_block_gf2`), real-time Structural Vision stream observers
(`stream_observer`), bounded external-memory windows (`external_window`), and procedural model
operators (`procedural_operator`) — into ONE compact, content-addressed Key State Capsule.

Governing Equation of Cross-Interpreter Key-State Portability:
$$\mathcal{K} = \bigl(\text{substrate},\, \tau,\, \mathcal{I},\, \mathbf{s}_0,\, \mathcal{L},\, \mathcal{E}_{\text{anchors}},\, \mathcal{B}_{\text{local}},\, \nu_{\mathcal{K}}\bigr)$$
$$\operatorname{Navigate}_{\text{host}}(\mathcal{K}, \Delta\tau) = \bigl(\tau + \Delta\tau \cdot s_{\text{stride}},\; \mathcal{L}^{(\Delta\tau)}(\mathbf{s}_0),\; \nu_{\mathcal{K}'}\bigr), \qquad \forall \text{host} \in \{\text{Rust}, \text{Python}, \text{WASM}, \text{C/RV32}\}$$
with bit-identical canonical digest $\nu_{\mathcal{K}'}$ and binary `VLKC` SHA-256 wire digest across
native Rust (`vl-core`), pure Python, C11 (`rv32_boot`), and zero-import WebAssembly (`vl_wasm.wasm`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
from typing import Any

from vl.accel import BRIDGE
from vl.canonical import MAX_SAFE_INTEGER, domain_digest, sha256_hex
from vl.triad import EpistemicStatus

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
CAPSULE_SCHEMA: str = "vl.key-state-capsule.v1"
VLKC_MAGIC: bytes = b"VLKC"
VLKC_VERSION: int = 1
VLKC_HEADER_LEN: int = 64

VLKC_KIND_LCG_MOD: int = 1
VLKC_KIND_CUBIC_SHEAR_U32: int = 2
VLKC_KIND_AFFINE_Z32: int = 3
VLKC_KIND_GF2_AFFINE: int = 4

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_UINT_DEC_RE = re.compile(r"\A(?:0|[1-9][0-9]{0,20})\Z")
_VALID_ANCHOR_SCOPES: frozenset[str] = frozenset(
    {"COMPLETE", "PARTIAL_CAPTURE", "OBSERVED_RANGE", "VERIFIED_RANGE", "SYNTHETIC"}
)
_VALID_STREAM_MODALITIES: frozenset[str] = frozenset(
    {"bytes", "text", "json", "html", "table", "http", "rv32_code"}
)
_VALID_STREAM_ROUTES: frozenset[str] = frozenset({"WARMUP", "ROUTINE", "INSPECT", "NOVEL"})
_JUMPABLE_SUBSTRATES: frozenset[str] = frozenset(
    {
        "lcg_mod",
        "cubic_shear_u32",
        "affine_z32",
        "gf2_affine",
        "rv32_block_z32",
        "rv32_block_gf2",
    }
)
_ALL_SUBSTRATES: frozenset[str] = _JUMPABLE_SUBSTRATES | frozenset(
    {"stream_observer", "external_window", "procedural_operator"}
)
_MASK32: int = 0xFFFF_FFFF
_U64_MAX: int = (1 << 64) - 1


class CapsuleError(ValueError):
    """Raised on malformed, tampered, off-stride, or epistemically refused Key State Capsules."""


def _req_non_bool_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise CapsuleError(f"{label} must be an integer (not bool).")
    return val


def _req_safe_int(val: Any, label: str) -> int:
    iv = _req_non_bool_int(val, label)
    if abs(iv) > MAX_SAFE_INTEGER:
        raise CapsuleError(f"{label} exceeds canonical JSON safe integer range.")
    return iv


def _req_u64_dec(val: Any, label: str) -> int:
    if type(val) is not str or _UINT_DEC_RE.fullmatch(val) is None:
        raise CapsuleError(f"{label} must be a canonical non-negative decimal string.")
    iv = int(val, 10)
    if not (0 <= iv <= _U64_MAX):
        raise CapsuleError(f"{label} out of uint64 range.")
    return iv


def _req_hex64(val: Any, label: str) -> str:
    if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
        raise CapsuleError(f"{label} must be a 64-character lowercase hex SHA-256 digest.")
    return val


@dataclass(frozen=True)
class ExternalSpaceAnchor:
    """Zero-local-ownership cryptographic coordinate binding a capsule to an external byte space."""

    space_id: str
    offset: int
    length: int
    sha256: str
    scope: str = "OBSERVED_RANGE"

    def __post_init__(self) -> None:
        if type(self.space_id) is not str or not self.space_id.strip():
            raise CapsuleError("ExternalSpaceAnchor.space_id must be a non-empty string.")
        off = _req_safe_int(self.offset, "ExternalSpaceAnchor.offset")
        ln = _req_safe_int(self.length, "ExternalSpaceAnchor.length")
        if off < 0 or ln < 0:
            raise CapsuleError("ExternalSpaceAnchor offset and length must be >= 0.")
        _req_hex64(self.sha256, "ExternalSpaceAnchor.sha256")
        if self.scope not in _VALID_ANCHOR_SCOPES:
            raise CapsuleError(f"Unsupported anchor scope {self.scope!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "length": self.length,
            "offset": self.offset,
            "scope": self.scope,
            "sha256": self.sha256,
            "space_id": self.space_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExternalSpaceAnchor:
        if not isinstance(data, Mapping):
            raise CapsuleError("ExternalSpaceAnchor must be a mapping.")
        expected = {"length", "offset", "scope", "sha256", "space_id"}
        if set(data.keys()) != expected:
            raise CapsuleError("ExternalSpaceAnchor has missing or unexpected keys.")
        return cls(
            space_id=data["space_id"],
            offset=data["offset"],
            length=data["length"],
            sha256=data["sha256"],
            scope=data["scope"],
        )


@dataclass(frozen=True)
class LocalMemoryBudget:
    """Strict bounded local memory invariant: `0 <= resident_bytes <= max_local_bytes`."""

    max_local_bytes: int
    resident_bytes: int

    def __post_init__(self) -> None:
        mx = _req_safe_int(self.max_local_bytes, "LocalMemoryBudget.max_local_bytes")
        res = _req_safe_int(self.resident_bytes, "LocalMemoryBudget.resident_bytes")
        if mx < 1:
            raise CapsuleError("LocalMemoryBudget.max_local_bytes must be >= 1.")
        if res < 0 or res > mx:
            raise CapsuleError(
                f"Local memory ceiling violated: resident_bytes={res} exceeds max_local_bytes={mx}."
            )

    def to_dict(self) -> dict[str, int]:
        return {
            "max_local_bytes": self.max_local_bytes,
            "resident_bytes": self.resident_bytes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LocalMemoryBudget:
        if not isinstance(data, Mapping) or set(data.keys()) != {"max_local_bytes", "resident_bytes"}:
            raise CapsuleError("Malformed LocalMemoryBudget.")
        return cls(max_local_bytes=data["max_local_bytes"], resident_bytes=data["resident_bytes"])


def _compute_anchor_binding_bytes(
    intention_scope: str, anchors: Sequence[ExternalSpaceAnchor]
) -> bytes:
    dg = domain_digest(
        "vl.key-state-anchor-binding.v1",
        {
            "external_anchors": [a.to_dict() for a in anchors],
            "intention_scope": intention_scope,
        },
    )
    return bytes.fromhex(dg)


def _validate_substrate_state_law(
    substrate: str, epistemic_status: str, state: Mapping[str, Any], law: Mapping[str, Any]
) -> None:
    if substrate not in _ALL_SUBSTRATES:
        raise CapsuleError(f"Unsupported capsule substrate {substrate!r}.")
    if substrate in _JUMPABLE_SUBSTRATES and epistemic_status != EpistemicStatus.CERTIFIED_GROUND.value:
        raise CapsuleError(
            f"Jumpable substrate {substrate!r} requires epistemic_status='certified_ground', got {epistemic_status!r}."
        )
    if epistemic_status not in (
        EpistemicStatus.CERTIFIED_GROUND.value,
        EpistemicStatus.OBSERVED.value,
    ):
        raise CapsuleError(f"Refused epistemic_status {epistemic_status!r} on KeyStateCapsule.")

    if substrate == "lcg_mod":
        if set(state.keys()) != {"x_dec"} or set(law.keys()) != {"a_dec", "c_dec", "modulus_dec"}:
            raise CapsuleError("Malformed lcg_mod state or law keys.")
        _req_u64_dec(law["a_dec"], "law.a_dec")
        _req_u64_dec(law["c_dec"], "law.c_dec")
        m = _req_u64_dec(law["modulus_dec"], "law.modulus_dec")
        x = _req_u64_dec(state["x_dec"], "state.x_dec")
        if m < 2 or x >= m:
            raise CapsuleError("lcg_mod requires modulus >= 2 and 0 <= x < modulus.")
    elif substrate == "cubic_shear_u32":
        if set(state.keys()) != {"x"} or set(law.keys()) != {"k"}:
            raise CapsuleError("Malformed cubic_shear_u32 state or law keys.")
        x = _req_non_bool_int(state["x"], "state.x")
        k = _req_non_bool_int(law["k"], "law.k")
        if not (0 <= x <= _MASK32) or not (0 <= k <= _MASK32) or (k & 0xFFFF) != 0:
            raise CapsuleError("cubic_shear_u32 requires u32 x, k with 65536 | k.")
    elif substrate in ("affine_z32", "rv32_block_z32"):
        req_state = {"values"} if substrate == "affine_z32" else {"cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "values"}
        if set(state.keys()) != req_state or set(law.keys()) != {"dim", "matrix"}:
            raise CapsuleError(f"Malformed {substrate} state or law keys.")
        dim = _req_non_bool_int(law["dim"], "law.dim")
        if not (1 <= dim <= 5):
            raise CapsuleError("affine_z32 requires 1 <= dim <= 5.")
        vals = state["values"]
        mat = law["matrix"]
        if not isinstance(vals, list) or len(vals) != dim:
            raise CapsuleError("affine_z32 state.values length must equal dim.")
        for idx, v in enumerate(vals):
            iv = _req_non_bool_int(v, f"state.values[{idx}]")
            if not (0 <= iv <= _MASK32):
                raise CapsuleError("affine_z32 state values must be uint32.")
        if not isinstance(mat, list) or len(mat) != dim:
            raise CapsuleError("affine_z32 law.matrix must be dim x dim.")
        for r_idx, row in enumerate(mat):
            if not isinstance(row, list) or len(row) != dim:
                raise CapsuleError(f"affine_z32 matrix row {r_idx} length mismatch.")
            for c_idx, mv in enumerate(row):
                imv = _req_non_bool_int(mv, f"law.matrix[{r_idx}][{c_idx}]")
                if not (0 <= imv <= _MASK32):
                    raise CapsuleError("affine_z32 matrix entries must be uint32.")
        if substrate == "rv32_block_z32":
            if dim < 2:
                raise CapsuleError("rv32_block_z32 requires dim >= 2 (at least one register plus homogeneous 1).")
            cnt_reg = _req_non_bool_int(state["cnt_reg"], "state.cnt_reg")
            loop_pc = _req_non_bool_int(state["loop_pc"], "state.loop_pc")
            trips = _req_safe_int(state["trips_remaining"], "state.trips_remaining")
            reg_ids = state["reg_ids"]
            if not (1 <= cnt_reg <= 31) or not (0 <= loop_pc <= _MASK32) or trips < 0:
                raise CapsuleError("Invalid rv32_block_z32 metadata.")
            if not isinstance(reg_ids, list) or len(reg_ids) != dim - 1:
                raise CapsuleError("rv32_block_z32 reg_ids must have length dim - 1.")
            seen_rids: set[int] = set()
            for rid in reg_ids:
                irid = _req_non_bool_int(rid, "reg_ids[]")
                if not (1 <= irid <= 31) or irid in seen_rids:
                    raise CapsuleError("Invalid or duplicate RV32 register id.")
                seen_rids.add(irid)
            if vals[-1] != 1:
                raise CapsuleError("rv32_block_z32 homogeneous coordinate values[-1] must equal 1.")
    elif substrate in ("gf2_affine", "rv32_block_gf2"):
        req_state = {"words_dec"} if substrate == "gf2_affine" else {"cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "words_dec"}
        if set(state.keys()) != req_state or set(law.keys()) != {"a_cols_hex", "b_words_dec", "n_words"}:
            raise CapsuleError(f"Malformed {substrate} state or law keys.")
        n_words = _req_non_bool_int(law["n_words"], "law.n_words")
        if not (1 <= n_words <= 8):
            raise CapsuleError("gf2_affine requires 1 <= n_words <= 8.")
        words = state["words_dec"]
        b_words = law["b_words_dec"]
        if not isinstance(words, list) or len(words) != n_words:
            raise CapsuleError("gf2_affine state.words_dec length must equal n_words.")
        if not isinstance(b_words, list) or len(b_words) != n_words:
            raise CapsuleError("gf2_affine law.b_words_dec length must equal n_words.")
        for i, w in enumerate(words):
            _req_u64_dec(w, f"state.words_dec[{i}]")
        for i, bw in enumerate(b_words):
            _req_u64_dec(bw, f"law.b_words_dec[{i}]")
        a_hex = law["a_cols_hex"]
        exp_hex_len = 2 * 8 * 64 * n_words * n_words
        if type(a_hex) is not str or len(a_hex) != exp_hex_len:
            raise CapsuleError("gf2_affine law.a_cols_hex length mismatch.")
        try:
            bytes.fromhex(a_hex)
        except ValueError as exc:
            raise CapsuleError("gf2_affine law.a_cols_hex must be valid lowercase hex.") from exc
        if a_hex != a_hex.lower():
            raise CapsuleError("gf2_affine law.a_cols_hex must be lowercase hex.")
        if substrate == "rv32_block_gf2":
            cnt_reg = _req_non_bool_int(state["cnt_reg"], "state.cnt_reg")
            loop_pc = _req_non_bool_int(state["loop_pc"], "state.loop_pc")
            trips = _req_safe_int(state["trips_remaining"], "state.trips_remaining")
            reg_ids = state["reg_ids"]
            if not (1 <= cnt_reg <= 31) or not (0 <= loop_pc <= _MASK32) or trips < 0:
                raise CapsuleError("Invalid rv32_block_gf2 metadata.")
            if not isinstance(reg_ids, list) or not (1 <= len(reg_ids) <= 4):
                raise CapsuleError("rv32_block_gf2 reg_ids must have 1..4 entries.")
            if len(reg_ids) * 32 > 64 * n_words:
                raise CapsuleError("rv32_block_gf2 reg_ids bit-width exceeds 64 * n_words.")
            seen_rids_gf2: set[int] = set()
            for rid in reg_ids:
                irid = _req_non_bool_int(rid, "reg_ids[]")
                if not (1 <= irid <= 31) or irid in seen_rids_gf2:
                    raise CapsuleError("Invalid or duplicate RV32 register id.")
                seen_rids_gf2.add(irid)
    elif substrate == "stream_observer":
        req_s = {"byte_offset", "last_modality", "last_route", "sequence", "state_digest", "window_digest"}
        req_l = {"dimension", "inspect_count", "law_hits", "novel_count", "routine_count", "stream_id", "window_size"}
        if set(state.keys()) != req_s or set(law.keys()) != req_l:
            raise CapsuleError("Malformed stream_observer state or law keys.")
        boff = _req_safe_int(state["byte_offset"], "state.byte_offset")
        seq = _req_safe_int(state["sequence"], "state.sequence")
        if boff < 0 or seq < 0:
            raise CapsuleError("stream_observer byte_offset and sequence must be >= 0.")
        if type(state["last_modality"]) is not str or state["last_modality"] not in _VALID_STREAM_MODALITIES:
            raise CapsuleError(f"Unsupported stream_observer last_modality {state['last_modality']!r}.")
        if type(state["last_route"]) is not str or state["last_route"] not in _VALID_STREAM_ROUTES:
            raise CapsuleError(f"Unsupported stream_observer last_route {state['last_route']!r}.")
        _req_hex64(state["state_digest"], "state.state_digest")
        _req_hex64(state["window_digest"], "state.window_digest")
        if type(law["stream_id"]) is not str or not law["stream_id"].strip():
            raise CapsuleError("stream_observer law.stream_id must be a non-empty string.")
        dim = _req_safe_int(law["dimension"], "law.dimension")
        wsz = _req_safe_int(law["window_size"], "law.window_size")
        if not (1 <= dim <= 1024) or wsz < 1:
            raise CapsuleError("stream_observer requires 1 <= dimension <= 1024 and window_size >= 1.")
        ins_c = _req_safe_int(law["inspect_count"], "law.inspect_count")
        law_h = _req_safe_int(law["law_hits"], "law.law_hits")
        nov_c = _req_safe_int(law["novel_count"], "law.novel_count")
        rou_c = _req_safe_int(law["routine_count"], "law.routine_count")
        if ins_c < 0 or law_h < 0 or nov_c < 0 or rou_c < 0:
            raise CapsuleError("stream_observer counters must be >= 0.")
        if rou_c + ins_c + nov_c > seq or law_h > seq:
            raise CapsuleError("stream_observer counters cannot exceed sequence.")
    elif substrate == "external_window":
        req_s = {"length", "offset", "space_id", "window_sha256"}
        req_l = {"locator", "total_external_bytes"}
        if set(state.keys()) != req_s or set(law.keys()) != req_l:
            raise CapsuleError("Malformed external_window state or law keys.")
        if type(state["space_id"]) is not str or not state["space_id"].strip():
            raise CapsuleError("external_window state.space_id must be a non-empty string.")
        if type(law["locator"]) is not str or not law["locator"].strip():
            raise CapsuleError("external_window law.locator must be a non-empty string.")
        off = _req_safe_int(state["offset"], "state.offset")
        ln = _req_safe_int(state["length"], "state.length")
        tot = _req_safe_int(law["total_external_bytes"], "law.total_external_bytes")
        _req_hex64(state["window_sha256"], "state.window_sha256")
        if off < 0 or ln < 0 or tot < 0 or off + ln > tot:
            raise CapsuleError("external_window bounds exceed total_external_bytes.")
    elif substrate == "procedural_operator":
        req_s = {"position", "state_digest"}
        req_l = {
            "compression_ratio_den",
            "compression_ratio_num",
            "genome_digest",
            "model_id",
            "synthesis_mode",
            "tensor_count",
        }
        if set(state.keys()) != req_s or set(law.keys()) != req_l:
            raise CapsuleError("Malformed procedural_operator state or law keys.")
        pos = _req_safe_int(state["position"], "state.position")
        if pos < 0:
            raise CapsuleError("procedural_operator position must be >= 0.")
        if type(law["model_id"]) is not str or not law["model_id"].strip():
            raise CapsuleError("procedural_operator law.model_id must be a non-empty string.")
        if type(law["synthesis_mode"]) is not str or not law["synthesis_mode"].strip():
            raise CapsuleError("procedural_operator law.synthesis_mode must be a non-empty string.")
        _req_hex64(state["state_digest"], "state.state_digest")
        _req_hex64(law["genome_digest"], "law.genome_digest")
        num = _req_safe_int(law["compression_ratio_num"], "law.compression_ratio_num")
        den = _req_safe_int(law["compression_ratio_den"], "law.compression_ratio_den")
        tc = _req_safe_int(law["tensor_count"], "law.tensor_count")
        if num <= 0 or den <= 0 or tc <= 0:
            raise CapsuleError("procedural_operator compression ratio and tensor_count must be > 0.")


def _validate_observable_time(ot: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(ot, Mapping) or set(ot.keys()) != {"clock_id", "origin", "stride", "tick"}:
        raise CapsuleError("observable_time must have exact keys {clock_id, origin, stride, tick}.")
    cid = ot["clock_id"]
    if type(cid) is not str or not cid.strip():
        raise CapsuleError("observable_time.clock_id must be a non-empty string.")
    origin = _req_safe_int(ot["origin"], "observable_time.origin")
    stride = _req_safe_int(ot["stride"], "observable_time.stride")
    tick = _req_safe_int(ot["tick"], "observable_time.tick")
    if stride <= 0:
        raise CapsuleError("observable_time.stride must be >= 1.")
    if (tick - origin) % stride != 0:
        raise CapsuleError(
            f"Observable Time coordinate tick={tick} violates frame (origin={origin}, stride={stride})."
        )
    return {"clock_id": cid, "origin": origin, "stride": stride, "tick": tick}


@dataclass(frozen=True)
class KeyStateCapsule:
    """Universal content-addressed, cross-interpreter Key State Capsule (`vl.key-state-capsule.v1`)."""

    capsule_id: str
    substrate: str
    epistemic_status: str
    observable_time: Mapping[str, Any]
    intention_scope: str
    state: Mapping[str, Any]
    law: Mapping[str, Any]
    external_anchors: tuple[ExternalSpaceAnchor, ...]
    local_memory_budget: LocalMemoryBudget
    parent_capsule_digest: str | None = None
    capsule_digest: str = ""

    def __post_init__(self) -> None:
        if type(self.capsule_id) is not str or not self.capsule_id.strip():
            raise CapsuleError("capsule_id must be a non-empty string.")
        if type(self.intention_scope) is not str or not self.intention_scope.strip():
            raise CapsuleError("intention_scope must be a non-empty string.")
        ot_clean = _validate_observable_time(self.observable_time)
        if not isinstance(self.state, Mapping) or not isinstance(self.law, Mapping):
            raise CapsuleError("state and law must be JSON objects.")
        st_clean = copy.deepcopy(dict(self.state))
        law_clean = copy.deepcopy(dict(self.law))
        _validate_substrate_state_law(self.substrate, self.epistemic_status, st_clean, law_clean)
        anchors_clean = tuple(self.external_anchors)
        for anc in anchors_clean:
            if not isinstance(anc, ExternalSpaceAnchor):
                raise CapsuleError("external_anchors must contain ExternalSpaceAnchor entries.")
        if not isinstance(self.local_memory_budget, LocalMemoryBudget):
            raise CapsuleError("local_memory_budget must be a LocalMemoryBudget.")
        if self.parent_capsule_digest is not None:
            _req_hex64(self.parent_capsule_digest, "parent_capsule_digest")

        object.__setattr__(self, "observable_time", ot_clean)
        object.__setattr__(self, "state", st_clean)
        object.__setattr__(self, "law", law_clean)
        object.__setattr__(self, "external_anchors", anchors_clean)

        body = self._digest_body()
        expected_dg = domain_digest(CAPSULE_SCHEMA, body)
        if self.capsule_digest:
            if self.capsule_digest != expected_dg:
                raise CapsuleError("KeyStateCapsule capsule_digest mismatch.")
        else:
            object.__setattr__(self, "capsule_digest", expected_dg)

    def _digest_body(self) -> dict[str, Any]:
        return {
            "capsule_id": self.capsule_id,
            "epistemic_status": self.epistemic_status,
            "external_anchors": [a.to_dict() for a in self.external_anchors],
            "intention_scope": self.intention_scope,
            "law": copy.deepcopy(dict(self.law)),
            "local_memory_budget": self.local_memory_budget.to_dict(),
            "observable_time": dict(self.observable_time),
            "parent_capsule_digest": self.parent_capsule_digest,
            "schema": CAPSULE_SCHEMA,
            "state": copy.deepcopy(dict(self.state)),
            "substrate": self.substrate,
        }

    def to_dict(self) -> dict[str, Any]:
        d = self._digest_body()
        d["capsule_digest"] = self.capsule_digest
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KeyStateCapsule:
        if not isinstance(data, Mapping):
            raise CapsuleError("KeyStateCapsule JSON must be an object.")
        expected_keys = {
            "capsule_digest",
            "capsule_id",
            "epistemic_status",
            "external_anchors",
            "intention_scope",
            "law",
            "local_memory_budget",
            "observable_time",
            "parent_capsule_digest",
            "schema",
            "state",
            "substrate",
        }
        if set(data.keys()) != expected_keys:
            raise CapsuleError("KeyStateCapsule missing or unexpected top-level keys.")
        if data["schema"] != CAPSULE_SCHEMA:
            raise CapsuleError(f"Expected schema {CAPSULE_SCHEMA!r}, got {data['schema']!r}.")
        decl_dg = _req_hex64(data["capsule_digest"], "capsule_digest")
        raw_anchors = data["external_anchors"]
        if not isinstance(raw_anchors, list):
            raise CapsuleError("external_anchors must be a list.")
        anchors = tuple(ExternalSpaceAnchor.from_dict(a) for a in raw_anchors)
        budget = LocalMemoryBudget.from_dict(data["local_memory_budget"])
        return cls(
            capsule_id=data["capsule_id"],
            substrate=data["substrate"],
            epistemic_status=data["epistemic_status"],
            observable_time=data["observable_time"],
            intention_scope=data["intention_scope"],
            state=data["state"],
            law=data["law"],
            external_anchors=anchors,
            local_memory_budget=budget,
            parent_capsule_digest=data["parent_capsule_digest"],
            capsule_digest=decl_dg,
        )

    @property
    def is_binary_jumpable(self) -> bool:
        return self.substrate in _JUMPABLE_SUBSTRATES

    def to_vlkc_binary(self) -> bytes:
        """Encode jumpable algebraic/RV32 capsules into the compact `VLKC` v1 binary wire format."""
        return encode_vlkc_binary(self)

    def navigate(
        self,
        delta_steps: int,
        *,
        interpreter: str = "auto",
        wasm_path: Path | None = None,
    ) -> tuple[KeyStateCapsule, dict[str, Any]]:
        r"""Advance this capsule along Observable Time by `delta_steps` steps across the chosen interpreter
        (`"auto"`, `"rust"`, `"python"`, `"wasm"`).

        Returns `(next_capsule, navigation_report)` where `next_capsule.parent_capsule_digest == self.capsule_digest`.
        """
        delta = _req_non_bool_int(delta_steps, "delta_steps")
        if not self.is_binary_jumpable:
            raise CapsuleError(
                f"Substrate {self.substrate!r} is an observation/anchor capsule and cannot execute algebraic jumps directly."
            )
        if self.substrate in ("rv32_block_z32", "rv32_block_gf2"):
            rem_trips = int(self.state["trips_remaining"])
            if delta < 0 or delta > rem_trips:
                raise CapsuleError(
                    f"RV32 loop capsule step delta_steps={delta} exceeds valid [0, trips_remaining={rem_trips}] exit bound."
                )
        interp = interpreter.strip().lower()
        if interp not in ("auto", "rust", "python", "wasm"):
            raise CapsuleError(f"Unsupported interpreter {interpreter!r}.")

        wire_in = self.to_vlkc_binary()
        if interp == "wasm":
            wire_out, wire_sha, wasm_meta = step_vlkc_binary_wasm(
                wire_in, delta, wasm_path=wasm_path
            )
            used = "wasm-vl-wasm"
            extra = wasm_meta
        elif interp == "python":
            wire_out, wire_sha = BRIDGE.capsule_step_binary(wire_in, delta, force_python=True)
            used = "python-exact"
            extra = {}
        elif interp == "rust":
            if not BRIDGE.is_native_loaded:
                raise CapsuleError("Rust native vl-core shared library is not loaded.")
            wire_out, wire_sha = BRIDGE.capsule_step_binary(wire_in, delta, force_python=False)
            used = "rust-vl-core"
            extra = {}
        else:
            wire_out, wire_sha = BRIDGE.capsule_step_binary(wire_in, delta, force_python=False)
            used = "rust-vl-core" if BRIDGE.is_native_loaded else "python-exact"
            extra = {}

        decoded = decode_vlkc_binary(wire_out)
        next_ot = dict(self.observable_time)
        next_ot["tick"] = decoded["tick"]

        next_state = dict(self.state)
        if self.substrate == "lcg_mod":
            next_state["x_dec"] = str(decoded["x"])
        elif self.substrate == "cubic_shear_u32":
            next_state["x"] = int(decoded["x"])
        elif self.substrate in ("affine_z32", "rv32_block_z32"):
            next_state["values"] = list(decoded["values"])
            if self.substrate == "rv32_block_z32":
                rem = int(self.state["trips_remaining"])
                next_state["trips_remaining"] = max(0, rem - delta)
        elif self.substrate in ("gf2_affine", "rv32_block_gf2"):
            next_state["words_dec"] = [str(w) for w in decoded["words"]]
            if self.substrate == "rv32_block_gf2":
                rem = int(self.state["trips_remaining"])
                next_state["trips_remaining"] = max(0, rem - delta)

        next_cap = KeyStateCapsule(
            capsule_id=self.capsule_id,
            substrate=self.substrate,
            epistemic_status=self.epistemic_status,
            observable_time=next_ot,
            intention_scope=self.intention_scope,
            state=next_state,
            law=self.law,
            external_anchors=self.external_anchors,
            local_memory_budget=self.local_memory_budget,
            parent_capsule_digest=self.capsule_digest,
        )
        return next_cap, {
            "delta_steps": delta,
            "from_capsule_digest": self.capsule_digest,
            "interpreter_used": used,
            "to_capsule_digest": next_cap.capsule_digest,
            "wire_bytes": len(wire_out),
            "wire_sha256": wire_sha,
            **extra,
        }

    # --- Convenient Typed Constructors Across All Substrates ---

    @classmethod
    def from_lcg(
        cls,
        *,
        capsule_id: str,
        a: int,
        c: int,
        modulus: int,
        x0: int,
        clock_id: str = "obs.lcg",
        origin: int = 0,
        stride: int = 1,
        tick: int = 0,
        intention_scope: str = "orbit:exact",
        external_anchors: Sequence[ExternalSpaceAnchor] = (),
        max_local_bytes: int = 4096,
    ) -> KeyStateCapsule:
        a_i = _req_non_bool_int(a, "a")
        c_i = _req_non_bool_int(c, "c")
        m_i = _req_non_bool_int(modulus, "modulus")
        x_i = _req_non_bool_int(x0, "x0")
        if not (2 <= m_i <= _U64_MAX):
            raise CapsuleError("lcg_mod requires 2 <= modulus <= 2^64 - 1.")
        return cls(
            capsule_id=capsule_id,
            substrate="lcg_mod",
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            observable_time={"clock_id": clock_id, "origin": origin, "stride": stride, "tick": tick},
            intention_scope=intention_scope,
            state={"x_dec": str(x_i % m_i)},
            law={
                "a_dec": str(a_i % m_i),
                "c_dec": str(c_i % m_i),
                "modulus_dec": str(m_i),
            },
            external_anchors=tuple(external_anchors),
            local_memory_budget=LocalMemoryBudget(max_local_bytes=max_local_bytes, resident_bytes=96),
        )

    @classmethod
    def from_cubic_shear(
        cls,
        *,
        capsule_id: str,
        x0: int,
        k: int,
        clock_id: str = "obs.shear",
        origin: int = 0,
        stride: int = 1,
        tick: int = 0,
        intention_scope: str = "bijection:word32",
        external_anchors: Sequence[ExternalSpaceAnchor] = (),
        max_local_bytes: int = 4096,
    ) -> KeyStateCapsule:
        return cls(
            capsule_id=capsule_id,
            substrate="cubic_shear_u32",
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            observable_time={"clock_id": clock_id, "origin": origin, "stride": stride, "tick": tick},
            intention_scope=intention_scope,
            state={"x": int(x0) & _MASK32},
            law={"k": int(k) & _MASK32},
            external_anchors=tuple(external_anchors),
            local_memory_budget=LocalMemoryBudget(max_local_bytes=max_local_bytes, resident_bytes=72),
        )

    @classmethod
    def from_affine_z32(
        cls,
        *,
        capsule_id: str,
        values: Sequence[int],
        matrix: Sequence[Sequence[int]],
        clock_id: str = "obs.z32",
        origin: int = 0,
        stride: int = 1,
        tick: int = 0,
        intention_scope: str = "ring:z2_32",
        rv32_meta: Mapping[str, Any] | None = None,
        external_anchors: Sequence[ExternalSpaceAnchor] = (),
        max_local_bytes: int = 4096,
    ) -> KeyStateCapsule:
        dim = len(values)
        norm_vals = [int(v) & _MASK32 for v in values]
        norm_mat = [[int(v) & _MASK32 for v in row] for row in matrix]
        wire_len = 68 + 4 * dim + 4 * dim * dim
        if rv32_meta is not None:
            substrate = "rv32_block_z32"
            st: dict[str, Any] = {
                "cnt_reg": int(rv32_meta["cnt_reg"]),
                "loop_pc": int(rv32_meta["loop_pc"]),
                "reg_ids": [int(r) for r in rv32_meta["reg_ids"]],
                "trips_remaining": int(rv32_meta["trips_remaining"]),
                "values": norm_vals,
            }
        else:
            substrate = "affine_z32"
            st = {"values": norm_vals}
        return cls(
            capsule_id=capsule_id,
            substrate=substrate,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            observable_time={"clock_id": clock_id, "origin": origin, "stride": stride, "tick": tick},
            intention_scope=intention_scope,
            state=st,
            law={"dim": dim, "matrix": norm_mat},
            external_anchors=tuple(external_anchors),
            local_memory_budget=LocalMemoryBudget(
                max_local_bytes=max(max_local_bytes, wire_len), resident_bytes=wire_len
            ),
        )

    @classmethod
    def from_gf2_affine(
        cls,
        *,
        capsule_id: str,
        n_words: int,
        x_words: Sequence[int],
        b_words: Sequence[int],
        a_cols: Sequence[int],
        clock_id: str = "obs.gf2",
        origin: int = 0,
        stride: int = 1,
        tick: int = 0,
        intention_scope: str = "field:f2",
        rv32_meta: Mapping[str, Any] | None = None,
        external_anchors: Sequence[ExternalSpaceAnchor] = (),
        max_local_bytes: int = 65536,
    ) -> KeyStateCapsule:
        a_raw = b"".join(struct.pack("<Q", int(w) & _U64_MAX) for w in a_cols)
        wire_len = 68 + 16 * n_words + len(a_raw)
        if rv32_meta is not None:
            substrate = "rv32_block_gf2"
            st: dict[str, Any] = {
                "cnt_reg": int(rv32_meta["cnt_reg"]),
                "loop_pc": int(rv32_meta["loop_pc"]),
                "reg_ids": [int(r) for r in rv32_meta["reg_ids"]],
                "trips_remaining": int(rv32_meta["trips_remaining"]),
                "words_dec": [str(int(w) & _U64_MAX) for w in x_words],
            }
        else:
            substrate = "gf2_affine"
            st = {"words_dec": [str(int(w) & _U64_MAX) for w in x_words]}
        return cls(
            capsule_id=capsule_id,
            substrate=substrate,
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            observable_time={"clock_id": clock_id, "origin": origin, "stride": stride, "tick": tick},
            intention_scope=intention_scope,
            state=st,
            law={
                "a_cols_hex": a_raw.hex(),
                "b_words_dec": [str(int(w) & _U64_MAX) for w in b_words],
                "n_words": int(n_words),
            },
            external_anchors=tuple(external_anchors),
            local_memory_budget=LocalMemoryBudget(
                max_local_bytes=max(max_local_bytes, wire_len), resident_bytes=wire_len
            ),
        )

    @classmethod
    def from_external_window(
        cls,
        *,
        capsule_id: str,
        space_id: str,
        locator: str,
        offset: int,
        length: int,
        total_external_bytes: int,
        window_sha256: str,
        tick: int,
        clock_id: str = "obs.external",
        intention_scope: str = "external:read-window",
        max_local_bytes: int = 65536,
        resident_bytes: int | None = None,
        scope: str = "OBSERVED_RANGE",
        parent_capsule_digest: str | None = None,
    ) -> KeyStateCapsule:
        res_b = length if resident_bytes is None else resident_bytes
        return cls(
            capsule_id=capsule_id,
            substrate="external_window",
            epistemic_status=EpistemicStatus.OBSERVED.value,
            observable_time={"clock_id": clock_id, "origin": 0, "stride": 1, "tick": tick},
            intention_scope=intention_scope,
            state={
                "length": length,
                "offset": offset,
                "space_id": space_id,
                "window_sha256": window_sha256,
            },
            law={"locator": locator, "total_external_bytes": total_external_bytes},
            external_anchors=(
                ExternalSpaceAnchor(
                    space_id=space_id,
                    offset=offset,
                    length=length,
                    sha256=window_sha256,
                    scope=scope,
                ),
            ),
            local_memory_budget=LocalMemoryBudget(
                max_local_bytes=max_local_bytes, resident_bytes=res_b
            ),
            parent_capsule_digest=parent_capsule_digest,
        )

    @classmethod
    def from_procedural_genome(
        cls,
        *,
        capsule_id: str,
        genome_manifest: Mapping[str, Any],
        position: int = 0,
        state_digest: str | None = None,
        clock_id: str = "obs.model",
        intention_scope: str = "model:procedural-ground",
        external_anchors: Sequence[ExternalSpaceAnchor] = (),
        max_local_bytes: int = 262_144,
        parent_capsule_digest: str | None = None,
    ) -> KeyStateCapsule:
        g_dg = _req_hex64(genome_manifest["genome_digest"], "genome_digest")
        proc_bytes = _req_safe_int(genome_manifest["procedural_bytes_total"], "procedural_bytes_total")
        st_dg = state_digest if state_digest is not None else sha256_hex(f"{g_dg}:{position}".encode())
        return cls(
            capsule_id=capsule_id,
            substrate="procedural_operator",
            epistemic_status=EpistemicStatus.CERTIFIED_GROUND.value,
            observable_time={"clock_id": clock_id, "origin": 0, "stride": 1, "tick": position},
            intention_scope=intention_scope,
            state={"position": position, "state_digest": st_dg},
            law={
                "compression_ratio_den": int(genome_manifest["compression_ratio_den"]),
                "compression_ratio_num": int(genome_manifest["compression_ratio_num"]),
                "genome_digest": g_dg,
                "model_id": str(genome_manifest["model_id"]),
                "synthesis_mode": str(genome_manifest["synthesis_mode"]),
                "tensor_count": len(genome_manifest["tensors"]),
            },
            external_anchors=tuple(external_anchors),
            local_memory_budget=LocalMemoryBudget(
                max_local_bytes=max(max_local_bytes, proc_bytes),
                resident_bytes=proc_bytes,
            ),
            parent_capsule_digest=parent_capsule_digest,
        )


def encode_vlkc_binary(capsule: KeyStateCapsule) -> bytes:
    """Encode a jumpable `KeyStateCapsule` into compact little-endian `VLKC` v1 bytes."""
    if not capsule.is_binary_jumpable:
        raise CapsuleError(f"Substrate {capsule.substrate!r} does not have a binary VLKC representation.")
    ot = capsule.observable_time
    anchor32 = _compute_anchor_binding_bytes(capsule.intention_scope, capsule.external_anchors)
    flags = 1 if capsule.substrate.startswith("rv32_") else 0

    if capsule.substrate == "lcg_mod":
        kind = VLKC_KIND_LCG_MOD
        body = struct.pack(
            "<QQQQ",
            int(capsule.law["a_dec"], 10),
            int(capsule.law["c_dec"], 10),
            int(capsule.law["modulus_dec"], 10),
            int(capsule.state["x_dec"], 10),
        )
    elif capsule.substrate == "cubic_shear_u32":
        kind = VLKC_KIND_CUBIC_SHEAR_U32
        body = struct.pack("<II", int(capsule.state["x"]), int(capsule.law["k"]))
    elif capsule.substrate in ("affine_z32", "rv32_block_z32"):
        kind = VLKC_KIND_AFFINE_Z32
        dim = int(capsule.law["dim"])
        vals = [int(v) & _MASK32 for v in capsule.state["values"]]
        flat_mat = [int(v) & _MASK32 for row in capsule.law["matrix"] for v in row]
        body = (
            struct.pack("<BBBB", dim, 0, 0, 0)
            + struct.pack(f"<{dim}I", *vals)
            + struct.pack(f"<{dim * dim}I", *flat_mat)
        )
    elif capsule.substrate in ("gf2_affine", "rv32_block_gf2"):
        kind = VLKC_KIND_GF2_AFFINE
        n_words = int(capsule.law["n_words"])
        x_w = [int(w, 10) for w in capsule.state["words_dec"]]
        b_w = [int(w, 10) for w in capsule.law["b_words_dec"]]
        a_bytes = bytes.fromhex(str(capsule.law["a_cols_hex"]))
        body = (
            struct.pack("<BBBB", n_words, 0, 0, 0)
            + struct.pack(f"<{n_words}Q", *x_w)
            + struct.pack(f"<{n_words}Q", *b_w)
            + a_bytes
        )
    else:
        raise CapsuleError(f"Unsupported binary capsule substrate {capsule.substrate!r}.")

    header = struct.pack(
        "<4sBBHqQq32s",
        VLKC_MAGIC,
        VLKC_VERSION,
        kind,
        flags,
        int(ot["origin"]),
        int(ot["stride"]),
        int(ot["tick"]),
        anchor32,
    )
    return header + body


def decode_vlkc_binary(raw: bytes | bytearray) -> dict[str, Any]:
    """Decode and strictly validate a binary `VLKC` v1 wire capsule."""
    buf = bytes(raw)
    if len(buf) < VLKC_HEADER_LEN:
        raise CapsuleError("VLKC binary payload shorter than 64-byte header.")
    magic, version, kind, flags, origin, stride, tick, anchor32 = struct.unpack_from(
        "<4sBBHqQq32s", buf, 0
    )
    if magic != VLKC_MAGIC or version != VLKC_VERSION:
        raise CapsuleError("Invalid VLKC magic or version.")
    if (flags & ~1) != 0:
        raise CapsuleError(f"Invalid VLKC flags {flags}.")
    if (flags & 1) != 0 and kind not in (VLKC_KIND_AFFINE_Z32, VLKC_KIND_GF2_AFFINE):
        raise CapsuleError("VLKC flags bit 0 (RV32 block) is only valid on kinds 3 and 4.")
    if stride == 0 or (tick - origin) % stride != 0:
        raise CapsuleError("VLKC Observable Time header violates (origin, stride) frame.")

    base: dict[str, Any] = {
        "anchor_sha256": anchor32.hex(),
        "flags": flags,
        "kind": kind,
        "origin": origin,
        "stride": stride,
        "tick": tick,
        "version": version,
        "wire_sha256": hashlib.sha256(buf).hexdigest(),
    }
    if kind == VLKC_KIND_LCG_MOD:
        if len(buf) != 96:
            raise CapsuleError("VLKC lcg_mod must be 96 bytes.")
        a, c, modulus, x = struct.unpack_from("<QQQQ", buf, 64)
        if modulus < 2 or x >= modulus:
            raise CapsuleError("Invalid VLKC lcg_mod parameters.")
        base.update({"a": a, "c": c, "modulus": modulus, "substrate": "lcg_mod", "x": x})
    elif kind == VLKC_KIND_CUBIC_SHEAR_U32:
        if len(buf) != 72:
            raise CapsuleError("VLKC cubic_shear_u32 must be 72 bytes.")
        x, k = struct.unpack_from("<II", buf, 64)
        if (k & 0xFFFF) != 0:
            raise CapsuleError("Invalid VLKC cubic_shear_u32 k (must be divisible by 65536).")
        base.update({"k": k, "substrate": "cubic_shear_u32", "x": x})
    elif kind == VLKC_KIND_AFFINE_Z32:
        if len(buf) < 68:
            raise CapsuleError("Truncated VLKC affine_z32 payload.")
        dim = buf[64]
        if not (1 <= dim <= 5) or buf[65:68] != b"\x00\x00\x00":
            raise CapsuleError("Invalid VLKC affine_z32 dimension/padding.")
        exp_len = 68 + 4 * dim + 4 * dim * dim
        if len(buf) != exp_len:
            raise CapsuleError("VLKC affine_z32 length mismatch.")
        vals = list(struct.unpack_from(f"<{dim}I", buf, 68))
        flat_m = struct.unpack_from(f"<{dim * dim}I", buf, 68 + 4 * dim)
        mat = [list(flat_m[i * dim : (i + 1) * dim]) for i in range(dim)]
        base.update(
            {
                "dim": dim,
                "matrix": mat,
                "substrate": "rv32_block_z32" if (flags & 1) else "affine_z32",
                "values": vals,
            }
        )
    elif kind == VLKC_KIND_GF2_AFFINE:
        if len(buf) < 68:
            raise CapsuleError("Truncated VLKC gf2_affine payload.")
        n_words = buf[64]
        if not (1 <= n_words <= 8) or buf[65:68] != b"\x00\x00\x00":
            raise CapsuleError("Invalid VLKC gf2_affine n_words/padding.")
        mat_u64s = 64 * n_words * n_words
        exp_len = 68 + 16 * n_words + 8 * mat_u64s
        if len(buf) != exp_len:
            raise CapsuleError("VLKC gf2_affine length mismatch.")
        x_w = list(struct.unpack_from(f"<{n_words}Q", buf, 68))
        b_w = list(struct.unpack_from(f"<{n_words}Q", buf, 68 + 8 * n_words))
        a_hex = buf[68 + 16 * n_words :].hex()
        base.update(
            {
                "a_cols_hex": a_hex,
                "b_words": b_w,
                "n_words": n_words,
                "substrate": "rv32_block_gf2" if (flags & 1) else "gf2_affine",
                "words": x_w,
            }
        )
    else:
        raise CapsuleError(f"Unsupported VLKC kind {kind}.")
    return base


def step_vlkc_binary_wasm(
    capsule_bytes: bytes | bytearray,
    delta_steps: int,
    *,
    wasm_path: Path | None = None,
) -> tuple[bytes, str, dict[str, Any]]:
    """Execute `vl_wasm_capsule_step` inside Node's WebAssembly engine verifying `imports === 0`."""
    delta = _req_non_bool_int(delta_steps, "delta_steps")
    if not (-(1 << 63) <= delta < (1 << 63)):
        raise CapsuleError("delta_steps overflows signed 64-bit integer for WASM.")
    raw = bytes(capsule_bytes)
    if not (VLKC_HEADER_LEN <= len(raw) <= 65536):
        raise CapsuleError("VLKC binary payload exceeds WASM 64 KiB scratch buffer.")
    wp = (
        wasm_path
        if wasm_path is not None
        else (WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm")
    )
    if not wp.is_file():
        raise CapsuleError(f"Import-free vl_wasm.wasm not found at {wp}.")

    js = (
        "const fs=require('fs');"
        f"const wasmBytes=fs.readFileSync({json.dumps(str(wp))});"
        "const mod=new WebAssembly.Module(wasmBytes);"
        "const imps=WebAssembly.Module.imports(mod);"
        "if(imps.length!==0) throw new Error('WASM imports must be 0, got '+imps.length);"
        "const inst=new WebAssembly.Instance(mod,{});"
        "const exp=inst.exports;"
        "const mem=new Uint8Array(exp.memory.buffer);"
        "const rawIn=Buffer.from(fs.readFileSync(0,'utf8').trim(),'hex');"
        "const inPtr=exp.vl_wasm_scratch_in_ptr();"
        "const capOutPtr=exp.vl_wasm_capsule_out_ptr();"
        "const dgOutPtr=exp.vl_wasm_scratch_out_ptr();"
        "mem.set(rawIn,inPtr);"
        f"const rc=exp.vl_wasm_capsule_step(rawIn.length,{delta}n);"
        "if(rc<=0) throw new Error('vl_wasm_capsule_step refused with rc='+rc);"
        "const outHex=Buffer.from(mem.subarray(capOutPtr,capOutPtr+rc)).toString('hex');"
        "const dgHex=Buffer.from(mem.subarray(dgOutPtr,dgOutPtr+32)).toString('hex');"
        "console.log(JSON.stringify({imports:0,wasm_bytes:wasmBytes.length,out_hex:outHex,wire_sha256:dgHex}));"
    )
    proc = subprocess.run(
        ["node", "-e", js],
        input=raw.hex(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        raise CapsuleError(f"WASM vl_wasm_capsule_step failed: {proc.stderr.strip() or proc.stdout.strip()}")
    parsed = json.loads(proc.stdout)
    out_bytes = bytes.fromhex(parsed["out_hex"])
    wire_sha = str(parsed["wire_sha256"])
    if hashlib.sha256(out_bytes).hexdigest() != wire_sha:
        raise CapsuleError("WASM wire SHA-256 mismatch against host SHA-256.")
    return out_bytes, wire_sha, {
        "wasm_bytes": int(parsed["wasm_bytes"]),
        "wasm_imports": int(parsed["imports"]),
    }


def verify_key_state_capsule(bundle: Mapping[str, Any]) -> KeyStateCapsule:
    """Validate and reconstruct a `KeyStateCapsule` from a canonical JSON dict."""
    return KeyStateCapsule.from_dict(bundle)


def verify_cross_interpreter_parity(
    capsule: KeyStateCapsule,
    delta_steps: int,
    *,
    include_wasm: bool = True,
    wasm_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the exact same `KeyStateCapsule` jump across Python, native Rust (`vl-core`),
    and zero-import `vl_wasm.wasm`, asserting bit-identical capsule digests and wire SHA-256!
    """
    py_cap, py_rep = capsule.navigate(delta_steps, interpreter="python")
    results: dict[str, dict[str, Any]] = {
        "python": {
            "capsule_digest": py_cap.capsule_digest,
            "wire_sha256": py_rep["wire_sha256"],
        }
    }
    if BRIDGE.is_native_loaded:
        rs_cap, rs_rep = capsule.navigate(delta_steps, interpreter="rust")
        if rs_cap.capsule_digest != py_cap.capsule_digest or rs_rep["wire_sha256"] != py_rep["wire_sha256"]:
            raise CapsuleError("Rust vs Python KeyStateCapsule parity mismatch!")
        results["rust"] = {
            "capsule_digest": rs_cap.capsule_digest,
            "wire_sha256": rs_rep["wire_sha256"],
        }
    if include_wasm:
        ws_cap, ws_rep = capsule.navigate(delta_steps, interpreter="wasm", wasm_path=wasm_path)
        if ws_cap.capsule_digest != py_cap.capsule_digest or ws_rep["wire_sha256"] != py_rep["wire_sha256"]:
            raise CapsuleError("WASM vs Python KeyStateCapsule parity mismatch!")
        results["wasm"] = {
            "capsule_digest": ws_cap.capsule_digest,
            "wasm_imports": ws_rep["wasm_imports"],
            "wire_sha256": ws_rep["wire_sha256"],
        }
    return {
        "bit_identical": True,
        "capsule_digest": py_cap.capsule_digest,
        "delta_steps": delta_steps,
        "interpreters_verified": sorted(results.keys()),
        "next_capsule": py_cap.to_dict(),
        "per_interpreter": results,
        "wire_sha256": py_rep["wire_sha256"],
    }
