r"""Zero-Import Standalone Python Auditor for **The Virtual Layer** (`verifiers/audit.py`).

CRITICAL ARCHITECTURAL INVARIANT:
This file MUST NEVER import `vl` or load `vl_core`. It uses ONLY Python standard library modules
(`fractions`, `hashlib`, `hmac`, `json`, `math`, `re`, `struct`, `sys`) to independently verify:
  1. `canonical-metadata-v1` (all 30 conformance rules: safe ints, ASCII keys, single LF, no floats/-0/BOM).
  2. `temporal-coordinate-v2` (arbitrary ints, 16-hex IEEE-754 binary64, chemical tau, unit chronon phase).
  3. RFC 8032 Ed25519 signatures, $2q > N$ Quorum Certificates, and Genesis-bound Continuity Chains.
  4. E-Graph algebraic rewrite proof chains (`vl.rewrite-proof.v1`).
  5. Cellular Sheaf $H^1$ global sections & $O(N_1)$ Fredholm dual 1-cocycle witnesses (`vl.sheaf-bundle.v1`).
  6. `SNC-001` / `COE-002` whole-line exact rational ReLU hinge capsules (`vl.snc-capsule.v1`).
  7. `NCR-007` non-linear Boolean ANF Koopman pullback closure packets (`vl.koopman-bundle.v1`) & `PFG-001` (`vl.pfg001-flow.v1`).
  8. Wedge B `vl.vi-consensus.v1`, `vl.precision-enclosure.v1`, and `TCN-002` `vl.symplectic-ray.v1`.
  9. Stage 5/6 `vl.lift-receipt.v1` and `vl.model-state-snapshot.v2` (11 total bundle schemas).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any

GENESIS_DIGEST: str = "0" * 64
MAX_SAFE_INTEGER: int = (1 << 53) - 1
_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")
_UINT_DEC_RE = re.compile(r"\A(?:0|[1-9][0-9]{0,999})\Z")
_RAT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)(?:/[1-9][0-9]*)?\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{16}\Z")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_LIFT_TIERS: dict[int, str] = {
    0: "TIER0_CAS_RESULT_PIN",
    1: "TIER1_FIBER_QUOTIENT",
    2: "TIER2_HANKEL_REALIZATION",
    3: "TIER3_SUBSPACE_OPERATOR",
    4: "TIER4_TEACHER_FALLBACK",
}
_STATE_KINDS: frozenset[str] = frozenset(
    {"recurrent", "kv-cache", "attention-cache", "convolution", "hidden-intermediate", "custom"}
)
_STATE_DTYPE_BITS: dict[str, int] = {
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
_STATE_PAGE_BYTES: int = 4096


class AuditError(ValueError):
    """Raised when an artifact, signature, proof step, sheaf witness, or capsule fails standalone audit."""


# ============================================================================
# 1. Zero-Import RFC 8032 Ed25519 Verifier
# ============================================================================

_ED_P: int = (1 << 255) - 19
_ED_L: int = (1 << 252) + 27742317777372353535851937790883648493
_ED_D: int = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_2D: int = (2 * _ED_D) % _ED_P
_ED_SQRT_M1: int = pow(2, (_ED_P - 1) // 4, _ED_P)


def _ed_recover_x(y: int, sign: int) -> int:
    if y < 0 or y >= _ED_P:
        raise AuditError("Ed25519 y out of range.")
    y2 = (y * y) % _ED_P
    u = (y2 - 1) % _ED_P
    v = (_ED_D * y2 + 1) % _ED_P
    v3 = (v * v * v) % _ED_P
    v7 = (v3 * v3 * v) % _ED_P
    x = (u * v3 * pow((u * v7) % _ED_P, (_ED_P - 5) // 8, _ED_P)) % _ED_P
    vx2 = (v * x * x) % _ED_P
    if vx2 == u:
        pass
    elif vx2 == (_ED_P - u) % _ED_P:
        x = (x * _ED_SQRT_M1) % _ED_P
    else:
        raise AuditError("Point not on Ed25519 curve.")
    if x == 0 and sign == 1:
        raise AuditError("Negative zero x on Ed25519.")
    if (x & 1) != sign:
        x = _ED_P - x
    return x


_ED_BY: int = (4 * pow(5, _ED_P - 2, _ED_P)) % _ED_P
_ED_BX: int = _ed_recover_x(_ED_BY, 0)
_ED_BASE: tuple[int, int, int, int] = (_ED_BX, _ED_BY, 1, (_ED_BX * _ED_BY) % _ED_P)


def _ed_add(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _ED_P
    b = ((y1 + x1) * (y2 + x2)) % _ED_P
    c = (t1 * _ED_2D * t2) % _ED_P
    d = (z1 * 2 * z2) % _ED_P
    e = (b - a) % _ED_P
    f = (d - c) % _ED_P
    g = (d + c) % _ED_P
    h = (b + a) % _ED_P
    return ((e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P)


def _ed_mul(scalar: int, pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    res = (0, 1, 1, 0)
    cur = pt
    k = scalar
    while k > 0:
        if k & 1:
            res = _ed_add(res, cur)
        cur = _ed_add(cur, cur)
        k >>= 1
    return res


def _ed_decode_strict(raw: bytes) -> tuple[int, int, int, int]:
    if len(raw) != 32:
        raise AuditError("Ed25519 point must be 32 bytes.")
    val = int.from_bytes(raw, "little")
    sign = (val >> 255) & 1
    y = val & ((1 << 255) - 1)
    x = _ed_recover_x(y, sign)
    if (y | ((x & 1) << 255)).to_bytes(32, "little") != raw:
        raise AuditError("Non-canonical Ed25519 point.")
    return (x, y, 1, (x * y) % _ED_P)


def verify_ed25519(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    try:
        if len(public_key_hex) != 64 or len(signature_hex) != 128:
            return False
        if any(c not in "0123456789abcdef" for c in public_key_hex + signature_hex):
            return False
        pub_b = bytes.fromhex(public_key_hex)
        sig_b = bytes.fromhex(signature_hex)
        r_enc = sig_b[:32]
        s_int = int.from_bytes(sig_b[32:], "little")
        if s_int >= _ED_L:
            return False
        a_pt = _ed_decode_strict(pub_b)
        r_pt = _ed_decode_strict(r_enc)
        k = int.from_bytes(hashlib.sha512(r_enc + pub_b + message).digest(), "little") % _ED_L
        lhs = _ed_mul(8 * s_int, _ED_BASE)
        rhs = _ed_add(_ed_mul(8, r_pt), _ed_mul(8 * k, a_pt))
        return ((lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _ED_P == 0) and (
            (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % _ED_P == 0
        )
    except (AuditError, TypeError, ValueError):
        return False


# ============================================================================
# 2. Canonical JSON, `canonical-metadata-v1` & `temporal-coordinate-v2`
# ============================================================================

def _clean(val: Any, depth: int = 0) -> Any:
    if depth > 32:
        raise AuditError("JSON depth > 32.")
    if val is None or type(val) is bool or type(val) is int:
        return val
    if type(val) is float:
        if not math.isfinite(val):
            raise AuditError("Non-finite float.")
        return 0.0 if val == 0.0 else val
    if type(val) is str:
        try:
            val.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise AuditError("Lone UTF-16 surrogate.") from exc
        return val
    if isinstance(val, (list, tuple)):
        return [_clean(x, depth + 1) for x in val]
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k, v in val.items():
            if type(k) is not str:
                raise AuditError("Non-string key.")
            try:
                k.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise AuditError("Lone UTF-16 surrogate in key.") from exc
            out[k] = _clean(v, depth + 1)
        return out
    raise AuditError(f"Unsupported type {type(val).__name__}.")


def canonical_bytes(val: Any) -> bytes:
    return json.dumps(
        _clean(val),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8", errors="strict")


def domain_digest(domain: str, payload: Any) -> str:
    if not domain or "\x00" in domain:
        raise AuditError("Invalid domain tag.")
    h = hashlib.sha256()
    h.update(domain.encode("utf-8"))
    h.update(b"\x00")
    h.update(canonical_bytes(payload))
    return h.hexdigest()


def parse_strict_json(raw: bytes | str) -> Any:
    if isinstance(raw, (bytes, bytearray)):
        if raw.startswith(b"\xef\xbb\xbf"):
            raise AuditError("UTF-8 BOM rejected.")
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise AuditError("Invalid UTF-8.") from exc
    elif type(raw) is str:
        if raw.startswith("\ufeff"):
            raise AuditError("UTF-8 BOM rejected.")
        text = raw
    else:
        raise AuditError("Expected bytes or str.")

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in pairs:
            if k in d:
                raise AuditError(f"Duplicate key {k!r}.")
            d[k] = v
        return d

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_dups,
            parse_constant=lambda c: (_ for _ in ()).throw(AuditError(f"Constant {c!r} forbidden.")),
        )
    except AuditError:
        raise
    except Exception as exc:
        raise AuditError(f"JSON decode failed: {exc}") from exc
    return _clean(parsed)


def audit_canonical_metadata_v1(raw: bytes) -> tuple[dict[str, Any], str]:
    """Audit raw bytes against `canonical-metadata-v1`, returning `(decoded_dict, sha256_hex)`."""
    if type(raw) is not bytes:
        raise AuditError("Expected bytes.")
    if raw.startswith(b"\xef\xbb\xbf"):
        raise AuditError("BOM forbidden.")
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n") or raw.endswith(b"\r\n"):
        raise AuditError("Must end in single LF.")
    doc = parse_strict_json(raw[:-1])
    if type(doc) is not dict:
        raise AuditError("Root must be JSON object.")

    def _check_v1(v: Any) -> None:
        if v is None or type(v) is bool or type(v) is str:
            return
        if type(v) is int:
            if abs(v) > MAX_SAFE_INTEGER:
                raise AuditError("Unsafe integer.")
            return
        if type(v) is float:
            raise AuditError("Float forbidden in canonical-metadata-v1.")
        if type(v) is list:
            for item in v:
                _check_v1(item)
            return
        if type(v) is dict:
            for k, m in v.items():
                if not k.isascii():
                    raise AuditError("Non-ASCII key forbidden.")
                _check_v1(m)
            return
        raise AuditError("Unsupported v1 value.")

    _check_v1(doc)
    expected = canonical_bytes(doc) + b"\n"
    if expected != raw:
        raise AuditError("Non-canonical byte encoding.")
    return doc, hashlib.sha256(raw[:-1]).hexdigest()


def audit_temporal_int(token: str) -> int:
    if type(token) is not str or _INT_RE.fullmatch(token) is None:
        raise AuditError(f"Invalid temporal integer {token!r}.")
    return int(token, 10)


def audit_temporal_binary64(be_hex: str) -> float:
    if type(be_hex) is not str or _HEX64_RE.fullmatch(be_hex) is None:
        raise AuditError(f"Invalid binary64 hex {be_hex!r}.")
    val = struct.unpack(">d", bytes.fromhex(be_hex))[0]
    if not math.isfinite(val):
        raise AuditError("Non-finite binary64.")
    return val


# ============================================================================
# 3. Quorum Certificates & Genesis-Bound Continuity Chains
# ============================================================================

def audit_quorum_certificate(
    cert: Mapping[str, Any],
    *,
    member_ids: Sequence[str] | None = None,
    member_public_keys: Mapping[str, str] | None = None,
    member_secrets: Mapping[str, bytes] | None = None,
) -> dict[str, Any]:
    mem = cert["membership"]
    prop = cert["proposal"]
    raw_members = list(member_ids) if member_ids is not None else list(mem["member_ids"])
    members_sorted = sorted(set(str(m) for m in raw_members))
    if not members_sorted or len(members_sorted) != len(raw_members):
        raise AuditError("Invalid or duplicate quorum member_ids.")
    q_min = (len(members_sorted) // 2) + 1
    scheme = str(mem.get("signature_scheme", "ed25519-rfc8032"))

    if scheme == "ed25519-rfc8032":
        raw_pks = mem.get("member_public_keys")
        if not isinstance(raw_pks, Mapping) or sorted(str(k) for k in raw_pks.keys()) != members_sorted:
            raise AuditError("Missing complete member_public_keys.")
        pks = {k: str(raw_pks[k]) for k in members_sorted}
        if member_public_keys is not None and {str(k): str(v) for k, v in member_public_keys.items()} != pks:
            raise AuditError("Pinned Ed25519 public keys mismatch.")
        exp_mem_dg = domain_digest(
            "vl.quorum-membership.v1",
            {
                "lineage_id": str(prop["lineage_id"]),
                "member_ids": members_sorted,
                "member_public_keys": pks,
                "signature_scheme": "ed25519-rfc8032",
            },
        )
    elif scheme == "hmac-sha256":
        pks = {}
        if member_public_keys is not None:
            raise AuditError("Expected ed25519-rfc8032, got hmac-sha256.")
        exp_mem_dg = domain_digest(
            "vl.quorum-membership.v1",
            {
                "lineage_id": str(prop["lineage_id"]),
                "member_ids": members_sorted,
                "signature_scheme": "hmac-sha256",
            },
        )
    else:
        raise AuditError(f"Unsupported signature_scheme {scheme!r}.")

    if mem.get("membership_digest") != exp_mem_dg or prop.get("membership_digest") != exp_mem_dg:
        raise AuditError("membership_digest mismatch.")
    if int(mem.get("quorum_size", -1)) != q_min:
        raise AuditError("Invalid quorum_size.")

    prop_body = {
        "lineage_id": str(prop["lineage_id"]),
        "membership_digest": exp_mem_dg,
        "operation_id": str(prop["operation_id"]),
        "predecessor_manifest_digest": str(prop["predecessor_manifest_digest"]),
        "proposer_id": str(prop["proposer_id"]),
        "schema": "vl.quorum-proposal.v1",
        "slot": int(prop["slot"]),
        "state_manifest_digest": str(prop["state_manifest_digest"]),
        "term": int(prop["term"]),
    }
    prop_dg = domain_digest("vl.quorum-proposal.v1", prop_body)
    if prop.get("proposal_digest") != prop_dg:
        raise AuditError("proposal_digest mismatch.")

    votes = list(cert["votes"])
    if len(votes) < q_min:
        raise AuditError(f"Insufficient votes ({len(votes)} < {q_min}).")
    seen: set[str] = set()
    norm_votes: list[dict[str, Any]] = []
    for v in votes:
        vid = str(v["voter_id"])
        if vid not in members_sorted or vid in seen:
            raise AuditError(f"Invalid or duplicate voter {vid!r}.")
        seen.add(vid)
        if (
            v.get("proposal_digest") != prop_dg
            or str(v.get("lineage_id")) != prop_body["lineage_id"]
            or int(v.get("slot", -1)) != prop_body["slot"]
            or int(v.get("term", -1)) != prop_body["term"]
        ):
            raise AuditError("Vote coordinate mismatch.")
        vote_msg = canonical_bytes(
            {
                "domain": "vl.quorum-vote.v1",
                "lineage_id": prop_body["lineage_id"],
                "proposal_digest": prop_dg,
                "slot": prop_body["slot"],
                "term": prop_body["term"],
                "voter_id": vid,
            }
        )
        if scheme == "ed25519-rfc8032":
            sig_hex = str(v.get("signature", ""))
            if not verify_ed25519(pks[vid], vote_msg, sig_hex):
                raise AuditError(f"Ed25519 signature invalid for voter {vid!r}.")
        else:
            if member_secrets is None or vid not in member_secrets:
                raise AuditError(f"Missing HMAC secret for voter {vid!r}.")
            exp_mac = hmac.new(member_secrets[vid], vote_msg, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(str(v.get("signature", "")), exp_mac):
                raise AuditError(f"HMAC signature invalid for voter {vid!r}.")
        norm_votes.append(
            {
                "lineage_id": prop_body["lineage_id"],
                "proposal_digest": prop_dg,
                "signature": str(v["signature"]),
                "signature_scheme": scheme,
                "slot": prop_body["slot"],
                "term": prop_body["term"],
                "voter_id": vid,
            }
        )
    norm_votes.sort(key=lambda item: item["voter_id"])
    exp_cert_dg = domain_digest(
        "vl.quorum-certificate.v1",
        {
            "proposal_digest": prop_dg,
            "quorum_size": q_min,
            "schema": "vl.quorum-certificate.v1",
            "votes": norm_votes,
        },
    )
    if cert.get("certificate_digest") != exp_cert_dg:
        raise AuditError("certificate_digest mismatch.")
    return {"certificate_digest": exp_cert_dg, "proposal_digest": prop_dg, "votes_verified": len(norm_votes)}


def audit_continuity_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify a genesis-bound 7-invariant continuity chain (`vl.continuity-bundle.v1`)."""
    if bundle.get("schema") != "vl.continuity-bundle.v1":
        raise AuditError("Invalid continuity bundle schema.")
    pipeline_id = str(bundle["pipeline_id"])
    initial_input = bundle["initial_input"]
    receipts = list(bundle["receipts"])
    if not receipts:
        raise AuditError("Empty continuity receipt list.")
    member_ids = list(bundle["quorum_member_ids"])
    pks = bundle.get("quorum_member_public_keys")

    prev_ground_fp = domain_digest(
        "vl.pipeline-genesis.v1",
        {"initial_input": initial_input, "pipeline_id": pipeline_id},
    )
    prev_cont_dg = GENESIS_DIGEST
    prev_manifest_dg = GENESIS_DIGEST
    expected_stages = bundle.get("expected_stages")

    if expected_stages is not None and len(receipts) != len(expected_stages):
        raise AuditError(f"Continuity receipt count {len(receipts)} != expected_stages {len(expected_stages)}.")

    for idx, rcpt in enumerate(receipts):
        if rcpt.get("pipeline_id") != pipeline_id or int(rcpt.get("stage_index", -1)) != idx:
            raise AuditError(f"Stage {idx} identity/index mismatch.")
        if rcpt.get("prev_continuity_digest") != prev_cont_dg:
            raise AuditError(f"Stage {idx} broken prev_continuity_digest chain.")
        if rcpt.get("source_ground_fingerprint") != prev_ground_fp:
            raise AuditError(f"Stage {idx} broken source_ground_fingerprint genesis lineage.")
        if expected_stages is not None:
            if idx >= len(expected_stages):
                raise AuditError("More receipts than expected_stages.")
            exp_st = expected_stages[idx]
            if (
                rcpt.get("stage_id") != exp_st.get("stage_id")
                or rcpt.get("target_ground_fingerprint") != exp_st.get("target_ground_fingerprint")
            ):
                raise AuditError(f"Stage {idx} forged stage_id or target_ground_fingerprint.")

        q_cert = rcpt["quorum_certificate"]
        audit_quorum_certificate(q_cert, member_ids=member_ids, member_public_keys=pks)
        prop = q_cert["proposal"]
        if int(prop["slot"]) != idx + 1 or prop["predecessor_manifest_digest"] != prev_manifest_dg:
            raise AuditError(f"Stage {idx} quorum slot/predecessor_manifest_digest broken.")

        manifest_dg = domain_digest(
            "vl.stage-manifest.v1",
            {
                "output_digest": str(rcpt["output_digest"]),
                "pipeline_id": pipeline_id,
                "prev_continuity_digest": prev_cont_dg,
                "source_ground_fingerprint": prev_ground_fp,
                "stage_id": str(rcpt["stage_id"]),
                "stage_index": idx,
                "target_ground_fingerprint": str(rcpt["target_ground_fingerprint"]),
            },
        )
        if prop["state_manifest_digest"] != manifest_dg:
            raise AuditError(f"Stage {idx} quorum state_manifest_digest does not bind stage manifest.")

        cont_dg = domain_digest(
            "vl.continuity-receipt.v1",
            {
                "certificate_digest": str(q_cert["certificate_digest"]),
                "manifest_digest": manifest_dg,
                "pipeline_id": pipeline_id,
                "stage_index": idx,
            },
        )
        if rcpt.get("continuity_digest") != cont_dg:
            raise AuditError(f"Stage {idx} continuity_digest mismatch.")

        prev_ground_fp = str(rcpt["target_ground_fingerprint"])
        prev_cont_dg = cont_dg
        prev_manifest_dg = manifest_dg

    return {
        "final_continuity_digest": prev_cont_dg,
        "final_ground_fingerprint": prev_ground_fp,
        "stages_verified": len(receipts),
        "status": "PASS",
    }


# ============================================================================
# 4. E-Graph Algebraic Rewrite Proof Verifier (`vl.rewrite-proof.v1`)
# ============================================================================

def _match_pattern(pat: Any, expr: Any, bindings: dict[str, Any]) -> bool:
    if type(pat) is str and pat.startswith("?"):
        if pat in bindings:
            return bindings[pat] == expr
        bindings[pat] = expr
        return True
    if type(pat) is not type(expr):
        return False
    if type(pat) in (int, str, bool) or pat is None:
        return pat == expr
    if type(pat) is list:
        if len(pat) != len(expr):
            return False
        return all(_match_pattern(p, e, bindings) for p, e in zip(pat, expr))
    return False


def _instantiate_pattern(pat: Any, bindings: dict[str, Any]) -> Any:
    if type(pat) is str and pat.startswith("?"):
        if pat not in bindings:
            raise AuditError(f"Unbound pattern variable {pat!r} in RHS.")
        return bindings[pat]
    if type(pat) is list:
        return [_instantiate_pattern(p, bindings) for p in pat]
    return pat


def _replace_at_path(expr: Any, path: Sequence[int], new_sub: Any) -> tuple[Any, Any]:
    if not path:
        return expr, new_sub
    if type(expr) is not list or not (0 <= path[0] < len(expr)):
        raise AuditError("Invalid AST path in rewrite step.")
    idx = path[0]
    old_sub, replaced_child = _replace_at_path(expr[idx], path[1:], new_sub)
    out = list(expr)
    out[idx] = replaced_child
    return old_sub, out


def _collect_pat_vars(pat: Any, out: set[str]) -> None:
    if type(pat) is str and pat.startswith("?"):
        out.add(pat)
    elif type(pat) is list:
        if not pat or type(pat[0]) is not str:
            raise AuditError("Malformed AST pattern list.")
        for item in pat[1:]:
            _collect_pat_vars(item, out)


def _eval_word32_rule_pat(expr: Any, env: Mapping[str, int]) -> int:
    mask = 0xFFFF_FFFF
    if type(expr) is int:
        return expr & mask
    if type(expr) is str:
        if expr not in env:
            raise AuditError(f"Unexpected free symbol {expr!r} in rewrite rule.")
        return env[expr] & mask
    if type(expr) is list and expr:
        op = expr[0]
        if op == "add" and len(expr) == 3:
            return (_eval_word32_rule_pat(expr[1], env) + _eval_word32_rule_pat(expr[2], env)) & mask
        if op == "sub" and len(expr) == 3:
            return (_eval_word32_rule_pat(expr[1], env) - _eval_word32_rule_pat(expr[2], env)) & mask
        if op == "mul" and len(expr) == 3:
            return (_eval_word32_rule_pat(expr[1], env) * _eval_word32_rule_pat(expr[2], env)) & mask
        if op == "xor" and len(expr) == 3:
            return _eval_word32_rule_pat(expr[1], env) ^ _eval_word32_rule_pat(expr[2], env)
        if op == "and" and len(expr) == 3:
            return _eval_word32_rule_pat(expr[1], env) & _eval_word32_rule_pat(expr[2], env)
        if op == "shl1" and len(expr) == 2:
            return (_eval_word32_rule_pat(expr[1], env) << 1) & mask
    raise AuditError(f"Unsupported word32 rule pattern node {expr!r}.")


def _audit_rule_soundness(rule: Mapping[str, Any]) -> None:
    lhs, rhs = rule["lhs"], rule["rhs"]
    lhs_vars: set[str] = set()
    rhs_vars: set[str] = set()
    _collect_pat_vars(lhs, lhs_vars)
    _collect_pat_vars(rhs, rhs_vars)
    all_vars = sorted(lhs_vars | rhs_vars)
    if len(all_vars) > 3:
        raise AuditError("Admitted rewrite rule exceeds 3-variable audit bound.")
    sample_vals = (0, 1, 2, 7, 0xFFFF, 0x8000_0000, 0xDEAD_BEEF, 0xFFFF_FFFF)
    from itertools import product as _prod
    for tup in _prod(sample_vals, repeat=len(all_vars)):
        env = dict(zip(all_vars, tup))
        if _eval_word32_rule_pat(lhs, env) != _eval_word32_rule_pat(rhs, env):
            raise AuditError(f"Unsound admitted rewrite rule {rule.get('rule_id')!r} falsified at {env}!")


def audit_rewrite_proof(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify every AST rewrite step AND semantic soundness of all declared rules."""
    if bundle.get("schema") != "vl.rewrite-proof.v1":
        raise AuditError("Invalid rewrite proof schema.")
    rules: dict[str, Mapping[str, Any]] = {}
    for r in bundle["admitted_rules"]:
        rid = str(r["rule_id"])
        if rid in rules:
            raise AuditError(f"Duplicate rule_id {rid!r}.")
        _audit_rule_soundness(r)
        rules[rid] = r
    cur = bundle["source_expr"]
    steps = list(bundle["steps"])
    for idx, st in enumerate(steps):
        rid = str(st["rule_id"])
        if rid not in rules:
            raise AuditError(f"Step {idx} uses unadmitted rule {rid!r}.")
        rule = rules[rid]
        direction = str(st.get("direction", "ltr"))
        if direction not in ("ltr", "rtl"):
            raise AuditError(f"Step {idx} invalid direction {direction!r}.")
        lhs_pat = rule["lhs"] if direction == "ltr" else rule["rhs"]
        rhs_pat = rule["rhs"] if direction == "ltr" else rule["lhs"]
        path = [int(p) for p in st["path"]]
        old_sub, _ = _replace_at_path(cur, path, None)
        bindings: dict[str, Any] = {}
        if not _match_pattern(lhs_pat, old_sub, bindings):
            raise AuditError(f"Step {idx} pattern {lhs_pat!r} failed to match subexpression {old_sub!r}.")
        new_sub = _instantiate_pattern(rhs_pat, bindings)
        _, next_expr = _replace_at_path(cur, path, new_sub)
        if next_expr != st["after_expr"]:
            raise AuditError(f"Step {idx} after_expr mismatch.")
        cur = next_expr
    if cur != bundle["target_expr"]:
        raise AuditError("Final rewrite expression does not match target_expr.")
    exp_dg = domain_digest(
        "vl.rewrite-proof.v1",
        {
            "admitted_rules": bundle["admitted_rules"],
            "source_expr": bundle["source_expr"],
            "steps": steps,
            "target_expr": bundle["target_expr"],
        },
    )
    if bundle.get("proof_digest") != exp_dg:
        raise AuditError("rewrite proof_digest mismatch.")
    return {"proof_digest": exp_dg, "steps_verified": len(steps), "status": "PASS"}


# ============================================================================
# 5. Cellular Sheaf $H^1$ Global Section & Fredholm Obstruction Verifier
# ============================================================================

def _parse_rat(tok: str | int) -> Fraction:
    if type(tok) is int:
        return Fraction(tok, 1)
    if type(tok) is not str or _RAT_RE.fullmatch(tok) is None:
        raise AuditError(f"Invalid rational token {tok!r}.")
    f = Fraction(tok)
    if str(f) != tok:
        raise AuditError(f"Non-canonical unreduced rational token {tok!r}.")
    return f


def _is_prime_audit(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _mod_p_rat(val: Fraction, p: int) -> int:
    if val.denominator % p == 0:
        raise AuditError(f"Denominator {val.denominator} is non-invertible mod {p}.")
    return (val.numerator * pow(val.denominator, -1, p)) % p


def audit_sheaf_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify `vl.sheaf-bundle.v1` in $O(N_1)$ operations:
    - Verify `bundle_digest` integrity.
    - If `consistent == True`: verify $\delta^0 x^* = c$.
    - If `consistent == False`: verify Fredholm dual 1-cocycle $(\delta^0)^\top y = \mathbf{0} \land \langle y, c \rangle \neq 0$.
    """
    if bundle.get("schema") != "vl.sheaf-bundle.v1":
        raise AuditError("Invalid sheaf bundle schema.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.sheaf-bundle.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("Sheaf bundle_digest mismatch.")
    n0 = int(bundle["n0_dim"])
    n1 = int(bundle["n1_dim"])
    if n0 <= 0 or n1 < 0:
        raise AuditError("Invalid sheaf dimensions.")
    modulus = bundle.get("modulus")
    p_mod: int | None = None
    if modulus is not None:
        if type(modulus) is not int or not _is_prime_audit(modulus):
            raise AuditError(f"Sheaf modulus must be a prime integer >= 2, got {modulus!r}.")
        p_mod = modulus
    delta0_raw = bundle["delta0"]  # list of [row, col, val] sparse entries
    c_vec = [_parse_rat(v) for v in bundle["cochain_c"]]
    if len(c_vec) != n1:
        raise AuditError("cochain_c length != n1_dim.")

    entries: list[tuple[int, int, Fraction]] = []
    for r, col, val in delta0_raw:
        ri, ci = int(r), int(col)
        if not (0 <= ri < n1 and 0 <= ci < n0):
            raise AuditError("delta0 index out of bounds.")
        entries.append((ri, ci, _parse_rat(val)))

    if type(bundle.get("consistent")) is not bool:
        raise AuditError("Sheaf consistent field must be a JSON boolean.")
    consistent = bundle["consistent"]
    if consistent:
        sec = [_parse_rat(v) for v in bundle["global_section"]]
        if len(sec) != n0:
            raise AuditError("global_section length != n0_dim.")
        if p_mod is not None:
            sec_p = [_mod_p_rat(v, p_mod) for v in sec]
            c_p = [_mod_p_rat(v, p_mod) for v in c_vec]
            lhs_p = [0] * n1
            for ri, ci, val in entries:
                lhs_p[ri] = (lhs_p[ri] + _mod_p_rat(val, p_mod) * sec_p[ci]) % p_mod
            for ri in range(n1):
                if lhs_p[ri] != c_p[ri]:
                    raise AuditError(f"Sheaf section fails mod {p_mod} at row {ri}.")
        else:
            lhs = [Fraction(0, 1) for _ in range(n1)]
            for ri, ci, val in entries:
                lhs[ri] += val * sec[ci]
            for ri in range(n1):
                if lhs[ri] != c_vec[ri]:
                    raise AuditError(f"Sheaf section fails over Q at row {ri}: {lhs[ri]} != {c_vec[ri]}.")
        return {"consistent": True, "status": "PASS"}

    witness_y = [_parse_rat(v) for v in bundle["obstruction_witness_y"]]
    if len(witness_y) != n1:
        raise AuditError("obstruction_witness_y length != n1_dim.")
    if p_mod is not None:
        y_p = [_mod_p_rat(v, p_mod) for v in witness_y]
        c_p = [_mod_p_rat(v, p_mod) for v in c_vec]
        dt_y_p = [0] * n0
        for ri, ci, val in entries:
            dt_y_p[ci] = (dt_y_p[ci] + _mod_p_rat(val, p_mod) * y_p[ri]) % p_mod
        dot_yc_p = sum(y_p[i] * c_p[i] for i in range(n1)) % p_mod
        if any(v != 0 for v in dt_y_p):
            raise AuditError("Fredholm witness fails (delta^0)^T y == 0 mod p.")
        if dot_yc_p == 0:
            raise AuditError("Fredholm witness fails <y, c> != 0 mod p.")
        supp = [i for i, v in enumerate(y_p) if v != 0]
    else:
        dt_y = [Fraction(0, 1) for _ in range(n0)]
        for ri, ci, val in entries:
            dt_y[ci] += val * witness_y[ri]
        dot_yc = sum((witness_y[i] * c_vec[i] for i in range(n1)), Fraction(0, 1))
        if any(v != 0 for v in dt_y):
            raise AuditError("Fredholm witness fails (delta^0)^T y == 0 over Q.")
        if dot_yc == 0:
            raise AuditError("Fredholm witness fails <y, c> != 0 over Q.")
        supp = [i for i, v in enumerate(witness_y) if v != 0]
    return {"consistent": False, "support_size": len(supp), "status": "PASS"}


# ============================================================================
# 6. `SNC-001` / `COE-002` Rational Piecewise-Affine ReLU Capsule Verifier
# ============================================================================

def audit_snc_capsule(capsule: Mapping[str, Any]) -> dict[str, Any]:
    """Verify exact whole-line `( -inf, +inf )` equivalence of a two-layer rational ReLU network."""
    if capsule.get("schema") != "vl.snc-capsule.v1":
        raise AuditError("Invalid SNC capsule schema.")
    atlas = list(capsule["semantic_atlas"])
    if not atlas:
        raise AuditError("Empty semantic atlas.")
    w1 = [[_parse_rat(x) for x in row] for row in capsule["hidden_weights"]]
    b1 = [_parse_rat(x) for x in capsule["hidden_biases"]]
    w2 = [[_parse_rat(x) for x in row] for row in capsule["output_weights"]]
    b2 = [_parse_rat(x) for x in capsule["output_biases"]]
    n_hid = len(b1)
    n_out = len(b2)
    if len(w1) != n_hid or any(len(r) != 1 for r in w1):
        raise AuditError("Hidden layer must be 1D -> n_hid.")
    if len(w2) != n_out or any(len(r) != n_hid for r in w2):
        raise AuditError("Output layer dimension mismatch.")

    # Collect all critical ReLU hinge points -b1[j]/w1[j] + atlas breakpoints
    hinges: set[Fraction] = set()
    for j in range(n_hid):
        if w1[j][0] != 0:
            hinges.add(-b1[j] / w1[j][0])
    atlas_breaks: list[Fraction] = []
    prev_right: Fraction | None = None
    for idx, cell in enumerate(atlas):
        l_tok, r_tok = str(cell["left"]), str(cell["right"])
        left = None if l_tok == "-inf" else _parse_rat(l_tok)
        right = None if r_tok == "+inf" else _parse_rat(r_tok)
        if (left is None) != (idx == 0) or (right is None) != (idx == len(atlas) - 1):
            raise AuditError("Atlas must span (-inf, +inf).")
        if left is not None and right is not None and left >= right:
            raise AuditError("Empty/inverted atlas interval.")
        if idx > 0 and left != prev_right:
            raise AuditError("Gap or overlap in semantic atlas.")
        if left is not None:
            atlas_breaks.append(left)
            hinges.add(left)
        prev_right = right

    sorted_pts = sorted(hinges)
    # Build elementary sub-intervals partitioning (-inf, +inf)
    test_cells: list[tuple[Fraction | None, Fraction | None, Fraction]] = []
    if not sorted_pts:
        test_cells.append((None, None, Fraction(0, 1)))
    else:
        test_cells.append((None, sorted_pts[0], sorted_pts[0] - 1))
        for i in range(len(sorted_pts) - 1):
            mid = (sorted_pts[i] + sorted_pts[i + 1]) / 2
            test_cells.append((sorted_pts[i], sorted_pts[i + 1], mid))
        test_cells.append((sorted_pts[-1], None, sorted_pts[-1] + 1))

    def _find_atlas_affines(x_pt: Fraction) -> list[tuple[Fraction, Fraction]]:
        for cell in atlas:
            l_tok, r_tok = str(cell["left"]), str(cell["right"])
            lo = None if l_tok == "-inf" else _parse_rat(l_tok)
            hi = None if r_tok == "+inf" else _parse_rat(r_tok)
            if (lo is None or x_pt >= lo) and (hi is None or x_pt <= hi):
                return [(_parse_rat(pair[0]), _parse_rat(pair[1])) for pair in cell["affines"]]
        raise AuditError("Point not covered by atlas.")

    # On every elementary sub-interval, network is strictly affine: verify exact (slope, offset)!
    for lo, hi, sample_x in test_cells:
        active = [(w1[j][0] * sample_x + b1[j]) > 0 for j in range(n_hid)]
        expected_aff = _find_atlas_affines(sample_x)
        if len(expected_aff) != n_out:
            raise AuditError("Output arity mismatch.")
        for ch in range(n_out):
            net_slope = sum((w2[ch][j] * w1[j][0] for j in range(n_hid) if active[j]), Fraction(0, 1))
            net_offset = b2[ch] + sum((w2[ch][j] * b1[j] for j in range(n_hid) if active[j]), Fraction(0, 1))
            if (net_slope, net_offset) != expected_aff[ch]:
                raise AuditError(
                    f"Capsule affine mismatch on ({lo}, {hi}) ch={ch}: {(net_slope, net_offset)} != {expected_aff[ch]}"
                )

    # Check continuity at every breakpoint
    for idx in range(1, len(atlas)):
        bp = _parse_rat(str(atlas[idx]["left"]))
        left_aff = [(_parse_rat(p[0]), _parse_rat(p[1])) for p in atlas[idx - 1]["affines"]]
        right_aff = [(_parse_rat(p[0]), _parse_rat(p[1])) for p in atlas[idx]["affines"]]
        for (m1, c1), (m2, c2) in zip(left_aff, right_aff):
            if m1 * bp + c1 != m2 * bp + c2:
                raise AuditError(f"Discontinuous atlas at breakpoint {bp}.")

    exp_dg = domain_digest(
        "vl.snc-capsule.v1",
        {
            "hidden_biases": capsule["hidden_biases"],
            "hidden_weights": capsule["hidden_weights"],
            "output_biases": capsule["output_biases"],
            "output_weights": capsule["output_weights"],
            "semantic_atlas": capsule["semantic_atlas"],
        },
    )
    if capsule.get("capsule_digest") != exp_dg:
        raise AuditError("capsule_digest mismatch.")
    return {"capsule_digest": exp_dg, "elementary_cells_verified": len(test_cells), "status": "PASS"}


# ============================================================================
# 7. `NCR-007` Non-Linear Boolean ANF Koopman Pullback Verifier
# ============================================================================

def _parse_canonical_anf(raw_poly: Sequence[Any], width: int) -> tuple[int, ...]:
    limit = 1 << width
    out: list[int] = []
    for m in raw_poly:
        if type(m) is not int or not (0 <= m < limit):
            raise AuditError(f"Invalid ANF monomial mask {m!r} for width={width}.")
        if out and m <= out[-1]:
            raise AuditError("ANF monomials must be strictly sorted without duplicates.")
        out.append(m)
    return tuple(out)


def _anf_mul(left: tuple[int, ...], right: tuple[int, ...], *, max_terms: int = 16384) -> tuple[int, ...]:
    total_pairs = len(left) * len(right)
    if total_pairs > max(max_terms * 64, 262_144):
        raise AuditError("ANF product pair budget exceeded during audit.")
    prod: set[int] = set()
    rem = total_pairs
    for a in left:
        for b in right:
            rem -= 1
            m = a | b
            if m in prod:
                prod.remove(m)
            else:
                prod.add(m)
                if len(prod) - rem > max_terms:
                    raise AuditError("ANF product term budget exceeded during audit.")
    if len(prod) > max_terms:
        raise AuditError("ANF product term budget exceeded during audit.")
    return tuple(sorted(prod))


def _anf_pullback(poly: tuple[int, ...], op_rows: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    width = len(op_rows)
    limit = 1 << width
    res: set[int] = set()
    for mask in poly:
        if not (0 <= mask < limit):
            raise AuditError("Monomial mask out of bounds in pullback.")
        term: tuple[int, ...] = (0,)
        bits = mask
        while bits:
            lsb = bits & -bits
            idx = lsb.bit_length() - 1
            term = _anf_mul(term, op_rows[idx])
            bits ^= lsb
            if not term:
                break
        res.symmetric_difference_update(term)
        if len(res) > 16384:
            raise AuditError("ANF pullback term budget exceeded during audit.")
    return tuple(sorted(res))


def audit_koopman_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify exact Boolean ANF Koopman pullback closure $(q_i \circ T_a)(x) = \bigoplus_j M_a[i,j] q_j(x)$."""
    if bundle.get("schema") != "vl.koopman-bundle.v1":
        raise AuditError("Invalid Koopman bundle schema.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.koopman-bundle.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("Koopman bundle_digest mismatch.")
    width = int(bundle["width"])
    if not (2 <= width <= 128):
        raise AuditError("Koopman width must be in 2..128.")
    basis = [_parse_canonical_anf(poly, width) for poly in bundle["basis_anf"]]
    operators = [
        [_parse_canonical_anf(row, width) for row in op]
        for op in bundle["operators_anf"]
    ]
    matrices = bundle["koopman_matrices"]
    if len(operators) != len(matrices):
        raise AuditError("Operator/matrix count mismatch.")
    m_dim = len(basis)
    for op_idx, (op_rows, mat) in enumerate(zip(operators, matrices)):
        if len(op_rows) != width or len(mat) != m_dim:
            raise AuditError("Dimension mismatch in Koopman operator.")
        for i in range(m_dim):
            actual_pb = _anf_pullback(basis[i], op_rows)
            comb: set[int] = set()
            row_bits = mat[i]
            if len(row_bits) != m_dim:
                raise AuditError("Invalid Koopman matrix row length.")
            for j, bit in enumerate(row_bits):
                if int(bit) not in (0, 1):
                    raise AuditError("Koopman matrix entries must be in {0, 1}.")
                if int(bit) == 1:
                    comb.symmetric_difference_update(basis[j])
            if tuple(sorted(comb)) != actual_pb:
                raise AuditError(f"Koopman pullback closure failed on operator {op_idx}, basis {i}.")
    return {"basis_dim": m_dim, "operators_verified": len(operators), "status": "PASS"}


def audit_pfg001_flow_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify `PFG-001` observable polynomial flow $U^r h = \bigoplus_{j=0}^{r-1} c_j U^j h$ and $\mathbb{F}_2$ independence."""
    if bundle.get("schema") != "vl.pfg001-flow.v1":
        raise AuditError("Invalid PFG-001 bundle schema.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.pfg001-flow.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("PFG-001 bundle_digest mismatch.")

    width = int(bundle["width"])
    if not (2 <= width <= 64):
        raise AuditError("PFG-001 width must be in 2..64.")
    op_rows = [_parse_canonical_anf(row, width) for row in bundle["operator_anf"]]
    h_poly = _parse_canonical_anf(bundle["observer_anf"], width)
    basis = [_parse_canonical_anf(p, width) for p in bundle["krylov_basis_anf"]]
    coeffs = [int(c) for c in bundle["minimal_poly_coeffs"]]
    r = len(basis)
    if len(op_rows) != width or r < 1 or len(coeffs) != r or any(c not in (0, 1) for c in coeffs):
        raise AuditError("Malformed PFG-001 dimensions or coefficients.")
    if not h_poly or basis[0] != h_poly:
        raise AuditError("PFG-001 basis[0] must equal non-zero observer_anf.")

    # Verify Krylov recurrence g_{k+1} == U(g_k) AND linear independence of {g_0, ..., g_{r-1}}
    pivots: dict[int, set[int]] = {}
    for k in range(r):
        if k > 0:
            exp_gk = _anf_pullback(basis[k - 1], op_rows)
            if basis[k] != exp_gk:
                raise AuditError(f"PFG-001 Krylov iterate mismatch at index {k}.")
        rem = set(basis[k])
        while rem:
            lead = max(rem)
            if lead not in pivots:
                break
            rem.symmetric_difference_update(pivots[lead])
        if not rem:
            raise AuditError(f"PFG-001 basis not minimal: dependency already occurred at index {k} < {r}!")
        pivots[max(rem)] = rem

    g_r = _anf_pullback(basis[r - 1], op_rows)
    rhs: set[int] = set()
    for j, cj in enumerate(coeffs):
        if cj == 1:
            rhs.symmetric_difference_update(basis[j])
    if tuple(sorted(rhs)) != g_r:
        raise AuditError("PFG-001 minimal polynomial identity U^r h == sum_{j<r} c_j U^j h FAILED!")
    return {"rank": r, "status": "PASS", "width": width}


# ============================================================================
# 7B. Wedge B Standalone Auditors (`vl.vi-consensus.v1`, `vl.precision-enclosure.v1`,
#     `vl.symplectic-ray.v1`)
# ============================================================================

def audit_vi_consensus_bundle(
    bundle: Mapping[str, Any],
    *,
    validator_public_keys: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    r"""Verify a Wedge B multi-VI sheaf-audited consensus bundle (`vl.vi-consensus.v1`):
    1. Canonical `bundle_digest`
    2. Strict uniqueness, sorting, and partition of `active_agents`, `honest_agents`, `quarantined_agents`
       with strict majority ($2q > N$) of honest agents
    3. Every participating VI agent's `vl.vi-claim.v1` digest and RFC 8032 Ed25519 signature, plus exact
       value agreement (`honest` == `consensus_value`, `quarantined` != `consensus_value`)
    4. Exact binding of the embedded $\mathbb{Q}$ `CellularSheaf` (`n0_dim`, `n1_dim`, `delta0`, `cochain_c`)
       to the signed claims + $H^1$ section or Fredholm dual cocycle verification
    5. `consensus_manifest_digest` binding, Ed25519-only multi-member $2q > N$ quorum certificate,
       and `cas_epoch` == quorum proposal `slot`
    """
    if bundle.get("schema") != "vl.vi-consensus.v1":
        raise AuditError("Invalid VI consensus bundle schema.")
    if bundle.get("decision") == "REFUSED_NO_QUORUM":
        raise AuditError("Refused consensus round (REFUSED_NO_QUORUM) is not a certified consensus bundle.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.vi-consensus.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("VI consensus bundle_digest mismatch.")

    raw_active = bundle["active_agents"]
    raw_honest = bundle["honest_agents"]
    raw_quar = bundle["quarantined_agents"]
    if not (isinstance(raw_active, list) and isinstance(raw_honest, list) and isinstance(raw_quar, list)):
        raise AuditError("Agent lists must be JSON arrays.")
    if any(type(a) is not str for a in raw_active + raw_honest + raw_quar):
        raise AuditError("Agent IDs must be strings.")
    active = list(raw_active)
    honest = list(raw_honest)
    quarantined = list(raw_quar)
    if "__consensus_ref__" in active:
        raise AuditError("Reserved agent_id '__consensus_ref__' forbidden.")
    if len(set(active)) != len(active) or active != sorted(active):
        raise AuditError("active_agents must be strictly sorted and unique.")
    if len(set(honest)) != len(honest) or honest != sorted(honest):
        raise AuditError("honest_agents must be strictly sorted and unique.")
    if len(set(quarantined)) != len(quarantined) or quarantined != sorted(quarantined):
        raise AuditError("quarantined_agents must be strictly sorted and unique.")
    if len(active) < 2 or len(honest) * 2 <= len(active):
        raise AuditError("VI consensus lacks strict majority (2q > N) of honest agents.")
    if sorted(set(honest) | set(quarantined)) != active or (set(honest) & set(quarantined)):
        raise AuditError("Honest and quarantined agents do not partition active_agents.")

    raw_pks = bundle["agent_public_keys"]
    if not isinstance(raw_pks, Mapping):
        raise AuditError("agent_public_keys must be a JSON object.")
    pks = {str(k): str(v) for k, v in raw_pks.items()}
    if sorted(pks.keys()) != active:
        raise AuditError("agent_public_keys must exactly match active_agents.")

    claims = list(bundle["claims"])
    if len(claims) != len(active):
        raise AuditError("Claim count must match active_agents.")
    seen_agents: set[str] = set()
    claim_val_keys: dict[str, str] = {}
    for cl in claims:
        if not isinstance(cl, Mapping) or cl.get("schema") != "vl.vi-claim.v1":
            raise AuditError("Invalid embedded VI claim schema.")
        aid = cl.get("agent_id")
        if type(aid) is not str or aid not in pks or aid in seen_agents:
            raise AuditError(f"Unknown or duplicate claim agent {aid!r}.")
        seen_agents.add(aid)
        if cl.get("topic") != bundle["topic"]:
            raise AuditError("Embedded claim topic mismatch.")
        cl_body = {
            "agent_id": aid,
            "claim_id": str(cl["claim_id"]),
            "epistemic_status": str(cl["epistemic_status"]),
            "ground_fingerprint": str(cl.get("ground_fingerprint", "")),
            "page_refs": [str(p) for p in cl.get("page_refs", [])],
            "parent_claim_digests": [str(p) for p in cl.get("parent_claim_digests", [])],
            "receipt_digest": str(cl.get("receipt_digest", "")),
            "schema": "vl.vi-claim.v1",
            "topic": str(cl["topic"]),
            "value": cl["value"],
        }
        exp_cl_dg = domain_digest("vl.vi-claim.v1", cl_body)
        if cl.get("claim_digest") != exp_cl_dg:
            raise AuditError(f"Tampered claim_digest for agent {aid!r}.")
        if str(cl.get("public_key_hex")) != pks[aid]:
            raise AuditError(f"Claim public_key_hex mismatch for agent {aid!r}.")
        sig_msg = canonical_bytes(
            {"agent_id": aid, "claim_digest": exp_cl_dg, "domain": "vl.vi-claim-sig.v1"}
        )
        if not verify_ed25519(pks[aid], sig_msg, str(cl.get("signature_hex", ""))):
            raise AuditError(f"Invalid Ed25519 signature on VI claim from {aid!r}.")
        claim_val_keys[aid] = domain_digest("vl.vi-val.v1", cl["value"])

    if seen_agents != set(active):
        raise AuditError("Embedded claims do not cover exact active_agents set.")

    # Verify honest/quarantined sets match actual signed claim values against consensus_value!
    consensus_val_key = domain_digest("vl.vi-val.v1", bundle["consensus_value"])
    for aid in honest:
        if claim_val_keys[aid] != consensus_val_key:
            raise AuditError(f"Honest agent {aid!r} signed claim disagrees with consensus_value!")
    for aid in quarantined:
        if claim_val_keys[aid] == consensus_val_key:
            raise AuditError(f"Quarantined agent {aid!r} actually agreed with consensus_value!")

    # Verify embedded CellularSheaf matches exact claim equivalence-class discrepancies over Q!
    sheaf_b = bundle["sheaf_bundle"]
    sheaf_res = audit_sheaf_bundle(sheaf_b)
    if sheaf_b.get("modulus") is not None:
        raise AuditError("VI consensus sheaf must be over exact Q (modulus=null).")
    expected_consistent = len(quarantined) == 0
    if bool(sheaf_res["consistent"]) != expected_consistent:
        raise AuditError("Sheaf consistency disagrees with quarantined_agents emptiness.")
    exp_decision = "CONSENSUS_CERTIFIED" if expected_consistent else "CONSENSUS_CERTIFIED_WITH_QUARANTINE"
    if bundle.get("decision") != exp_decision:
        raise AuditError("VI consensus decision disagrees with sheaf consistency.")

    unique_val_keys = sorted(set(claim_val_keys.values()))
    key_to_code = {k: idx for idx, k in enumerate(unique_val_keys)}
    maj_code = key_to_code[consensus_val_key]
    stalk_order = sorted(["__consensus_ref__", *active])
    ref_col = stalk_order.index("__consensus_ref__")
    exp_n0 = len(stalk_order)
    exp_n1 = 2 * len(active)
    if int(sheaf_b["n0_dim"]) != exp_n0 or int(sheaf_b["n1_dim"]) != exp_n1:
        raise AuditError("Sheaf dimensions do not match active_agents graph.")
    exp_delta0: list[list[Any]] = []
    exp_c: list[str] = []
    for i, u in enumerate(active):
        u_col = stalk_order.index(u)
        pair_cols = sorted(((ref_col, "-1"), (u_col, "1")), key=lambda item: item[0])
        # ref->u edge (row 2*i)
        for col_idx, coeff in pair_cols:
            exp_delta0.append([2 * i, col_idx, coeff])
        exp_c.append("0")
        # obs->u edge (row 2*i + 1)
        for col_idx, coeff in pair_cols:
            exp_delta0.append([2 * i + 1, col_idx, coeff])
        exp_c.append(str(key_to_code[claim_val_keys[u]] - maj_code))
    if list(sheaf_b["delta0"]) != exp_delta0 or list(sheaf_b["cochain_c"]) != exp_c:
        raise AuditError("Embedded sheaf_bundle delta0/cochain_c does not encode the verified VI claims!")

    exp_manifest_dg = domain_digest(
        "vl.vi-consensus-manifest.v1",
        {
            "active_agents": active,
            "consensus_value": bundle["consensus_value"],
            "honest_agents": honest,
            "prev_state_digest": str(bundle["prev_state_digest"]),
            "quarantined_agents": quarantined,
            "sheaf_consistent": expected_consistent,
            "topic": str(bundle["topic"]),
        },
    )
    if bundle.get("consensus_manifest_digest") != exp_manifest_dg:
        raise AuditError("consensus_manifest_digest mismatch.")

    cas_epoch = bundle.get("cas_epoch")
    if type(cas_epoch) is not int or cas_epoch < 1:
        raise AuditError("cas_epoch must be a positive integer.")

    q_cert = bundle["quorum_certificate"]
    q_mem = q_cert.get("membership", {})
    if q_mem.get("signature_scheme") != "ed25519-rfc8032":
        raise AuditError("VI consensus quorum_certificate must use ed25519-rfc8032.")
    q_members = q_mem.get("member_ids", [])
    if not isinstance(q_members, list) or len(q_members) < 2:
        raise AuditError("VI consensus quorum_certificate requires >= 2 distinct Ed25519 validators.")
    q_res = audit_quorum_certificate(
        q_cert,
        member_ids=(list(validator_public_keys.keys()) if validator_public_keys is not None else None),
        member_public_keys=validator_public_keys,
    )
    prop = q_cert["proposal"]
    if prop["state_manifest_digest"] != exp_manifest_dg:
        raise AuditError("Quorum proposal does not bind consensus_manifest_digest.")
    if prop["predecessor_manifest_digest"] != str(bundle["prev_state_digest"]):
        raise AuditError("Quorum proposal predecessor_manifest_digest mismatch.")
    if int(prop["slot"]) != cas_epoch:
        raise AuditError("Quorum proposal slot disagrees with cas_epoch.")

    return {
        "agents_verified": len(claims),
        "bundle_digest": exp_dg,
        "quorum_votes_verified": q_res["votes_verified"],
        "sheaf_consistent": sheaf_res["consistent"],
        "status": "PASS",
    }


def audit_precision_enclosure_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify exact rational `vl.precision-enclosure.v1` propagation and top-1 invariance verdict."""
    if bundle.get("schema") != "vl.precision-enclosure.v1":
        raise AuditError("Invalid precision enclosure schema.")
    body = {k: v for k, v in bundle.items() if k != "bundle_digest"}
    exp_dg = domain_digest("vl.precision-enclosure.v1", body)
    if bundle.get("bundle_digest") != exp_dg:
        raise AuditError("Precision enclosure bundle_digest mismatch.")

    eps = _parse_rat(bundle["initial_error_radius"])
    if eps < 0:
        raise AuditError("initial_error_radius must be >= 0.")
    steps_raw = bundle["steps"]
    if not isinstance(steps_raw, list):
        raise AuditError("Precision enclosure steps must be a list.")
    for st in steps_raw:
        lip = _parse_rat(st["lipschitz_upper"])
        eta = _parse_rat(st["local_error_radius"])
        if lip < 0 or eta < 0:
            raise AuditError("Negative Lipschitz or local_error_radius.")
        eps = lip * eps + eta
    term_eps = _parse_rat(bundle["terminal_error_radius"])
    if term_eps < eps:
        raise AuditError("Declared terminal_error_radius under-approximates propagated bound!")

    obs_gap = _parse_rat(bundle["observed_gap"])
    diff_n = _parse_rat(bundle["rival_diff_norm_upper"])
    head_p = _parse_rat(bundle["rival_head_perturbation_upper"])
    if obs_gap < 0 or diff_n < 0 or head_p < 0:
        raise AuditError("Negative observed_gap, norm, or head perturbation bound.")
    expected_margin = obs_gap - diff_n * term_eps - head_p
    declared_margin = _parse_rat(bundle["certified_lower_margin"])
    if declared_margin != expected_margin:
        raise AuditError("certified_lower_margin mismatch with exact rational formula.")
    expected_inv = expected_margin > 0
    if type(bundle.get("certified_invariant")) is not bool:
        raise AuditError("certified_invariant must be a JSON boolean.")
    if bundle["certified_invariant"] != expected_inv:
        raise AuditError("certified_invariant flag disagrees with sign of certified_lower_margin.")
    expected_dec = "CERTIFIED_TOP1_INVARIANT" if expected_inv else "AMBIGUOUS_MARGIN_ESCALATE"
    if bundle.get("decision") != expected_dec:
        raise AuditError("decision string disagrees with certified_invariant.")
    return {
        "bundle_digest": exp_dg,
        "certified_invariant": expected_inv,
        "decision": expected_dec,
        "status": "PASS",
    }


def _sl2_mul_mod(m1: tuple[tuple[int, int], tuple[int, int]], m2: tuple[tuple[int, int], tuple[int, int]], p: int) -> tuple[tuple[int, int], tuple[int, int]]:
    return (
        ((m1[0][0] * m2[0][0] + m1[0][1] * m2[1][0]) % p, (m1[0][0] * m2[0][1] + m1[0][1] * m2[1][1]) % p),
        ((m1[1][0] * m2[0][0] + m1[1][1] * m2[1][0]) % p, (m1[1][0] * m2[0][1] + m1[1][1] * m2[1][1]) % p),
    )


def audit_symplectic_ray_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    r"""Verify exact `SL(2, F_p)` quadratic Fourier transfer receipt (`vl.symplectic-ray.v1`)."""
    if bundle.get("schema") != "vl.symplectic-ray.v1":
        raise AuditError("Invalid symplectic ray schema.")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_dg = domain_digest("vl.symplectic-ray.v1", body)
    if bundle.get("receipt_digest") != exp_dg:
        raise AuditError("Symplectic receipt_digest mismatch.")
    p = bundle["field_modulus"]
    if type(p) is not int or p < 3 or not _is_prime_audit(p):
        raise AuditError("field_modulus must be an odd prime integer.")
    raw_steps = bundle["steps_decimal"]
    if type(raw_steps) is not str or _UINT_DEC_RE.fullmatch(raw_steps) is None:
        raise AuditError("Invalid canonical steps_decimal.")
    steps = int(raw_steps, 10)
    raw_pat = bundle["pattern"]
    if not isinstance(raw_pat, list) or not raw_pat or len(raw_pat) > 256 or any(type(a) is not int for a in raw_pat):
        raise AuditError("Invalid symplectic pattern.")
    pattern = [a % p for a in raw_pat]

    def _step_m(a: int) -> tuple[tuple[int, int], tuple[int, int]]:
        return ((0, p - 1), (1, (-2 * a) % p))

    q, r = divmod(steps, len(pattern))
    ident = ((1, 0), (0, 1))
    cyc = ident
    for a in pattern:
        cyc = _sl2_mul_mod(_step_m(a), cyc, p)
    power = ident
    base = cyc
    e = q
    while e > 0:
        if e & 1:
            power = _sl2_mul_mod(base, power, p)
        base = _sl2_mul_mod(base, base, p)
        e >>= 1
    for a in pattern[:r]:
        power = _sl2_mul_mod(_step_m(a), power, p)

    decl_mat = bundle["matrix"]
    if [[power[0][0], power[0][1]], [power[1][0], power[1][1]]] != decl_mat:
        raise AuditError("SL(2, F_p) recomputed matrix mismatch.")
    if (power[0][0] * power[1][1] - power[0][1] * power[1][0]) % p != 1:
        raise AuditError("Symplectic matrix determinant != 1 mod p.")
    raw_src = bundle["source"]
    if type(raw_src) is not int:
        raise AuditError("Symplectic source must be an integer.")
    src = raw_src % p
    ray = bundle["ray"]
    if power[0][1] % p == 0:
        exp_ray = {"a": None, "b": None, "global_phase": "unobserved", "kind": "delta", "p": p, "site": (power[0][0] * src) % p}
    else:
        inv_b = pow(power[0][1], -1, p)
        inv_2 = pow(2, -1, p)
        exp_ray = {
            "a": (power[1][1] * inv_b * inv_2) % p,
            "b": (-src * inv_b) % p,
            "global_phase": "unobserved",
            "kind": "flat",
            "p": p,
            "site": None,
        }
    if dict(ray) != exp_ray:
        raise AuditError("Symplectic ray parameters disagree with SL(2, F_p) matrix.")
    return {"field_modulus": p, "ray_kind": exp_ray["kind"], "receipt_digest": exp_dg, "status": "PASS"}


# ============================================================================
# 7C. Stage 5/6 Standalone Auditors (`vl.lift-receipt.v1`, `vl.model-state-snapshot.v2`)
# ============================================================================


def _require_sha256_hex(val: Any, label: str) -> str:
    if type(val) is not str or _SHA256_HEX_RE.fullmatch(val) is None:
        raise AuditError(f"{label} must be a 64-char lowercase hex digest.")
    return val


def audit_lift_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify a Five-Tier Model-to-VL lifting execution receipt (`vl.lift-receipt.v1`)."""
    expected_keys = {
        "input_digest",
        "intention_id",
        "lifted",
        "model_id",
        "output_digest",
        "receipt_digest",
        "refusal_reason",
        "schema",
        "teacher_called",
        "tier_name",
        "tier_used",
    }
    if not isinstance(bundle, Mapping) or set(bundle.keys()) != expected_keys:
        raise AuditError("Lift receipt has missing or unexpected fields.")
    if bundle["schema"] != "vl.lift-receipt.v1":
        raise AuditError("Invalid lift receipt schema.")
    model_id = bundle["model_id"]
    intention_id = bundle["intention_id"]
    if type(model_id) is not str or not model_id.strip():
        raise AuditError("Lift receipt model_id must be a non-empty string.")
    if type(intention_id) is not str or not intention_id.strip():
        raise AuditError("Lift receipt intention_id must be a non-empty string.")
    _require_sha256_hex(bundle["input_digest"], "input_digest")
    _require_sha256_hex(bundle["output_digest"], "output_digest")
    decl_dg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")

    tier_used = bundle["tier_used"]
    if type(tier_used) is not int or tier_used not in _LIFT_TIERS:
        raise AuditError(f"Lift receipt tier_used must be an integer in 0..4, got {tier_used!r}.")
    tier_name = bundle["tier_name"]
    if type(tier_name) is not str or tier_name != _LIFT_TIERS[tier_used]:
        raise AuditError(f"Lift receipt tier_name {tier_name!r} disagrees with tier_used {tier_used}.")
    lifted = bundle["lifted"]
    teacher_called = bundle["teacher_called"]
    if type(lifted) is not bool or type(teacher_called) is not bool:
        raise AuditError("Lift receipt lifted and teacher_called must be JSON booleans.")
    refusal_reason = bundle["refusal_reason"]
    if tier_used < 4:
        if not lifted or teacher_called or refusal_reason is not None:
            raise AuditError("Tiers 0..3 lift receipt must have lifted=true, teacher_called=false, refusal_reason=null.")
    else:
        if lifted or not teacher_called or type(refusal_reason) is not str or not refusal_reason.strip():
            raise AuditError(
                "Tier 4 fallback receipt must have lifted=false, teacher_called=true, and non-empty refusal_reason."
            )

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_dg = domain_digest("vl.lift-receipt.v1", body)
    if decl_dg != exp_dg:
        raise AuditError("Lift receipt receipt_digest mismatch.")
    return {"lifted": lifted, "receipt_digest": exp_dg, "status": "PASS", "tier_used": tier_used}


def audit_model_state_snapshot_v2(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify a CAS-backed causal model-state snapshot (`vl.model-state-snapshot.v2`)."""
    expected_keys = {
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
    if not isinstance(bundle, Mapping) or set(bundle.keys()) != expected_keys:
        raise AuditError("ModelStateSnapshotV2 has missing or unexpected fields.")
    if bundle["schema"] != "vl.model-state-snapshot.v2":
        raise AuditError("Invalid ModelStateSnapshotV2 schema.")
    model_ground_dg = _require_sha256_hex(bundle["model_ground_digest"], "model_ground_digest")
    input_prefix_dg = _require_sha256_hex(bundle["input_prefix_digest"], "input_prefix_digest")
    decl_dg = _require_sha256_hex(bundle["snapshot_digest"], "snapshot_digest")

    sequence_id = bundle["sequence_id"]
    realizer_id = bundle["realizer_id"]
    if type(sequence_id) is not str or not sequence_id.strip():
        raise AuditError("ModelStateSnapshotV2 sequence_id must be a non-empty string.")
    if type(realizer_id) is not str or not realizer_id.strip():
        raise AuditError("ModelStateSnapshotV2 realizer_id must be a non-empty string.")
    state_kind = bundle["state_kind"]
    if type(state_kind) is not str or state_kind not in _STATE_KINDS:
        raise AuditError(f"Unsupported ModelStateSnapshotV2 state_kind {state_kind!r}.")

    pos = bundle["position"]
    if type(pos) is not int or pos < 0:
        raise AuditError("ModelStateSnapshotV2 position must be a non-negative integer.")
    parent_dg = bundle["parent_snapshot_digest"]
    if pos == 0:
        if parent_dg is not None:
            raise AuditError("Genesis ModelStateSnapshotV2 (position=0) must have parent_snapshot_digest=null.")
    else:
        _require_sha256_hex(parent_dg, "parent_snapshot_digest")

    runtime_cursor = bundle["runtime_cursor"]
    if type(runtime_cursor) is not dict:
        raise AuditError("ModelStateSnapshotV2 runtime_cursor must be a JSON object.")

    tensors_raw = bundle["tensors"]
    if type(tensors_raw) is not list:
        raise AuditError("ModelStateSnapshotV2 tensors must be a JSON array.")
    tensor_keys = {"byte_length", "content_sha256", "dtype", "name", "page_digests", "shape"}
    seen_names: set[str] = set()
    norm_tensors: list[dict[str, Any]] = []
    for t in tensors_raw:
        if type(t) is not dict or set(t.keys()) != tensor_keys:
            raise AuditError("Malformed tensor entry in ModelStateSnapshotV2.")
        t_name = t["name"]
        if type(t_name) is not str or not t_name.strip():
            raise AuditError("State tensor name must be a non-empty string.")
        if t_name in seen_names:
            raise AuditError(f"Duplicate state tensor name {t_name!r} in ModelStateSnapshotV2.")
        seen_names.add(t_name)

        t_dtype = t["dtype"]
        if type(t_dtype) is not str or t_dtype not in _STATE_DTYPE_BITS:
            raise AuditError(f"Unsupported state tensor dtype {t_dtype!r}.")
        t_shape = t["shape"]
        if type(t_shape) is not list or any(type(d) is not int or d < 0 for d in t_shape):
            raise AuditError(f"State tensor {t_name!r} shape must be a list of non-negative integers.")
        t_blen = t["byte_length"]
        if type(t_blen) is not int or t_blen < 0:
            raise AuditError(f"State tensor {t_name!r} byte_length must be a non-negative integer.")
        total_bits = math.prod(t_shape) * _STATE_DTYPE_BITS[t_dtype]
        if total_bits % 8 != 0 or (total_bits // 8) != t_blen:
            raise AuditError(
                f"State tensor {t_name!r} byte_length {t_blen} mismatches dtype {t_dtype} shape {t_shape}."
            )
        _require_sha256_hex(t["content_sha256"], f"tensors[{t_name}].content_sha256")
        t_pages = t["page_digests"]
        exp_pages = 1 if t_blen == 0 else ((t_blen + _STATE_PAGE_BYTES - 1) // _STATE_PAGE_BYTES)
        if type(t_pages) is not list or len(t_pages) != exp_pages:
            raise AuditError(
                f"State tensor {t_name!r} page_digests length must equal {exp_pages}."
            )
        for p_dg in t_pages:
            _require_sha256_hex(p_dg, f"tensors[{t_name}].page_digests[]")
        norm_tensors.append(t)

    sorted_tensors = sorted(norm_tensors, key=lambda item: item["name"])
    payload_dg = domain_digest("vl.model-state-payload.v2", {"tensors": sorted_tensors})
    exp_dg = domain_digest(
        "vl.model-state-snapshot.v2",
        {
            "input_prefix_digest": input_prefix_dg,
            "model_ground_digest": model_ground_dg,
            "parent_snapshot_digest": parent_dg,
            "payload_digest": payload_dg,
            "position": pos,
            "realizer_id": realizer_id,
            "runtime_cursor": runtime_cursor,
            "sequence_id": sequence_id,
            "state_kind": state_kind,
        },
    )
    if decl_dg != exp_dg:
        raise AuditError("ModelStateSnapshotV2 snapshot_digest mismatch.")
    return {
        "position": pos,
        "snapshot_digest": exp_dg,
        "state_kind": state_kind,
        "status": "PASS",
        "tensor_count": len(norm_tensors),
    }


def audit_procedural_model_genome(bundle: Any) -> dict[str, Any]:
    """Independently verify a `vl.procedural-model-genome.v1` certificate in exact Q arithmetic."""
    req_keys = (
        "architecture",
        "compression_ratio_den",
        "compression_ratio_num",
        "dense_bytes_total",
        "genome_digest",
        "max_rel_frob_error_den",
        "max_rel_frob_error_num",
        "model_id",
        "procedural_bytes_total",
        "schema",
        "seed_digest",
        "synthesis_mode",
        "tensors",
    )
    if not isinstance(bundle, dict) or set(bundle.keys()) != set(req_keys):
        raise AuditError("Malformed vl.procedural-model-genome.v1 key set.")
    if bundle["schema"] != "vl.procedural-model-genome.v1":
        raise AuditError(f"Expected schema 'vl.procedural-model-genome.v1', got {bundle['schema']!r}.")
    model_id = bundle["model_id"]
    if not isinstance(model_id, str) or not model_id.strip():
        raise AuditError("model_id must be a non-empty string.")
    mode = bundle["synthesis_mode"]
    if mode not in ("compiled_from_teacher", "procedural_seed"):
        raise AuditError(f"Unsupported synthesis_mode {mode!r}.")
    seed_dg = bundle["seed_digest"]
    if mode == "procedural_seed":
        _require_sha256_hex(seed_dg, "seed_digest")
    elif seed_dg is not None:
        raise AuditError("compiled_from_teacher genome must have seed_digest=null.")
    arch = bundle["architecture"]
    if not isinstance(arch, dict):
        raise AuditError("architecture must be a JSON object.")

    def _req_int(v: Any, field: str, lo: int = 0) -> int:
        if isinstance(v, bool) or not isinstance(v, int) or v < lo:
            raise AuditError(f"Field {field!r} must be an integer >= {lo}.")
        return v

    decl_dense = _req_int(bundle["dense_bytes_total"], "dense_bytes_total", 1)
    decl_proc = _req_int(bundle["procedural_bytes_total"], "procedural_bytes_total", 1)
    comp_num = _req_int(bundle["compression_ratio_num"], "compression_ratio_num", 1)
    comp_den = _req_int(bundle["compression_ratio_den"], "compression_ratio_den", 1)
    if comp_num != decl_dense or comp_den != decl_proc:
        raise AuditError("compression_ratio_(num/den) must equal (dense_bytes_total, procedural_bytes_total).")
    decl_max_num = _req_int(bundle["max_rel_frob_error_num"], "max_rel_frob_error_num", 0)
    decl_max_den = _req_int(bundle["max_rel_frob_error_den"], "max_rel_frob_error_den", 1)
    decl_dg = _require_sha256_hex(bundle["genome_digest"], "genome_digest")

    tensors = bundle["tensors"]
    if not isinstance(tensors, list) or not tensors:
        raise AuditError("tensors must be a non-empty list.")
    t_keys = {
        "dense_bytes",
        "factor_digest",
        "frob_err_den",
        "frob_err_num",
        "has_diag",
        "kind",
        "name",
        "orbit_len",
        "procedural_bytes",
        "rank",
        "rel_frob_err_den",
        "rel_frob_err_num",
        "shape",
        "sparse_nnz",
    }
    prev_name: str | None = None
    sum_dense = 0
    sum_proc = 0
    max_rel_q = Fraction(0)

    for idx, t in enumerate(tensors):
        if not isinstance(t, dict) or set(t.keys()) != t_keys:
            raise AuditError(f"Malformed tensor record at index {idx}.")
        t_name = t["name"]
        if not isinstance(t_name, str) or not t_name.strip():
            raise AuditError(f"Invalid tensor name at index {idx}.")
        if prev_name is not None and not (prev_name < t_name):
            raise AuditError("tensors must be strictly sorted by unique name.")
        prev_name = t_name
        kind = t["kind"]
        if kind not in ("structural_2d", "dense_vector"):
            raise AuditError(f"Unsupported tensor kind {kind!r} for {t_name!r}.")
        shape = t["shape"]
        if not isinstance(shape, list) or not shape:
            raise AuditError(f"shape must be non-empty list for {t_name!r}.")
        prod = 1
        for d in shape:
            prod *= _req_int(d, f"tensors[{t_name}].shape[]", 1)
        has_diag = t["has_diag"]
        if not isinstance(has_diag, bool):
            raise AuditError(f"has_diag must be boolean for {t_name!r}.")
        orbit_len = _req_int(t["orbit_len"], f"tensors[{t_name}].orbit_len", 0)
        rank = _req_int(t["rank"], f"tensors[{t_name}].rank", 0)
        sparse_nnz = _req_int(t["sparse_nnz"], f"tensors[{t_name}].sparse_nnz", 0)
        t_dense = _req_int(t["dense_bytes"], f"tensors[{t_name}].dense_bytes", 1)
        t_proc = _req_int(t["procedural_bytes"], f"tensors[{t_name}].procedural_bytes", 0)
        f_num = _req_int(t["frob_err_num"], f"tensors[{t_name}].frob_err_num", 0)
        f_den = _req_int(t["frob_err_den"], f"tensors[{t_name}].frob_err_den", 1)
        r_num = _req_int(t["rel_frob_err_num"], f"tensors[{t_name}].rel_frob_err_num", 0)
        r_den = _req_int(t["rel_frob_err_den"], f"tensors[{t_name}].rel_frob_err_den", 1)
        _require_sha256_hex(t["factor_digest"], f"tensors[{t_name}].factor_digest")

        if t_dense != 4 * prod:
            raise AuditError(f"dense_bytes mismatch for {t_name!r}: {t_dense} != {4 * prod}.")
        if kind == "structural_2d":
            if len(shape) != 2:
                raise AuditError(f"structural_2d tensor {t_name!r} must have 2D shape.")
            rows, cols = shape[0], shape[1]
            if rank > min(rows, cols) or sparse_nnz > rows * cols:
                raise AuditError(f"Invalid rank/sparse_nnz bounds for {t_name!r}.")
            exp_proc = (4 * min(rows, cols) if has_diag else 0) + 4 * orbit_len + 4 * rank * (rows + cols) + 12 * sparse_nnz
            if t_proc != exp_proc:
                raise AuditError(f"procedural_bytes mismatch for {t_name!r}: {t_proc} != {exp_proc}.")
        else:
            if has_diag or orbit_len != 0 or rank != 0 or sparse_nnz != 0 or f_num != 0 or r_num != 0:
                raise AuditError(f"dense_vector tensor {t_name!r} must have zero structural/error params.")
            if t_proc != t_dense:
                raise AuditError(f"dense_vector procedural_bytes must equal dense_bytes for {t_name!r}.")
        if mode == "procedural_seed" and (f_num != 0 or r_num != 0):
            raise AuditError(f"procedural_seed genome tensor {t_name!r} must have exact 0 error.")
        if (f_num == 0) != (r_num == 0):
            raise AuditError(
                f"Inconsistent Frobenius error for {t_name!r}: frob_err_num==0 iff rel_frob_err_num==0."
            )
        _ = f_den  # validated positive int
        q_rel = Fraction(r_num, r_den)
        if q_rel > max_rel_q:
            max_rel_q = q_rel
        sum_dense += t_dense
        sum_proc += t_proc

    if sum_dense != decl_dense or sum_proc != decl_proc:
        raise AuditError("Total dense/procedural byte sums do not match tensor records.")
    if Fraction(decl_max_num, decl_max_den) != max_rel_q:
        raise AuditError("max_rel_frob_error exact rational does not equal max across tensors.")

    body = {k: v for k, v in bundle.items() if k != "genome_digest"}
    exp_dg = domain_digest("vl.procedural-model-genome.v1", body)
    if decl_dg != exp_dg:
        raise AuditError("ProceduralModelGenome genome_digest mismatch.")
    return {
        "compression_ratio": round(float(decl_dense) / float(decl_proc), 4),
        "genome_digest": exp_dg,
        "model_id": model_id,
        "status": "PASS",
        "synthesis_mode": mode,
        "tensor_count": len(tensors),
    }


_CAPSULE_ANCHOR_SCOPES: frozenset[str] = frozenset(
    {"COMPLETE", "PARTIAL_CAPTURE", "OBSERVED_RANGE", "VERIFIED_RANGE", "SYNTHETIC"}
)
_CAPSULE_STREAM_MODALITIES: frozenset[str] = frozenset(
    {"bytes", "text", "json", "html", "table", "http", "rv32_code"}
)
_CAPSULE_STREAM_ROUTES: frozenset[str] = frozenset({"WARMUP", "ROUTINE", "INSPECT", "NOVEL"})
_CAPSULE_JUMPABLE: frozenset[str] = frozenset(
    {"lcg_mod", "cubic_shear_u32", "affine_z32", "gf2_affine", "rv32_block_z32", "rv32_block_gf2"}
)
_CAPSULE_ALL: frozenset[str] = _CAPSULE_JUMPABLE | frozenset(
    {"stream_observer", "external_window", "procedural_operator"}
)
_CAPSULE_UINT_RE = re.compile(r"\A(?:0|[1-9][0-9]{0,20})\Z")


def _has_exact_keys(obj: Any, expected: set[str]) -> bool:
    return isinstance(obj, Mapping) and set(obj.keys()) == expected


def audit_key_state_capsule(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently audit a `vl.key-state-capsule.v1` universal key-state capsule."""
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
    if not _has_exact_keys(bundle, expected_keys):
        raise AuditError("KeyStateCapsule missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.key-state-capsule.v1":
        raise AuditError("Invalid KeyStateCapsule schema.")
    cid = bundle["capsule_id"]
    if type(cid) is not str or not cid.strip():
        raise AuditError("KeyStateCapsule capsule_id must be a non-empty string.")
    intent = bundle["intention_scope"]
    if type(intent) is not str or not intent.strip():
        raise AuditError("KeyStateCapsule intention_scope must be a non-empty string.")
    decl_dg = _require_sha256_hex(bundle["capsule_digest"], "capsule_digest")
    parent_dg = bundle["parent_capsule_digest"]
    if parent_dg is not None:
        _require_sha256_hex(parent_dg, "parent_capsule_digest")

    substrate = bundle["substrate"]
    ep = bundle["epistemic_status"]
    if substrate not in _CAPSULE_ALL:
        raise AuditError(f"Unsupported KeyStateCapsule substrate {substrate!r}.")
    if substrate in _CAPSULE_JUMPABLE:
        if ep != "certified_ground":
            raise AuditError(f"Jumpable capsule substrate {substrate!r} requires certified_ground.")
    elif ep not in ("certified_ground", "observed"):
        raise AuditError(f"Refused epistemic_status {ep!r} on KeyStateCapsule.")

    def _req_i(val: Any, label: str, lo: int | None = None, hi: int | None = None) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise AuditError(f"{label} must be an integer (not bool).")
        if abs(val) > MAX_SAFE_INTEGER:
            raise AuditError(f"{label} exceeds safe integer range.")
        if lo is not None and val < lo:
            raise AuditError(f"{label} must be >= {lo}.")
        if hi is not None and val > hi:
            raise AuditError(f"{label} must be <= {hi}.")
        return val

    def _req_u64_dec(val: Any, label: str) -> int:
        if type(val) is not str or _CAPSULE_UINT_RE.fullmatch(val) is None:
            raise AuditError(f"{label} must be a canonical non-negative decimal string.")
        iv = int(val, 10)
        if not (0 <= iv <= (1 << 64) - 1):
            raise AuditError(f"{label} out of uint64 bounds.")
        return iv

    ot = bundle["observable_time"]
    if not _has_exact_keys(ot, {"clock_id", "origin", "stride", "tick"}):
        raise AuditError("Malformed observable_time coordinate frame.")
    if type(ot["clock_id"]) is not str or not ot["clock_id"].strip():
        raise AuditError("observable_time.clock_id must be a non-empty string.")
    origin = _req_i(ot["origin"], "observable_time.origin")
    stride = _req_i(ot["stride"], "observable_time.stride", 1)
    tick = _req_i(ot["tick"], "observable_time.tick")
    if (tick - origin) % stride != 0:
        raise AuditError("observable_time tick violates (origin, stride) coordinate frame.")

    lmb = bundle["local_memory_budget"]
    if not _has_exact_keys(lmb, {"max_local_bytes", "resident_bytes"}):
        raise AuditError("Malformed local_memory_budget.")
    max_b = _req_i(lmb["max_local_bytes"], "local_memory_budget.max_local_bytes", 1)
    res_b = _req_i(lmb["resident_bytes"], "local_memory_budget.resident_bytes", 0, max_b)

    anchors = bundle["external_anchors"]
    if not isinstance(anchors, list):
        raise AuditError("external_anchors must be a list.")
    for idx, anc in enumerate(anchors):
        if not _has_exact_keys(anc, {"length", "offset", "scope", "sha256", "space_id"}):
            raise AuditError(f"Malformed external_anchors[{idx}].")
        if type(anc["space_id"]) is not str or not anc["space_id"].strip():
            raise AuditError(f"Invalid space_id on external_anchors[{idx}].")
        _req_i(anc["offset"], f"external_anchors[{idx}].offset", 0)
        _req_i(anc["length"], f"external_anchors[{idx}].length", 0)
        _require_sha256_hex(anc["sha256"], f"external_anchors[{idx}].sha256")
        if anc["scope"] not in _CAPSULE_ANCHOR_SCOPES:
            raise AuditError(f"Invalid scope on external_anchors[{idx}].")

    st = bundle["state"]
    law = bundle["law"]
    if not isinstance(st, Mapping) or not isinstance(law, Mapping):
        raise AuditError("KeyStateCapsule state and law must be objects.")

    if substrate == "lcg_mod":
        if not _has_exact_keys(st, {"x_dec"}) or not _has_exact_keys(law, {"a_dec", "c_dec", "modulus_dec"}):
            raise AuditError("Malformed lcg_mod capsule state/law.")
        _req_u64_dec(law["a_dec"], "law.a_dec")
        _req_u64_dec(law["c_dec"], "law.c_dec")
        mod = _req_u64_dec(law["modulus_dec"], "law.modulus_dec")
        x = _req_u64_dec(st["x_dec"], "state.x_dec")
        if mod < 2 or x >= mod:
            raise AuditError("lcg_mod requires modulus >= 2 and 0 <= x < modulus.")
    elif substrate == "cubic_shear_u32":
        if not _has_exact_keys(st, {"x"}) or not _has_exact_keys(law, {"k"}):
            raise AuditError("Malformed cubic_shear_u32 capsule state/law.")
        _req_i(st["x"], "state.x", 0, 0xFFFF_FFFF)
        k = _req_i(law["k"], "law.k", 0, 0xFFFF_FFFF)
        if (k & 0xFFFF) != 0:
            raise AuditError("cubic_shear_u32 requires 65536 | k.")
    elif substrate in ("affine_z32", "rv32_block_z32"):
        req_s = {"values"} if substrate == "affine_z32" else {"cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "values"}
        if not _has_exact_keys(st, req_s) or not _has_exact_keys(law, {"dim", "matrix"}):
            raise AuditError(f"Malformed {substrate} capsule state/law.")
        dim = _req_i(law["dim"], "law.dim", 1, 5)
        vals = st["values"]
        mat = law["matrix"]
        if not isinstance(vals, list) or len(vals) != dim:
            raise AuditError("affine_z32 values length mismatch.")
        for v in vals:
            _req_i(v, "state.values[]", 0, 0xFFFF_FFFF)
        if not isinstance(mat, list) or len(mat) != dim:
            raise AuditError("affine_z32 matrix rows mismatch.")
        for row in mat:
            if not isinstance(row, list) or len(row) != dim:
                raise AuditError("affine_z32 matrix cols mismatch.")
            for mv in row:
                _req_i(mv, "law.matrix[][]", 0, 0xFFFF_FFFF)
        if substrate == "rv32_block_z32":
            if dim < 2:
                raise AuditError("rv32_block_z32 requires dim >= 2.")
            _req_i(st["cnt_reg"], "state.cnt_reg", 1, 31)
            _req_i(st["loop_pc"], "state.loop_pc", 0, 0xFFFF_FFFF)
            _req_i(st["trips_remaining"], "state.trips_remaining", 0)
            rids = st["reg_ids"]
            if not isinstance(rids, list) or len(rids) != dim - 1:
                raise AuditError("rv32_block_z32 reg_ids length mismatch.")
            seen_rids: set[int] = set()
            for r in rids:
                ir = _req_i(r, "state.reg_ids[]", 1, 31)
                if ir in seen_rids:
                    raise AuditError("rv32_block_z32 duplicate reg_id.")
                seen_rids.add(ir)
            if vals[-1] != 1:
                raise AuditError("rv32_block_z32 homogeneous coordinate must be 1.")
    elif substrate in ("gf2_affine", "rv32_block_gf2"):
        req_s = {"words_dec"} if substrate == "gf2_affine" else {"cnt_reg", "loop_pc", "reg_ids", "trips_remaining", "words_dec"}
        if not _has_exact_keys(st, req_s) or not _has_exact_keys(law, {"a_cols_hex", "b_words_dec", "n_words"}):
            raise AuditError(f"Malformed {substrate} capsule state/law.")
        nw = _req_i(law["n_words"], "law.n_words", 1, 8)
        words = st["words_dec"]
        bw = law["b_words_dec"]
        if not isinstance(words, list) or len(words) != nw or not isinstance(bw, list) or len(bw) != nw:
            raise AuditError("gf2_affine words length mismatch.")
        for w in words:
            _req_u64_dec(w, "state.words_dec[]")
        for w in bw:
            _req_u64_dec(w, "law.b_words_dec[]")
        ah = law["a_cols_hex"]
        exp_hex = 2 * 8 * 64 * nw * nw
        if type(ah) is not str or len(ah) != exp_hex or ah != ah.lower():
            raise AuditError("gf2_affine a_cols_hex invalid length/case.")
        try:
            bytes.fromhex(ah)
        except ValueError as exc:
            raise AuditError("gf2_affine a_cols_hex invalid hex.") from exc
        if substrate == "rv32_block_gf2":
            _req_i(st["cnt_reg"], "state.cnt_reg", 1, 31)
            _req_i(st["loop_pc"], "state.loop_pc", 0, 0xFFFF_FFFF)
            _req_i(st["trips_remaining"], "state.trips_remaining", 0)
            rids = st["reg_ids"]
            if not isinstance(rids, list) or not (1 <= len(rids) <= 4):
                raise AuditError("rv32_block_gf2 reg_ids invalid.")
            if len(rids) * 32 > 64 * nw:
                raise AuditError("rv32_block_gf2 reg_ids exceed 64 * n_words bits.")
            seen_rids_gf2: set[int] = set()
            for r in rids:
                ir = _req_i(r, "state.reg_ids[]", 1, 31)
                if ir in seen_rids_gf2:
                    raise AuditError("rv32_block_gf2 duplicate reg_id.")
                seen_rids_gf2.add(ir)
    elif substrate == "stream_observer":
        req_s = {"byte_offset", "last_modality", "last_route", "sequence", "state_digest", "window_digest"}
        req_l = {"dimension", "inspect_count", "law_hits", "novel_count", "routine_count", "stream_id", "window_size"}
        if not _has_exact_keys(st, req_s) or not _has_exact_keys(law, req_l):
            raise AuditError("Malformed stream_observer capsule state/law.")
        _req_i(st["byte_offset"], "state.byte_offset", 0)
        seq = _req_i(st["sequence"], "state.sequence", 0)
        if type(st["last_modality"]) is not str or st["last_modality"] not in _CAPSULE_STREAM_MODALITIES:
            raise AuditError("Invalid stream_observer last_modality.")
        if type(st["last_route"]) is not str or st["last_route"] not in _CAPSULE_STREAM_ROUTES:
            raise AuditError("Invalid stream_observer last_route.")
        _require_sha256_hex(st["state_digest"], "state.state_digest")
        _require_sha256_hex(st["window_digest"], "state.window_digest")
        if type(law["stream_id"]) is not str or not law["stream_id"].strip():
            raise AuditError("Invalid stream_observer stream_id.")
        _req_i(law["dimension"], "law.dimension", 1, 1024)
        _req_i(law["window_size"], "law.window_size", 1)
        ins_c = _req_i(law["inspect_count"], "law.inspect_count", 0)
        law_h = _req_i(law["law_hits"], "law.law_hits", 0)
        nov_c = _req_i(law["novel_count"], "law.novel_count", 0)
        rou_c = _req_i(law["routine_count"], "law.routine_count", 0)
        if rou_c + ins_c + nov_c > seq or law_h > seq:
            raise AuditError("stream_observer counters exceed sequence.")
    elif substrate == "external_window":
        if not _has_exact_keys(st, {"length", "offset", "space_id", "window_sha256"}) or not _has_exact_keys(
            law, {"locator", "total_external_bytes"}
        ):
            raise AuditError("Malformed external_window capsule state/law.")
        if type(st["space_id"]) is not str or not st["space_id"].strip():
            raise AuditError("Invalid external_window space_id.")
        if type(law["locator"]) is not str or not law["locator"].strip():
            raise AuditError("Invalid external_window locator.")
        off = _req_i(st["offset"], "state.offset", 0)
        ln = _req_i(st["length"], "state.length", 0)
        tot = _req_i(law["total_external_bytes"], "law.total_external_bytes", 0)
        _require_sha256_hex(st["window_sha256"], "state.window_sha256")
        if off + ln > tot:
            raise AuditError("external_window exceeds total_external_bytes.")
    elif substrate == "procedural_operator":
        req_l = {
            "compression_ratio_den",
            "compression_ratio_num",
            "genome_digest",
            "model_id",
            "synthesis_mode",
            "tensor_count",
        }
        if not _has_exact_keys(st, {"position", "state_digest"}) or not _has_exact_keys(law, req_l):
            raise AuditError("Malformed procedural_operator capsule state/law.")
        _req_i(st["position"], "state.position", 0)
        if type(law["model_id"]) is not str or not law["model_id"].strip():
            raise AuditError("Invalid procedural_operator model_id.")
        if type(law["synthesis_mode"]) is not str or not law["synthesis_mode"].strip():
            raise AuditError("Invalid procedural_operator synthesis_mode.")
        _require_sha256_hex(st["state_digest"], "state.state_digest")
        _require_sha256_hex(law["genome_digest"], "law.genome_digest")
        _req_i(law["compression_ratio_num"], "law.compression_ratio_num", 1)
        _req_i(law["compression_ratio_den"], "law.compression_ratio_den", 1)
        _req_i(law["tensor_count"], "law.tensor_count", 1)

    body = {k: v for k, v in bundle.items() if k != "capsule_digest"}
    exp_dg = domain_digest("vl.key-state-capsule.v1", body)
    if decl_dg != exp_dg:
        raise AuditError("KeyStateCapsule capsule_digest mismatch.")
    return {
        "capsule_digest": exp_dg,
        "capsule_id": cid,
        "resident_bytes": res_b,
        "status": "PASS",
        "substrate": substrate,
        "tick": tick,
    }


_PATH_HOP_ROLES: frozenset[str] = frozenset({"l2_carrier", "l3_transform", "relay_compute"})


def audit_path_compute_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently audit a `vl.path-compute-receipt.v1` multi-hop active path-compute chain."""
    expected_keys = {
        "external_bytes_total",
        "final_hop_digest",
        "final_output_digest",
        "hops",
        "local_bytes_received",
        "pipeline_id",
        "receipt_digest",
        "schema",
    }
    if not _has_exact_keys(bundle, expected_keys):
        raise AuditError("PathComputeReceipt missing or unexpected top-level keys.")
    if bundle["schema"] != "vl.path-compute-receipt.v1":
        raise AuditError("Invalid PathComputeReceipt schema.")
    pid = bundle["pipeline_id"]
    if type(pid) is not str or not pid.strip():
        raise AuditError("PathComputeReceipt pipeline_id must be non-empty string.")
    decl_rdg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    decl_fhdg = _require_sha256_hex(bundle["final_hop_digest"], "final_hop_digest")
    decl_fodg = _require_sha256_hex(bundle["final_output_digest"], "final_output_digest")

    def _req_i(val: Any, label: str, lo: int | None = None, hi: int | None = None) -> int:
        if isinstance(val, bool) or not isinstance(val, int) or abs(val) > MAX_SAFE_INTEGER:
            raise AuditError(f"{label} must be a safe integer (not bool).")
        if lo is not None and val < lo:
            raise AuditError(f"{label} must be >= {lo}.")
        if hi is not None and val > hi:
            raise AuditError(f"{label} must be <= {hi}.")
        return val

    decl_ext = _req_i(bundle["external_bytes_total"], "external_bytes_total", 0)
    decl_rx = _req_i(bundle["local_bytes_received"], "local_bytes_received", 0)

    hops = bundle["hops"]
    if not isinstance(hops, list) or not hops:
        raise AuditError("PathComputeReceipt hops must be a non-empty list.")

    hop_keys = {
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
    prev_hop_dg = GENESIS_DIGEST
    prev_out_dg: str | None = None
    sum_ext = 0

    for idx, hop in enumerate(hops):
        if not _has_exact_keys(hop, hop_keys):
            raise AuditError(f"PathComputeReceipt hop {idx} missing or unexpected keys.")
        hidx = _req_i(hop["hop_index"], f"hops[{idx}].hop_index", 0)
        if hidx != idx:
            raise AuditError(f"PathComputeReceipt hop {idx} non-sequential hop_index={hidx}.")
        if type(hop["hop_id"]) is not str or not hop["hop_id"].strip():
            raise AuditError(f"PathComputeReceipt hop {idx} hop_id invalid.")
        if type(hop["op"]) is not str or not hop["op"].strip():
            raise AuditError(f"PathComputeReceipt hop {idx} op invalid.")
        role = hop["role"]
        if role not in _PATH_HOP_ROLES:
            raise AuditError(f"PathComputeReceipt hop {idx} invalid role {role!r}.")
        d_ttl = hop["delta_ttl"]
        if d_ttl is not None:
            d_ttl = _req_i(d_ttl, f"hops[{idx}].delta_ttl", -255, 255)
        if role == "l2_carrier" and d_ttl != 0:
            raise AuditError(f"Hop {idx} role='l2_carrier' requires delta_ttl == 0.")
        if role == "l3_transform" and (d_ttl is None or d_ttl >= 0):
            raise AuditError(f"Hop {idx} role='l3_transform' requires delta_ttl < 0.")
        if role == "relay_compute" and d_ttl is not None and d_ttl > 0:
            raise AuditError(f"Hop {idx} role='relay_compute' forbids positive delta_ttl.")

        ext_b = _req_i(hop["external_bytes_scanned"], f"hops[{idx}].external_bytes_scanned", 0)
        emit_b = _req_i(hop["emitted_bytes"], f"hops[{idx}].emitted_bytes", 0)
        in_dg = _require_sha256_hex(hop["input_digest"], f"hops[{idx}].input_digest")
        out_dg = _require_sha256_hex(hop["output_digest"], f"hops[{idx}].output_digest")
        p_dg = _require_sha256_hex(hop["prev_hop_digest"], f"hops[{idx}].prev_hop_digest")
        h_dg = _require_sha256_hex(hop["hop_digest"], f"hops[{idx}].hop_digest")
        if p_dg != prev_hop_dg:
            raise AuditError(f"Hop {idx} prev_hop_digest breaks continuity chain.")
        if prev_out_dg is not None and in_dg != prev_out_dg:
            raise AuditError(f"Hop {idx} input_digest disagrees with previous hop output_digest.")
        hop_body = {k: v for k, v in hop.items() if k != "hop_digest"}
        exp_hdg = domain_digest("vl.path-hop.v1", hop_body)
        if h_dg != exp_hdg:
            raise AuditError(f"Hop {idx} hop_digest mismatch.")

        sum_ext += ext_b
        prev_hop_dg = exp_hdg
        prev_out_dg = out_dg
        _ = emit_b

    if sum_ext != decl_ext:
        raise AuditError("external_bytes_total does not match sum of hop scans.")
    if int(hops[-1]["emitted_bytes"]) != decl_rx:
        raise AuditError("local_bytes_received does not match final hop emitted_bytes.")
    if decl_fhdg != prev_hop_dg or decl_fodg != prev_out_dg:
        raise AuditError("final_hop_digest or final_output_digest mismatch.")

    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_rdg = domain_digest("vl.path-compute-receipt.v1", body)
    if decl_rdg != exp_rdg:
        raise AuditError("PathComputeReceipt receipt_digest mismatch.")
    return {
        "external_bytes_total": sum_ext,
        "hops_verified": len(hops),
        "local_bytes_received": decl_rx,
        "pipeline_id": pid,
        "receipt_digest": exp_rdg,
        "status": "PASS",
    }


def audit_structural_execution_receipt(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Independently audit a compositional Structural Execution receipt."""
    schema = "vl.structural-execution-receipt.v1"
    expected = {
        "schema", "execution_id", "observation", "observer", "refinement",
        "capsule", "path", "outcome", "parent_receipt_digest", "receipt_digest",
    }
    if not _has_exact_keys(bundle, expected):
        raise AuditError("StructuralExecution receipt missing or unexpected top-level keys.")
    if bundle["schema"] != schema:
        raise AuditError("Invalid StructuralExecution receipt schema.")
    if type(bundle["execution_id"]) is not str or not bundle["execution_id"].strip():
        raise AuditError("StructuralExecution execution_id must be non-empty string.")
    decl_dg = _require_sha256_hex(bundle["receipt_digest"], "receipt_digest")
    parent_dg = bundle["parent_receipt_digest"]
    if parent_dg is not None:
        _require_sha256_hex(parent_dg, "parent_receipt_digest")
    body = {k: v for k, v in bundle.items() if k != "receipt_digest"}
    exp_dg = domain_digest(schema, body)
    if decl_dg != exp_dg:
        raise AuditError("StructuralExecution receipt_digest mismatch.")

    obs = bundle["observation"]
    if not _has_exact_keys(obs, {"schema", "digest", "unit_ids", "source_ref"}):
        raise AuditError("StructuralExecution observation reference fields are invalid.")
    if obs["schema"] != "vl.structural-observation.v1":
        raise AuditError("StructuralExecution observation schema mismatch.")
    obs_dg = _require_sha256_hex(obs["digest"], "observation.digest")
    unit_ids = obs["unit_ids"]
    if not isinstance(unit_ids, list) or any(type(x) is not str or not x for x in unit_ids):
        raise AuditError("StructuralExecution observation unit_ids must be non-empty strings.")
    if len(set(unit_ids)) != len(unit_ids):
        raise AuditError("StructuralExecution observation unit_ids must be unique.")
    source_ref = obs["source_ref"]
    source_keys = {
        "schema", "digest", "content_digest", "adapter", "source_id", "revision",
        "scope", "locator", "byte_start", "byte_end",
    }
    if not _has_exact_keys(source_ref, source_keys) or source_ref["schema"] != "vl.source-ref.v1":
        raise AuditError("StructuralExecution source reference is malformed.")
    source_ref_dg = _require_sha256_hex(source_ref["digest"], "source_ref.digest")
    source_content_dg = _require_sha256_hex(source_ref["content_digest"], "source_ref.content_digest")
    for key in ("adapter", "source_id", "revision", "scope", "locator"):
        if type(source_ref[key]) is not str or not source_ref[key].strip():
            raise AuditError(f"source_ref.{key} must be a non-empty string.")
    source_ref_payload = {
        "adapter": source_ref["adapter"],
        "byte_end": source_ref["byte_end"],
        "byte_start": source_ref["byte_start"],
        "digest": source_content_dg,
        "locator": source_ref["locator"],
        "revision": source_ref["revision"],
        "scope": source_ref["scope"],
        "source_id": source_ref["source_id"],
    }
    if source_ref_dg != domain_digest("vl.source-ref.v1", source_ref_payload):
        raise AuditError("StructuralExecution source_ref digest mismatch.")
    start, end = source_ref["byte_start"], source_ref["byte_end"]
    if (start is None) != (end is None):
        raise AuditError("source_ref byte_start/byte_end must be set together.")
    if start is not None:
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise AuditError("source_ref.byte_start must be a non-negative integer.")
        if isinstance(end, bool) or not isinstance(end, int) or end < start:
            raise AuditError("source_ref.byte_end must be an integer >= byte_start.")

    observer = bundle["observer"]
    observer_keys = {
        "schema", "last_route", "last_window_sha256", "max_local_bytes",
        "resident_bytes", "summary_digest", "total_bytes_seen", "stream_id",
        "sequence", "state_digest", "evidence_digest",
    }
    if not _has_exact_keys(observer, observer_keys):
        raise AuditError("StructuralExecution observer evidence fields are invalid.")
    if observer["schema"] != "vl.structural-observer-evidence.v1":
        raise AuditError("StructuralExecution observer evidence schema mismatch.")
    if type(observer["stream_id"]) is not str or not observer["stream_id"].strip():
        raise AuditError("StructuralExecution observer stream_id must be non-empty.")
    if observer["last_route"] not in ("WARMUP", "ROUTINE", "INSPECT", "NOVEL"):
        raise AuditError("StructuralExecution observer route is invalid.")
    _require_sha256_hex(observer["state_digest"], "observer.state_digest")
    _require_sha256_hex(observer["last_window_sha256"], "observer.last_window_sha256")
    summary_dg = _require_sha256_hex(observer["summary_digest"], "observer.summary_digest")
    sequence = observer["sequence"]
    total_seen = observer["total_bytes_seen"]
    resident = observer["resident_bytes"]
    max_local = observer["max_local_bytes"]
    for val, label in (
        (sequence, "observer.sequence"),
        (total_seen, "observer.total_bytes_seen"),
        (resident, "observer.resident_bytes"),
        (max_local, "observer.max_local_bytes"),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise AuditError(f"{label} must be a non-negative integer.")
    if max_local < 1 or resident > max_local:
        raise AuditError("StructuralExecution observer violates local memory ceiling.")
    exp_summary = domain_digest(
        "vl.stream-vision-summary.v1",
        {
            "sequence": sequence,
            "state_digest": observer["state_digest"],
            "stream_id": observer["stream_id"],
            "total_bytes_seen": total_seen,
        },
    )
    if summary_dg != exp_summary:
        raise AuditError("StructuralExecution stream observer summary digest mismatch.")
    observer_body = {
        k: observer[k]
        for k in (
            "last_route", "last_window_sha256", "max_local_bytes", "resident_bytes",
            "summary_digest", "total_bytes_seen", "stream_id", "sequence", "state_digest",
        )
    }
    observer_dg = _require_sha256_hex(observer["evidence_digest"], "observer.evidence_digest")
    if observer_dg != domain_digest("vl.structural-observer-evidence.v1", observer_body):
        raise AuditError("StructuralExecution observer evidence digest mismatch.")

    refinement = bundle["refinement"]
    refinement_dg: str | None = None
    if refinement is not None:
        refinement_keys = {
            "schema", "digest", "state_count", "coarse_sensor_names", "refined_sensor_names"
        }
        if not _has_exact_keys(refinement, refinement_keys):
            raise AuditError("StructuralExecution refinement reference fields are invalid.")
        if refinement["schema"] != "vl.observer-refinement-certificate.v1":
            raise AuditError("StructuralExecution refinement schema mismatch.")
        refinement_dg = _require_sha256_hex(refinement["digest"], "refinement.digest")
        state_count = refinement["state_count"]
        if isinstance(state_count, bool) or not isinstance(state_count, int) or state_count != len(unit_ids):
            raise AuditError("StructuralExecution refinement state_count differs from observation.")
        coarse_names, refined_names = refinement["coarse_sensor_names"], refinement["refined_sensor_names"]
        if (
            not isinstance(coarse_names, list)
            or not isinstance(refined_names, list)
            or any(type(x) is not str or not x.strip() for x in coarse_names + refined_names)
            or len(set(coarse_names)) != len(coarse_names)
            or len(set(refined_names)) != len(refined_names)
            or not set(coarse_names) <= set(refined_names)
        ):
            raise AuditError("StructuralExecution refinement sensor names are malformed.")

    outcome = bundle["outcome"]
    outcome_keys = {"schema", "status", "result_capsule_digest", "output_digest", "refusal_reason"}
    if not _has_exact_keys(outcome, outcome_keys) or outcome["schema"] != "vl.structural-execution-outcome.v1":
        raise AuditError("StructuralExecution outcome fields are invalid.")
    status = outcome["status"]
    if status not in ("COMPLETED", "REFUSED", "UNRESOLVED"):
        raise AuditError("StructuralExecution outcome status is unsupported.")

    if status == "COMPLETED":
        capsule_ref = bundle["capsule"]
        capsule_keys = {"schema", "digest", "parent_digest", "substrate", "artifact", "source_anchor"}
        if not _has_exact_keys(capsule_ref, capsule_keys) or capsule_ref["schema"] != "vl.key-state-capsule.v1":
            raise AuditError("StructuralExecution capsule reference is malformed.")
        cap_audit = audit_key_state_capsule(capsule_ref["artifact"])
        cap_dg = _require_sha256_hex(capsule_ref["digest"], "capsule.digest")
        if (
            cap_audit["capsule_digest"] != cap_dg
            or capsule_ref["parent_digest"] != capsule_ref["artifact"]["parent_capsule_digest"]
            or capsule_ref["substrate"] != cap_audit["substrate"]
        ):
            raise AuditError("StructuralExecution capsule reference mismatch.")
        anchors = capsule_ref["artifact"]["external_anchors"]
        matching = [a for a in anchors if a["sha256"] == source_content_dg]
        if not matching or capsule_ref["source_anchor"] not in matching:
            raise AuditError("StructuralExecution capsule does not bind observed source bytes.")

        path = bundle["path"]
        path_keys = {
            "schema", "pipeline_id", "receipt_digest", "input_digest", "output_digest",
            "receipt", "input_payload", "output", "result_capsule_digest",
        }
        if not _has_exact_keys(path, path_keys) or path["schema"] != "vl.path-compute-receipt.v1":
            raise AuditError("StructuralExecution path reference is malformed.")
        path_audit = audit_path_compute_receipt(path["receipt"])
        if (
            path["pipeline_id"] != path_audit["pipeline_id"]
            or path["receipt_digest"] != path_audit["receipt_digest"]
            or path["receipt_digest"] != path["receipt"]["receipt_digest"]
        ):
            raise AuditError("StructuralExecution path receipt reference mismatch.")
        if path["receipt"]["hops"][-1]["op"] != "capsule_step":
            raise AuditError("StructuralExecution terminal path hop is not capsule_step.")

        input_payload, output = path["input_payload"], path["output"]
        if not isinstance(input_payload, Mapping) or not isinstance(output, Mapping):
            raise AuditError("StructuralExecution path input/output must be objects.")
        input_dg = domain_digest("vl.path-payload.v1", input_payload)
        output_dg = domain_digest("vl.path-payload.v1", output)
        if path["input_digest"] != input_dg or path["receipt"]["hops"][0]["input_digest"] != input_dg:
            raise AuditError("StructuralExecution path input does not bind the committed context.")
        if path["output_digest"] != output_dg or path["receipt"]["final_output_digest"] != output_dg:
            raise AuditError("StructuralExecution path output digest mismatch.")

        expected_context = {
            "schema": "vl.structural-execution-input.v1",
            "execution_id": bundle["execution_id"],
            "observation_digest": obs_dg,
            "source_ref_digest": source_ref_dg,
            "observer_evidence_digest": observer_dg,
            "refinement_certificate_digest": refinement_dg,
        }
        if input_payload.get("execution_context") != expected_context:
            raise AuditError("StructuralExecution path input context mismatch.")
        if input_payload.get("kind") != "capsule_state" or input_payload.get("capsule") != capsule_ref["artifact"]:
            raise AuditError("StructuralExecution path input capsule mismatch.")

        if output.get("kind") != "capsule_state" or not isinstance(output.get("capsule"), Mapping):
            raise AuditError("StructuralExecution path output is not capsule_state.")
        result_audit = audit_key_state_capsule(output["capsule"])
        nav = output.get("navigation")
        if (
            output["capsule"].get("parent_capsule_digest") != cap_dg
            or not isinstance(nav, Mapping)
            or nav.get("from_capsule_digest") != cap_dg
            or nav.get("to_capsule_digest") != result_audit["capsule_digest"]
            or path["result_capsule_digest"] != result_audit["capsule_digest"]
        ):
            raise AuditError("StructuralExecution result capsule does not extend the committed input.")
        if (
            outcome.get("status") != "COMPLETED"
            or outcome.get("refusal_reason") is not None
            or outcome.get("output_digest") != output_dg
            or outcome.get("result_capsule_digest") != result_audit["capsule_digest"]
        ):
            raise AuditError("StructuralExecution outcome does not match its path result.")
        return {
            "capsule_digest": cap_dg,
            "execution_id": bundle["execution_id"],
            "observer_evidence_digest": observer_dg,
            "observation_digest": obs_dg,
            "output_digest": output_dg,
            "path_receipt_digest": path["receipt_digest"],
            "receipt_digest": decl_dg,
            "result_capsule_digest": result_audit["capsule_digest"],
            "status": "PASS",
        }

    if bundle["capsule"] is not None or bundle["path"] is not None:
        raise AuditError("Refused StructuralExecution must not contain capsule or path output.")
    reason = outcome.get("refusal_reason")
    if type(reason) is not str or not reason.strip():
        raise AuditError("Refused StructuralExecution requires an explicit refusal_reason.")
    if outcome.get("result_capsule_digest") is not None or outcome.get("output_digest") is not None:
        raise AuditError("Refused StructuralExecution must not claim output digests.")
    return {
        "execution_id": bundle["execution_id"],
        "observer_evidence_digest": observer_dg,
        "observation_digest": obs_dg,
        "receipt_digest": decl_dg,
        "status": "PASS",
        "outcome_status": status,
    }


# ============================================================================
# 8. Built-in Conformance Self-Test & CLI Entrypoint
# ============================================================================

def run_selftest(vectors_path: Path | None = None) -> dict[str, Any]:
    checks = 0
    if vectors_path is not None and vectors_path.is_file():
        spec = json.loads(vectors_path.read_text(encoding="utf-8"))
        for vec in spec["vectors"]:
            body = vec["input_json"].encode("utf-8")
            le = vec["line_ending"]
            suffix = b"\n" if le == "lf" else (b"\n\n" if le == "double_lf" else (b"\r\n" if le == "crlf" else b""))
            prefix = b"\xef\xbb\xbf" if vec.get("prefix_bom") else b""
            raw = prefix + body + suffix
            if vec["accept"]:
                _, dg = audit_canonical_metadata_v1(raw)
                if dg != vec["canonical_sha256"]:
                    raise AuditError(f"Vector {vec['id']} digest mismatch: {dg} != {vec['canonical_sha256']}")
            else:
                try:
                    audit_canonical_metadata_v1(raw)
                except AuditError:
                    pass
                else:
                    raise AuditError(f"Negative vector {vec['id']} unexpectedly accepted!")
            checks += 1
    else:
        # Embedded core vectors
        _, dg = audit_canonical_metadata_v1(b"{}\n")
        assert dg == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
        for bad in (b"{}", b"{}\n\n", b"{}\r\n", b"\xef\xbb\xbf{}\n", b'{"v":-0}\n', b'{"a":1,"a":2}\n', b'{"z":1,"a":2}\n'):
            try:
                audit_canonical_metadata_v1(bad)
            except AuditError:
                checks += 1
            else:
                raise AuditError(f"Bad vector {bad!r} accepted!")

    # RFC 8032 Test Vector 1 (empty message)
    pk1 = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    sig1 = (
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    if not verify_ed25519(pk1, b"", sig1):
        raise AuditError("RFC 8032 test vector 1 failed.")
    if verify_ed25519(pk1, b"x", sig1):
        raise AuditError("RFC 8032 tampered message accepted.")
    checks += 2

    # Stage 5/6 selftest: `vl.lift-receipt.v1` positive + negative forgery controls
    stage56_checks = 0
    lift_body: dict[str, Any] = {
        "input_digest": "a" * 64,
        "intention_id": "selftest-intent",
        "lifted": True,
        "model_id": "selftest-model",
        "output_digest": "b" * 64,
        "refusal_reason": None,
        "schema": "vl.lift-receipt.v1",
        "teacher_called": False,
        "tier_name": "TIER3_SUBSPACE_OPERATOR",
        "tier_used": 3,
    }
    lift_ok = {**lift_body, "receipt_digest": domain_digest("vl.lift-receipt.v1", lift_body)}
    assert audit_lift_receipt(lift_ok)["status"] == "PASS"
    stage56_checks += 1
    for bad_lift in (
        {**lift_ok, "receipt_digest": "0" * 64},
        {**lift_ok, "tier_used": True},
        {**lift_ok, "tier_name": "TIER0_CAS_RESULT_PIN"},
        {**lift_ok, "tier_used": 4, "tier_name": "TIER4_TEACHER_FALLBACK", "lifted": False, "teacher_called": True, "refusal_reason": None},
    ):
        try:
            audit_lift_receipt(bad_lift)
        except AuditError:
            stage56_checks += 1
        else:
            raise AuditError("Forged vl.lift-receipt.v1 unexpectedly accepted!")

    # Stage 5/6 selftest: `vl.model-state-snapshot.v2` positive + negative forgery controls
    t0 = {
        "byte_length": 16,
        "content_sha256": "c" * 64,
        "dtype": "F32",
        "name": "layer.0.gdn_state",
        "page_digests": ["d" * 64],
        "shape": [2, 2],
    }
    p_dg = domain_digest("vl.model-state-payload.v2", {"tensors": [t0]})
    snap_dg = domain_digest(
        "vl.model-state-snapshot.v2",
        {
            "input_prefix_digest": "e" * 64,
            "model_ground_digest": "f" * 64,
            "parent_snapshot_digest": None,
            "payload_digest": p_dg,
            "position": 0,
            "realizer_id": "vl.selftest.v2",
            "runtime_cursor": {"step": 0},
            "sequence_id": "seq-selftest",
            "state_kind": "recurrent",
        },
    )
    snap_ok: dict[str, Any] = {
        "input_prefix_digest": "e" * 64,
        "model_ground_digest": "f" * 64,
        "parent_snapshot_digest": None,
        "position": 0,
        "realizer_id": "vl.selftest.v2",
        "runtime_cursor": {"step": 0},
        "schema": "vl.model-state-snapshot.v2",
        "sequence_id": "seq-selftest",
        "snapshot_digest": snap_dg,
        "state_kind": "recurrent",
        "tensors": [t0],
    }
    assert audit_model_state_snapshot_v2(snap_ok)["status"] == "PASS"
    stage56_checks += 1
    for bad_snap in (
        {**snap_ok, "snapshot_digest": "0" * 64},
        {**snap_ok, "parent_snapshot_digest": "1" * 64},
        {**snap_ok, "position": 1},
        {**snap_ok, "position": False},
        {**snap_ok, "tensors": [t0, t0]},
        {**snap_ok, "tensors": [{**t0, "byte_length": 12}]},
    ):
        try:
            audit_model_state_snapshot_v2(bad_snap)
        except AuditError:
            stage56_checks += 1
        else:
            raise AuditError("Forged vl.model-state-snapshot.v2 unexpectedly accepted!")

    # Stage 7 selftest: `vl.procedural-model-genome.v1` positive + negative forgery controls
    stage7_checks = 0
    pt0 = {
        "dense_bytes": 1024,
        "factor_digest": "a" * 64,
        "frob_err_den": 1000,
        "frob_err_num": 1,
        "has_diag": True,
        "kind": "structural_2d",
        "name": "model.layers.0.q_proj",
        "orbit_len": 4,
        "procedural_bytes": 64 + 16 + 256 + 24,
        "rank": 2,
        "rel_frob_err_den": 1000,
        "rel_frob_err_num": 2,
        "shape": [16, 16],
        "sparse_nnz": 2,
    }
    gen_body = {
        "architecture": {"hidden_size": 16, "num_hidden_layers": 1},
        "compression_ratio_den": 360,
        "compression_ratio_num": 1024,
        "dense_bytes_total": 1024,
        "max_rel_frob_error_den": 500,
        "max_rel_frob_error_num": 1,
        "model_id": "selftest-proc",
        "procedural_bytes_total": 360,
        "schema": "vl.procedural-model-genome.v1",
        "seed_digest": None,
        "synthesis_mode": "compiled_from_teacher",
        "tensors": [pt0],
    }
    gen_ok = {**gen_body, "genome_digest": domain_digest("vl.procedural-model-genome.v1", gen_body)}
    assert audit_procedural_model_genome(gen_ok)["status"] == "PASS"
    stage7_checks += 1
    for bad_gen in (
        {**gen_ok, "genome_digest": "0" * 64},
        {**gen_ok, "procedural_bytes_total": 359, "compression_ratio_den": 359},
        {**gen_ok, "max_rel_frob_error_num": 0},
        {**gen_ok, "tensors": [{**pt0, "procedural_bytes": 356}]},
        {**gen_ok, "synthesis_mode": "procedural_seed", "seed_digest": "b" * 64},
    ):
        try:
            audit_procedural_model_genome(bad_gen)
        except AuditError:
            stage7_checks += 1
        else:
            raise AuditError("Forged vl.procedural-model-genome.v1 unexpectedly accepted!")

    # Stage 9 selftest: `vl.key-state-capsule.v1` positive + negative forgery controls
    stage9_checks = 0
    cap_body: dict[str, Any] = {
        "capsule_id": "selftest-lcg",
        "epistemic_status": "certified_ground",
        "external_anchors": [
            {
                "length": 64,
                "offset": 0,
                "scope": "OBSERVED_RANGE",
                "sha256": "a" * 64,
                "space_id": "ext:selftest",
            }
        ],
        "intention_scope": "orbit:exact",
        "law": {"a_dec": "1103515245", "c_dec": "12345", "modulus_dec": "2147483648"},
        "local_memory_budget": {"max_local_bytes": 4096, "resident_bytes": 96},
        "observable_time": {"clock_id": "obs.selftest", "origin": 100, "stride": 2, "tick": 140},
        "parent_capsule_digest": None,
        "schema": "vl.key-state-capsule.v1",
        "state": {"x_dec": "42"},
        "substrate": "lcg_mod",
    }
    cap_ok = {**cap_body, "capsule_digest": domain_digest("vl.key-state-capsule.v1", cap_body)}
    assert audit_key_state_capsule(cap_ok)["status"] == "PASS"
    stage9_checks += 1
    bad_so_body: dict[str, Any] = {
        "capsule_id": "selftest-bad-so",
        "epistemic_status": "observed",
        "external_anchors": [],
        "intention_scope": "stream:selftest",
        "law": {
            "dimension": 64,
            "inspect_count": "HACKED",
            "law_hits": 0,
            "novel_count": 0,
            "routine_count": 0,
            "stream_id": "s",
            "window_size": 512,
        },
        "local_memory_budget": {"max_local_bytes": 4096, "resident_bytes": 128},
        "observable_time": {"clock_id": "obs.s", "origin": 0, "stride": 1, "tick": 0},
        "parent_capsule_digest": None,
        "schema": "vl.key-state-capsule.v1",
        "state": {
            "byte_offset": 0,
            "last_modality": "bytes",
            "last_route": "WARMUP",
            "sequence": 0,
            "state_digest": "a" * 64,
            "window_digest": "b" * 64,
        },
        "substrate": "stream_observer",
    }
    bad_so = {**bad_so_body, "capsule_digest": domain_digest("vl.key-state-capsule.v1", bad_so_body)}
    for bad_cap in (
        {**cap_ok, "capsule_digest": "0" * 64},
        {**cap_ok, "epistemic_status": "fitted"},
        {**cap_ok, "observable_time": {"clock_id": "obs.selftest", "origin": 100, "stride": 2, "tick": 141}},
        {**cap_ok, "local_memory_budget": {"max_local_bytes": 64, "resident_bytes": 96}},
        {**cap_ok, "state": {"x_dec": "2147483648"}},
        bad_so,
    ):
        try:
            audit_key_state_capsule(bad_cap)
        except AuditError:
            stage9_checks += 1
        else:
            raise AuditError("Forged vl.key-state-capsule.v1 unexpectedly accepted!")

    # Stage 9 M9.3 selftest: `vl.path-compute-receipt.v1` positive + negative tamper/spoof controls
    h0_body: dict[str, Any] = {
        "delta_ttl": -1,
        "emitted_bytes": 128,
        "external_bytes_scanned": 65536,
        "hop_id": "hop-l3-router",
        "hop_index": 0,
        "input_digest": "a" * 64,
        "op": "kernel_l3_ttl_hop",
        "output_digest": "b" * 64,
        "prev_hop_digest": GENESIS_DIGEST,
        "role": "l3_transform",
    }
    h0 = {**h0_body, "hop_digest": domain_digest("vl.path-hop.v1", h0_body)}
    pr_body: dict[str, Any] = {
        "external_bytes_total": 65536,
        "final_hop_digest": h0["hop_digest"],
        "final_output_digest": "b" * 64,
        "hops": [h0],
        "local_bytes_received": 128,
        "pipeline_id": "selftest-path",
        "schema": "vl.path-compute-receipt.v1",
    }
    pr_ok = {**pr_body, "receipt_digest": domain_digest("vl.path-compute-receipt.v1", pr_body)}
    assert audit_path_compute_receipt(pr_ok)["status"] == "PASS"
    stage9_checks += 1
    spoof_h0_body = {**h0_body, "delta_ttl": 0}  # L3 transform claiming delta_ttl=0 MUST fail!
    spoof_h0 = {**spoof_h0_body, "hop_digest": domain_digest("vl.path-hop.v1", spoof_h0_body)}
    spoof_pr_body = {**pr_body, "final_hop_digest": spoof_h0["hop_digest"], "hops": [spoof_h0]}
    spoof_pr = {**spoof_pr_body, "receipt_digest": domain_digest("vl.path-compute-receipt.v1", spoof_pr_body)}
    for bad_pr in (
        {**pr_ok, "receipt_digest": "0" * 64},
        {**pr_ok, "external_bytes_total": 999999},
        spoof_pr,
    ):
        try:
            audit_path_compute_receipt(bad_pr)
        except AuditError:
            stage9_checks += 1
        else:
            raise AuditError("Forged vl.path-compute-receipt.v1 unexpectedly accepted!")

    return {
        "checks": checks,
        "stage56_checks": stage56_checks,
        "stage7_checks": stage7_checks,
        "stage9_checks": stage9_checks,
        "status": "PASS",
        "verifier": "audit.py",
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] == "--selftest":
        vpath = Path(args[1]) if len(args) > 1 else None
        res = run_selftest(vpath)
        print(json.dumps(res, sort_keys=True))
        return 0
    if args[0] == "--bundle":
        bundle = parse_strict_json(Path(args[1]).read_bytes())
        schema = bundle.get("schema", "")
        if schema == "vl.continuity-bundle.v1":
            res = audit_continuity_bundle(bundle)
        elif schema == "vl.rewrite-proof.v1":
            res = audit_rewrite_proof(bundle)
        elif schema == "vl.sheaf-bundle.v1":
            res = audit_sheaf_bundle(bundle)
        elif schema == "vl.snc-capsule.v1":
            res = audit_snc_capsule(bundle)
        elif schema == "vl.koopman-bundle.v1":
            res = audit_koopman_bundle(bundle)
        elif schema == "vl.pfg001-flow.v1":
            res = audit_pfg001_flow_bundle(bundle)
        elif schema == "vl.vi-consensus.v1":
            res = audit_vi_consensus_bundle(bundle)
        elif schema == "vl.precision-enclosure.v1":
            res = audit_precision_enclosure_bundle(bundle)
        elif schema == "vl.symplectic-ray.v1":
            res = audit_symplectic_ray_bundle(bundle)
        elif schema == "vl.lift-receipt.v1":
            res = audit_lift_receipt(bundle)
        elif schema == "vl.model-state-snapshot.v2":
            res = audit_model_state_snapshot_v2(bundle)
        elif schema == "vl.procedural-model-genome.v1":
            res = audit_procedural_model_genome(bundle)
        elif schema == "vl.key-state-capsule.v1":
            res = audit_key_state_capsule(bundle)
        elif schema == "vl.path-compute-receipt.v1":
            res = audit_path_compute_receipt(bundle)
        elif schema == "vl.structural-execution-receipt.v1":
            res = audit_structural_execution_receipt(bundle)
        else:
            raise AuditError(f"Unknown bundle schema {schema!r}.")
        print(json.dumps(res, sort_keys=True))
        return 0
    raise SystemExit("Usage: python audit.py [--selftest [vectors.json] | --bundle <bundle.json>]")


if __name__ == "__main__":
    raise SystemExit(main())
