"""Standalone Python auditor for signed transport/execution attestations.

The trust-policy file is a separate verifier input, not part of the signed bundle.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping

from audit import AuditError, canonical_bytes, domain_digest, parse_strict_json, verify_ed25519

ATTESTATION_SCHEMA = "vl.transport-execution-attestation.v1"
CLAIM_SCHEMA = "vl.transport-execution-claim.v1"
REMOTE_HOP_CLAIM_SCHEMA = "vl.transport-execution-claim.v2"
REMOTE_HOP_RECEIPT_SCHEMA = "vl.remote-path-hop-receipt.v1"
TRANSPORT_SCHEMA = "vl.transport-observation.v1"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX128 = re.compile(r"^[0-9a-f]{128}$")


def _keys(value: Any, expected: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise AuditError(f"{label} missing or unexpected keys.")
    return value


def _str(value: Any, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise AuditError(f"{label} must be a non-empty string.")
    return value


def _sha(value: Any, label: str, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    if type(value) is not str or HEX64.fullmatch(value) is None:
        raise AuditError(f"{label} must be lowercase SHA-256 hex.")
    return value


def _uint(value: Any, label: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise AuditError(f"{label} must be an integer >= {minimum}.")
    return value


def audit_transport_execution_attestation(
    attestation: Mapping[str, Any],
    trust_policy: Mapping[str, Any],
    *,
    expected_nonce: str | None = None,
    expected_request_id: str | None = None,
    expected_path_receipt_digest: str | None = None,
    now_epoch_ms: int | None = None,
    max_clock_skew_ms: int | None = 300_000,
) -> dict[str, Any]:
    """Independently verify both Ed25519 claims and the transport/trust bindings."""
    policy = _keys(
        trust_policy,
        {"schema", "trusted_reporters", "trusted_peers"},
        "trust policy",
    )
    if policy["schema"] != "vl.transport-trust-policy.v1":
        raise AuditError("Invalid trust-policy schema.")
    reporters = policy["trusted_reporters"]
    peers = policy["trusted_peers"]
    if not isinstance(reporters, Mapping) or not isinstance(peers, Mapping):
        raise AuditError("Trust maps must be JSON objects.")

    a = _keys(
        attestation,
        {
            "schema", "issuer_id", "issuer_public_key_hex", "request_id", "nonce", "sequence",
            "observed_at_epoch_ms", "transport", "peer_claim", "attestation_digest",
            "signature_hex", "signature_scheme",
        },
        "attestation",
    )
    if a["schema"] != ATTESTATION_SCHEMA or a["signature_scheme"] != "ed25519-rfc8032":
        raise AuditError("Unsupported transport attestation schema or signature scheme.")
    issuer = _str(a["issuer_id"], "issuer_id")
    issuer_pk = _sha(a["issuer_public_key_hex"], "issuer_public_key_hex")
    if reporters.get(issuer) != issuer_pk:
        raise AuditError("Attestation issuer is not anchored by the external trust policy.")
    request_id = _str(a["request_id"], "request_id")
    nonce = _sha(a["nonce"], "nonce")
    if expected_nonce is not None and nonce != _sha(expected_nonce, "expected_nonce"):
        raise AuditError("Nonce does not match outstanding challenge.")
    if expected_request_id is not None and request_id != expected_request_id:
        raise AuditError("request_id does not match expected request.")
    sequence = _uint(a["sequence"], "sequence")
    observed_at = _uint(a["observed_at_epoch_ms"], "observed_at_epoch_ms")
    if type(a["signature_hex"]) is not str or HEX128.fullmatch(a["signature_hex"]) is None:
        raise AuditError("Malformed observer signature.")
    a_body = {k: v for k, v in a.items() if k not in ("attestation_digest", "signature_hex", "signature_scheme")}
    a_digest = domain_digest(ATTESTATION_SCHEMA, a_body)
    if a["attestation_digest"] != a_digest:
        raise AuditError("Attestation digest mismatch.")
    a_msg = canonical_bytes(
        {"attestation_digest": a_digest, "domain": "vl.transport-execution-attestation.sig.v1"}
    )
    if not verify_ed25519(issuer_pk, a_msg, a["signature_hex"]):
        raise AuditError("Invalid observer Ed25519 signature.")

    if a["peer_claim"].get("schema") == CLAIM_SCHEMA:
        claim_keys = {
            "schema", "peer_id", "public_key_hex", "request_id", "nonce", "hop_index",
            "stage_id", "input_digest", "output_digest", "parent_capsule_digest",
            "result_capsule_digest", "path_receipt_digest", "tls_server_cert_sha256",
            "sequence", "issued_at_epoch_ms", "claim_digest", "signature_hex", "signature_scheme",
        }
    elif a["peer_claim"].get("schema") == REMOTE_HOP_CLAIM_SCHEMA:
        claim_keys = {
            "schema", "peer_id", "public_key_hex", "request_id", "nonce", "hop_index",
            "hop_id", "stage_id", "input_digest", "output_digest", "parent_capsule_digest",
            "result_capsule_digest", "path_receipt_digest", "tls_server_cert_sha256",
            "sequence", "issued_at_epoch_ms", "hop_receipt", "claim_digest", "signature_hex", "signature_scheme",
        }
    else:
        raise AuditError("Unsupported peer claim schema.")
    c = _keys(a["peer_claim"], claim_keys, "peer claim")
    if c["signature_scheme"] != "ed25519-rfc8032":
        raise AuditError("Unsupported peer claim signature scheme.")
    peer_id = _str(c["peer_id"], "peer_id")
    peer_policy = peers.get(peer_id)
    required_peer_fields = {
        "public_key_hex", "tls_cert_sha256", "allowed_hosts", "allowed_ports"
    }
    optional_peer_fields = {"generation", "sequence_floor", "last_sequence"}
    if (
        not isinstance(peer_policy, Mapping)
        or not required_peer_fields.issubset(peer_policy)
        or set(peer_policy) - required_peer_fields - optional_peer_fields
    ):
        raise AuditError("Peer is not pinned by the external trust policy.")
    peer_pk = _sha(c["public_key_hex"], "peer public_key_hex")
    if peer_policy["public_key_hex"] != peer_pk:
        raise AuditError("Peer signing key does not match trust anchor.")
    if c["request_id"] != request_id or c["nonce"] != nonce:
        raise AuditError("Peer claim is not bound to this request and nonce.")
    peer_sequence = _uint(c["sequence"], "peer sequence")
    sequence_floor = _uint(peer_policy.get("sequence_floor", 1), "peer sequence_floor")
    last_sequence = _uint(peer_policy.get("last_sequence", 0), "peer last_sequence", minimum=0)
    if peer_sequence < max(sequence_floor, last_sequence + 1):
        raise AuditError("Peer sequence is below the trust lifecycle floor or high-water mark.")
    if "generation" in peer_policy:
        _uint(peer_policy["generation"], "peer generation")
    issued_at = _uint(c["issued_at_epoch_ms"], "peer issued_at_epoch_ms")
    hop_index = _uint(c["hop_index"], "peer hop_index", minimum=0)
    _str(c["stage_id"], "peer stage_id")
    for field in ("input_digest", "output_digest", "path_receipt_digest", "tls_server_cert_sha256"):
        _sha(c[field], f"peer.{field}")
    _sha(c["parent_capsule_digest"], "peer.parent_capsule_digest", nullable=True)
    _sha(
        c["result_capsule_digest"], "peer.result_capsule_digest",
        nullable=(c["schema"] == REMOTE_HOP_CLAIM_SCHEMA),
    )
    if c["schema"] == REMOTE_HOP_CLAIM_SCHEMA:
        _str(c["hop_id"], "peer.hop_id")
        receipt = _keys(
            c["hop_receipt"],
            {
                "schema", "request_id", "nonce", "hop_index", "hop_id", "stage_id",
                "stage_digest", "input_digest", "output_digest", "op", "role",
                "delta_ttl", "external_bytes_scanned", "emitted_bytes", "receipt_digest",
            },
            "remote hop receipt",
        )
        if receipt["schema"] != REMOTE_HOP_RECEIPT_SCHEMA:
            raise AuditError("Invalid remote hop receipt schema.")
        _str(receipt["request_id"], "hop_receipt.request_id")
        _sha(receipt["nonce"], "hop_receipt.nonce")
        if receipt["hop_index"] != hop_index or receipt["hop_id"] != c["hop_id"]:
            raise AuditError("Remote hop receipt index/ID mismatch.")
        if receipt["request_id"] != request_id or receipt["nonce"] != nonce:
            raise AuditError("Remote hop receipt challenge mismatch.")
        if receipt["stage_id"] != c["stage_id"] or receipt["input_digest"] != c["input_digest"] or receipt["output_digest"] != c["output_digest"]:
            raise AuditError("Remote hop receipt stage/input/output binding mismatch.")
        for field in ("hop_id", "stage_id", "op", "role"):
            _str(receipt[field], f"hop_receipt.{field}")
        for field in ("stage_digest", "input_digest", "output_digest"):
            _sha(receipt[field], f"hop_receipt.{field}")
        if receipt["delta_ttl"] is not None and type(receipt["delta_ttl"]) is not int:
            raise AuditError("hop_receipt.delta_ttl must be integer or null.")
        for field in ("external_bytes_scanned", "emitted_bytes"):
            _uint(receipt[field], f"hop_receipt.{field}", minimum=0)
        receipt_body = {k: v for k, v in receipt.items() if k != "receipt_digest"}
        receipt_digest = domain_digest(REMOTE_HOP_RECEIPT_SCHEMA, receipt_body)
        if receipt["receipt_digest"] != receipt_digest or c["path_receipt_digest"] != receipt_digest:
            raise AuditError("Remote hop receipt digest mismatch.")
    if expected_path_receipt_digest is not None and c["path_receipt_digest"] != _sha(
        expected_path_receipt_digest, "expected_path_receipt_digest"
    ):
        raise AuditError("path receipt digest mismatch.")
    c_body = {k: v for k, v in c.items() if k not in ("claim_digest", "signature_hex", "signature_scheme")}
    c_digest = domain_digest(c["schema"], c_body)
    if c["claim_digest"] != c_digest:
        raise AuditError("Peer claim digest mismatch.")
    if type(c["signature_hex"]) is not str or HEX128.fullmatch(c["signature_hex"]) is None:
        raise AuditError("Malformed peer signature.")
    c_sig_domain = (
        "vl.transport-execution-claim.v2.sig.v1"
        if c["schema"] == REMOTE_HOP_CLAIM_SCHEMA
        else "vl.transport-execution-claim.sig.v1"
    )
    c_msg = canonical_bytes({"claim_digest": c_digest, "domain": c_sig_domain})
    if not verify_ed25519(peer_pk, c_msg, c["signature_hex"]):
        raise AuditError("Invalid peer execution Ed25519 signature.")

    t = _keys(
        a["transport"],
        {
            "schema", "scheme", "host", "port", "pinned_ip", "http_status",
            "tls_peer_cert_sha256", "tls_version", "tls_cipher", "alpn_protocol",
            "tls_hostname_verified", "authorization_header_sent", "client_certificate_configured",
        },
        "transport observation",
    )
    if t["schema"] != TRANSPORT_SCHEMA or t["scheme"] != "https":
        raise AuditError("Successful remote execution requires HTTPS.")
    host = _str(t["host"], "transport.host").lower()
    allowed_hosts = peer_policy["allowed_hosts"]
    if not isinstance(allowed_hosts, list) or host not in [str(x).lower() for x in allowed_hosts]:
        raise AuditError("Observed TLS hostname is not allowed for this peer.")
    try:
        ipaddress.ip_address(str(t["pinned_ip"]))
    except ValueError as exc:
        raise AuditError("Observed pinned IP is malformed.") from exc
    _uint(t["port"], "transport.port")
    if t["port"] > 65535:
        raise AuditError("Observed port is outside TCP range.")
    allowed_ports = peer_policy["allowed_ports"]
    if not isinstance(allowed_ports, list) or t["port"] not in allowed_ports:
        raise AuditError("Observed TCP port is not allowed for this peer.")
    if type(t["http_status"]) is not int or not 200 <= t["http_status"] < 300:
        raise AuditError("Non-success HTTP status cannot attest successful execution.")
    if t["tls_hostname_verified"] is not True:
        raise AuditError("Local TLS hostname/certificate verification was not established.")
    observed_cert = _sha(t["tls_peer_cert_sha256"], "transport.tls_peer_cert_sha256")
    trusted_cert = _sha(peer_policy["tls_cert_sha256"], "trust.tls_cert_sha256")
    claimed_cert = _sha(c["tls_server_cert_sha256"], "peer.tls_server_cert_sha256")
    if observed_cert != trusted_cert or claimed_cert != observed_cert:
        raise AuditError("Observed, claimed, and trusted TLS certificate pins differ.")
    _str(t["tls_version"], "transport.tls_version")
    _str(t["tls_cipher"], "transport.tls_cipher")
    if type(t["authorization_header_sent"]) is not bool:
        raise AuditError("authorization_header_sent must be boolean.")
    if t["client_certificate_configured"] is not None and type(t["client_certificate_configured"]) is not bool:
        raise AuditError("client_certificate_configured must be boolean or null.")

    if max_clock_skew_ms is not None:
        current = int(time.time() * 1000) if now_epoch_ms is None else int(now_epoch_ms)
        if abs(current - observed_at) > max_clock_skew_ms or abs(current - issued_at) > max_clock_skew_ms:
            raise AuditError("Attestation is outside configured freshness window.")
    return {
        "attestation_digest": a_digest,
        "peer_claim_digest": c_digest,
        "issuer_id": issuer,
        "peer_id": peer_id,
        "request_id": request_id,
        "nonce": nonce,
        "sequence": sequence,
        "peer_sequence": peer_sequence,
        "hop_index": hop_index,
        "stage_id": c["stage_id"],
        "input_digest": c["input_digest"],
        "output_digest": c["output_digest"],
        "path_receipt_digest": c["path_receipt_digest"],
        "hop_id": c.get("hop_id"),
        "status": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--trust-policy", required=True)
    parser.add_argument("--nonce")
    parser.add_argument("--request-id")
    parser.add_argument("--path-receipt")
    args = parser.parse_args()
    bundle = parse_strict_json(Path(args.bundle).read_bytes())
    policy = parse_strict_json(Path(args.trust_policy).read_bytes())
    result = audit_transport_execution_attestation(
        bundle,
        policy,
        expected_nonce=args.nonce,
        expected_request_id=args.request_id,
        expected_path_receipt_digest=args.path_receipt,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
