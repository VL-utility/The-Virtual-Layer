"""Verifiable per-hop transport and execution attestations.

Evidence is deliberately split:
* a remote peer signs what it claims to have executed;
* the local transport observer signs what its pinned socket observed.

Neither signature substitutes for the other's trust policy. In particular, a
self-supplied public key is never a trust anchor, and an Authorization header
being sent is not proof that the remote application authorized the request.
"""
from __future__ import annotations

import ipaddress
import os
from pathlib import Path
import re
import sqlite3
import time
from collections.abc import Mapping
from typing import Any

from vl.authority import AuthorityRefusedError
from vl.canonical import Ed25519Keypair, canonical_bytes, domain_digest, ed25519_verify

CLAIM_SCHEMA = "vl.transport-execution-claim.v1"
REMOTE_HOP_CLAIM_SCHEMA = "vl.transport-execution-claim.v2"
REMOTE_HOP_RECEIPT_SCHEMA = "vl.remote-path-hop-receipt.v1"
ATTESTATION_SCHEMA = "vl.transport-execution-attestation.v1"
TRANSPORT_SCHEMA = "vl.transport-observation.v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX128 = re.compile(r"^[0-9a-f]{128}$")


class TransportAttestationError(AuthorityRefusedError):
    """A transport/execution claim failed strict verification or replay admission."""


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise TransportAttestationError(f"{name} must be a non-empty string.")
    return value


def _digest(value: Any, name: str, *, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    if type(value) is not str or _HEX64.fullmatch(value) is None:
        raise TransportAttestationError(f"{name} must be a lowercase SHA-256 hex digest.")
    return value


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise TransportAttestationError(f"{name} must be a positive integer.")
    return value


def _exact_keys(value: Any, expected: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise TransportAttestationError(f"{name} has missing or unexpected fields.")
    return value


def transport_observation_from_response(
    response: Any,
    *,
    authorization_header_sent: bool | None = None,
    client_certificate_configured: bool | None = None,
) -> dict[str, Any]:
    """Create a local observation from PinnedHttpResponse; never records credentials."""
    required = ("status", "pinned_ip", "host", "scheme")
    if any(not hasattr(response, field) for field in required):
        raise TransportAttestationError("response is not a PinnedHttpResponse-compatible object.")
    scheme = str(response.scheme).lower()
    if scheme not in ("https", "http"):
        raise TransportAttestationError("Unsupported observed transport scheme.")
    tls_fields = {
        "tls_peer_cert_sha256": getattr(response, "tls_peer_cert_sha256", None),
        "tls_version": getattr(response, "tls_version", None),
        "tls_cipher": getattr(response, "tls_cipher", None),
        "alpn_protocol": getattr(response, "alpn_protocol", None),
        "tls_hostname_verified": getattr(response, "tls_hostname_verified", False),
    }
    if scheme == "http" and any(
        tls_fields[k] is not None for k in ("tls_peer_cert_sha256", "tls_version", "tls_cipher", "alpn_protocol")
    ):
        raise TransportAttestationError("Plain HTTP response unexpectedly carries TLS evidence.")
    if scheme == "https":
        _digest(tls_fields["tls_peer_cert_sha256"], "tls_peer_cert_sha256")
        _text(tls_fields["tls_version"], "tls_version")
        _text(tls_fields["tls_cipher"], "tls_cipher")
        if type(tls_fields["tls_hostname_verified"]) is not bool:
            raise TransportAttestationError("tls_hostname_verified must be boolean.")
    if authorization_header_sent is None:
        authorization_header_sent = getattr(response, "authorization_header_sent", False)
    if client_certificate_configured is None:
        client_certificate_configured = getattr(response, "client_certificate_configured", None)
    if type(authorization_header_sent) is not bool:
        raise TransportAttestationError("authorization_header_sent must be boolean.")
    if client_certificate_configured is not None and type(client_certificate_configured) is not bool:
        raise TransportAttestationError("client_certificate_configured must be boolean or null.")
    try:
        ipaddress.ip_address(str(response.pinned_ip))
    except ValueError as exc:
        raise TransportAttestationError("Observed pinned_ip is not a valid IP address.") from exc
    return {
        "schema": TRANSPORT_SCHEMA,
        "scheme": scheme,
        "host": _text(str(response.host).lower(), "host"),
        "port": int(getattr(response, "port", 443 if scheme == "https" else 80)),
        "pinned_ip": str(response.pinned_ip),
        "http_status": int(response.status),
        "tls_peer_cert_sha256": tls_fields["tls_peer_cert_sha256"],
        "tls_version": tls_fields["tls_version"],
        "tls_cipher": tls_fields["tls_cipher"],
        "alpn_protocol": tls_fields["alpn_protocol"],
        "tls_hostname_verified": bool(tls_fields["tls_hostname_verified"]),
        "authorization_header_sent": authorization_header_sent,
        "client_certificate_configured": client_certificate_configured,
    }


def build_signed_hop_execution_claim(
    *,
    peer_id: str,
    keypair: Ed25519Keypair,
    request_id: str,
    nonce: str,
    hop_index: int,
    stage_id: str,
    input_digest: str,
    output_digest: str,
    parent_capsule_digest: str | None,
    result_capsule_digest: str,
    path_receipt_digest: str,
    tls_server_cert_sha256: str,
    sequence: int,
    issued_at_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Build a peer-signed claim binding a specific request nonce to one path hop."""
    if type(hop_index) is not int or hop_index < 0:
        raise TransportAttestationError("hop_index must be a non-negative integer.")
    body = {
        "schema": CLAIM_SCHEMA,
        "peer_id": _text(peer_id, "peer_id"),
        "public_key_hex": _text(keypair.public_key_hex, "public_key_hex"),
        "request_id": _text(request_id, "request_id"),
        "nonce": _digest(nonce, "nonce"),
        "hop_index": hop_index,
        "stage_id": _text(stage_id, "stage_id"),
        "input_digest": _digest(input_digest, "input_digest"),
        "output_digest": _digest(output_digest, "output_digest"),
        "parent_capsule_digest": _digest(parent_capsule_digest, "parent_capsule_digest", nullable=True),
        "result_capsule_digest": _digest(result_capsule_digest, "result_capsule_digest"),
        "path_receipt_digest": _digest(path_receipt_digest, "path_receipt_digest"),
        "tls_server_cert_sha256": _digest(tls_server_cert_sha256, "tls_server_cert_sha256"),
        "sequence": _positive_int(sequence, "sequence"),
        "issued_at_epoch_ms": int(time.time() * 1000) if issued_at_epoch_ms is None else _positive_int(
            issued_at_epoch_ms, "issued_at_epoch_ms"
        ),
    }
    claim_digest = domain_digest(CLAIM_SCHEMA, body)
    signature = keypair.sign(
        canonical_bytes({"claim_digest": claim_digest, "domain": "vl.transport-execution-claim.sig.v1"})
    )
    return {
        **body,
        "claim_digest": claim_digest,
        "signature_hex": signature,
        "signature_scheme": "ed25519-rfc8032",
    }



def build_remote_hop_receipt(
    *, request_id: str, nonce: str, hop_index: int, hop_id: str, stage_id: str,
    stage_digest: str, input_digest: str, output_digest: str, op: str, role: str,
    delta_ttl: int | None, external_bytes_scanned: int, emitted_bytes: int,
) -> dict[str, Any]:
    """Build the canonical peer-local receipt for one executed remote path stage."""
    if type(hop_index) is not int or hop_index < 0:
        raise TransportAttestationError("hop_index must be a non-negative integer.")
    if type(delta_ttl) not in (int, type(None)):
        raise TransportAttestationError("delta_ttl must be an integer or null.")
    if type(external_bytes_scanned) is not int or external_bytes_scanned < 0:
        raise TransportAttestationError("external_bytes_scanned must be a non-negative integer.")
    if type(emitted_bytes) is not int or emitted_bytes < 0:
        raise TransportAttestationError("emitted_bytes must be a non-negative integer.")
    body = {
        "schema": REMOTE_HOP_RECEIPT_SCHEMA,
        "request_id": _text(request_id, "request_id"),
        "nonce": _digest(nonce, "nonce"),
        "hop_index": hop_index,
        "hop_id": _text(hop_id, "hop_id"),
        "stage_id": _text(stage_id, "stage_id"),
        "stage_digest": _digest(stage_digest, "stage_digest"),
        "input_digest": _digest(input_digest, "input_digest"),
        "output_digest": _digest(output_digest, "output_digest"),
        "op": _text(op, "op"),
        "role": _text(role, "role"),
        "delta_ttl": delta_ttl,
        "external_bytes_scanned": external_bytes_scanned,
        "emitted_bytes": emitted_bytes,
    }
    return {**body, "receipt_digest": domain_digest(REMOTE_HOP_RECEIPT_SCHEMA, body)}


def verify_remote_hop_receipt(receipt: Mapping[str, Any]) -> str:
    """Verify exact schema, types and domain digest for a peer-issued one-hop receipt."""
    expected = {
        "schema", "request_id", "nonce", "hop_index", "hop_id", "stage_id",
        "stage_digest", "input_digest", "output_digest", "op", "role",
        "delta_ttl", "external_bytes_scanned", "emitted_bytes", "receipt_digest",
    }
    rec = _exact_keys(receipt, expected, "remote hop receipt")
    if rec["schema"] != REMOTE_HOP_RECEIPT_SCHEMA:
        raise TransportAttestationError("Invalid remote hop receipt schema.")
    _text(rec["request_id"], "hop_receipt.request_id")
    _digest(rec["nonce"], "hop_receipt.nonce")
    if type(rec["hop_index"]) is not int or rec["hop_index"] < 0:
        raise TransportAttestationError("hop_receipt.hop_index must be non-negative.")
    for name in ("hop_id", "stage_id", "op", "role"):
        _text(rec[name], f"hop_receipt.{name}")
    for name in ("stage_digest", "input_digest", "output_digest"):
        _digest(rec[name], f"hop_receipt.{name}")
    if type(rec["delta_ttl"]) not in (int, type(None)):
        raise TransportAttestationError("hop_receipt.delta_ttl must be integer or null.")
    for name in ("external_bytes_scanned", "emitted_bytes"):
        if type(rec[name]) is not int or rec[name] < 0:
            raise TransportAttestationError(f"hop_receipt.{name} must be non-negative.")
    body = {k: v for k, v in rec.items() if k != "receipt_digest"}
    expected_digest = domain_digest(REMOTE_HOP_RECEIPT_SCHEMA, body)
    if rec["receipt_digest"] != expected_digest:
        raise TransportAttestationError("Remote hop receipt digest mismatch.")
    return expected_digest


def build_signed_remote_hop_execution_claim(
    *, peer_id: str, keypair: Ed25519Keypair, request_id: str, nonce: str,
    hop_index: int, hop_id: str, stage_id: str, input_digest: str, output_digest: str,
    path_receipt_digest: str, tls_server_cert_sha256: str, sequence: int,
    hop_receipt: Mapping[str, Any], parent_capsule_digest: str | None = None,
    result_capsule_digest: str | None = None, issued_at_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Sign a live remote hop claim; capsule links are nullable when the hop is not capsule-backed."""
    if type(hop_index) is not int or hop_index < 0:
        raise TransportAttestationError("hop_index must be a non-negative integer.")
    receipt_digest = verify_remote_hop_receipt(hop_receipt)
    if receipt_digest != path_receipt_digest:
        raise TransportAttestationError("path_receipt_digest does not match hop_receipt.")
    body = {
        "schema": REMOTE_HOP_CLAIM_SCHEMA,
        "peer_id": _text(peer_id, "peer_id"),
        "public_key_hex": keypair.public_key_hex,
        "request_id": _text(request_id, "request_id"),
        "nonce": _digest(nonce, "nonce"),
        "hop_index": hop_index,
        "hop_id": _text(hop_id, "hop_id"),
        "stage_id": _text(stage_id, "stage_id"),
        "input_digest": _digest(input_digest, "input_digest"),
        "output_digest": _digest(output_digest, "output_digest"),
        "parent_capsule_digest": _digest(parent_capsule_digest, "parent_capsule_digest", nullable=True),
        "result_capsule_digest": _digest(result_capsule_digest, "result_capsule_digest", nullable=True),
        "path_receipt_digest": receipt_digest,
        "tls_server_cert_sha256": _digest(tls_server_cert_sha256, "tls_server_cert_sha256"),
        "sequence": _positive_int(sequence, "sequence"),
        "issued_at_epoch_ms": int(time.time() * 1000) if issued_at_epoch_ms is None else _positive_int(
            issued_at_epoch_ms, "issued_at_epoch_ms"
        ),
        "hop_receipt": dict(hop_receipt),
    }
    for field in ("request_id", "nonce", "hop_index", "hop_id", "stage_id", "input_digest", "output_digest"):
        if hop_receipt.get(field) != body[field]:
            raise TransportAttestationError(f"hop_receipt.{field} does not match execution claim.")
    claim_digest = domain_digest(REMOTE_HOP_CLAIM_SCHEMA, body)
    signature = keypair.sign(
        canonical_bytes({"claim_digest": claim_digest, "domain": "vl.transport-execution-claim.v2.sig.v1"})
    )
    return {
        **body, "claim_digest": claim_digest, "signature_hex": signature,
        "signature_scheme": "ed25519-rfc8032",
    }

def build_signed_transport_execution_attestation(
    *,
    issuer_id: str,
    keypair: Ed25519Keypair,
    request_id: str,
    nonce: str,
    sequence: int,
    transport: Mapping[str, Any],
    peer_claim: Mapping[str, Any],
    observed_at_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Sign the local observer's transport facts and bind the peer's signed execution claim."""
    t = _exact_keys(
        transport,
        {
            "schema", "scheme", "host", "port", "pinned_ip", "http_status",
            "tls_peer_cert_sha256", "tls_version", "tls_cipher", "alpn_protocol",
            "tls_hostname_verified", "authorization_header_sent", "client_certificate_configured",
        },
        "transport observation",
    )
    if peer_claim.get("schema") == CLAIM_SCHEMA:
        c_expected = {
            "schema", "peer_id", "public_key_hex", "request_id", "nonce", "hop_index",
            "stage_id", "input_digest", "output_digest", "parent_capsule_digest",
            "result_capsule_digest", "path_receipt_digest", "tls_server_cert_sha256",
            "sequence", "issued_at_epoch_ms", "claim_digest", "signature_hex", "signature_scheme",
        }
    elif peer_claim.get("schema") == REMOTE_HOP_CLAIM_SCHEMA:
        c_expected = {
            "schema", "peer_id", "public_key_hex", "request_id", "nonce", "hop_index",
            "hop_id", "stage_id", "input_digest", "output_digest", "parent_capsule_digest",
            "result_capsule_digest", "path_receipt_digest", "tls_server_cert_sha256",
            "sequence", "issued_at_epoch_ms", "hop_receipt", "claim_digest", "signature_hex", "signature_scheme",
        }
    else:
        raise TransportAttestationError("Unsupported peer execution claim schema.")
    c = _exact_keys(peer_claim, c_expected, "peer claim")
    body = {
        "schema": ATTESTATION_SCHEMA,
        "issuer_id": _text(issuer_id, "issuer_id"),
        "issuer_public_key_hex": _text(keypair.public_key_hex, "issuer_public_key_hex"),
        "request_id": _text(request_id, "request_id"),
        "nonce": _digest(nonce, "nonce"),
        "sequence": _positive_int(sequence, "sequence"),
        "observed_at_epoch_ms": int(time.time() * 1000) if observed_at_epoch_ms is None else _positive_int(
            observed_at_epoch_ms, "observed_at_epoch_ms"
        ),
        "transport": dict(t),
        "peer_claim": dict(c),
    }
    attestation_digest = domain_digest(ATTESTATION_SCHEMA, body)
    signature = keypair.sign(
        canonical_bytes(
            {
                "attestation_digest": attestation_digest,
                "domain": "vl.transport-execution-attestation.sig.v1",
            }
        )
    )
    return {
        **body,
        "attestation_digest": attestation_digest,
        "signature_hex": signature,
        "signature_scheme": "ed25519-rfc8032",
    }


def verify_transport_execution_attestation(
    attestation: Mapping[str, Any],
    *,
    trusted_reporters: Mapping[str, str],
    trusted_peers: Mapping[str, Mapping[str, Any]],
    expected_nonce: str | None = None,
    expected_request_id: str | None = None,
    expected_path_receipt_digest: str | None = None,
    now_epoch_ms: int | None = None,
    max_clock_skew_ms: int | None = 300_000,
) -> dict[str, Any]:
    """Verify both signatures, configured identities, TLS pin, request challenge and hop lineage."""
    keys = {
        "schema", "issuer_id", "issuer_public_key_hex", "request_id", "nonce", "sequence",
        "observed_at_epoch_ms", "transport", "peer_claim", "attestation_digest",
        "signature_hex", "signature_scheme",
    }
    a = _exact_keys(attestation, keys, "attestation")
    if a["schema"] != ATTESTATION_SCHEMA or a["signature_scheme"] != "ed25519-rfc8032":
        raise TransportAttestationError("Unsupported transport attestation schema or signature scheme.")
    issuer = _text(a["issuer_id"], "issuer_id")
    issuer_pk = _digest(a["issuer_public_key_hex"], "issuer_public_key_hex")  # 32-byte Ed25519 key is hex64
    if trusted_reporters.get(issuer) != issuer_pk:
        raise TransportAttestationError("Attestation issuer is not anchored by trusted_reporters.")
    request_id = _text(a["request_id"], "request_id")
    nonce = _digest(a["nonce"], "nonce")
    if expected_nonce is not None and nonce != _digest(expected_nonce, "expected_nonce"):
        raise TransportAttestationError("Attestation nonce does not match the caller's challenge.")
    if expected_request_id is not None and request_id != expected_request_id:
        raise TransportAttestationError("Attestation request_id does not match the outstanding request.")
    sequence = _positive_int(a["sequence"], "sequence")
    observed_at = _positive_int(a["observed_at_epoch_ms"], "observed_at_epoch_ms")
    if a["signature_scheme"] != "ed25519-rfc8032" or _HEX128.fullmatch(str(a["signature_hex"])) is None:
        raise TransportAttestationError("Malformed Ed25519 attestation signature.")
    a_body = {k: v for k, v in a.items() if k not in ("attestation_digest", "signature_hex", "signature_scheme")}
    a_digest = domain_digest(ATTESTATION_SCHEMA, a_body)
    if a["attestation_digest"] != a_digest:
        raise TransportAttestationError("Attestation digest mismatch.")
    a_sig_msg = canonical_bytes(
        {"attestation_digest": a_digest, "domain": "vl.transport-execution-attestation.sig.v1"}
    )
    if not ed25519_verify(issuer_pk, a_sig_msg, str(a["signature_hex"])):
        raise TransportAttestationError("Invalid local observer Ed25519 signature.")

    if a["peer_claim"].get("schema") == CLAIM_SCHEMA:
        c_expected = {
            "schema", "peer_id", "public_key_hex", "request_id", "nonce", "hop_index",
            "stage_id", "input_digest", "output_digest", "parent_capsule_digest",
            "result_capsule_digest", "path_receipt_digest", "tls_server_cert_sha256",
            "sequence", "issued_at_epoch_ms", "claim_digest", "signature_hex", "signature_scheme",
        }
    elif a["peer_claim"].get("schema") == REMOTE_HOP_CLAIM_SCHEMA:
        c_expected = {
            "schema", "peer_id", "public_key_hex", "request_id", "nonce", "hop_index",
            "hop_id", "stage_id", "input_digest", "output_digest", "parent_capsule_digest",
            "result_capsule_digest", "path_receipt_digest", "tls_server_cert_sha256",
            "sequence", "issued_at_epoch_ms", "hop_receipt", "claim_digest", "signature_hex", "signature_scheme",
        }
    else:
        raise TransportAttestationError("Unsupported peer execution claim schema.")
    c = _exact_keys(a["peer_claim"], c_expected, "peer claim")
    if c["signature_scheme"] != "ed25519-rfc8032":
        raise TransportAttestationError("Unsupported peer execution signature scheme.")
    peer_id = _text(c["peer_id"], "peer_id")
    peer_policy = trusted_peers.get(peer_id)
    if not isinstance(peer_policy, Mapping):
        raise TransportAttestationError("Execution peer is not anchored by trusted_peers.")
    peer_pk = _digest(c["public_key_hex"], "peer public_key_hex")
    if peer_policy.get("public_key_hex") != peer_pk:
        raise TransportAttestationError("Peer signing key does not match configured trust anchor.")
    if c["request_id"] != request_id or c["nonce"] != nonce:
        raise TransportAttestationError("Peer claim is not bound to this request and nonce.")
    peer_sequence = _positive_int(c["sequence"], "peer sequence")
    sequence_floor = peer_policy.get("sequence_floor", 1)
    last_sequence = peer_policy.get("last_sequence", 0)
    if type(sequence_floor) is not int or sequence_floor < 1:
        raise TransportAttestationError("Trusted peer sequence_floor must be a positive integer.")
    if type(last_sequence) is not int or last_sequence < 0:
        raise TransportAttestationError("Trusted peer last_sequence must be a non-negative integer.")
    if peer_sequence < max(sequence_floor, last_sequence + 1):
        raise TransportAttestationError("Peer sequence is below the trust lifecycle floor or high-water mark.")
    _positive_int(c["issued_at_epoch_ms"], "peer issued_at_epoch_ms")
    if type(c["hop_index"]) is not int or c["hop_index"] < 0:
        raise TransportAttestationError("peer hop_index must be a non-negative integer.")
    for name in ("input_digest", "output_digest", "path_receipt_digest", "tls_server_cert_sha256"):
        _digest(c[name], f"peer.{name}")
    _digest(c["parent_capsule_digest"], "peer.parent_capsule_digest", nullable=True)
    _digest(
        c["result_capsule_digest"],
        "peer.result_capsule_digest",
        nullable=(c["schema"] == REMOTE_HOP_CLAIM_SCHEMA),
    )
    _text(c["stage_id"], "peer.stage_id")
    if c["schema"] == REMOTE_HOP_CLAIM_SCHEMA:
        hop_receipt_digest = verify_remote_hop_receipt(c["hop_receipt"])
        if hop_receipt_digest != c["path_receipt_digest"]:
            raise TransportAttestationError("Peer hop receipt digest does not match claim path_receipt_digest.")
        for field in ("request_id", "nonce", "hop_index", "hop_id", "stage_id", "input_digest", "output_digest"):
            if c["hop_receipt"][field] != c[field]:
                raise TransportAttestationError(f"Peer hop receipt {field} does not match signed claim.")
    if expected_path_receipt_digest is not None and c["path_receipt_digest"] != _digest(
        expected_path_receipt_digest, "expected_path_receipt_digest"
    ):
        raise TransportAttestationError("Peer claim path receipt does not match expected path receipt.")
    c_body = {k: v for k, v in c.items() if k not in ("claim_digest", "signature_hex", "signature_scheme")}
    c_schema = str(c["schema"])
    c_digest = domain_digest(c_schema, c_body)
    if c["claim_digest"] != c_digest:
        raise TransportAttestationError("Peer execution claim digest mismatch.")
    if _HEX128.fullmatch(str(c["signature_hex"])) is None:
        raise TransportAttestationError("Malformed peer Ed25519 signature.")
    c_domain = (
        "vl.transport-execution-claim.v2.sig.v1"
        if c_schema == REMOTE_HOP_CLAIM_SCHEMA
        else "vl.transport-execution-claim.sig.v1"
    )
    c_sig_msg = canonical_bytes({"claim_digest": c_digest, "domain": c_domain})
    if not ed25519_verify(peer_pk, c_sig_msg, str(c["signature_hex"])):
        raise TransportAttestationError("Invalid peer execution Ed25519 signature.")

    t = _exact_keys(
        a["transport"],
        {
            "schema", "scheme", "host", "port", "pinned_ip", "http_status",
            "tls_peer_cert_sha256", "tls_version", "tls_cipher", "alpn_protocol",
            "tls_hostname_verified", "authorization_header_sent", "client_certificate_configured",
        },
        "transport observation",
    )
    if t["schema"] != TRANSPORT_SCHEMA or t["scheme"] != "https":
        raise TransportAttestationError("Remote execution attestation requires HTTPS transport.")
    host = _text(t["host"], "transport.host").lower()
    allowed_hosts = peer_policy.get("allowed_hosts")
    if not isinstance(allowed_hosts, (list, tuple, set)) or host not in {str(x).lower() for x in allowed_hosts}:
        raise TransportAttestationError("Observed TLS hostname is not allowed for this peer.")
    try:
        ipaddress.ip_address(str(t["pinned_ip"]))
    except ValueError as exc:
        raise TransportAttestationError("Observed pinned IP is malformed.") from exc
    if type(t["port"]) is not int or not 1 <= t["port"] <= 65535:
        raise TransportAttestationError("Observed port is invalid.")
    allowed_ports = peer_policy.get("allowed_ports")
    if not isinstance(allowed_ports, (list, tuple, set)) or t["port"] not in allowed_ports:
        raise TransportAttestationError("Observed TCP port is not allowed for this peer.")
    if type(t["http_status"]) is not int or not 200 <= t["http_status"] < 300:
        raise TransportAttestationError("Non-success HTTP response cannot attest successful execution.")
    if t["tls_hostname_verified"] is not True:
        raise TransportAttestationError("Local TLS hostname/certificate verification was not established.")
    observed_cert = _digest(t["tls_peer_cert_sha256"], "transport.tls_peer_cert_sha256")
    trusted_cert = _digest(peer_policy.get("tls_cert_sha256"), "trusted peer tls_cert_sha256")
    claimed_cert = _digest(c["tls_server_cert_sha256"], "peer.tls_server_cert_sha256")
    if observed_cert != trusted_cert or claimed_cert != observed_cert:
        raise TransportAttestationError("Observed, claimed, and configured TLS server certificate pins differ.")
    _text(t["tls_version"], "transport.tls_version")
    _text(t["tls_cipher"], "transport.tls_cipher")
    if type(t["authorization_header_sent"]) is not bool:
        raise TransportAttestationError("authorization_header_sent must be boolean.")
    if t["client_certificate_configured"] is not None and type(t["client_certificate_configured"]) is not bool:
        raise TransportAttestationError("client_certificate_configured must be boolean or null.")
    if type(t["tls_hostname_verified"]) is not bool:
        raise TransportAttestationError("tls_hostname_verified must be boolean.")

    current = int(time.time() * 1000) if now_epoch_ms is None else int(now_epoch_ms)
    if max_clock_skew_ms is not None:
        if abs(current - observed_at) > max_clock_skew_ms:
            raise TransportAttestationError("Local transport observation is outside freshness window.")
        if abs(current - int(c["issued_at_epoch_ms"])) > max_clock_skew_ms:
            raise TransportAttestationError("Peer execution claim is outside freshness window.")
    return {
        "attestation_digest": a_digest,
        "peer_claim_digest": c_digest,
        "issuer_id": issuer,
        "peer_id": peer_id,
        "request_id": request_id,
        "nonce": nonce,
        "sequence": sequence,
        "peer_sequence": int(c["sequence"]),
        "hop_index": int(c["hop_index"]),
        "stage_id": c["stage_id"],
        "input_digest": c["input_digest"],
        "output_digest": c["output_digest"],
        "path_receipt_digest": c["path_receipt_digest"],
        "hop_id": c.get("hop_id"),
        "hop_receipt": dict(c["hop_receipt"]) if c["schema"] == REMOTE_HOP_CLAIM_SCHEMA else None,
        "parent_capsule_digest": c["parent_capsule_digest"],
        "result_capsule_digest": c["result_capsule_digest"],
        "status": "PASS",
    }


class AttestationReplayStore:
    """Crash-safe SQLite replay ledger with atomic per-identity sequence advancement.

    The database must live on protected durable storage. Restoring an old database
    snapshot can roll replay state back; deployments should pair this ledger with
    an independently supplied, one-time expected_nonce challenge.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise TransportAttestationError("Replay ledger symlink refused.")
        existed = self.path.exists()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sequence_state (identity TEXT PRIMARY KEY, last_sequence INTEGER NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS seen_nonces (nonce TEXT PRIMARY KEY, attestation_digest TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS consumed_peer_challenges (nonce TEXT PRIMARY KEY, request_id TEXT NOT NULL, peer_id TEXT NOT NULL)"
            )
        if not existed and os.name != "nt":
            os.chmod(self.path, 0o600)

    def consume_peer_challenge(self, *, nonce: str, request_id: str, peer_id: str) -> None:
        """Consume a remote execution challenge before running any requested work."""
        nonce_dg = _digest(nonce, "challenge nonce")
        request = _text(request_id, "challenge request_id")
        peer = _text(peer_id, "peer_id")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO consumed_peer_challenges(nonce,request_id,peer_id) VALUES (?,?,?)",
                (nonce_dg, request, peer),
            )
            conn.execute("COMMIT")
        except sqlite3.IntegrityError as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise TransportAttestationError("Remote execution challenge replay refused.") from exc
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30.0, isolation_level=None)

    def accept(
        self,
        attestation: Mapping[str, Any],
        *,
        trusted_reporters: Mapping[str, str],
        trusted_peers: Mapping[str, Mapping[str, Any]],
        expected_nonce: str,
        expected_request_id: str | None = None,
        expected_path_receipt_digest: str | None = None,
    ) -> dict[str, Any]:
        """Verify then atomically consume nonce and both issuer sequence numbers."""
        result = verify_transport_execution_attestation(
            attestation,
            trusted_reporters=trusted_reporters,
            trusted_peers=trusted_peers,
            expected_nonce=expected_nonce,
            expected_request_id=expected_request_id,
            expected_path_receipt_digest=expected_path_receipt_digest,
        )
        identities = (
            ("reporter:" + result["issuer_id"], result["sequence"]),
            ("peer:" + result["peer_id"], result["peer_sequence"]),
        )
        if identities[0][0] == identities[1][0]:
            raise TransportAttestationError("Reporter and peer sequence namespaces collided.")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO seen_nonces(nonce, attestation_digest) VALUES (?, ?)",
                (result["nonce"], result["attestation_digest"]),
            )
            for identity, sequence in identities:
                row = conn.execute(
                    "SELECT last_sequence FROM sequence_state WHERE identity = ?", (identity,)
                ).fetchone()
                last_sequence = 0 if row is None else int(row[0])
                if sequence <= last_sequence:
                    raise TransportAttestationError(
                        f"Replay/order refusal for {identity}: sequence {sequence} is not greater than {last_sequence}."
                    )
                conn.execute(
                    "INSERT INTO sequence_state(identity,last_sequence) VALUES (?,?) "
                    "ON CONFLICT(identity) DO UPDATE SET last_sequence=excluded.last_sequence",
                    (identity, sequence),
                )
            conn.execute("COMMIT")
        except sqlite3.IntegrityError as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise TransportAttestationError("Replay refusal: nonce already consumed or duplicate ledger key.") from exc
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return {**result, "replay_protected": True}
