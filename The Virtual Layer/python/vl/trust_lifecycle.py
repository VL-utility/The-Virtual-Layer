"""Signed peer-key transitions and a monotonic, revocable trust registry.

The registry authority is pinned out of band. Peer rotations are separately
dual-signed by the retiring and replacement Ed25519 keys, so registry changes
cannot silently rewrite an existing peer identity. The local SQLite journal
is append-only through this API and detects stale/forked updates; it is not a
substitute for an independently replicated quorum against whole-database
rollback.
"""
from __future__ import annotations

import ipaddress
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

from vl.authority import AuthorityRefusedError, advisory_file_lock
from vl.canonical import (
    Ed25519Keypair,
    canonical_bytes,
    domain_digest,
    ed25519_verify,
    parse_strict_json,
)

PEER_KEY_TRANSITION_SCHEMA = "vl.transport-peer-key-transition.v1"
TRUST_REGISTRY_SCHEMA = "vl.transport-trust-registry.v1"
TRUST_REGISTRY_SIGNATURE_DOMAIN = "vl.transport-trust-registry.sig.v1"
_PEER_TRANSITION_OLD_DOMAIN = "vl.transport-peer-key-transition.old-key.sig.v1"
_PEER_TRANSITION_NEW_DOMAIN = "vl.transport-peer-key-transition.new-key.sig.v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX128 = re.compile(r"^[0-9a-f]{128}$")
_PEER_FIELDS = {
    "peer_id",
    "generation",
    "genesis_public_key_hex",
    "genesis_tls_cert_sha256",
    "public_key_hex",
    "tls_cert_sha256",
    "allowed_hosts",
    "allowed_ports",
    "status",
    "revoked_at_epoch_ms",
    "last_sequence",
    "sequence_floor",
    "transition_chain",
}
_TRANSITION_FIELDS = {
    "schema",
    "peer_id",
    "from_generation",
    "to_generation",
    "previous_public_key_hex",
    "next_public_key_hex",
    "previous_tls_cert_sha256",
    "next_tls_cert_sha256",
    "last_sequence_old_key",
    "new_sequence_floor",
    "previous_transition_digest",
    "issued_at_epoch_ms",
    "transition_digest",
    "previous_key_signature_hex",
    "next_key_signature_hex",
    "signature_scheme",
}
_REGISTRY_FIELDS = {
    "schema",
    "registry_id",
    "version",
    "previous_registry_digest",
    "authority_id",
    "authority_public_key_hex",
    "issued_at_epoch_ms",
    "expires_at_epoch_ms",
    "peers",
    "registry_digest",
    "signature_hex",
    "signature_scheme",
}


class TransportTrustLifecycleError(AuthorityRefusedError):
    """A peer identity transition or trust-registry lifecycle invariant failed."""


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value or value.strip() != value:
        raise TransportTrustLifecycleError(f"{name} must be non-empty trimmed text.")
    return value


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise TransportTrustLifecycleError(f"{name} must be an integer >= {minimum}.")
    return value


def _digest(value: Any, name: str, *, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    if type(value) is not str or _HEX64.fullmatch(value) is None:
        raise TransportTrustLifecycleError(f"{name} must be lowercase SHA-256 hex.")
    return value


def _signature(value: Any, name: str) -> str:
    if type(value) is not str or _HEX128.fullmatch(value) is None:
        raise TransportTrustLifecycleError(f"{name} must be a 64-byte Ed25519 signature in lowercase hex.")
    return value


def _exact(value: Any, fields: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise TransportTrustLifecycleError(f"{name} has missing or unexpected fields.")
    return value


def _host_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise TransportTrustLifecycleError("allowed_hosts must be a list.")
    hosts: list[str] = []
    for item in value:
        host = _text(item, "allowed host").lower()
        if len(host) > 253 or "*" in host or "/" in host or "://" in host:
            raise TransportTrustLifecycleError("Wildcard, URL, or oversized host policy is refused.")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            labels = host.split(".")
            if any(
                not label
                or len(label) > 63
                or not label[0].isalnum()
                or not label[-1].isalnum()
                or any(not (ch.isascii() and (ch.isalnum() or ch == "-")) for ch in label)
                for label in labels
            ):
                raise TransportTrustLifecycleError("allowed_hosts contains a malformed DNS name.")
        hosts.append(host)
    if hosts != sorted(set(hosts)):
        raise TransportTrustLifecycleError("allowed_hosts must be sorted and unique.")
    return hosts


def _port_list(value: Any) -> list[int]:
    if not isinstance(value, (list, tuple)):
        raise TransportTrustLifecycleError("allowed_ports must be a list.")
    ports = [_integer(item, "allowed port", minimum=1) for item in value]
    if any(port > 65535 for port in ports) or ports != sorted(set(ports)):
        raise TransportTrustLifecycleError("allowed_ports must be sorted, unique TCP ports in 1..65535.")
    return ports


def build_signed_peer_key_transition(
    *,
    peer_id: str,
    from_generation: int,
    previous_public_key_hex: str,
    next_public_key_hex: str,
    previous_tls_cert_sha256: str,
    next_tls_cert_sha256: str,
    previous_keypair: Ed25519Keypair,
    next_keypair: Ed25519Keypair,
    last_sequence_old_key: int,
    previous_transition_digest: str | None = None,
    issued_at_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Create a dual-signed, predecessor-linked identity and TLS-pin transition."""
    peer = _text(peer_id, "peer_id")
    generation = _integer(from_generation, "from_generation", minimum=1)
    old_key = _digest(previous_public_key_hex, "previous_public_key_hex")
    new_key = _digest(next_public_key_hex, "next_public_key_hex")
    old_cert = _digest(previous_tls_cert_sha256, "previous_tls_cert_sha256")
    new_cert = _digest(next_tls_cert_sha256, "next_tls_cert_sha256")
    last_sequence = _integer(last_sequence_old_key, "last_sequence_old_key")
    predecessor = _digest(previous_transition_digest, "previous_transition_digest", nullable=True)
    issued = int(time.time() * 1000) if issued_at_epoch_ms is None else _integer(
        issued_at_epoch_ms, "issued_at_epoch_ms", minimum=1
    )
    if previous_keypair.public_key_hex != old_key:
        raise TransportTrustLifecycleError("Retiring keypair does not match previous_public_key_hex.")
    if next_keypair.public_key_hex != new_key:
        raise TransportTrustLifecycleError("Replacement keypair does not match next_public_key_hex.")
    if old_key == new_key:
        raise TransportTrustLifecycleError("A key transition must replace the public key.")
    body = {
        "schema": PEER_KEY_TRANSITION_SCHEMA,
        "peer_id": peer,
        "from_generation": generation,
        "to_generation": generation + 1,
        "previous_public_key_hex": old_key,
        "next_public_key_hex": new_key,
        "previous_tls_cert_sha256": old_cert,
        "next_tls_cert_sha256": new_cert,
        "last_sequence_old_key": last_sequence,
        "new_sequence_floor": last_sequence + 1,
        "previous_transition_digest": predecessor,
        "issued_at_epoch_ms": issued,
    }
    transition_digest = domain_digest(PEER_KEY_TRANSITION_SCHEMA, body)
    old_message = canonical_bytes({
        "transition_digest": transition_digest,
        "domain": _PEER_TRANSITION_OLD_DOMAIN,
    })
    new_message = canonical_bytes({
        "transition_digest": transition_digest,
        "domain": _PEER_TRANSITION_NEW_DOMAIN,
    })
    return {
        **body,
        "transition_digest": transition_digest,
        "previous_key_signature_hex": previous_keypair.sign(old_message),
        "next_key_signature_hex": next_keypair.sign(new_message),
        "signature_scheme": "ed25519-rfc8032",
    }


def verify_peer_key_transition(
    transition: Mapping[str, Any],
    *,
    expected_peer_id: str,
    expected_generation: int,
    expected_public_key_hex: str,
    expected_tls_cert_sha256: str,
    expected_previous_transition_digest: str | None,
    minimum_last_sequence: int = 0,
) -> dict[str, Any]:
    """Verify both key signatures and exact continuity from a known peer state."""
    item = _exact(transition, _TRANSITION_FIELDS, "peer key transition")
    if item["schema"] != PEER_KEY_TRANSITION_SCHEMA or item["signature_scheme"] != "ed25519-rfc8032":
        raise TransportTrustLifecycleError("Unsupported peer key transition schema or signature scheme.")
    peer = _text(item["peer_id"], "transition.peer_id")
    generation = _integer(item["from_generation"], "transition.from_generation", minimum=1)
    next_generation = _integer(item["to_generation"], "transition.to_generation", minimum=2)
    if peer != expected_peer_id or generation != expected_generation or next_generation != generation + 1:
        raise TransportTrustLifecycleError("Peer key transition identity or generation is discontinuous.")
    old_key = _digest(item["previous_public_key_hex"], "transition.previous_public_key_hex")
    new_key = _digest(item["next_public_key_hex"], "transition.next_public_key_hex")
    old_cert = _digest(item["previous_tls_cert_sha256"], "transition.previous_tls_cert_sha256")
    new_cert = _digest(item["next_tls_cert_sha256"], "transition.next_tls_cert_sha256")
    predecessor = _digest(item["previous_transition_digest"], "transition.previous_transition_digest", nullable=True)
    expected_predecessor = _digest(
        expected_previous_transition_digest, "expected_previous_transition_digest", nullable=True
    )
    last_sequence = _integer(item["last_sequence_old_key"], "transition.last_sequence_old_key")
    floor = _integer(item["new_sequence_floor"], "transition.new_sequence_floor", minimum=1)
    issued = _integer(item["issued_at_epoch_ms"], "transition.issued_at_epoch_ms", minimum=1)
    if old_key != _digest(expected_public_key_hex, "expected_public_key_hex"):
        raise TransportTrustLifecycleError("Transition does not start at the currently trusted peer key.")
    if old_cert != _digest(expected_tls_cert_sha256, "expected_tls_cert_sha256"):
        raise TransportTrustLifecycleError("Transition does not start at the currently trusted TLS pin.")
    if predecessor != expected_predecessor:
        raise TransportTrustLifecycleError("Peer key transition predecessor digest does not match.")
    if last_sequence < _integer(minimum_last_sequence, "minimum_last_sequence"):
        raise TransportTrustLifecycleError("Peer key transition would roll back the known signing sequence.")
    if floor != last_sequence + 1 or new_key == old_key:
        raise TransportTrustLifecycleError("Peer key transition sequence floor or replacement key is invalid.")
    _signature(item["previous_key_signature_hex"], "previous_key_signature_hex")
    _signature(item["next_key_signature_hex"], "next_key_signature_hex")
    body = {key: value for key, value in item.items() if key not in {
        "transition_digest", "previous_key_signature_hex", "next_key_signature_hex", "signature_scheme"
    }}
    actual_digest = domain_digest(PEER_KEY_TRANSITION_SCHEMA, body)
    if item["transition_digest"] != actual_digest:
        raise TransportTrustLifecycleError("Peer key transition digest mismatch.")
    old_message = canonical_bytes({
        "transition_digest": actual_digest,
        "domain": _PEER_TRANSITION_OLD_DOMAIN,
    })
    new_message = canonical_bytes({
        "transition_digest": actual_digest,
        "domain": _PEER_TRANSITION_NEW_DOMAIN,
    })
    if not ed25519_verify(old_key, old_message, item["previous_key_signature_hex"]):
        raise TransportTrustLifecycleError("Retiring peer key did not authorize the transition.")
    if not ed25519_verify(new_key, new_message, item["next_key_signature_hex"]):
        raise TransportTrustLifecycleError("Replacement peer-key signature did not prove possession.")
    return {
        "peer_id": peer,
        "generation": next_generation,
        "public_key_hex": new_key,
        "tls_cert_sha256": new_cert,
        "last_sequence": last_sequence,
        "sequence_floor": floor,
        "transition_digest": actual_digest,
        "status": "PASS",
    }


def build_trust_peer_record(
    *,
    peer_id: str,
    public_key_hex: str,
    tls_cert_sha256: str,
    allowed_hosts: Sequence[str],
    allowed_ports: Sequence[int],
    generation: int = 1,
    genesis_public_key_hex: str | None = None,
    genesis_tls_cert_sha256: str | None = None,
    transition_chain: Sequence[Mapping[str, Any]] = (),
    last_sequence: int = 0,
    status: str = "active",
    revoked_at_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Build one normalized registry peer entry, including its complete rotation chain."""
    current_key = _digest(public_key_hex, "public_key_hex")
    current_cert = _digest(tls_cert_sha256, "tls_cert_sha256")
    genesis_key = current_key if genesis_public_key_hex is None else _digest(
        genesis_public_key_hex, "genesis_public_key_hex"
    )
    genesis_cert = current_cert if genesis_tls_cert_sha256 is None else _digest(
        genesis_tls_cert_sha256, "genesis_tls_cert_sha256"
    )
    chain = [dict(item) for item in transition_chain]
    floor = 1
    if chain:
        # The full state-machine validation is performed by _verify_peer_record.
        last = chain[-1]
        if isinstance(last, Mapping) and type(last.get("new_sequence_floor")) is int:
            floor = last["new_sequence_floor"]
    record = {
        "peer_id": _text(peer_id, "peer_id"),
        "generation": _integer(generation, "generation", minimum=1),
        "genesis_public_key_hex": genesis_key,
        "genesis_tls_cert_sha256": genesis_cert,
        "public_key_hex": current_key,
        "tls_cert_sha256": current_cert,
        "allowed_hosts": _host_list(list(allowed_hosts)),
        "allowed_ports": _port_list(list(allowed_ports)),
        "status": status,
        "revoked_at_epoch_ms": revoked_at_epoch_ms,
        "last_sequence": _integer(last_sequence, "last_sequence"),
        "sequence_floor": floor,
        "transition_chain": chain,
    }
    _verify_peer_record(record)
    return record


def _verify_peer_record(peer_record: Mapping[str, Any]) -> dict[str, Any]:
    p = _exact(peer_record, _PEER_FIELDS, "trust registry peer")
    peer_id = _text(p["peer_id"], "peer.peer_id")
    generation = _integer(p["generation"], "peer.generation", minimum=1)
    genesis_key = _digest(p["genesis_public_key_hex"], "peer.genesis_public_key_hex")
    genesis_cert = _digest(p["genesis_tls_cert_sha256"], "peer.genesis_tls_cert_sha256")
    current_key = _digest(p["public_key_hex"], "peer.public_key_hex")
    current_cert = _digest(p["tls_cert_sha256"], "peer.tls_cert_sha256")
    hosts = _host_list(p["allowed_hosts"])
    ports = _port_list(p["allowed_ports"])
    status = p["status"]
    if status not in ("active", "revoked"):
        raise TransportTrustLifecycleError("Peer status must be active or revoked.")
    revoked_at = p["revoked_at_epoch_ms"]
    if status == "active" and revoked_at is not None:
        raise TransportTrustLifecycleError("Active peer cannot carry a revocation timestamp.")
    if status == "revoked":
        _integer(revoked_at, "peer.revoked_at_epoch_ms", minimum=1)
    last_sequence = _integer(p["last_sequence"], "peer.last_sequence")
    sequence_floor = _integer(p["sequence_floor"], "peer.sequence_floor", minimum=1)
    chain = p["transition_chain"]
    if not isinstance(chain, list) or len(chain) != generation - 1:
        raise TransportTrustLifecycleError("Peer transition chain length does not match its generation.")
    state_key, state_cert = genesis_key, genesis_cert
    state_generation = 1
    predecessor: str | None = None
    sequence_high_water = 0
    last_transition_issued = 0
    for transition in chain:
        result = verify_peer_key_transition(
            transition,
            expected_peer_id=peer_id,
            expected_generation=state_generation,
            expected_public_key_hex=state_key,
            expected_tls_cert_sha256=state_cert,
            expected_previous_transition_digest=predecessor,
            minimum_last_sequence=sequence_high_water,
        )
        transition_issued = int(transition["issued_at_epoch_ms"])
        if transition_issued <= last_transition_issued:
            raise TransportTrustLifecycleError("Peer key transition issue times must increase.")
        last_transition_issued = transition_issued
        state_key = result["public_key_hex"]
        state_cert = result["tls_cert_sha256"]
        state_generation = result["generation"]
        predecessor = result["transition_digest"]
        sequence_high_water = result["last_sequence"]
    expected_floor = 1 if not chain else int(chain[-1]["new_sequence_floor"])
    if (
        state_generation != generation
        or state_key != current_key
        or state_cert != current_cert
        or sequence_floor != expected_floor
        or last_sequence < sequence_high_water
    ):
        raise TransportTrustLifecycleError("Peer registry state does not equal its signed transition chain.")
    return dict(p)


def build_signed_trust_registry(
    *,
    registry_id: str,
    version: int,
    previous_registry_digest: str | None,
    authority_id: str,
    authority_keypair: Ed25519Keypair,
    peers: Sequence[Mapping[str, Any]],
    issued_at_epoch_ms: int | None = None,
    expires_at_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Build an authority-signed registry snapshot with deterministic peer ordering."""
    registry_version = _integer(version, "version", minimum=1)
    predecessor = _digest(previous_registry_digest, "previous_registry_digest", nullable=True)
    if (registry_version == 1) != (predecessor is None):
        raise TransportTrustLifecycleError("Registry version 1 must have no predecessor; later versions must.")
    issued = int(time.time() * 1000) if issued_at_epoch_ms is None else _integer(
        issued_at_epoch_ms, "issued_at_epoch_ms", minimum=1
    )
    expires = issued + 86_400_000 if expires_at_epoch_ms is None else _integer(
        expires_at_epoch_ms, "expires_at_epoch_ms", minimum=1
    )
    if expires <= issued:
        raise TransportTrustLifecycleError("Trust registry expiry must follow its issue time.")
    normalized = [_verify_peer_record(peer) for peer in peers]
    normalized.sort(key=lambda item: item["peer_id"])
    peer_ids = [item["peer_id"] for item in normalized]
    if len(set(peer_ids)) != len(peer_ids):
        raise TransportTrustLifecycleError("Trust registry contains duplicate peer IDs.")
    body = {
        "schema": TRUST_REGISTRY_SCHEMA,
        "registry_id": _text(registry_id, "registry_id"),
        "version": registry_version,
        "previous_registry_digest": predecessor,
        "authority_id": _text(authority_id, "authority_id"),
        "authority_public_key_hex": authority_keypair.public_key_hex,
        "issued_at_epoch_ms": issued,
        "expires_at_epoch_ms": expires,
        "peers": normalized,
    }
    registry_digest = domain_digest(TRUST_REGISTRY_SCHEMA, body)
    message = canonical_bytes({
        "registry_digest": registry_digest,
        "domain": TRUST_REGISTRY_SIGNATURE_DOMAIN,
    })
    return {
        **body,
        "registry_digest": registry_digest,
        "signature_hex": authority_keypair.sign(message),
        "signature_scheme": "ed25519-rfc8032",
    }


def verify_signed_trust_registry(
    registry: Mapping[str, Any],
    *,
    trusted_authority_id: str,
    trusted_authority_public_key_hex: str,
    expected_registry_id: str | None = None,
    expected_version: int | None = None,
    expected_previous_digest: str | None = None,
    now_epoch_ms: int | None = None,
    max_clock_skew_ms: int | None = 300_000,
) -> dict[str, Any]:
    """Verify authority signature, expiry, peer policy, and every embedded key transition."""
    r = _exact(registry, _REGISTRY_FIELDS, "trust registry")
    if r["schema"] != TRUST_REGISTRY_SCHEMA or r["signature_scheme"] != "ed25519-rfc8032":
        raise TransportTrustLifecycleError("Unsupported trust registry schema or signature scheme.")
    registry_id = _text(r["registry_id"], "registry.registry_id")
    version = _integer(r["version"], "registry.version", minimum=1)
    predecessor = _digest(r["previous_registry_digest"], "registry.previous_registry_digest", nullable=True)
    if (version == 1) != (predecessor is None):
        raise TransportTrustLifecycleError("Trust registry predecessor does not match its version.")
    if expected_registry_id is not None and registry_id != expected_registry_id:
        raise TransportTrustLifecycleError("Trust registry ID differs from the configured registry.")
    if expected_version is not None and version != _integer(expected_version, "expected_version", minimum=1):
        raise TransportTrustLifecycleError("Trust registry version differs from the required version.")
    if expected_previous_digest is not None and predecessor != _digest(
        expected_previous_digest, "expected_previous_digest"
    ):
        raise TransportTrustLifecycleError("Trust registry predecessor differs from the required digest.")
    authority_id = _text(r["authority_id"], "registry.authority_id")
    authority_key = _digest(r["authority_public_key_hex"], "registry.authority_public_key_hex")
    if authority_id != _text(trusted_authority_id, "trusted_authority_id"):
        raise TransportTrustLifecycleError("Trust registry authority ID is not externally trusted.")
    if authority_key != _digest(trusted_authority_public_key_hex, "trusted_authority_public_key_hex"):
        raise TransportTrustLifecycleError("Trust registry authority key is not externally trusted.")
    issued = _integer(r["issued_at_epoch_ms"], "registry.issued_at_epoch_ms", minimum=1)
    expires = _integer(r["expires_at_epoch_ms"], "registry.expires_at_epoch_ms", minimum=1)
    if expires <= issued:
        raise TransportTrustLifecycleError("Trust registry validity interval is empty.")
    current = int(time.time() * 1000) if now_epoch_ms is None else _integer(
        now_epoch_ms, "now_epoch_ms", minimum=1
    )
    if current > expires:
        raise TransportTrustLifecycleError("Trust registry has expired.")
    if max_clock_skew_ms is not None and current + _integer(
        max_clock_skew_ms, "max_clock_skew_ms"
    ) < issued:
        raise TransportTrustLifecycleError("Trust registry issue time is too far in the future.")
    peers = r["peers"]
    if not isinstance(peers, list):
        raise TransportTrustLifecycleError("Trust registry peers must be a list.")
    normalized = [_verify_peer_record(peer) for peer in peers]
    peer_ids = [item["peer_id"] for item in normalized]
    if peer_ids != sorted(set(peer_ids)):
        raise TransportTrustLifecycleError("Trust registry peers must be sorted and unique.")
    body = {key: value for key, value in r.items() if key not in {
        "registry_digest", "signature_hex", "signature_scheme"
    }}
    actual_digest = domain_digest(TRUST_REGISTRY_SCHEMA, body)
    if r["registry_digest"] != actual_digest:
        raise TransportTrustLifecycleError("Trust registry digest mismatch.")
    signature = _signature(r["signature_hex"], "registry.signature_hex")
    message = canonical_bytes({
        "registry_digest": actual_digest,
        "domain": TRUST_REGISTRY_SIGNATURE_DOMAIN,
    })
    if not ed25519_verify(authority_key, message, signature):
        raise TransportTrustLifecycleError("Trust registry authority signature is invalid.")
    return {**dict(r), "verified": True}


def _peer_state_continues(previous: Mapping[str, Any], current: Mapping[str, Any]) -> None:
    old = _verify_peer_record(previous)
    new = _verify_peer_record(current)
    if old["peer_id"] != new["peer_id"]:
        raise TransportTrustLifecycleError("Peer identity changed while comparing registry versions.")
    if (
        old["genesis_public_key_hex"] != new["genesis_public_key_hex"]
        or old["genesis_tls_cert_sha256"] != new["genesis_tls_cert_sha256"]
    ):
        raise TransportTrustLifecycleError("Peer genesis trust anchor cannot be rewritten.")
    old_chain, new_chain = old["transition_chain"], new["transition_chain"]
    if new_chain[:len(old_chain)] != old_chain:
        raise TransportTrustLifecycleError("Peer key-transition history cannot be rewritten or truncated.")
    if old["status"] == "revoked":
        if new["status"] != "revoked":
            raise TransportTrustLifecycleError("A revoked peer identity cannot be reactivated.")
        if (
            old["generation"] != new["generation"]
            or old["public_key_hex"] != new["public_key_hex"]
            or old["tls_cert_sha256"] != new["tls_cert_sha256"]
            or old_chain != new_chain
            or old["revoked_at_epoch_ms"] != new["revoked_at_epoch_ms"]
            or new["last_sequence"] < old["last_sequence"]
        ):
            raise TransportTrustLifecycleError("Revoked peer identity is immutable.")
    elif new["status"] == "revoked":
        if (
            old["generation"] != new["generation"]
            or old["public_key_hex"] != new["public_key_hex"]
            or old["tls_cert_sha256"] != new["tls_cert_sha256"]
            or old_chain != new_chain
            or new["last_sequence"] < old["last_sequence"]
        ):
            raise TransportTrustLifecycleError("Revoke the current peer identity before rotating it.")
    else:
        if new["generation"] < old["generation"] or new["last_sequence"] < old["last_sequence"]:
            raise TransportTrustLifecycleError("Peer generation or sequence high-water cannot move backward.")
        if len(new_chain) == len(old_chain):
            if (
                old["generation"] != new["generation"]
                or old["public_key_hex"] != new["public_key_hex"]
                or old["tls_cert_sha256"] != new["tls_cert_sha256"]
                or old["sequence_floor"] != new["sequence_floor"]
            ):
                raise TransportTrustLifecycleError("Peer key or TLS pin changed without a signed transition.")
        else:
            state = {
                "peer_id": old["peer_id"],
                "generation": old["generation"],
                "public_key_hex": old["public_key_hex"],
                "tls_cert_sha256": old["tls_cert_sha256"],
                "transition_digest": None if not old_chain else old_chain[-1]["transition_digest"],
                "last_sequence": old["last_sequence"],
            }
            for transition in new_chain[len(old_chain):]:
                verified = verify_peer_key_transition(
                    transition,
                    expected_peer_id=state["peer_id"],
                    expected_generation=state["generation"],
                    expected_public_key_hex=state["public_key_hex"],
                    expected_tls_cert_sha256=state["tls_cert_sha256"],
                    expected_previous_transition_digest=state["transition_digest"],
                    minimum_last_sequence=state["last_sequence"],
                )
                state.update({
                    "generation": verified["generation"],
                    "public_key_hex": verified["public_key_hex"],
                    "tls_cert_sha256": verified["tls_cert_sha256"],
                    "transition_digest": verified["transition_digest"],
                    "last_sequence": verified["last_sequence"],
                })
            if (
                state["generation"] != new["generation"]
                or state["public_key_hex"] != new["public_key_hex"]
                or state["tls_cert_sha256"] != new["tls_cert_sha256"]
                or new["sequence_floor"] != new_chain[-1]["new_sequence_floor"]
            ):
                raise TransportTrustLifecycleError("Registry peer state does not follow appended key transitions.")


class TransportTrustRegistryStore:
    """Crash-safe local append-only trust-registry journal with monotonic head checks.

    The registry authority key is supplied out of band on every install/read.
    SQLite WAL/FULL and BEGIN IMMEDIATE make each version/head update atomic.
    Whole-database rollback still requires an external quorum or trusted
    checkpoint; this store intentionally makes no distributed-consensus claim.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise TransportTrustLifecycleError("Trust registry database symlink refused.")
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self._thread_lock = threading.RLock()
        existed = self.path.exists()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS registry_entries ("
                "registry_id TEXT NOT NULL, version INTEGER NOT NULL, digest TEXT NOT NULL, "
                "document BLOB NOT NULL, PRIMARY KEY(registry_id,version), UNIQUE(registry_id,digest))"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS registry_heads ("
                "registry_id TEXT PRIMARY KEY, version INTEGER NOT NULL, digest TEXT NOT NULL)"
            )
        if not existed and os.name != "nt":
            os.chmod(self.path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        if self.path.is_symlink():
            raise TransportTrustLifecycleError("Trust registry database symlink refused.")
        return sqlite3.connect(self.path, timeout=30.0, isolation_level=None)

    def install(
        self,
        registry: Mapping[str, Any],
        *,
        trusted_authority_id: str,
        trusted_authority_public_key_hex: str,
        now_epoch_ms: int | None = None,
    ) -> dict[str, Any]:
        """Verify and atomically append exactly the next registry version."""
        verified = verify_signed_trust_registry(
            registry,
            trusted_authority_id=trusted_authority_id,
            trusted_authority_public_key_hex=trusted_authority_public_key_hex,
            now_epoch_ms=now_epoch_ms,
        )
        registry_id = verified["registry_id"]
        version = verified["version"]
        digest = verified["registry_digest"]
        document = canonical_bytes(dict(registry))
        with self._thread_lock, advisory_file_lock(self._lock_path):
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                head = conn.execute(
                    "SELECT version,digest FROM registry_heads WHERE registry_id=?",
                    (registry_id,),
                ).fetchone()
                if head is None:
                    if version != 1 or verified["previous_registry_digest"] is not None:
                        raise TransportTrustLifecycleError("First installed trust registry must be version 1.")
                    if any(peer["status"] != "active" for peer in verified["peers"]):
                        raise TransportTrustLifecycleError("Initial trust registry peers must be active.")
                else:
                    previous_version, previous_digest = int(head[0]), str(head[1])
                    if version != previous_version + 1 or verified["previous_registry_digest"] != previous_digest:
                        raise TransportTrustLifecycleError("Trust registry version is stale, skipped, or forked.")
                    row = conn.execute(
                        "SELECT document FROM registry_entries WHERE registry_id=? AND version=?",
                        (registry_id, previous_version),
                    ).fetchone()
                    if row is None:
                        raise TransportTrustLifecycleError("Trust registry head has no matching immutable entry.")
                    previous = parse_strict_json(bytes(row[0]))
                    if (
                        previous["authority_id"] != verified["authority_id"]
                        or previous["authority_public_key_hex"] != verified["authority_public_key_hex"]
                    ):
                        raise TransportTrustLifecycleError(
                            "Trust registry signing authority cannot rotate inside the same registry lineage."
                        )
                    if verified["issued_at_epoch_ms"] <= previous["issued_at_epoch_ms"]:
                        raise TransportTrustLifecycleError("Trust registry issue time must increase with its version.")
                    old_peers = {item["peer_id"]: item for item in previous["peers"]}
                    new_peers = {item["peer_id"]: item for item in verified["peers"]}
                    for peer_id, old_peer in old_peers.items():
                        new_peer = new_peers.get(peer_id)
                        if new_peer is None:
                            raise TransportTrustLifecycleError("A peer must be explicitly revoked, not removed.")
                        _peer_state_continues(old_peer, new_peer)
                        if (
                            old_peer["status"] == "active"
                            and new_peer["status"] == "revoked"
                            and new_peer["revoked_at_epoch_ms"] < previous["issued_at_epoch_ms"]
                        ):
                            raise TransportTrustLifecycleError("Peer revocation predates the preceding registry version.")
                    for peer_id, new_peer in new_peers.items():
                        if peer_id not in old_peers:
                            if (
                                new_peer["generation"] != 1
                                or new_peer["transition_chain"]
                                or new_peer["status"] != "active"
                                or new_peer["last_sequence"] != 0
                            ):
                                raise TransportTrustLifecycleError("New peers must begin at active generation 1.")
                conn.execute(
                    "INSERT INTO registry_entries(registry_id,version,digest,document) VALUES (?,?,?,?)",
                    (registry_id, version, digest, document),
                )
                conn.execute(
                    "INSERT INTO registry_heads(registry_id,version,digest) VALUES (?,?,?) "
                    "ON CONFLICT(registry_id) DO UPDATE SET version=excluded.version,digest=excluded.digest",
                    (registry_id, version, digest),
                )
                conn.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise TransportTrustLifecycleError("Duplicate or conflicting trust registry version.") from exc
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        return verified

    def latest(
        self,
        registry_id: str,
        *,
        trusted_authority_id: str,
        trusted_authority_public_key_hex: str,
        now_epoch_ms: int | None = None,
    ) -> dict[str, Any]:
        """Load and re-verify the durable head against the externally pinned authority."""
        rid = _text(registry_id, "registry_id")
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT h.version,h.digest,e.version,e.digest,e.document "
                "FROM registry_heads h "
                "JOIN registry_entries e ON e.registry_id=h.registry_id AND e.version=h.version "
                "WHERE h.registry_id=?",
                (rid,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            raise TransportTrustLifecycleError("Trust registry has no installed version.")
        head_version, head_digest, entry_version, entry_digest, document = row
        if int(head_version) != int(entry_version) or str(head_digest) != str(entry_digest):
            raise TransportTrustLifecycleError("Trust registry durable head does not match its immutable entry.")
        registry = parse_strict_json(bytes(document))
        verified = verify_signed_trust_registry(
            registry,
            trusted_authority_id=trusted_authority_id,
            trusted_authority_public_key_hex=trusted_authority_public_key_hex,
            expected_registry_id=rid,
            expected_version=int(head_version),
            now_epoch_ms=now_epoch_ms,
        )
        if verified["registry_digest"] != str(head_digest):
            raise TransportTrustLifecycleError("Trust registry durable head digest does not match the signed document.")
        return verified


def trusted_execution_peers_from_registry(
    registry: Mapping[str, Any],
    *,
    trusted_authority_id: str,
    trusted_authority_public_key_hex: str,
    now_epoch_ms: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Project only verified active peers into VLDaemonRuntime's existing trust-policy shape."""
    # verify_signed_trust_registry returns an annotated in-memory result
    # ("verified": True). Remove that annotation before strict wire-schema
    # re-validation; never permit it as an additional serialized field.
    wire_registry = dict(registry)
    wire_registry.pop("verified", None)
    verified = verify_signed_trust_registry(
        wire_registry,
        trusted_authority_id=trusted_authority_id,
        trusted_authority_public_key_hex=trusted_authority_public_key_hex,
        now_epoch_ms=now_epoch_ms,
    )
    return {
        peer["peer_id"]: {
            "public_key_hex": peer["public_key_hex"],
            "tls_cert_sha256": peer["tls_cert_sha256"],
            "allowed_hosts": list(peer["allowed_hosts"]),
            "allowed_ports": list(peer["allowed_ports"]),
            "generation": peer["generation"],
            "sequence_floor": peer["sequence_floor"],
            "last_sequence": peer["last_sequence"],
        }
        for peer in verified["peers"]
        if peer["status"] == "active"
    }
