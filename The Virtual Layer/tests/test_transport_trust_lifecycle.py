"""Stage 10.4 — signed peer identity transitions and revocable trust registries."""
from __future__ import annotations

import copy
from pathlib import Path
import sqlite3

import pytest

from vl.canonical import Ed25519Keypair
from vl.trust_lifecycle import (
    TransportTrustLifecycleError,
    TransportTrustRegistryStore,
    build_signed_peer_key_transition,
    build_signed_trust_registry,
    build_trust_peer_record,
    trusted_execution_peers_from_registry,
    verify_peer_key_transition,
    verify_signed_trust_registry,
)

NOW = 1_790_000_000_000


def _key(seed: int) -> Ed25519Keypair:
    return Ed25519Keypair.from_seed(bytes([seed]) * 32)


def _pin(label: str) -> str:
    import hashlib

    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _peer(
    keypair: Ed25519Keypair,
    *,
    tls_pin: str,
    generation: int = 1,
    genesis_key: str | None = None,
    genesis_pin: str | None = None,
    chain: tuple[dict, ...] = (),
    last_sequence: int = 0,
    status: str = "active",
    revoked_at: int | None = None,
) -> dict:
    return build_trust_peer_record(
        peer_id="peer-alpha",
        generation=generation,
        genesis_public_key_hex=genesis_key,
        genesis_tls_cert_sha256=genesis_pin,
        public_key_hex=keypair.public_key_hex,
        tls_cert_sha256=tls_pin,
        allowed_hosts=["peer.example.test", "peer.internal.test"],
        allowed_ports=[443, 8443],
        transition_chain=chain,
        last_sequence=last_sequence,
        status=status,
        revoked_at_epoch_ms=revoked_at,
    )


def _registry(
    authority: Ed25519Keypair,
    peers: list[dict],
    *,
    version: int,
    previous: str | None,
    issued: int,
) -> dict:
    return build_signed_trust_registry(
        registry_id="vl-production-peers",
        version=version,
        previous_registry_digest=previous,
        authority_id="ops-root-01",
        authority_keypair=authority,
        peers=peers,
        issued_at_epoch_ms=issued,
        expires_at_epoch_ms=issued + 20_000,
    )


def _rotate(
    old_peer: dict,
    old_key: Ed25519Keypair,
    next_key: Ed25519Keypair,
    *,
    next_pin: str,
    last_sequence: int,
) -> tuple[dict, dict]:
    predecessor = old_peer["transition_chain"][-1]["transition_digest"] if old_peer["transition_chain"] else None
    transition = build_signed_peer_key_transition(
        peer_id=old_peer["peer_id"],
        from_generation=old_peer["generation"],
        previous_public_key_hex=old_peer["public_key_hex"],
        next_public_key_hex=next_key.public_key_hex,
        previous_tls_cert_sha256=old_peer["tls_cert_sha256"],
        next_tls_cert_sha256=next_pin,
        previous_keypair=old_key,
        next_keypair=next_key,
        last_sequence_old_key=last_sequence,
        previous_transition_digest=predecessor,
        issued_at_epoch_ms=NOW + 100,
    )
    peer = _peer(
        next_key,
        tls_pin=next_pin,
        generation=old_peer["generation"] + 1,
        genesis_key=old_peer["genesis_public_key_hex"],
        genesis_pin=old_peer["genesis_tls_cert_sha256"],
        chain=tuple([*old_peer["transition_chain"], transition]),
        last_sequence=last_sequence,
    )
    return peer, transition


def test_peer_key_transition_requires_old_authority_new_possession_and_sequence_continuity():
    old_key, new_key = _key(1), _key(2)
    old_pin, new_pin = _pin("old-tls"), _pin("new-tls")
    transition = build_signed_peer_key_transition(
        peer_id="peer-alpha",
        from_generation=1,
        previous_public_key_hex=old_key.public_key_hex,
        next_public_key_hex=new_key.public_key_hex,
        previous_tls_cert_sha256=old_pin,
        next_tls_cert_sha256=new_pin,
        previous_keypair=old_key,
        next_keypair=new_key,
        last_sequence_old_key=19,
        issued_at_epoch_ms=NOW,
    )
    verified = verify_peer_key_transition(
        transition,
        expected_peer_id="peer-alpha",
        expected_generation=1,
        expected_public_key_hex=old_key.public_key_hex,
        expected_tls_cert_sha256=old_pin,
        expected_previous_transition_digest=None,
        minimum_last_sequence=19,
    )
    assert verified["generation"] == 2
    assert verified["public_key_hex"] == new_key.public_key_hex
    assert verified["tls_cert_sha256"] == new_pin
    assert verified["sequence_floor"] == 20

    with pytest.raises(TransportTrustLifecycleError, match="sequence"):
        verify_peer_key_transition(
            transition,
            expected_peer_id="peer-alpha",
            expected_generation=1,
            expected_public_key_hex=old_key.public_key_hex,
            expected_tls_cert_sha256=old_pin,
            expected_previous_transition_digest=None,
            minimum_last_sequence=20,
        )

    tampered = copy.deepcopy(transition)
    tampered["next_key_signature_hex"] = "0" * 128
    with pytest.raises(TransportTrustLifecycleError, match="signature"):
        verify_peer_key_transition(
            tampered,
            expected_peer_id="peer-alpha",
            expected_generation=1,
            expected_public_key_hex=old_key.public_key_hex,
            expected_tls_cert_sha256=old_pin,
            expected_previous_transition_digest=None,
        )


def test_registry_install_is_monotonic_restart_safe_and_projects_live_peer_policy(tmp_path: Path):
    authority = _key(9)
    old_key, new_key = _key(3), _key(4)
    old_pin, new_pin = _pin("peer-cert-old"), _pin("peer-cert-new")
    peer_v1 = _peer(old_key, tls_pin=old_pin, last_sequence=7)
    registry_v1 = _registry(authority, [peer_v1], version=1, previous=None, issued=NOW)
    verify_signed_trust_registry(
        registry_v1,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 1,
    )
    store_path = tmp_path / "trust-registry.sqlite3"
    store = TransportTrustRegistryStore(store_path)
    store.install(
        registry_v1,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 1,
    )

    peer_v2, transition = _rotate(
        peer_v1, old_key, new_key, next_pin=new_pin, last_sequence=7
    )
    registry_v2 = _registry(
        authority,
        [peer_v2],
        version=2,
        previous=registry_v1["registry_digest"],
        issued=NOW + 200,
    )
    installed = store.install(
        registry_v2,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 201,
    )
    assert installed["registry_digest"] == registry_v2["registry_digest"]
    assert transition["transition_digest"] == peer_v2["transition_chain"][-1]["transition_digest"]

    reopened = TransportTrustRegistryStore(store_path)
    latest = reopened.latest(
        "vl-production-peers",
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 202,
    )
    trusted = trusted_execution_peers_from_registry(
        latest,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 202,
    )
    assert trusted["peer-alpha"]["public_key_hex"] == new_key.public_key_hex
    assert trusted["peer-alpha"]["tls_cert_sha256"] == new_pin
    assert trusted["peer-alpha"]["allowed_hosts"] == ["peer.example.test", "peer.internal.test"]
    assert trusted["peer-alpha"]["allowed_ports"] == [443, 8443]
    assert trusted["peer-alpha"]["sequence_floor"] == 8


def test_registry_rejects_tampering_wrong_authority_expiry_and_unlinked_rotation(tmp_path: Path):
    authority, old_key, new_key = _key(10), _key(11), _key(12)
    old_pin = _pin("peer-cert-a")
    peer = _peer(old_key, tls_pin=old_pin)
    registry = _registry(authority, [peer], version=1, previous=None, issued=NOW)

    altered = copy.deepcopy(registry)
    altered["peers"][0]["allowed_hosts"] = ["attacker.example.test"]
    with pytest.raises(TransportTrustLifecycleError, match="digest"):
        verify_signed_trust_registry(
            altered,
            trusted_authority_id="ops-root-01",
            trusted_authority_public_key_hex=authority.public_key_hex,
            now_epoch_ms=NOW + 1,
        )

    with pytest.raises(TransportTrustLifecycleError, match="authority"):
        verify_signed_trust_registry(
            registry,
            trusted_authority_id="ops-root-01",
            trusted_authority_public_key_hex=_key(99).public_key_hex,
            now_epoch_ms=NOW + 1,
        )
    with pytest.raises(TransportTrustLifecycleError, match="expired"):
        verify_signed_trust_registry(
            registry,
            trusted_authority_id="ops-root-01",
            trusted_authority_public_key_hex=authority.public_key_hex,
            now_epoch_ms=NOW + 20_001,
        )

    # A registry authority cannot rewrite the peer's current key without an
    # old-key authorization + new-key proof-of-possession record.
    unlinked = _peer(new_key, tls_pin=_pin("peer-cert-b"))
    forked = _registry(
        authority, [unlinked], version=2, previous=registry["registry_digest"], issued=NOW + 200
    )
    store = TransportTrustRegistryStore(tmp_path / "fork.sqlite3")
    store.install(
        registry,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 1,
    )
    with pytest.raises(TransportTrustLifecycleError, match="genesis|transition"):
        store.install(
            forked,
            trusted_authority_id="ops-root-01",
            trusted_authority_public_key_hex=authority.public_key_hex,
            now_epoch_ms=NOW + 201,
        )


def test_registry_rejects_stale_forks_peer_removal_and_revocation_reactivation(tmp_path: Path):
    authority, old_key, new_key = _key(20), _key(21), _key(22)
    old_pin = _pin("revocation-tls-a")
    peer_v1 = _peer(old_key, tls_pin=old_pin, last_sequence=4)
    registry_v1 = _registry(authority, [peer_v1], version=1, previous=None, issued=NOW)
    store = TransportTrustRegistryStore(tmp_path / "revocation.sqlite3")
    store.install(
        registry_v1,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 1,
    )

    peer_v2, _ = _rotate(
        peer_v1, old_key, new_key, next_pin=_pin("revocation-tls-b"), last_sequence=4
    )
    registry_v2 = _registry(
        authority,
        [peer_v2],
        version=2,
        previous=registry_v1["registry_digest"],
        issued=NOW + 200,
    )
    store.install(
        registry_v2,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 201,
    )

    # A valid signature alone cannot install a stale version or a fork from
    # an earlier registry digest.
    with pytest.raises(TransportTrustLifecycleError, match="stale|forked"):
        store.install(
            registry_v1,
            trusted_authority_id="ops-root-01",
            trusted_authority_public_key_hex=authority.public_key_hex,
            now_epoch_ms=NOW + 202,
        )
    fork = _registry(
        authority,
        [peer_v2],
        version=3,
        previous=registry_v1["registry_digest"],
        issued=NOW + 300,
    )
    with pytest.raises(TransportTrustLifecycleError, match="stale|forked"):
        store.install(
            fork,
            trusted_authority_id="ops-root-01",
            trusted_authority_public_key_hex=authority.public_key_hex,
            now_epoch_ms=NOW + 301,
        )

    revoked = build_trust_peer_record(
        peer_id=peer_v2["peer_id"],
        generation=peer_v2["generation"],
        genesis_public_key_hex=peer_v2["genesis_public_key_hex"],
        genesis_tls_cert_sha256=peer_v2["genesis_tls_cert_sha256"],
        public_key_hex=peer_v2["public_key_hex"],
        tls_cert_sha256=peer_v2["tls_cert_sha256"],
        allowed_hosts=peer_v2["allowed_hosts"],
        allowed_ports=peer_v2["allowed_ports"],
        transition_chain=peer_v2["transition_chain"],
        last_sequence=peer_v2["last_sequence"],
        status="revoked",
        revoked_at_epoch_ms=NOW + 350,
    )
    registry_v3 = _registry(
        authority,
        [revoked],
        version=3,
        previous=registry_v2["registry_digest"],
        issued=NOW + 400,
    )
    store.install(
        registry_v3,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 401,
    )
    assert trusted_execution_peers_from_registry(
        registry_v3,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 402,
    ) == {}

    reactivated = build_trust_peer_record(
        peer_id=peer_v2["peer_id"],
        generation=peer_v2["generation"],
        genesis_public_key_hex=peer_v2["genesis_public_key_hex"],
        genesis_tls_cert_sha256=peer_v2["genesis_tls_cert_sha256"],
        public_key_hex=peer_v2["public_key_hex"],
        tls_cert_sha256=peer_v2["tls_cert_sha256"],
        allowed_hosts=peer_v2["allowed_hosts"],
        allowed_ports=peer_v2["allowed_ports"],
        transition_chain=peer_v2["transition_chain"],
        last_sequence=peer_v2["last_sequence"],
    )
    registry_v4 = _registry(
        authority,
        [reactivated],
        version=4,
        previous=registry_v3["registry_digest"],
        issued=NOW + 500,
    )
    with pytest.raises(TransportTrustLifecycleError, match="reactivated"):
        store.install(
            registry_v4,
            trusted_authority_id="ops-root-01",
            trusted_authority_public_key_hex=authority.public_key_hex,
            now_epoch_ms=NOW + 501,
        )


def test_registry_latest_detects_durable_head_metadata_tampering(tmp_path: Path):
    authority, peer_key = _key(30), _key(31)
    registry = _registry(
        authority,
        [_peer(peer_key, tls_pin=_pin("head-check"))],
        version=1,
        previous=None,
        issued=NOW,
    )
    path = tmp_path / "tampered-head.sqlite3"
    store = TransportTrustRegistryStore(path)
    store.install(
        registry,
        trusted_authority_id="ops-root-01",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=NOW + 1,
    )
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE registry_heads SET digest=? WHERE registry_id=?",
            (_pin("wrong-head"), "vl-production-peers"),
        )
        connection.commit()

    reopened = TransportTrustRegistryStore(path)
    with pytest.raises(TransportTrustLifecycleError, match="head"):
        reopened.latest(
            "vl-production-peers",
            trusted_authority_id="ops-root-01",
            trusted_authority_public_key_hex=authority.public_key_hex,
            now_epoch_ms=NOW + 2,
        )
