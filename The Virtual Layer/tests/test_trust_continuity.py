"""Stage 10.5 — fixed-membership quorum anchors for trust-registry continuity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time

import pytest

from vl.attestation_identity import PersistentTransportIdentity
from vl.canonical import Ed25519Keypair, canonical_bytes, domain_digest
from vl.trust_continuity import (
    DurableTrustAuthority,
    TrustCommitDecision,
    TrustContinuityCoordinator,
    TrustContinuityError,
    TrustContinuityMembership,
    TrustContinuityProposal,
    TrustContinuityProof,
    TrustPrepareCertificate,
    TrustPrepareVote,
    verify_trust_continuity_proof,
)
from vl.trust_lifecycle import (
    TransportTrustRegistryStore,
    build_signed_trust_registry,
    build_trust_peer_record,
)

NOW = int(time.time() * 1000)
REGISTRY_ID = "vl-continuity-test-registry"
MEMBERS = ("anchor-a", "anchor-b", "anchor-c")


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _root_key() -> Ed25519Keypair:
    return Ed25519Keypair.from_seed(bytes.fromhex("71" * 32))


def _peer(seed: int) -> dict:
    key = Ed25519Keypair.from_seed(bytes([seed]) * 32)
    pin = _digest(f"tls-pin-{seed}".encode())
    return build_trust_peer_record(
        peer_id=f"peer-{seed}",
        public_key_hex=key.public_key_hex,
        tls_cert_sha256=pin,
        allowed_hosts=["peer.example.test"],
        allowed_ports=[443],
    )


def _registry(
    version: int,
    predecessor: str | None,
    *,
    peers: list[dict] | None = None,
) -> dict:
    return build_signed_trust_registry(
        registry_id=REGISTRY_ID,
        version=version,
        previous_registry_digest=predecessor,
        authority_id="registry-root",
        authority_keypair=_root_key(),
        peers=[] if peers is None else peers,
        issued_at_epoch_ms=NOW + version * 100,
        expires_at_epoch_ms=NOW + version * 100 + 86_400_000,
    )


def _cluster(tmp_path: Path):
    identities = {
        member: PersistentTransportIdentity(tmp_path / member / "identity")
        for member in MEMBERS
    }
    membership = TrustContinuityMembership(
        lineage_id="vl-production-trust-lineage",
        registry_id=REGISTRY_ID,
        coordinator_id=MEMBERS[0],
        registry_authority_id="registry-root",
        registry_authority_public_key_hex=_root_key().public_key_hex,
        member_ids=MEMBERS,
        member_public_keys={member: identity.public_key_hex for member, identity in identities.items()},
    )
    authorities = {
        member: DurableTrustAuthority(membership, member, tmp_path / member)
        for member in MEMBERS
    }
    return membership, authorities, TrustContinuityCoordinator(membership, authorities)


def _proposal(membership: TrustContinuityMembership, registry: dict) -> TrustContinuityProposal:
    return TrustContinuityProposal(
        membership_digest=membership.digest,
        lineage_id=membership.lineage_id,
        registry_id=membership.registry_id,
        generation=registry["version"],
        predecessor_registry_digest=(
            membership.genesis_registry_digest
            if registry["version"] == 1
            else registry["previous_registry_digest"]
        ),
        registry_digest=registry["registry_digest"],
        proposer_id=membership.coordinator_id,
        registry_document=registry,
    )


def test_quorum_seals_signed_registry_and_restores_exact_high_water_after_restart(tmp_path: Path):
    membership, authorities, coordinator = _cluster(tmp_path)
    registry_v1 = _registry(1, None, peers=[_peer(1)])
    proof_v1 = coordinator.seal_registry(
        registry_v1,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_000,
    )
    assert len(proof_v1.certificate.votes) == 3
    assert len(proof_v1.decisions) == 3
    assert coordinator.high_water() == (1, registry_v1["registry_digest"])
    assert verify_trust_continuity_proof(proof_v1.snapshot(), membership=membership) == proof_v1

    store = TransportTrustRegistryStore(tmp_path / "local-registry.sqlite3")
    installed_v1 = coordinator.install_registry(
        store,
        registry_v1,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_001,
    )
    assert installed_v1["registry_digest"] == registry_v1["registry_digest"]

    registry_v2 = _registry(2, registry_v1["registry_digest"], peers=[_peer(1), _peer(2)])
    proof_v2 = coordinator.seal_registry(
        registry_v2,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_200,
    )
    assert proof_v2.proposal.generation == 2
    coordinator.install_registry(
        store,
        registry_v2,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_201,
    )

    # Reconstruct all three authority processes from their independent durable
    # journals and file-protected identities.
    reopened = {
        member: DurableTrustAuthority(membership, member, tmp_path / member)
        for member in MEMBERS
    }
    restored = TrustContinuityCoordinator(membership, reopened)
    assert all(authority.verify() for authority in reopened.values())
    assert restored.high_water() == (2, registry_v2["registry_digest"])
    restored_proof = restored.latest_proof()
    assert restored_proof is not None
    assert restored_proof.snapshot() == proof_v2.snapshot()
    assert restored.verify_current_registry(
        registry_v2,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_202,
    )

    with pytest.raises(TrustContinuityError, match="stale|conflicts"):
        restored.verify_current_registry(
            registry_v1,
            trusted_authority_id="registry-root",
            trusted_authority_public_key_hex=_root_key().public_key_hex,
            now_epoch_ms=NOW + 1_203,
        )


def test_one_local_commit_is_not_a_global_head_and_retry_reuses_exact_certificate(tmp_path: Path):
    membership, authorities, coordinator = _cluster(tmp_path)
    registry = _registry(1, None)
    proposal = _proposal(membership, registry)

    vote_a = authorities[MEMBERS[0]].prepare(proposal)
    vote_b = authorities[MEMBERS[1]].prepare(proposal)
    certificate = TrustPrepareCertificate(membership.digest, proposal.digest, (vote_a, vote_b))
    decision_a = authorities[MEMBERS[0]].commit(proposal, certificate)
    assert decision_a.registry_digest == registry["registry_digest"]

    # B and C still report the genesis head: one durable local decision is not
    # enough to move the externally admitted high-water.
    assert coordinator.high_water() == (0, membership.genesis_registry_digest)
    assert coordinator.latest_proof() is None
    with pytest.raises(TrustContinuityError, match="No non-genesis"):
        coordinator.verify_current_registry(
            registry,
            trusted_authority_id="registry-root",
            trusted_authority_public_key_hex=_root_key().public_key_hex,
            now_epoch_ms=NOW + 1_000,
        )

    # Simulate a coordinator/process restart between one and two COMMITs.
    reopened = {
        member: DurableTrustAuthority(membership, member, tmp_path / member)
        for member in MEMBERS
    }
    resumed = TrustContinuityCoordinator(membership, reopened)
    proof = resumed.seal_registry(
        registry,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_001,
    )
    assert proof.certificate.snapshot() == certificate.snapshot()
    assert len(proof.decisions) >= membership.quorum_size
    assert resumed.high_water() == (1, registry["registry_digest"])


def test_conflicting_prepared_history_cannot_gather_a_second_majority(tmp_path: Path):
    membership, authorities, coordinator = _cluster(tmp_path)
    original = _registry(1, None, peers=[_peer(3)])
    conflicting = _registry(1, None, peers=[_peer(4)])
    original_proposal = _proposal(membership, original)
    authorities[MEMBERS[0]].prepare(original_proposal)
    authorities[MEMBERS[1]].prepare(original_proposal)

    # The two original votes lock a majority-intersecting set. A conflicting
    # value can collect only C's vote and therefore cannot be certified.
    with pytest.raises(TrustContinuityError, match="prepare quorum"):
        coordinator.seal_registry(
            conflicting,
            trusted_authority_id="registry-root",
            trusted_authority_public_key_hex=_root_key().public_key_hex,
            now_epoch_ms=NOW + 1_000,
        )

    proof = coordinator.seal_registry(
        original,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_001,
    )
    assert proof.proposal.digest == original_proposal.digest
    assert coordinator.high_water() == (1, original["registry_digest"])


def test_partition_without_read_or_prepare_quorum_fails_closed(tmp_path: Path):
    membership, authorities, _ = _cluster(tmp_path)
    registry = _registry(1, None)

    minority = TrustContinuityCoordinator(membership, {MEMBERS[1]: authorities[MEMBERS[1]]})
    with pytest.raises(TrustContinuityError, match="read quorum"):
        minority.seal_registry(
            registry,
            trusted_authority_id="registry-root",
            trusted_authority_public_key_hex=_root_key().public_key_hex,
            now_epoch_ms=NOW + 1_000,
        )

    # The partition containing the configured coordinator and one independent
    # member has a strict majority and can commit while C is unavailable.
    majority_partition = TrustContinuityCoordinator(
        membership,
        {MEMBERS[0]: authorities[MEMBERS[0]], MEMBERS[1]: authorities[MEMBERS[1]]},
    )
    proof = majority_partition.seal_registry(
        registry,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_001,
    )
    assert len(proof.decisions) == 2
    assert majority_partition.high_water() == (1, registry["registry_digest"])


def test_restored_stale_authority_disk_cannot_roll_back_quorum_high_water(tmp_path: Path):
    membership, authorities, coordinator = _cluster(tmp_path)
    registry_v1 = _registry(1, None)
    coordinator.seal_registry(
        registry_v1,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_000,
    )

    stale_snapshot = tmp_path / "anchor-c-at-v1.sqlite3"
    source_path = authorities[MEMBERS[2]].path
    with sqlite3.connect(source_path) as source, sqlite3.connect(stale_snapshot) as destination:
        source.backup(destination)

    registry_v2 = _registry(2, registry_v1["registry_digest"])
    coordinator.seal_registry(
        registry_v2,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_200,
    )

    # Restore only C's v1 journal volume. A and B still independently report
    # the v2 quorum head; stale C cannot make v1 current again.
    with sqlite3.connect(source_path) as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm"):
        Path(str(source_path) + suffix).unlink(missing_ok=True)
    shutil.copy2(stale_snapshot, source_path)
    stale_c = DurableTrustAuthority(membership, MEMBERS[2], tmp_path / MEMBERS[2])
    assert stale_c.verify()

    reopened = {
        MEMBERS[0]: DurableTrustAuthority(membership, MEMBERS[0], tmp_path / MEMBERS[0]),
        MEMBERS[1]: DurableTrustAuthority(membership, MEMBERS[1], tmp_path / MEMBERS[1]),
        MEMBERS[2]: stale_c,
    }
    restored = TrustContinuityCoordinator(membership, reopened)
    assert restored.high_water() == (2, registry_v2["registry_digest"])
    with pytest.raises(TrustContinuityError, match="stale|conflicts"):
        restored.verify_current_registry(
            registry_v1,
            trusted_authority_id="registry-root",
            trusted_authority_public_key_hex=_root_key().public_key_hex,
            now_epoch_ms=NOW + 1_300,
        )

    # The current majority can advance without the stale participant. The
    # stale authority refuses generation 3 because it still has generation 1.
    registry_v3 = _registry(3, registry_v2["registry_digest"])
    proof_v3 = restored.seal_registry(
        registry_v3,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_400,
    )
    assert len(proof_v3.decisions) == 2
    assert restored.high_water() == (3, registry_v3["registry_digest"])


def test_proof_tampering_and_nonmember_signatures_are_rejected(tmp_path: Path):
    membership, authorities, coordinator = _cluster(tmp_path)
    registry = _registry(1, None)
    proof = coordinator.seal_registry(
        registry,
        trusted_authority_id="registry-root",
        trusted_authority_public_key_hex=_root_key().public_key_hex,
        now_epoch_ms=NOW + 1_000,
    )
    tampered = proof.snapshot()
    tampered["decisions"][0]["registry_digest"] = "f" * 64
    with pytest.raises(TrustContinuityError):
        verify_trust_continuity_proof(tampered, membership=membership)

    # A proof must carry distinct, configured members. Replacing a decision
    # member ID without its private key cannot manufacture a majority.
    wrong_member = proof.snapshot()
    wrong_member["decisions"][0]["member_id"] = "anchor-outsider"
    with pytest.raises(TrustContinuityError):
        verify_trust_continuity_proof(wrong_member, membership=membership)


def test_authority_journal_detects_hash_chain_tampering(tmp_path: Path):
    membership, authorities, _ = _cluster(tmp_path)
    authority = authorities[MEMBERS[0]]
    registry = _registry(1, None)
    authority.prepare(_proposal(membership, registry))

    with sqlite3.connect(authority.path) as connection:
        connection.execute("DROP TRIGGER trust_journal_no_update")
        row = connection.execute("SELECT sequence,event_json FROM journal_events").fetchone()
        connection.execute(
            "UPDATE journal_events SET event_json=? WHERE sequence=?",
            (b'{"schema":"tampered"}', row[0]),
        )
        connection.commit()

    assert authority.verify() is False
    with pytest.raises(TrustContinuityError, match="integrity"):
        DurableTrustAuthority(membership, MEMBERS[0], tmp_path / MEMBERS[0])


def test_independent_authority_prepare_and_commit_survive_real_process_exit(tmp_path: Path):
    # Provision the independent signing identities and the membership snapshot
    # in the parent process, then let separate child processes own every
    # participant's prepare and commit operation.
    identity_map = {
        member: PersistentTransportIdentity(tmp_path / member / "identity")
        for member in MEMBERS
    }
    membership = TrustContinuityMembership(
        lineage_id="vl-process-boundary-lineage",
        registry_id=REGISTRY_ID,
        coordinator_id=MEMBERS[0],
        registry_authority_id="registry-root",
        registry_authority_public_key_hex=_root_key().public_key_hex,
        member_ids=MEMBERS,
        member_public_keys={member: identity.public_key_hex for member, identity in identity_map.items()},
    )
    registry = _registry(1, None, peers=[_peer(8)])
    proposal = _proposal(membership, registry)
    child = r"""
import json, sys
from pathlib import Path
from vl.trust_continuity import (
    DurableTrustAuthority, TrustContinuityMembership,
    TrustContinuityProposal, TrustPrepareCertificate,
)
request = json.loads(sys.stdin.read())
membership = TrustContinuityMembership.from_snapshot(request["membership"])
authority = DurableTrustAuthority(membership, request["member"], request["data_dir"])
proposal = TrustContinuityProposal.from_snapshot(request["proposal"])
if request["operation"] == "prepare":
    result = authority.prepare(proposal).snapshot()
elif request["operation"] == "commit":
    certificate = TrustPrepareCertificate.from_snapshot(request["certificate"])
    result = authority.commit(proposal, certificate).snapshot()
else:
    raise SystemExit("unknown child operation")
sys.stdout.write(json.dumps(result, sort_keys=True))
"""

    def invoke(member: str, operation: str, certificate: dict | None = None) -> dict:
        request = {
            "membership": membership.snapshot(),
            "member": member,
            "data_dir": str(tmp_path / member),
            "operation": operation,
            "proposal": proposal.snapshot(),
            "certificate": certificate,
        }
        completed = subprocess.run(
            [sys.executable, "-c", child],
            input=json.dumps(request, sort_keys=True),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return json.loads(completed.stdout)

    # Round-tripping through the public schema ensures child output is
    # treated as untrusted serialized protocol data.
    votes = tuple(TrustPrepareVote.from_snapshot(invoke(member, "prepare")) for member in MEMBERS)
    certificate = TrustPrepareCertificate(membership.digest, proposal.digest, votes)
    _ = [invoke(member, "commit", certificate.snapshot()) for member in MEMBERS]

    # Every child has exited. A fresh parent-side object graph must reconstruct
    # the same current head solely from the three independent durable journals.
    reopened = {
        member: DurableTrustAuthority(membership, member, tmp_path / member)
        for member in MEMBERS
    }
    coordinator = TrustContinuityCoordinator(membership, reopened)
    proof = coordinator.latest_proof()
    assert proof is not None
    assert proof.proposal.digest == proposal.digest
    assert coordinator.high_water() == (1, registry["registry_digest"])


def test_each_prepare_authority_checks_registry_document_against_pinned_root(tmp_path: Path):
    membership, authorities, coordinator = _cluster(tmp_path)
    attacker_root = Ed25519Keypair.from_seed(bytes.fromhex("ee" * 32))
    forged = build_signed_trust_registry(
        registry_id=REGISTRY_ID,
        version=1,
        previous_registry_digest=None,
        authority_id="attacker-root",
        authority_keypair=attacker_root,
        peers=[],
        issued_at_epoch_ms=NOW + 100,
        expires_at_epoch_ms=NOW + 86_400_100,
    )
    forged_proposal = _proposal(membership, forged)
    with pytest.raises(TrustContinuityError, match="pinned registry authority"):
        authorities[MEMBERS[0]].prepare(forged_proposal)

    with pytest.raises(TrustContinuityError, match="fixed membership root"):
        coordinator.seal_registry(
            forged,
            trusted_authority_id="attacker-root",
            trusted_authority_public_key_hex=attacker_root.public_key_hex,
            now_epoch_ms=NOW + 1_000,
        )


def test_fixed_membership_rejects_non_majority_and_duplicate_authority_keys(tmp_path: Path):
    one, two = _key_for_membership(tmp_path)
    with pytest.raises(TrustContinuityError, match="strict-majority"):
        TrustContinuityMembership(
            lineage_id="invalid-two-member-lineage",
            registry_id=REGISTRY_ID,
            coordinator_id="member-a",
            registry_authority_id="registry-root",
            registry_authority_public_key_hex=_root_key().public_key_hex,
            member_ids=("member-a", "member-b"),
            member_public_keys={
                "member-a": one.public_key_hex,
                "member-b": two.public_key_hex,
            },
            quorum_size=1,
        )

    with pytest.raises(TrustContinuityError, match="distinct Ed25519"):
        TrustContinuityMembership(
            lineage_id="invalid-duplicate-keys",
            registry_id=REGISTRY_ID,
            coordinator_id="member-a",
            registry_authority_id="registry-root",
            registry_authority_public_key_hex=_root_key().public_key_hex,
            member_ids=("member-a", "member-b", "member-c"),
            member_public_keys={
                "member-a": one.public_key_hex,
                "member-b": two.public_key_hex,
                "member-c": two.public_key_hex,
            },
        )


def _key_for_membership(tmp_path: Path):
    a = PersistentTransportIdentity(tmp_path / "membership-a" / "identity")
    b = PersistentTransportIdentity(tmp_path / "membership-b" / "identity")
    return a, b


def test_proposal_detaches_and_freezes_registry_document_and_binds_predecessor(tmp_path: Path):
    membership, authorities, _ = _cluster(tmp_path)
    registry = _registry(1, None, peers=[_peer(17)])
    proposal = _proposal(membership, registry)
    original_digest = proposal.digest

    # Mutating the caller's source document after proposal construction must
    # not change the proposal's content identity.
    registry["peers"].clear()
    assert proposal.digest == original_digest
    assert len(proposal.snapshot()["registry_document"]["peers"]) == 1

    with pytest.raises((AttributeError, TypeError)):
        proposal.registry_document["peers"].append(_peer(18))
    with pytest.raises(TypeError):
        proposal.registry_document["peers"][0]["peer_id"] = "rewritten-peer"

    bad_predecessor = TrustContinuityProposal(
        membership_digest=membership.digest,
        lineage_id=membership.lineage_id,
        registry_id=membership.registry_id,
        generation=1,
        predecessor_registry_digest="f" * 64,
        registry_digest=proposal.registry_digest,
        proposer_id=membership.coordinator_id,
        registry_document=proposal.snapshot()["registry_document"],
    )
    with pytest.raises(TrustContinuityError, match="predecessor"):
        authorities[MEMBERS[0]].prepare(bad_predecessor)


def test_commit_decision_from_nonvoting_member_cannot_complete_a_certificate(tmp_path: Path):
    membership, authorities, _ = _cluster(tmp_path)
    registry = _registry(1, None)
    proposal = _proposal(membership, registry)
    vote_a = authorities[MEMBERS[0]].prepare(proposal)
    vote_b = authorities[MEMBERS[1]].prepare(proposal)
    certificate = TrustPrepareCertificate(membership.digest, proposal.digest, (vote_a, vote_b))

    decision_a = authorities[MEMBERS[0]].commit(proposal, certificate)
    # C is a configured member and can sign arbitrary bytes with its own key,
    # but it did not durably prepare and is not in this certificate's voter set.
    body = {
        "schema": "vl.transport-trust-continuity-commit-decision.v1",
        "member_id": MEMBERS[2],
        "proposal_digest": proposal.digest,
        "generation": proposal.generation,
        "registry_digest": proposal.registry_digest,
        "certificate_digest": certificate.digest,
        "authority_sequence": 500,
    }
    decision_digest = domain_digest(body["schema"], body)
    signature = authorities[MEMBERS[2]].identity.keypair.sign(
        canonical_bytes({
            "domain": "vl.transport-trust-continuity.commit.sig.v1",
            "payload_digest": decision_digest,
        })
    )
    forged_decision = TrustCommitDecision(
        member_id=MEMBERS[2],
        proposal_digest=proposal.digest,
        generation=proposal.generation,
        registry_digest=proposal.registry_digest,
        certificate_digest=certificate.digest,
        authority_sequence=500,
        signature_hex=signature,
    )
    forged_proof = TrustContinuityProof(
        proposal, certificate, (decision_a, forged_decision)
    )
    with pytest.raises(TrustContinuityError, match="voting member"):
        verify_trust_continuity_proof(forged_proof, membership=membership)
