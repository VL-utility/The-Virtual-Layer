"""Quorum-anchored continuity for signed transport trust registries.

The protocol assumes fixed membership and independently durable, crash-fault
authority journals. Each participant persists one prepare choice per registry
generation before signing it. A strict-majority prepare certificate is required
for any commit decision, and a strict-majority set of durable signed commit
decisions is required before a registry head is considered current.

This module deliberately does not claim Byzantine fault tolerance or protection
against rollback of a majority of authority journals. Authority keys and the
membership snapshot are provisioned out of band.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
import threading
import time
from types import MappingProxyType
from typing import Any

from vl.attestation_identity import PersistentTransportIdentity, TransportIdentityError
from vl.authority import AuthorityRefusedError, advisory_file_lock
from vl.canonical import (
    canonical_bytes,
    domain_digest,
    ed25519_verify,
    parse_strict_json,
)
from vl.trust_lifecycle import (
    TransportTrustLifecycleError,
    TransportTrustRegistryStore,
    verify_signed_trust_registry,
)

MEMBERSHIP_SCHEMA = "vl.transport-trust-continuity-membership.v1"
PROPOSAL_SCHEMA = "vl.transport-trust-continuity-proposal.v1"
PREPARE_VOTE_SCHEMA = "vl.transport-trust-continuity-prepare-vote.v1"
CERTIFICATE_SCHEMA = "vl.transport-trust-continuity-certificate.v1"
COMMIT_DECISION_SCHEMA = "vl.transport-trust-continuity-commit-decision.v1"
HEAD_SCHEMA = "vl.transport-trust-continuity-head.v1"
PROOF_SCHEMA = "vl.transport-trust-continuity-proof.v1"
JOURNAL_EVENT_SCHEMA = "vl.transport-trust-authority-journal-event.v1"
_GENESIS_EVENT_HASH = "0" * 64
_PREPARE_DOMAIN = "vl.transport-trust-continuity.prepare.sig.v1"
_COMMIT_DOMAIN = "vl.transport-trust-continuity.commit.sig.v1"
_HEAD_DOMAIN = "vl.transport-trust-continuity.head.sig.v1"


class TrustContinuityError(AuthorityRefusedError):
    """A fixed-membership trust-continuity invariant failed."""


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value or value.strip() != value or "\x00" in value:
        raise TrustContinuityError(f"{name} must be non-empty trimmed text.")
    return value


def _uint(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise TrustContinuityError(f"{name} must be an integer >= {minimum}.")
    return value


def _sha(value: Any, name: str) -> str:
    if type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise TrustContinuityError(f"{name} must be lowercase SHA-256 hex.")
    return value


def _exact(value: Any, fields: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise TrustContinuityError(f"{name} has missing or unexpected fields.")
    return value


def _freeze_json(value: Any) -> Any:
    """Recursively detach and freeze a canonical JSON-compatible value."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    """Return a detached plain JSON tree from recursively frozen proposal data."""
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    return value


def _sig_message(domain: str, payload_digest: str) -> bytes:
    return canonical_bytes({"domain": domain, "payload_digest": payload_digest})


@dataclass(frozen=True)
class TrustContinuityMembership:
    """Immutable, externally provisioned authority set with strict-majority intersection."""

    lineage_id: str
    registry_id: str
    coordinator_id: str
    registry_authority_id: str
    registry_authority_public_key_hex: str
    member_ids: tuple[str, ...]
    member_public_keys: Mapping[str, str]
    quorum_size: int | None = None

    def __post_init__(self) -> None:
        _text(self.lineage_id, "lineage_id")
        _text(self.registry_id, "registry_id")
        _text(self.coordinator_id, "coordinator_id")
        _text(self.registry_authority_id, "registry_authority_id")
        registry_root_key = _sha(
            self.registry_authority_public_key_hex, "registry_authority_public_key_hex"
        )
        if not isinstance(self.member_ids, (list, tuple)) or not self.member_ids:
            raise TrustContinuityError("membership requires a non-empty finite member sequence.")
        members = tuple(_text(item, "member_id") for item in self.member_ids)
        if len(set(members)) != len(members):
            raise TrustContinuityError("membership member IDs must be unique.")
        members = tuple(sorted(members))
        if self.coordinator_id not in members:
            raise TrustContinuityError("coordinator_id must be a configured membership member.")
        if not isinstance(self.member_public_keys, Mapping):
            raise TrustContinuityError("member_public_keys must be a mapping.")
        if set(self.member_public_keys) != set(members):
            raise TrustContinuityError("member public keys must exactly cover the fixed membership.")
        keys = {member: _sha(self.member_public_keys[member], f"public key for {member}") for member in members}
        if len(set(keys.values())) != len(keys):
            raise TrustContinuityError("each authority must have a distinct Ed25519 public key.")
        if registry_root_key in keys.values():
            raise TrustContinuityError("Registry authority key must be distinct from continuity-member keys.")
        selected = len(members) // 2 + 1 if self.quorum_size is None else _uint(
            self.quorum_size, "quorum_size", minimum=1
        )
        if selected > len(members) or 2 * selected <= len(members):
            raise TrustContinuityError("quorum_size must satisfy the strict-majority rule (2q > N) and q <= N.")
        object.__setattr__(self, "member_ids", members)
        object.__setattr__(self, "member_public_keys", MappingProxyType(keys))
        object.__setattr__(self, "registry_authority_public_key_hex", registry_root_key)
        object.__setattr__(self, "quorum_size", selected)

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": MEMBERSHIP_SCHEMA,
            "lineage_id": self.lineage_id,
            "registry_id": self.registry_id,
            "coordinator_id": self.coordinator_id,
            "registry_authority_id": self.registry_authority_id,
            "registry_authority_public_key_hex": self.registry_authority_public_key_hex,
            "member_ids": list(self.member_ids),
            "member_public_keys": dict(self.member_public_keys),
            "quorum_size": self.quorum_size,
        }

    @property
    def digest(self) -> str:
        return domain_digest(MEMBERSHIP_SCHEMA, self.snapshot())

    @property
    def genesis_registry_digest(self) -> str:
        return domain_digest(
            "vl.transport-trust-continuity-genesis.v1",
            {"lineage_id": self.lineage_id, "registry_id": self.registry_id, "membership_digest": self.digest},
        )

    @classmethod
    def from_snapshot(cls, payload: Mapping[str, Any]) -> "TrustContinuityMembership":
        fields = {
            "schema", "lineage_id", "registry_id", "coordinator_id",
            "registry_authority_id", "registry_authority_public_key_hex",
            "member_ids", "member_public_keys", "quorum_size",
        }
        item = _exact(payload, fields, "membership")
        if item["schema"] != MEMBERSHIP_SCHEMA:
            raise TrustContinuityError("Unsupported trust-continuity membership schema.")
        return cls(
            item["lineage_id"], item["registry_id"], item["coordinator_id"],
            item["registry_authority_id"], item["registry_authority_public_key_hex"],
            tuple(item["member_ids"]), dict(item["member_public_keys"]), item["quorum_size"],
        )


@dataclass(frozen=True)
class TrustContinuityProposal:
    """One immutable predecessor-to-registry transition proposed for quorum commitment."""

    membership_digest: str
    lineage_id: str
    registry_id: str
    generation: int
    predecessor_registry_digest: str
    registry_digest: str
    proposer_id: str
    registry_document: Mapping[str, Any]

    def __post_init__(self) -> None:
        _sha(self.membership_digest, "proposal membership_digest")
        _text(self.lineage_id, "proposal lineage_id")
        _text(self.registry_id, "proposal registry_id")
        _uint(self.generation, "proposal generation", minimum=1)
        _sha(self.predecessor_registry_digest, "proposal predecessor_registry_digest")
        _sha(self.registry_digest, "proposal registry_digest")
        _text(self.proposer_id, "proposal proposer_id")
        if not isinstance(self.registry_document, Mapping):
            raise TrustContinuityError("proposal registry_document must be a mapping.")
        try:
            detached = parse_strict_json(canonical_bytes(dict(self.registry_document)))
        except (TypeError, ValueError) as exc:
            raise TrustContinuityError("proposal registry_document is not canonical JSON data.") from exc
        if not isinstance(detached, Mapping):
            raise TrustContinuityError("proposal registry_document must decode to an object.")
        object.__setattr__(self, "registry_document", _freeze_json(detached))

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": PROPOSAL_SCHEMA,
            "membership_digest": self.membership_digest,
            "lineage_id": self.lineage_id,
            "registry_id": self.registry_id,
            "generation": self.generation,
            "predecessor_registry_digest": self.predecessor_registry_digest,
            "registry_digest": self.registry_digest,
            "proposer_id": self.proposer_id,
            "registry_document": _thaw_json(self.registry_document),
        }

    @property
    def digest(self) -> str:
        return domain_digest(PROPOSAL_SCHEMA, self.snapshot())

    @classmethod
    def from_snapshot(cls, payload: Mapping[str, Any]) -> "TrustContinuityProposal":
        item = _exact(
            payload,
            {
                "schema", "membership_digest", "lineage_id", "registry_id",
                "generation", "predecessor_registry_digest", "registry_digest", "proposer_id",
                "registry_document",
            },
            "continuity proposal",
        )
        if item["schema"] != PROPOSAL_SCHEMA:
            raise TrustContinuityError("Unsupported trust-continuity proposal schema.")
        return cls(
            item["membership_digest"], item["lineage_id"], item["registry_id"],
            item["generation"], item["predecessor_registry_digest"],
            item["registry_digest"], item["proposer_id"], item["registry_document"],
        )


@dataclass(frozen=True)
class TrustPrepareVote:
    """Signed participant choice, durably journaled before the vote is returned."""

    member_id: str
    membership_digest: str
    proposal_digest: str
    authority_sequence: int
    signature_hex: str

    def __post_init__(self) -> None:
        _text(self.member_id, "vote member_id")
        _sha(self.membership_digest, "vote membership_digest")
        _sha(self.proposal_digest, "vote proposal_digest")
        _uint(self.authority_sequence, "vote authority_sequence", minimum=1)
        if type(self.signature_hex) is not str or len(self.signature_hex) != 128 or any(
            ch not in "0123456789abcdef" for ch in self.signature_hex
        ):
            raise TrustContinuityError("vote signature_hex must be a 64-byte Ed25519 signature.")

    def body(self) -> dict[str, Any]:
        return {
            "schema": PREPARE_VOTE_SCHEMA,
            "member_id": self.member_id,
            "membership_digest": self.membership_digest,
            "proposal_digest": self.proposal_digest,
            "authority_sequence": self.authority_sequence,
        }

    def snapshot(self) -> dict[str, Any]:
        return {**self.body(), "signature_hex": self.signature_hex}

    @classmethod
    def from_snapshot(cls, payload: Mapping[str, Any]) -> "TrustPrepareVote":
        item = _exact(
            payload,
            {"schema", "member_id", "membership_digest", "proposal_digest", "authority_sequence", "signature_hex"},
            "prepare vote",
        )
        if item["schema"] != PREPARE_VOTE_SCHEMA:
            raise TrustContinuityError("Unsupported trust prepare-vote schema.")
        return cls(
            item["member_id"], item["membership_digest"], item["proposal_digest"],
            item["authority_sequence"], item["signature_hex"],
        )


@dataclass(frozen=True)
class TrustPrepareCertificate:
    """Fixed-membership strict-majority prepare votes for one exact proposal."""

    membership_digest: str
    proposal_digest: str
    votes: tuple[TrustPrepareVote, ...]

    def __post_init__(self) -> None:
        _sha(self.membership_digest, "certificate membership_digest")
        _sha(self.proposal_digest, "certificate proposal_digest")
        if not isinstance(self.votes, (list, tuple)) or not self.votes:
            raise TrustContinuityError("prepare certificate requires a non-empty vote sequence.")
        votes = tuple(self.votes)
        if any(not isinstance(item, TrustPrepareVote) for item in votes):
            raise TrustContinuityError("prepare certificate votes must be typed.")
        ids = tuple(item.member_id for item in votes)
        if len(ids) != len(set(ids)):
            raise TrustContinuityError("prepare certificate contains duplicate members.")
        object.__setattr__(self, "votes", tuple(sorted(votes, key=lambda v: v.member_id)))

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": CERTIFICATE_SCHEMA,
            "membership_digest": self.membership_digest,
            "proposal_digest": self.proposal_digest,
            "votes": [vote.snapshot() for vote in self.votes],
        }

    @property
    def digest(self) -> str:
        return domain_digest(CERTIFICATE_SCHEMA, self.snapshot())

    @classmethod
    def from_snapshot(cls, payload: Mapping[str, Any]) -> "TrustPrepareCertificate":
        item = _exact(payload, {"schema", "membership_digest", "proposal_digest", "votes"}, "prepare certificate")
        if item["schema"] != CERTIFICATE_SCHEMA or not isinstance(item["votes"], list):
            raise TrustContinuityError("Malformed trust prepare certificate.")
        return cls(
            item["membership_digest"], item["proposal_digest"],
            tuple(TrustPrepareVote.from_snapshot(vote) for vote in item["votes"]),
        )


@dataclass(frozen=True)
class TrustCommitDecision:
    """One member's durable signed decision for the exact prepare certificate."""

    member_id: str
    proposal_digest: str
    generation: int
    registry_digest: str
    certificate_digest: str
    authority_sequence: int
    signature_hex: str

    def __post_init__(self) -> None:
        _text(self.member_id, "decision member_id")
        _sha(self.proposal_digest, "decision proposal_digest")
        _uint(self.generation, "decision generation", minimum=1)
        _sha(self.registry_digest, "decision registry_digest")
        _sha(self.certificate_digest, "decision certificate_digest")
        _uint(self.authority_sequence, "decision authority_sequence", minimum=1)
        if type(self.signature_hex) is not str or len(self.signature_hex) != 128 or any(
            ch not in "0123456789abcdef" for ch in self.signature_hex
        ):
            raise TrustContinuityError("decision signature_hex must be a 64-byte Ed25519 signature.")

    def body(self) -> dict[str, Any]:
        return {
            "schema": COMMIT_DECISION_SCHEMA,
            "member_id": self.member_id,
            "proposal_digest": self.proposal_digest,
            "generation": self.generation,
            "registry_digest": self.registry_digest,
            "certificate_digest": self.certificate_digest,
            "authority_sequence": self.authority_sequence,
        }

    def snapshot(self) -> dict[str, Any]:
        return {**self.body(), "signature_hex": self.signature_hex}

    @classmethod
    def from_snapshot(cls, payload: Mapping[str, Any]) -> "TrustCommitDecision":
        item = _exact(
            payload,
            {
                "schema", "member_id", "proposal_digest", "generation", "registry_digest",
                "certificate_digest", "authority_sequence", "signature_hex",
            },
            "commit decision",
        )
        if item["schema"] != COMMIT_DECISION_SCHEMA:
            raise TrustContinuityError("Unsupported trust commit-decision schema.")
        return cls(
            item["member_id"], item["proposal_digest"], item["generation"],
            item["registry_digest"], item["certificate_digest"],
            item["authority_sequence"], item["signature_hex"],
        )


@dataclass(frozen=True)
class TrustContinuityProof:
    """Quorum certificate plus independently signed durable commit decisions."""

    proposal: TrustContinuityProposal
    certificate: TrustPrepareCertificate
    decisions: tuple[TrustCommitDecision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.proposal, TrustContinuityProposal):
            raise TrustContinuityError("proof requires a typed proposal.")
        if not isinstance(self.certificate, TrustPrepareCertificate):
            raise TrustContinuityError("proof requires a typed prepare certificate.")
        if not isinstance(self.decisions, (list, tuple)) or not self.decisions:
            raise TrustContinuityError("proof requires a non-empty decision sequence.")
        decisions = tuple(self.decisions)
        if any(not isinstance(item, TrustCommitDecision) for item in decisions):
            raise TrustContinuityError("proof decisions must be typed.")
        ids = tuple(item.member_id for item in decisions)
        if len(ids) != len(set(ids)):
            raise TrustContinuityError("proof contains duplicate decision members.")
        object.__setattr__(self, "decisions", tuple(sorted(decisions, key=lambda d: d.member_id)))

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": PROOF_SCHEMA,
            "proposal": self.proposal.snapshot(),
            "certificate": self.certificate.snapshot(),
            "decisions": [decision.snapshot() for decision in self.decisions],
        }

    @classmethod
    def from_snapshot(cls, payload: Mapping[str, Any]) -> "TrustContinuityProof":
        item = _exact(payload, {"schema", "proposal", "certificate", "decisions"}, "continuity proof")
        if item["schema"] != PROOF_SCHEMA or not isinstance(item["decisions"], list):
            raise TrustContinuityError("Malformed trust continuity proof.")
        return cls(
            TrustContinuityProposal.from_snapshot(item["proposal"]),
            TrustPrepareCertificate.from_snapshot(item["certificate"]),
            tuple(TrustCommitDecision.from_snapshot(v) for v in item["decisions"]),
        )


def _verify_vote(vote: TrustPrepareVote, proposal: TrustContinuityProposal, membership: TrustContinuityMembership) -> None:
    if (
        vote.member_id not in membership.member_ids
        or vote.membership_digest != membership.digest
        or vote.proposal_digest != proposal.digest
    ):
        raise TrustContinuityError("Prepare vote is not bound to the configured membership and proposal.")
    msg = _sig_message(_PREPARE_DOMAIN, domain_digest(PREPARE_VOTE_SCHEMA, vote.body()))
    if not ed25519_verify(membership.member_public_keys[vote.member_id], msg, vote.signature_hex):
        raise TrustContinuityError(f"Prepare vote signature is invalid for member {vote.member_id}.")


def _verify_certificate(
    certificate: TrustPrepareCertificate,
    proposal: TrustContinuityProposal,
    membership: TrustContinuityMembership,
) -> None:
    if (
        certificate.membership_digest != membership.digest
        or certificate.proposal_digest != proposal.digest
    ):
        raise TrustContinuityError("Prepare certificate does not bind the configured proposal and membership.")
    members = tuple(v.member_id for v in certificate.votes)
    if (
        len(members) < int(membership.quorum_size)
        or membership.coordinator_id not in members
        or len(members) != len(set(members))
        or any(member not in membership.member_ids for member in members)
    ):
        raise TrustContinuityError("Prepare certificate does not contain the required strict-majority coordinator quorum.")
    for vote in certificate.votes:
        _verify_vote(vote, proposal, membership)


def _verify_decision(
    decision: TrustCommitDecision,
    proposal: TrustContinuityProposal,
    certificate: TrustPrepareCertificate,
    membership: TrustContinuityMembership,
) -> None:
    certificate_members = {vote.member_id for vote in certificate.votes}
    if (
        decision.member_id not in membership.member_ids
        or decision.member_id not in certificate_members
        or decision.proposal_digest != proposal.digest
        or decision.generation != proposal.generation
        or decision.registry_digest != proposal.registry_digest
        or decision.certificate_digest != certificate.digest
    ):
        raise TrustContinuityError("Commit decision does not match a voting member of the certified registry proposal.")
    msg = _sig_message(_COMMIT_DOMAIN, domain_digest(COMMIT_DECISION_SCHEMA, decision.body()))
    if not ed25519_verify(membership.member_public_keys[decision.member_id], msg, decision.signature_hex):
        raise TrustContinuityError(f"Commit decision signature is invalid for member {decision.member_id}.")


def verify_trust_continuity_proof(
    proof: TrustContinuityProof | Mapping[str, Any],
    *,
    membership: TrustContinuityMembership,
) -> TrustContinuityProof:
    """Offline verification of fixed membership, prepare signatures, and durable commit-majority signatures."""
    parsed = proof if isinstance(proof, TrustContinuityProof) else TrustContinuityProof.from_snapshot(proof)
    proposal = parsed.proposal
    if (
        proposal.membership_digest != membership.digest
        or proposal.lineage_id != membership.lineage_id
        or proposal.registry_id != membership.registry_id
        or proposal.proposer_id != membership.coordinator_id
        or proposal.generation < 1
    ):
        raise TrustContinuityError("Continuity proposal does not match the externally configured membership.")
    _verify_certificate(parsed.certificate, proposal, membership)
    decision_members = tuple(d.member_id for d in parsed.decisions)
    if (
        len(decision_members) < int(membership.quorum_size)
        or len(decision_members) != len(set(decision_members))
        or any(member not in membership.member_ids for member in decision_members)
    ):
        raise TrustContinuityError("Continuity proof lacks a strict-majority durable commit quorum.")
    for decision in parsed.decisions:
        _verify_decision(decision, proposal, parsed.certificate, membership)
    return parsed


class DurableTrustAuthority:
    """One fixed-membership participant with an independently durable hash-chained journal."""

    def __init__(
        self,
        membership: TrustContinuityMembership,
        member_id: str,
        data_dir: Path | str,
    ) -> None:
        if not isinstance(membership, TrustContinuityMembership):
            raise TrustContinuityError("Durable authority requires typed fixed membership.")
        self.membership = membership
        self.member_id = _text(member_id, "member_id")
        if self.member_id not in membership.member_ids:
            raise TrustContinuityError("Authority is not a member of the configured fixed membership.")
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.data_dir.is_symlink():
            raise TrustContinuityError("Authority data directory symlink refused.")
        if os.name != "nt":
            os.chmod(self.data_dir, 0o700)
        self.identity = PersistentTransportIdentity(self.data_dir / "identity")
        if self.identity.public_key_hex != membership.member_public_keys[self.member_id]:
            raise TrustContinuityError("Persistent authority key does not match the external membership anchor.")
        self.path = self.data_dir / "trust-authority.sqlite3"
        self._lock_path = self.data_dir / ".trust-authority.lock"
        self._thread_lock = threading.RLock()
        if self.path.is_symlink():
            raise TrustContinuityError("Authority journal symlink refused.")
        existed = self.path.exists()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS journal_events ("
                "sequence INTEGER PRIMARY KEY, previous_event_hash TEXT NOT NULL, "
                "event_json BLOB NOT NULL, event_hash TEXT NOT NULL UNIQUE)"
            )
            conn.execute(
                "CREATE TRIGGER IF NOT EXISTS trust_journal_no_update "
                "BEFORE UPDATE ON journal_events BEGIN SELECT RAISE(ABORT,'trust journal is append-only'); END"
            )
            conn.execute(
                "CREATE TRIGGER IF NOT EXISTS trust_journal_no_delete "
                "BEFORE DELETE ON journal_events BEGIN SELECT RAISE(ABORT,'trust journal is append-only'); END"
            )
        if not existed and os.name != "nt":
            os.chmod(self.path, 0o600)
        # Opening a participant is a verification operation, never an implicit repair.
        if not self.verify():
            raise TrustContinuityError("Authority journal failed integrity verification.")

    def _connect(self) -> sqlite3.Connection:
        if self.path.is_symlink():
            raise TrustContinuityError("Authority journal symlink refused.")
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA synchronous=FULL")
        return conn

    def _validate_proposal(
        self,
        proposal: TrustContinuityProposal,
        *,
        require_current_registry: bool = False,
    ) -> None:
        if (
            not isinstance(proposal, TrustContinuityProposal)
            or proposal.membership_digest != self.membership.digest
            or proposal.lineage_id != self.membership.lineage_id
            or proposal.registry_id != self.membership.registry_id
            or proposal.proposer_id != self.membership.coordinator_id
        ):
            raise TrustContinuityError("Proposal does not match this authority's fixed membership.")
        try:
            registry_document = _thaw_json(proposal.registry_document)
            issued_at = registry_document.get("issued_at_epoch_ms")
            verified = verify_signed_trust_registry(
                registry_document,
                trusted_authority_id=self.membership.registry_authority_id,
                trusted_authority_public_key_hex=self.membership.registry_authority_public_key_hex,
                now_epoch_ms=None if require_current_registry else issued_at,
            )
        except (TransportTrustLifecycleError, TypeError, ValueError) as exc:
            raise TrustContinuityError(f"Registry document is not valid under the pinned registry authority: {exc}") from exc
        expected_predecessor = (
            self.membership.genesis_registry_digest
            if proposal.generation == 1
            else verified["previous_registry_digest"]
        )
        if (
            verified["registry_id"] != proposal.registry_id
            or verified["version"] != proposal.generation
            or verified["registry_digest"] != proposal.registry_digest
            or proposal.predecessor_registry_digest != expected_predecessor
        ):
            raise TrustContinuityError(
                "Proposal registry document does not match its signed registry coordinates or predecessor."
            )

    def _replay(self, conn: sqlite3.Connection) -> dict[str, Any]:
        rows = conn.execute(
            "SELECT sequence,previous_event_hash,event_json,event_hash FROM journal_events ORDER BY sequence"
        ).fetchall()
        previous = _GENESIS_EVENT_HASH
        prepared: dict[int, tuple[TrustContinuityProposal, TrustPrepareVote]] = {}
        committed: dict[int, tuple[TrustContinuityProposal, TrustPrepareCertificate, TrustCommitDecision]] = {}
        last_authority_sequence = 0
        for expected_seq, row in enumerate(rows, start=1):
            sequence, previous_hash, event_raw, event_hash = row
            if int(sequence) != expected_seq or str(previous_hash) != previous:
                raise TrustContinuityError("Authority journal sequence or predecessor hash is discontinuous.")
            try:
                event = parse_strict_json(bytes(event_raw))
            except Exception as exc:
                raise TrustContinuityError(f"Authority journal event {expected_seq} is malformed.") from exc
            if not isinstance(event, Mapping) or event.get("schema") != JOURNAL_EVENT_SCHEMA:
                raise TrustContinuityError("Authority journal event schema is invalid.")
            calculated = domain_digest(
                JOURNAL_EVENT_SCHEMA,
                {"sequence": expected_seq, "previous_event_hash": previous, "event": dict(event)},
            )
            if calculated != event_hash:
                raise TrustContinuityError("Authority journal hash-chain verification failed.")
            kind = event.get("kind")
            if kind == "prepare":
                item = _exact(event, {"schema", "kind", "proposal", "vote"}, "prepare journal event")
                proposal = TrustContinuityProposal.from_snapshot(item["proposal"])
                vote = TrustPrepareVote.from_snapshot(item["vote"])
                self._validate_proposal(proposal)
                if (
                    vote.member_id != self.member_id
                    or vote.membership_digest != self.membership.digest
                    or vote.proposal_digest != proposal.digest
                ):
                    raise TrustContinuityError("Journaled prepare vote has invalid member/proposal binding.")
                _verify_vote(vote, proposal, self.membership)
                if vote.authority_sequence <= last_authority_sequence:
                    raise TrustContinuityError("Authority signing sequence moved backward within its journal.")
                last_authority_sequence = vote.authority_sequence
                head_generation = max(committed, default=0)
                head_digest = (
                    committed[head_generation][0].registry_digest
                    if head_generation else self.membership.genesis_registry_digest
                )
                if proposal.generation != head_generation + 1 or proposal.predecessor_registry_digest != head_digest:
                    raise TrustContinuityError("Prepared proposal does not extend this authority's committed head.")
                old = prepared.get(proposal.generation)
                if old is not None and old[0].digest != proposal.digest:
                    raise TrustContinuityError("Authority journal contains conflicting prepared values for one slot.")
                prepared[proposal.generation] = (proposal, vote)
            elif kind == "commit":
                item = _exact(event, {"schema", "kind", "proposal", "certificate", "decision"}, "commit journal event")
                proposal = TrustContinuityProposal.from_snapshot(item["proposal"])
                certificate = TrustPrepareCertificate.from_snapshot(item["certificate"])
                decision = TrustCommitDecision.from_snapshot(item["decision"])
                self._validate_proposal(proposal)
                prepared_item = prepared.get(proposal.generation)
                if prepared_item is None or prepared_item[0].digest != proposal.digest:
                    raise TrustContinuityError("Commit event has no matching durable local prepare.")
                _verify_certificate(certificate, proposal, self.membership)
                local_votes = {v.member_id: v for v in certificate.votes}
                if local_votes.get(self.member_id) != prepared_item[1]:
                    raise TrustContinuityError("Commit certificate omits or changes this authority's durable prepare vote.")
                _verify_decision(decision, proposal, certificate, self.membership)
                if decision.authority_sequence <= last_authority_sequence:
                    raise TrustContinuityError("Authority signing sequence moved backward within its journal.")
                last_authority_sequence = decision.authority_sequence
                head_generation = max(committed, default=0)
                head_digest = (
                    committed[head_generation][0].registry_digest
                    if head_generation else self.membership.genesis_registry_digest
                )
                if proposal.generation != head_generation + 1 or proposal.predecessor_registry_digest != head_digest:
                    raise TrustContinuityError("Committed proposal does not extend this authority's local head.")
                if decision.member_id != self.member_id:
                    raise TrustContinuityError("Commit decision member does not match journal owner.")
                committed[proposal.generation] = (proposal, certificate, decision)
            else:
                raise TrustContinuityError("Authority journal has an unknown event kind.")
            previous = str(event_hash)
        return {
            "event_count": len(rows),
            "last_event_hash": previous,
            "prepared": prepared,
            "committed": committed,
        }

    def _append_event_locked(
        self,
        conn: sqlite3.Connection,
        state: Mapping[str, Any],
        event: Mapping[str, Any],
    ) -> None:
        sequence = int(state["event_count"]) + 1
        previous_hash = str(state["last_event_hash"])
        event_doc = {"schema": JOURNAL_EVENT_SCHEMA, **dict(event)}
        raw = canonical_bytes(event_doc)
        event_hash = domain_digest(
            JOURNAL_EVENT_SCHEMA,
            {"sequence": sequence, "previous_event_hash": previous_hash, "event": event_doc},
        )
        conn.execute(
            "INSERT INTO journal_events(sequence,previous_event_hash,event_json,event_hash) VALUES (?,?,?,?)",
            (sequence, previous_hash, raw, event_hash),
        )

    def prepare(self, proposal: TrustContinuityProposal) -> TrustPrepareVote:
        """Fsync a single slot choice before returning the authority's signed vote."""
        self._validate_proposal(proposal, require_current_registry=True)
        with self._thread_lock, advisory_file_lock(self._lock_path):
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                state = self._replay(conn)
                existing = state["prepared"].get(proposal.generation)
                if existing is not None:
                    if existing[0].digest != proposal.digest:
                        raise TrustContinuityError("Authority has durably prepared a conflicting proposal at this slot.")
                    conn.execute("COMMIT")
                    return existing[1]
                head_generation = max(state["committed"], default=0)
                head_digest = (
                    state["committed"][head_generation][0].registry_digest
                    if head_generation else self.membership.genesis_registry_digest
                )
                if proposal.generation != head_generation + 1 or proposal.predecessor_registry_digest != head_digest:
                    raise TrustContinuityError("Proposal is stale, skips a generation, or has the wrong predecessor.")
                sequence = self.identity.next_sequence()
                vote_body = {
                    "schema": PREPARE_VOTE_SCHEMA,
                    "member_id": self.member_id,
                    "membership_digest": self.membership.digest,
                    "proposal_digest": proposal.digest,
                    "authority_sequence": sequence,
                }
                vote_digest = domain_digest(PREPARE_VOTE_SCHEMA, vote_body)
                signature = self.identity.keypair.sign(_sig_message(_PREPARE_DOMAIN, vote_digest))
                vote = TrustPrepareVote(
                    self.member_id, self.membership.digest, proposal.digest, sequence, signature
                )
                self._append_event_locked(
                    conn, state, {"kind": "prepare", "proposal": proposal.snapshot(), "vote": vote.snapshot()}
                )
                conn.execute("COMMIT")
                # Re-read the complete journal after the durable commit.
                self._replay(conn)
                return vote
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def commit(
        self,
        proposal: TrustContinuityProposal,
        certificate: TrustPrepareCertificate,
    ) -> TrustCommitDecision:
        """Fsync a commit decision only after validating the exact majority certificate."""
        self._validate_proposal(proposal, require_current_registry=True)
        _verify_certificate(certificate, proposal, self.membership)
        with self._thread_lock, advisory_file_lock(self._lock_path):
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                state = self._replay(conn)
                existing = state["committed"].get(proposal.generation)
                if existing is not None:
                    if existing[0].digest != proposal.digest or existing[1].digest != certificate.digest:
                        raise TrustContinuityError("Authority already committed a different proposal or certificate at this slot.")
                    conn.execute("COMMIT")
                    return existing[2]
                prepared = state["prepared"].get(proposal.generation)
                if prepared is None or prepared[0].digest != proposal.digest:
                    raise TrustContinuityError("Authority has not durably prepared this exact proposal.")
                cert_votes = {vote.member_id: vote for vote in certificate.votes}
                if cert_votes.get(self.member_id) != prepared[1]:
                    raise TrustContinuityError("Commit certificate omits this authority's exact durable vote.")
                sequence = self.identity.next_sequence()
                body = {
                    "schema": COMMIT_DECISION_SCHEMA,
                    "member_id": self.member_id,
                    "proposal_digest": proposal.digest,
                    "generation": proposal.generation,
                    "registry_digest": proposal.registry_digest,
                    "certificate_digest": certificate.digest,
                    "authority_sequence": sequence,
                }
                decision_digest = domain_digest(COMMIT_DECISION_SCHEMA, body)
                signature = self.identity.keypair.sign(_sig_message(_COMMIT_DOMAIN, decision_digest))
                decision = TrustCommitDecision(
                    self.member_id, proposal.digest, proposal.generation, proposal.registry_digest,
                    certificate.digest, sequence, signature,
                )
                self._append_event_locked(
                    conn, state, {
                        "kind": "commit",
                        "proposal": proposal.snapshot(),
                        "certificate": certificate.snapshot(),
                        "decision": decision.snapshot(),
                    }
                )
                conn.execute("COMMIT")
                self._replay(conn)
                return decision
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def stored_certificate(self, proposal: TrustContinuityProposal) -> TrustPrepareCertificate | None:
        self._validate_proposal(proposal)
        conn = self._connect()
        try:
            state = self._replay(conn)
        finally:
            conn.close()
        item = state["committed"].get(proposal.generation)
        if item is None or item[0].digest != proposal.digest:
            return None
        return item[1]

    def read_head(self) -> dict[str, Any]:
        """Return a signed snapshot of the participant's locally durable trust head."""
        conn = self._connect()
        try:
            state = self._replay(conn)
        finally:
            conn.close()
        generation = max(state["committed"], default=0)
        if generation:
            proposal, certificate, decision = state["committed"][generation]
            registry_digest = proposal.registry_digest
            proposal_doc = proposal.snapshot()
            certificate_doc = certificate.snapshot()
            decision_doc = decision.snapshot()
        else:
            registry_digest = self.membership.genesis_registry_digest
            proposal_doc = certificate_doc = decision_doc = None
        sequence = self.identity.next_sequence()
        body = {
            "schema": HEAD_SCHEMA,
            "member_id": self.member_id,
            "membership_digest": self.membership.digest,
            "generation": generation,
            "registry_digest": registry_digest,
            "proposal": proposal_doc,
            "certificate": certificate_doc,
            "decision": decision_doc,
            "authority_sequence": sequence,
        }
        head_digest = domain_digest(HEAD_SCHEMA, body)
        signature = self.identity.keypair.sign(_sig_message(_HEAD_DOMAIN, head_digest))
        return {**body, "signature_hex": signature}

    def verify(self) -> bool:
        """Replay the full append-only hash chain and verify all persisted signatures."""
        conn = self._connect()
        try:
            self._replay(conn)
            return True
        except (TrustContinuityError, TransportIdentityError, OSError, sqlite3.Error):
            return False
        finally:
            conn.close()


def _verify_head_snapshot(
    snapshot: Mapping[str, Any],
    *,
    membership: TrustContinuityMembership,
) -> tuple[int, str, TrustContinuityProposal | None, TrustPrepareCertificate | None, TrustCommitDecision | None]:
    item = _exact(
        snapshot,
        {
            "schema", "member_id", "membership_digest", "generation", "registry_digest",
            "proposal", "certificate", "decision", "authority_sequence", "signature_hex",
        },
        "authority head snapshot",
    )
    if item["schema"] != HEAD_SCHEMA:
        raise TrustContinuityError("Unsupported authority head snapshot schema.")
    member = _text(item["member_id"], "head member_id")
    if member not in membership.member_ids or item["membership_digest"] != membership.digest:
        raise TrustContinuityError("Authority head is outside the configured membership.")
    generation = _uint(item["generation"], "head generation")
    registry_digest = _sha(item["registry_digest"], "head registry_digest")
    head_sequence = _uint(item["authority_sequence"], "head authority_sequence", minimum=1)
    body = {key: value for key, value in item.items() if key != "signature_hex"}
    digest = domain_digest(HEAD_SCHEMA, body)
    signature = item["signature_hex"]
    if type(signature) is not str or len(signature) != 128 or not ed25519_verify(
        membership.member_public_keys[member], _sig_message(_HEAD_DOMAIN, digest), signature
    ):
        raise TrustContinuityError("Authority head snapshot signature is invalid.")
    if generation == 0:
        if (
            registry_digest != membership.genesis_registry_digest
            or item["proposal"] is not None
            or item["certificate"] is not None
            or item["decision"] is not None
        ):
            raise TrustContinuityError("Authority genesis head is malformed.")
        return 0, registry_digest, None, None, None
    proposal = TrustContinuityProposal.from_snapshot(item["proposal"])
    certificate = TrustPrepareCertificate.from_snapshot(item["certificate"])
    decision = TrustCommitDecision.from_snapshot(item["decision"])
    if proposal.generation != generation or proposal.registry_digest != registry_digest:
        raise TrustContinuityError("Authority head proposal does not match its generation or digest.")
    _verify_certificate(certificate, proposal, membership)
    _verify_decision(decision, proposal, certificate, membership)
    if decision.member_id != member:
        raise TrustContinuityError("Authority head includes another member's commit decision.")
    if head_sequence <= decision.authority_sequence:
        raise TrustContinuityError("Authority head sequence does not follow its durable commit decision.")
    return generation, registry_digest, proposal, certificate, decision


class TrustContinuityCoordinator:
    """Coordinates prepare, commit, and quorum reads over independently journaled authorities."""

    def __init__(
        self,
        membership: TrustContinuityMembership,
        authorities: Mapping[str, DurableTrustAuthority],
    ) -> None:
        if not isinstance(membership, TrustContinuityMembership):
            raise TrustContinuityError("Coordinator requires typed fixed membership.")
        if not isinstance(authorities, Mapping) or not authorities:
            raise TrustContinuityError("Coordinator requires at least one available authority.")
        selected: dict[str, DurableTrustAuthority] = {}
        for member_id, authority in authorities.items():
            if (
                not isinstance(member_id, str)
                or not isinstance(authority, DurableTrustAuthority)
                or member_id != authority.member_id
                or member_id not in membership.member_ids
                or authority.membership.digest != membership.digest
            ):
                raise TrustContinuityError("Authority mapping does not match fixed membership.")
            selected[member_id] = authority
        self.membership = membership
        self.authorities = dict(sorted(selected.items()))

    def _read_heads(self) -> dict[str, tuple[int, str, TrustContinuityProposal | None, TrustPrepareCertificate | None, TrustCommitDecision | None]]:
        states: dict[str, tuple[int, str, TrustContinuityProposal | None, TrustPrepareCertificate | None, TrustCommitDecision | None]] = {}
        for member_id, authority in self.authorities.items():
            try:
                snapshot = authority.read_head()
                state = _verify_head_snapshot(snapshot, membership=self.membership)
            except (AuthorityRefusedError, OSError, sqlite3.Error):
                continue
            if state[4] is not None and state[4].member_id != member_id:
                continue
            states[member_id] = state
        return states

    def high_water(self) -> tuple[int, str]:
        """Return only a state observed identically by a configured strict read quorum."""
        states = self._read_heads()
        grouped: dict[tuple[int, str], list[str]] = defaultdict(list)
        for member, state in states.items():
            grouped[(state[0], state[1])].append(member)
        supported = [
            (state, members) for state, members in grouped.items()
            if len(members) >= int(self.membership.quorum_size)
        ]
        if len(supported) != 1:
            raise TrustContinuityError("Available independent authorities do not establish one unique read quorum.")
        return supported[0][0]

    def latest_proof(self) -> TrustContinuityProof | None:
        """Read the latest committed registry only when a strict majority reports the same durable head."""
        states = self._read_heads()
        grouped: dict[tuple[int, str], list[str]] = defaultdict(list)
        for member, state in states.items():
            grouped[(state[0], state[1])].append(member)
        supported = [
            (state_key, members) for state_key, members in grouped.items()
            if len(members) >= int(self.membership.quorum_size)
        ]
        if len(supported) != 1:
            raise TrustContinuityError("Available independent authorities do not establish one unique read quorum.")
        (generation, registry_digest), members = supported[0]
        if generation == 0:
            return None
        proposals: dict[str, TrustContinuityProposal] = {}
        certificates: dict[str, TrustPrepareCertificate] = {}
        decisions: list[TrustCommitDecision] = []
        for member in members:
            _, _, proposal, certificate, decision = states[member]
            if proposal is None or certificate is None or decision is None:
                continue
            proposals[proposal.digest] = proposal
            certificates[certificate.digest] = certificate
            decisions.append(decision)
        if len(proposals) != 1 or len(certificates) != 1 or len(decisions) < int(self.membership.quorum_size):
            raise TrustContinuityError("Read quorum lacks one matching durable proposal/certificate/decision set.")
        proof = TrustContinuityProof(next(iter(proposals.values())), next(iter(certificates.values())), tuple(decisions))
        return verify_trust_continuity_proof(proof, membership=self.membership)

    def seal_registry(
        self,
        registry: Mapping[str, Any],
        *,
        trusted_authority_id: str,
        trusted_authority_public_key_hex: str,
        now_epoch_ms: int | None = None,
    ) -> TrustContinuityProof:
        """Anchor a signed trust-registry version through durable prepare and commit majorities."""
        if (
            trusted_authority_id != self.membership.registry_authority_id
            or _sha(trusted_authority_public_key_hex, "trusted_authority_public_key_hex")
            != self.membership.registry_authority_public_key_hex
        ):
            raise TrustContinuityError("Supplied registry authority differs from the fixed membership root.")
        verified = verify_signed_trust_registry(
            registry,
            trusted_authority_id=self.membership.registry_authority_id,
            trusted_authority_public_key_hex=self.membership.registry_authority_public_key_hex,
            now_epoch_ms=now_epoch_ms,
        )
        if verified["registry_id"] != self.membership.registry_id:
            raise TrustContinuityError("Trust registry ID does not match fixed continuity membership.")
        try:
            current_generation, current_digest = self.high_water()
        except TrustContinuityError as exc:
            raise TrustContinuityError(f"Cannot propose without a unique read quorum: {exc}") from exc
        expected_generation = current_generation + 1
        if verified["version"] != expected_generation:
            raise TrustContinuityError(
                f"Trust registry version {verified['version']} does not extend committed generation {current_generation}."
            )
        expected_registry_predecessor = None if current_generation == 0 else current_digest
        if verified["previous_registry_digest"] != expected_registry_predecessor:
            raise TrustContinuityError("Trust registry predecessor does not match quorum-anchored high-water.")
        proposal = TrustContinuityProposal(
            self.membership.digest,
            self.membership.lineage_id,
            self.membership.registry_id,
            expected_generation,
            current_digest,
            verified["registry_digest"],
            self.membership.coordinator_id,
            dict(registry),
        )

        votes: dict[str, TrustPrepareVote] = {}
        failures: dict[str, str] = {}

        # A partial commit must resume with its original certificate, never a
        # newly enlarged vote set. Discover it before asking non-certificate
        # members to prepare, otherwise their unused votes could strand a slot.
        stored: TrustPrepareCertificate | None = None
        for authority in self.authorities.values():
            try:
                candidate = authority.stored_certificate(proposal)
            except (AuthorityRefusedError, OSError, sqlite3.Error):
                continue
            if candidate is not None:
                if stored is not None and candidate.snapshot() != stored.snapshot():
                    raise TrustContinuityError("Authorities disagree on the certificate for a partially committed proposal.")
                stored = candidate

        if stored is not None:
            certificate = stored
            _verify_certificate(certificate, proposal, self.membership)
        else:
            for member, authority in self.authorities.items():
                try:
                    vote = authority.prepare(proposal)
                    _verify_vote(vote, proposal, self.membership)
                    votes[member] = vote
                except (AuthorityRefusedError, OSError, sqlite3.Error) as exc:
                    failures[member] = str(exc)
            if (
                len(votes) < int(self.membership.quorum_size)
                or self.membership.coordinator_id not in votes
            ):
                raise TrustContinuityError(
                    "Trust registry lacks a strict-majority prepare quorum"
                    + (f": {failures}" if failures else "")
                )
            certificate = TrustPrepareCertificate(
                self.membership.digest, proposal.digest, tuple(votes[m] for m in sorted(votes))
            )
            _verify_certificate(certificate, proposal, self.membership)

        decisions: dict[str, TrustCommitDecision] = {}
        for member in certificate.votes:
            authority = self.authorities.get(member.member_id)
            if authority is None:
                continue
            try:
                decision = authority.commit(proposal, certificate)
                _verify_decision(decision, proposal, certificate, self.membership)
                decisions[member.member_id] = decision
            except (AuthorityRefusedError, OSError, sqlite3.Error) as exc:
                failures[member.member_id] = str(exc)
        if len(decisions) < int(self.membership.quorum_size):
            raise TrustContinuityError(
                "Trust registry lacks a strict-majority durable commit quorum"
                + (f": {failures}" if failures else "")
            )
        proof = TrustContinuityProof(proposal, certificate, tuple(decisions.values()))
        verify_trust_continuity_proof(proof, membership=self.membership)
        latest = self.latest_proof()
        if latest is None or latest.proposal.digest != proposal.digest:
            raise TrustContinuityError("Committed proposal is not yet supported by the read quorum.")
        return latest

    def verify_current_registry(
        self,
        registry: Mapping[str, Any],
        *,
        trusted_authority_id: str,
        trusted_authority_public_key_hex: str,
        now_epoch_ms: int | None = None,
    ) -> TrustContinuityProof:
        """Require the supplied signed registry to equal the current quorum-read high-water."""
        if (
            trusted_authority_id != self.membership.registry_authority_id
            or _sha(trusted_authority_public_key_hex, "trusted_authority_public_key_hex")
            != self.membership.registry_authority_public_key_hex
        ):
            raise TrustContinuityError("Supplied registry authority differs from the fixed membership root.")
        verified_registry = verify_signed_trust_registry(
            registry,
            trusted_authority_id=self.membership.registry_authority_id,
            trusted_authority_public_key_hex=self.membership.registry_authority_public_key_hex,
            now_epoch_ms=now_epoch_ms,
        )
        proof = self.latest_proof()
        if proof is None:
            raise TrustContinuityError("No non-genesis registry has a durable commit quorum.")
        proposal = proof.proposal
        if (
            verified_registry["registry_id"] != self.membership.registry_id
            or verified_registry["version"] != proposal.generation
            or verified_registry["registry_digest"] != proposal.registry_digest
            or proposal.predecessor_registry_digest
            != (self.membership.genesis_registry_digest if proposal.generation == 1 else verified_registry["previous_registry_digest"])
        ):
            raise TrustContinuityError("Supplied trust registry is stale, ahead of, or conflicts with quorum high-water.")
        return proof

    def install_registry(
        self,
        store: TransportTrustRegistryStore,
        registry: Mapping[str, Any],
        *,
        trusted_authority_id: str,
        trusted_authority_public_key_hex: str,
        now_epoch_ms: int | None = None,
    ) -> dict[str, Any]:
        """Install only after the exact registry has been verified as the current quorum-anchored head."""
        self.verify_current_registry(
            registry,
            trusted_authority_id=trusted_authority_id,
            trusted_authority_public_key_hex=trusted_authority_public_key_hex,
            now_epoch_ms=now_epoch_ms,
        )
        return store.install(
            registry,
            trusted_authority_id=trusted_authority_id,
            trusted_authority_public_key_hex=trusted_authority_public_key_hex,
            now_epoch_ms=now_epoch_ms,
        )
