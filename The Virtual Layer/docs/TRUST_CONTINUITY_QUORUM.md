# Stage 10.5 — Quorum-anchored trust continuity

## Purpose

Stage 10.4 made trust-registry snapshots signed, versioned, locally durable,
and monotonic within one installation. A local SQLite head still cannot prove
that a restored volume is the latest state held by the wider deployment.

Stage 10.5 anchors each registry digest in a fixed set of independent durable
authority journals. A registry is current only when:

1. the registry signature and validity interval verify against the
   out-of-band registry authority key;
2. a strict-majority set of authorities durably prepared the exact registry
   proposal, including its predecessor;
3. a strict-majority set durably committed that exact prepare certificate;
4. a strict-majority read observes the same committed head.

The public API is in `vl.trust_continuity`.

## Fixed membership

`TrustContinuityMembership` binds:

- lineage ID and registry ID;
- one configured coordinator identity;
- the separately trusted registry-authority ID and Ed25519 public key;
- sorted, unique authority member IDs;
- one externally provisioned Ed25519 public key per member;
- a strict-majority quorum size `q`, satisfying `2q > N`.

The membership digest includes every key and policy coordinate. Its genesis
registry digest is derived from the lineage ID, registry ID, and membership
digest. Changing membership or member keys creates a new lineage and requires
an out-of-band provisioning event. Membership is not learned from a proposal
or a registry document.

The coordinator must be one of the configured prepare voters. This follows
the fixed-owner model used by the E-CPU recovery-lineage protocol. A partition
that cannot reach the coordinator may retain read access when it has a read
quorum, but cannot create a new registry generation.

## Proposal and prepare vote

A proposal binds:

- membership digest and lineage ID;
- registry ID;
- exact generation;
- predecessor registry digest;
- new registry digest;
- fixed coordinator identity.

Every proposal carries the complete signed registry document, not just its
digest. Each participant independently verifies that document against the
registry-authority root pinned in the fixed membership, checks its registry ID,
version, and content digest, and checks that the proposal is exactly its local
committed generation plus one and extends its local head digest. Registry
validity is checked at prepare and again at commit; historical journal replay
verifies the original authority signature without requiring an expired
historical registry to remain current. The coordinator is therefore not the
only participant validating the document it asks the quorum to anchor.

Before returning a vote, each participant persists a signed prepare event in
its own journal. The journal refuses a different proposal at an already
prepared generation. The vote signs the membership digest, proposal digest,
member ID, and that authority identity's monotonic signing sequence.

The coordinator requires at least `q` distinct valid votes, including the
configured coordinator, before it forms a prepare certificate. A minority
prepare is not a commitment.

## Commit decision

A participant accepts a prepare certificate only when:

- every vote is signed by the public key pinned for that member;
- all votes bind the exact membership and proposal;
- the set contains at least `q` distinct configured members;
- the configured coordinator is among the voters.

The participant must also have durably prepared that exact proposal and its
own exact vote must appear in the certificate. It then writes a signed commit
decision to its journal. The decision binds the proposal, registry digest,
generation, certificate digest, member ID, and authority signing sequence.

A proposal is globally committed only after `q` independently durable
decisions have been collected. A single local COMMIT, even with a valid
certificate, does not move the externally admitted high-water mark.

If a coordinator crashes after one or more local commits, a retry discovers
the certificate from a committed authority and reuses it byte-for-byte. It
does not mint a larger certificate with a different voter projection. If the
certificate's required participants are unavailable, the retry refuses until
enough of those authorities return.

## Independent participant journals

Each `DurableTrustAuthority` has:

- its own persistent Ed25519 identity under a protected identity directory;
- its own SQLite database;
- WAL mode and `synchronous=FULL`;
- an append-only event table with update/delete refusal triggers;
- a SHA-256 predecessor chain over every canonical journal event;
- replay-time validation of proposal order, prepare signatures, certificates,
  commit decisions, and local generation continuity.

The participant's journal is independent from the other authority paths.
Operationally they must also be independent failure domains: separate hosts,
volumes, credentials, backups, and administrative control. Putting all member
directories on the same filesystem or host demonstrates protocol behavior but
does not deliver production fault-domain independence.

The journal can detect record mutation, truncation of a suffix only when
contradicted by later local metadata, and broken predecessor links. It cannot
detect a complete rollback of its own database in isolation. The quorum read
is what detects one stale-restored journal when the remaining strict majority
still retains the newer committed head.

## Quorum read and current-registry admission

Each authority returns a signed snapshot of its locally durable head. The
coordinator verifies the head signature and, for non-genesis heads, the
prepare certificate and member's durable commit decision.

The reader groups responses by exact `(generation, registry_digest)`. It
requires one and only one group with at least `q` members. Conflicting
quorum-supported heads or no read quorum are refusal states.

For a non-genesis head, the returned `TrustContinuityProof` contains the
proposal, prepare certificate, and matching durable commit decisions. The
offline verifier can validate that proof against the externally pinned
membership. Offline verification establishes that a generation was committed;
it does not establish that it is still the latest generation.

`TrustContinuityCoordinator.verify_current_registry` performs the online
quorum read and requires an exact match with the signed registry supplied by
the caller. `install_registry` does that check before forwarding the registry
to Stage 10.4's `TransportTrustRegistryStore`.

Therefore an old but correctly signed registry and old but correctly signed
proof cannot be accepted as the current head while a newer read quorum is
available.

## Failure and recovery behavior

The Stage 10.5 tests exercise:

- three independent authority directories and stable signing keys;
- version 1 and version 2 registry commitment;
- process-like reconstruction of authorities and coordinator;
- one local commit with no read-quorum advancement;
- retry after coordinator restart with exact certificate reuse;
- conflicting prepare histories and quorum intersection;
- a minority partition that cannot read or commit;
- a coordinator-containing majority partition that can commit;
- restoration of one authority journal to an older database snapshot;
- advancement by the remaining majority while the stale member refuses;
- journal event mutation and proof tampering.

A restored stale member cannot make its older head current when the other
members still establish a strict majority at the newer head. The stale member
is excluded from the next prepare because its local predecessor is behind.

## Fault model and limits

This is a fixed-membership crash-fault protocol with authenticated authority
identities and durable non-equivocating participant journals. It is not a
Byzantine consensus protocol. The safety argument depends on each authority
honouring its one-prepare-per-slot journal and protecting its signing key.

Strict-majority intersection gives
`|Q_1 \cap Q_2| \ge 2q-N > 0`. The intersecting honest participant cannot
durably prepare two different proposals for the same generation.

The implementation does not claim:

- safety if a quorum of authority databases is rolled back or replaced;
- safety if an authority key is stolen and used to equivocate outside its
  journal;
- availability without the coordinator member;
- liveness during a partition without a strict majority;
- Byzantine fault tolerance;
- automatic membership/key rotation or dynamic membership;
- atomic snapshots across multiple registries;
- hardware-backed non-exportable keys.

For a three-member group with `q=2`, one stale or unavailable journal can be
outvoted. If two journals are restored to the same old snapshot, the remaining
member alone cannot prove the newer head. A stronger design would need an
additional independent trust root, trusted monotonic hardware, external
transparency witness, or cross-domain checkpoint.

The Stage 10.4 registry authority and the Stage 10.5 continuity authorities are
separate roles. The registry-authority root is pinned inside the continuity
membership and cannot be silently changed within that lineage. A registry
signature authorizes the contents of a registry; the continuity quorum
establishes that a particular signed registry became the committed lineage
head.
