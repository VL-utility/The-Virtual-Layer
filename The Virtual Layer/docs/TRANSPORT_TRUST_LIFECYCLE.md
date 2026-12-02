# Stage 10.4 — transport trust lifecycle

## Purpose

Stage 10.3 made remote execution claims verifiable at execution time. A caller
still had to maintain peer public keys and TLS certificate pins as static trust
configuration. That left identity rotation, certificate rotation, policy
versioning, revocation, and trust rollback as operator-managed gaps.

Stage 10.4 gives those changes explicit, verifiable records:

- a peer key transition is signed by the retiring key and the replacement key;
- the transition binds both the old and new TLS certificate pins;
- the next signing-sequence floor is derived from the last sequence accepted
  under the retiring key;
- a trust registry is signed by a separately pinned authority and linked to its
  predecessor by version and digest;
- a durable local registry store accepts only the next version, refuses forks
  and rollback, preserves peer transition history, and makes revocation
  irreversible within a peer identity;
- the verified active-peer projection has the same mapping shape already
  consumed by `VLDaemonRuntime(trusted_execution_peers=...)`.

The public API is in `vl.trust_lifecycle`.

## Trust roles

There are three distinct authorities:

1. **Registry authority.** Its public key is configured out of band. It
   authorizes peer membership, allowed host/port policy, TLS pins, and
   revocation. The registry authority key cannot change inside one registry
   lineage. Rotating this root requires an out-of-band deployment ceremony.
2. **Peer identity.** Each peer has a stable `peer_id`, a generation, an
   Ed25519 signing key, and a TLS server certificate pin. The registry's
   genesis record anchors generation 1. Each subsequent generation requires a
   dual-signed transition.
3. **Local observer/replay ledger.** Stage 10.3 continues to own the caller's
   observed TLS evidence, request nonce consumption, and peer sequence
   high-water. Stage 10.4 supplies versioned trust policy; it does not replace
   online challenge freshness or replay admission.

Do not treat a peer's self-presented public key as a trust anchor. Do not treat
an `Authorization` header, peer ID string, DNS name, or certificate pin as
proof of execution by itself.

## Peer key transition

Schema: `vl.transport-peer-key-transition.v1`.

A transition binds:

- stable peer ID;
- exact `from_generation -> to_generation` step (`to = from + 1`);
- previous and replacement Ed25519 public keys;
- previous and replacement TLS certificate SHA-256 pins;
- the last signing sequence accepted under the retiring key;
- the next key's minimum sequence (`last_sequence_old_key + 1`);
- the previous transition digest, or null for the first rotation;
- issue time;
- a signature under the retiring key and a proof-of-possession signature
  under the replacement key.

The two signatures use distinct domain strings. A registry entry carries its
complete transition chain from the genesis identity, so an offline verifier
does not need to trust only the most recent transition.

The caller must supply the correct observed signing-sequence high-water when
building the transition. The peer's `AttestationReplayStore` remains the
online source of replay admission and must retain its state across this
rotation. The Stage 10.3 claim verifier and both standalone transport auditors
also consume the projected `sequence_floor` and `last_sequence`: a signed
claim below either bound is refused before replay-ledger admission. A transition
record is not permission to reset that database.

## Signed trust registry

Schema: `vl.transport-trust-registry.v1`.

A registry snapshot contains a stable registry ID, monotonically increasing
version, predecessor digest, externally pinned authority ID and public key,
validity interval, and a sorted set of peer records. Each peer record contains:

- genesis and current peer signing keys;
- genesis and current TLS pins;
- the complete dual-signed transition chain;
- allowed hostnames and TCP ports;
- active or revoked status and the revocation timestamp;
- signing-sequence high-water and next-key sequence floor.

The authority signs a domain-separated digest over the exact canonical body.
The public key inside the registry must equal the key configured out of band.
The registry version and predecessor digest are checked independently of the
signature: a correctly signed old registry is still stale.

Peer policy may change under the registry authority, but peer key or TLS-pin
changes require an appended signed transition. A peer cannot be silently
removed; it must be explicitly revoked. Revocation is terminal for that
`peer_id`. Re-admission is a new identity with a new peer ID and a new genesis
record, not an in-place reversal of revocation.

## Local durable installation

`TransportTrustRegistryStore` writes canonical registry documents and the
current head in one SQLite transaction (`WAL`, `synchronous=FULL`,
`BEGIN IMMEDIATE`). On install it checks:

- first install is version 1 with no predecessor;
- subsequent installs are exactly `head.version + 1`;
- predecessor digest equals the stored head digest;
- the registry authority remains unchanged;
- issue times advance;
- every prior peer remains present;
- transition chains are never truncated or rewritten;
- key/TLS rotation is accompanied by a valid appended dual-signed transition;
- known signing sequences do not move backward;
- revoked identities remain revoked.

After a process restart, `latest()` reads the persisted head and re-verifies
the authority signature and expiry.

The store is append-only through its public API. Its SQLite file is still a
local durability boundary: an attacker able to roll back the entire database
can roll back its local head too. The store does not claim independent
fault-domain replication, Byzantine consensus, or hardware monotonic storage.

## Integration

The trust-registry projection intentionally reuses the existing daemon policy
shape, so a caller can opt into Stage 10.3 strict attestation without
translating registry fields by hand:

    authority_id = "ops-root-01"
    authority_public_key_hex = load_operator_root_from_deployment()

    store = TransportTrustRegistryStore(data_dir / "transport-trust.sqlite3")
    registry = store.latest(
        "vl-production-peers",
        trusted_authority_id=authority_id,
        trusted_authority_public_key_hex=authority_public_key_hex,
    )
    trusted_peers = trusted_execution_peers_from_registry(
        registry,
        trusted_authority_id=authority_id,
        trusted_authority_public_key_hex=authority_public_key_hex,
    )

    runtime = VLDaemonRuntime(
        data_dir / "runtime",
        trusted_execution_peers=trusted_peers,
        require_remote_attestations=True,
    )

Only active peers appear in the projection. A revoked or unknown peer is not
admitted. The registry is read at runtime construction in this integration;
live hot-reload and atomic reconfiguration of active path fabrics are not
claimed by this stage.

Registry validity is checked when loaded. Deployments should refresh the
registry before expiry and distribute updates through their normal authenticated
configuration channel. The trust authority private key must not be stored in a
peer runtime directory.

## Relationship to E-CPU recovery lineage

The account's E-CPU implementation provides a useful next layer:
`mailcpu/recovery_lineage.py` and `docs/RECOVERY_LINEAGE.md` bind exact state
artifacts to a predecessor chain and a fixed-membership, durable strict-majority
commit protocol. The forwarding recovery design also makes the important
distinction between one peer's independently recovered state and a globally
atomic multi-peer snapshot.

Stage 10.4 deliberately stops at a durable local trust head. The natural next
integration is to anchor registry digests through independent recovery
authorities, using the E-CPU seed-commit/recovery-lineage algebra rather than
inventing a second vote/certificate/decision protocol. That integration needs
process-level tests with separate authority journals and crash/restart cuts
before it can be described as distributed rollback resistance.

## Proof boundary

The Stage 10.4 tests establish deterministic signature, transition, registry,
restart, stale/fork, and revocation behavior. They do not establish:

- distributed authority availability or strict-majority commitment;
- protection against rollback of the entire local SQLite trust store;
- automatic discovery or authentication of new peers;
- automatic live reload of a running daemon's policy;
- registry-authority root rotation;
- exactly-once external effects;
- hardware-backed key custody or non-exportable private keys.

These are explicit follow-on engineering gates, not implied capabilities.
