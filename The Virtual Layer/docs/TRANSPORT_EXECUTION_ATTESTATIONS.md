# Verifiable Transport and Execution Attestations (Stage 10.2)

## Purpose

Stage 10.1 makes outbound daemon transport DNS-pinned and TLS-verified. Stage 9/Structural Execution v1 composes source evidence, observer state, capsule lineage, path computation, and a result receipt. Stage 10.2 binds one remote path hop to both of those systems without conflating their evidence classes.

## Two independent signed assertions

1. **Peer execution claim** — signed by the remote execution peer's Ed25519 key. It binds the peer identity, request ID, caller nonce, hop index, stage ID, input/output digests, parent/result capsule digests, path receipt digest, peer sequence, issuance time, and the peer's asserted TLS server-certificate fingerprint.
2. **Local transport attestation** — signed by the client-side observer's Ed25519 key. It binds the peer claim to locally observed host, port, pinned IP, HTTP status, TLS peer-certificate fingerprint, negotiated TLS version/cipher/ALPN, local hostname/certificate-verification policy, authorization-header presence, and client-certificate configuration.

The peer claim is not proof that the local client connected to that peer. The local transport record is not proof that the peer executed the claimed stage. Verification requires both trusted identities and exact agreement between the observed TLS fingerprint, the peer's asserted fingerprint, and the externally configured fingerprint pin.

## Trust and refusal rules

- Trust policy is a separate verifier input with schema `vl.transport-trust-policy.v1`; it is not embedded in or signed by the attestation.
- A self-supplied public key never establishes identity. Reporter and peer keys must match verifier-configured trust anchors.
- Successful remote execution requires HTTPS, a verified TLS hostname/certificate context, matching TLS certificate pins, a configured allowed hostname and port and TCP port, a valid pinned IP, a 2xx response, valid Ed25519 signatures, and matching request ID/nonce.
- Authorization-header presence means only that the client sent such a header. It is not proof that an application authorization policy accepted it. The token itself is never serialized.
- Client-certificate configuration is recorded as true/false/unknown. It does not independently prove that the server requested or accepted mTLS.
- Missing peer claim, malformed evidence, non-2xx response, HTTP, unverified TLS, wrong identity, mismatched capsule/path digests, stale claims, or failed signature causes refusal. Refusals do not generate successful output or a successful attestation.
- The replay ledger consumes a one-time nonce and advances reporter and peer sequences in one SQLite transaction using WAL and FULL synchronous durability. The database must be protected against rollback. A one-time caller challenge remains required because restoring an older database snapshot can restore older replay state.

## Canonical schemas

- `vl.transport-observation.v1`: client-local transport facts.
- `vl.transport-execution-claim.v1`: remote peer-signed execution claim.
- `vl.transport-execution-attestation.v1`: local observer-signed envelope binding the peer claim to transport facts.
- `vl.transport-trust-policy.v1`: verifier-side trust anchors, supplied separately.

Digests use the repository's canonical JSON and domain-separated SHA-256 functions. Signatures use RFC 8032 Ed25519 with separate domains for peer claims and local attestations.

## Use

Python API: `build_signed_hop_execution_claim`, `transport_observation_from_response`, `build_signed_transport_execution_attestation`, `verify_transport_execution_attestation`, and `AttestationReplayStore.accept`.

Standalone auditors require two separate files:

```bash
python verifiers/audit_transport.py --bundle attestation.json --trust-policy trust-policy.json --nonce <one-time-hex> --request-id <request-id>
node verifiers/audit_transport.mjs --bundle attestation.json --trust-policy trust-policy.json --nonce <one-time-hex> --request-id <request-id>
```

Both auditors verify the same schema and should return matching summaries.

## Assurance boundary

The attestation proves that the trusted peer key signed a claim and that a trusted local observer signed a transport record whose observed TLS certificate matches the policy pin. It does not prove the truth of an arbitrary computation merely because a peer signed it. Execution validity remains bounded by the trustworthiness of the peer implementation, its key custody, the correctness of the input/output digests and path/capsule validators, and the verifier's freshness/replay policy. The capsule digest and path receipt digest are cross-links, not a substitute for independently auditing those referenced artifacts.
