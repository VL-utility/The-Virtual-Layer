# Stage 10.3 — Live Attested Daemon Path Execution

## Scope

Stage 10.2 introduced signed transport/execution evidence. Stage 10.3 makes that evidence part of the live `ActivePathComputeFabric` remote-hop protocol.

A remote hop in strict mode uses a challenge-response exchange over the Stage 10.1 DNS-pinned HTTPS client:

1. The caller resolves the target from its external trust policy, validates the URL hostname and port, creates a random request ID and 256-bit nonce, and sends a `vl.remote-path-execution-challenge.v1` containing the hop index/ID, stage ID/digest, input digest, and optional capsule lineage.
2. Before executing the requested stage, the daemon checks that the request arrived on a TLS socket, that the configured server certificate pin is available, that the challenge is well-formed and exactly matches the supplied stage/input, and that the nonce has not previously been consumed in its durable challenge ledger.
3. The daemon executes exactly one stage, computes the output digest, constructs a `vl.remote-path-hop-receipt.v1`, and signs a `vl.transport-execution-claim.v2` using its persistent Ed25519 identity.
4. The caller independently checks the returned operation/role and output digest, validates the peer claim and hop receipt, constructs a local `vl.transport-execution-attestation.v1` from the actual pinned TLS response, and atomically consumes the nonce while advancing the reporter and peer sequence high-water marks.
5. The path fabric composes its existing `vl.path-compute-receipt.v1` with one signed attestation reference per remote hop into `vl.attested-path-compute-receipt.v1`. The completed bundle is re-verified before return.

## Evidence and schemas

- `vl.remote-path-execution-challenge.v1` — caller challenge; short-lived, one-use 256-bit nonce.
- `vl.remote-path-hop-receipt.v1` — content-addressed stage receipt binding stage, input/output, hop identity/index, operation/role, TTL effect, external bytes scanned, and emitted bytes.
- `vl.transport-execution-claim.v2` — peer-signed claim binding the hop receipt, request/nonce, peer identity, TLS server certificate pin, signer sequence, optional parent/result capsule digests, and the stage input/output.
- `vl.transport-execution-attestation.v1` — caller-signed observation binding the peer claim to the actual local HTTPS/TLS/IP-pinned connection.
- `vl.attested-path-compute-receipt.v1` — a base path receipt plus references to every remote-hop attestation and the declared remote hop indices.

For non-capsule stages, parent and result capsule digests are explicitly null. This does not weaken the stage receipt: its own digest links the concrete input and output. For capsule-backed work, callers can supply the parent/result capsule digests; independent capsule navigation verification remains a separate check.

## Persistent identity and key rotation

Each daemon stores a stable random peer ID, Ed25519 seed, and generation in `<data_dir>/transport_identity/identity.json`. POSIX directories/files are restricted to 0700/0600, and updates use an advisory lock, fsync, and atomic replacement. A separate SQLite WAL/FULL database allocates monotonic signer sequences across process restarts.

`VLDaemonRuntime.rotate_transport_identity()` rotates the signing key while preserving stable peer ID, generation increments, and sequence state continues. Rotation is not automatic trust migration: operators must distribute and install the new public-key trust anchor before strict peers accept claims from the new generation. The TLS server certificate pin is a separate trust object and rotates independently.

The identity seed is protected by filesystem permissions, not encrypted by the application. Deployments must protect the daemon data directory and backups. Restoring an old identity or replay database snapshot can roll back local state; pair durable ledgers with caller-generated fresh one-time nonces and protected storage.

## Strict-mode configuration

The runtime accepts `trusted_execution_peers` as a mapping from peer ID to:

```json
{
  "public_key_hex": "<trusted Ed25519 public key>",
  "tls_cert_sha256": "<trusted server certificate SHA-256>",
  "allowed_hosts": ["worker.example.internal"],
  "allowed_ports": [7331]
}
```

Set `require_remote_attestations=True` to require signed evidence for every remote hop in an `execute_path_compute` pipeline. This runtime-wide requirement cannot be disabled by an individual hop. Alternatively, on a compatibility-mode runtime, a particular remote hop may opt in using `require_attestation: true` and `peer_id`. Strict attested hops always require HTTPS, explicit trust anchors, an allowed hostname/port, a persistent local identity/replay store, and a returned peer claim.

The peer's TLS certificate pin is derived from `ssl_certfile` when the daemon server is constructed. When a caller-supplied opaque `SSLContext` is used, the operator must supply `attestation_tls_cert_sha256` explicitly; the application will not infer a certificate identity from an opaque context.

## Independent verification

Runtime verifier: `verify_attested_path_compute_receipt`.

Standalone auditors (both consume the same separate trust-policy file):

```bash
python verifiers/audit_attested_path.py --bundle attested-path.json --trust-policy trust-policy.json --expected-remote-hop-indices 0,1
node verifiers/audit_attested_path.mjs --bundle attested-path.json --trust-policy trust-policy.json --expected-remote-hop-indices 0,1
```

The offline auditors verify canonical digests, peer and observer Ed25519 signatures, external trust anchors, pinned TLS certificate identity, the base path hash chain, and each peer hop receipt against its exact path hop. Because offline auditing has no live challenge ledger, it does not prove that a nonce was unused at the time of execution or that the bundle is fresh. Live replay protection is provided by the caller/peer durable replay stores and one-time challenge.

## Assurance boundary

A peer signature proves that the trusted peer key signed a claim about its execution; it does not prove arbitrary computation is correct. The local observer signature records the peer certificate and endpoint seen by the trusted caller. The base path receipt remains independently checked, and all remote hops in strict mode must have a matching attestation. A skipped remote attestation, wrong key, wrong TLS pin, wrong hostname/port, reused nonce, altered stage/input/output, invalid hop receipt, broken path lineage, or non-HTTPS execution causes refusal.

The current live implementation attests one-stage remote daemon requests and composes them into multi-hop paths. It intentionally refuses a challenge that attempts to wrap a nested peer-side pipeline; nested pipelines must be decomposed into separately challenged remote hops so each hop has its own trust boundary and evidence.
