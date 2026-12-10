# Durable Effect-Owner Receipts

## Why this boundary exists

A local write-ahead ledger can persist an operation intent before invoking an
effect and persist the result afterward. That alone does not close the crash
window between the external effect occurring and the local commit becoming
durable.

For example:

```text
outer WAL:  INTENT ───────────────────────────── COMMIT
effect:                 external mutation
process:                                       crash
```

After restart, the outer WAL contains the intent but no result. Re-running an
arbitrary callback can repeat the external mutation. The outer ledger cannot
infer whether the effect occurred from the absence of its own commit record.

The Virtual Layer now separates two authorities:

1. **Effect owner:** atomically applies or replays one effect by operation
   identity and persists its result and receipt in the same durable transaction.
2. **Receiver EffectLedger:** records the intent, validates the effect-owner
   receipt, records `EFFECT_APPLIED`, and then records its own `COMMIT`.

The key requirement is that the effect owner, not merely the receiver, must
provide durable idempotency for the external mutation.

## Protocol

The new public types in `vl.authority` are:

- `DurableEffectExecutor`: the effect-owner protocol;
- `EffectExecutionReceipt`: operation ID, intent digest, receipt digest,
  result, and whether the effect was executed during this call;
- `EffectLedger.execute_with_durable_effect_executor`: receiver-side
  execution and recovery entry point.

The effect owner implements a structural receipt protocol:

```python
execute_or_replay(
    *,
    operation_id: str,
    intent_digest: str,
    intent_payload: Any,
) -> EffectExecutionReceiptLike

verify_receipt(receipt: EffectExecutionReceiptLike) -> bool
```

The local `EffectExecutionReceipt` dataclass is a reference implementation;
the ledger accepts any object exposing the same five receipt fields. The
effect owner does not need to import the Virtual Layer package.

Its required behavior is stronger than returning a hash:

- a first request atomically performs the effect and stores its result and
  receipt under `operation_id`;
- a repeated request with the same intent digest returns the exact stored
  result and receipt without performing the effect again;
- reusing the operation ID with a different intent digest is refused;
- receipt verification checks the receipt against the effect owner's durable
  record.

The receiver protocol is:

```text
INTENT
  │
  ▼
Effect owner: atomic effect + durable result/receipt
  │
  ▼
EFFECT_APPLIED (receipt digest + exact result)
  │
  ▼
COMMIT (receipt digest bound to intent + result)
  │
  ▼
recover / publish
```

The `COMMIT` receipt is versioned separately from the original pure-callback
record. Replay of an externally committed operation must go through the same
effect-owner authority. The compatibility callback method refuses to replay
a record created under the external-effect protocol.

## Recovery cuts tested

`tests/test_durable_effect_executor.py` uses a real child interpreter and a
SQLite effect owner whose application-state mutation and effect receipt are
committed in one `BEGIN IMMEDIATE` transaction with `synchronous=FULL`.

It injects process termination at four boundaries:

1. **After effect-owner commit, before receiver EFFECT_APPLIED.** The owner
   returns the already committed result and receipt on restart.
2. **After receiver EFFECT_APPLIED, before receiver COMMIT.** The receiver
   verifies the saved effect-owner receipt and completes its own commit without
   calling the effect executor again.
3. **Torn EFFECT_APPLIED frame.** The incomplete final JSONL frame is truncated;
   the effect owner supplies the committed result and receipt again.
4. **Torn COMMIT frame.** The valid EFFECT_APPLIED prefix is retained, the
   incomplete COMMIT suffix is removed, and the verified effect-owner receipt
   completes the commit.

The tests assert one application-state mutation across each recovery, exact
result replay, refusal of a different intent under the same operation ID, and
refusal to replay external records through the pure-callback API. They also
verify that an untrusted/forged receipt is rejected.

## Cross-repository effect owner: E-CPU

E-CPU's `FencedGroundEffectReceiver` now implements the same structural
protocol. It accepts an exact `{"claim": PublishedGroundEffect.to_dict()}`
intent, binds the caller's intent digest and operation ID to that typed claim,
and persists the intent record, local register mutation, effect log and
protocol receipt in one SQLite `BEGIN IMMEDIATE` transaction. The receiver
checks its installed quorum fence before any new effect and validates a
replayed operation against the exact saved claim and effect receipt.

The E-CPU adapter is implemented independently in
`mailcpu.fenced_effect_receiver`; it does not import VL. For separate
processes, `AuthenticatedGroundEffectClient` exposes the same two methods
over the existing mutual-TLS receiver service. It can be passed directly as
the stage's `effect_executor`; the stage-specific builder supplies the
published claim and any pipeline context. The receiver independently
recomputes the shared `vl.wal-intent.v1` digest over the outer operation ID
and full payload, while separately enforcing its semantic resource-effect ID.

The corresponding draft review is
[E-CPU PR #13](https://github.com/VL-utility/E-CPU/pull/13). This demonstrates
the shared receipt contract across repository boundaries and an authenticated
process boundary. The receiver still only authorizes its local fenced register
resource; its existing trust and host-attestation limits remain in force.

## Cross-repository effect owner: FileVisor

FileVisor's `ArtifactPublicationExecutor` implements the same structural
receipt interface for a narrower resource effect: a durable mapping from an
outer operation ID to an already-retained immutable content-addressed
artifact. It uses FileVisor's verified journal, checkpoint-bounded recovery,
and content-addressed object store. Its stage intent can include the artifact
reference, source/target ground fingerprints, and an input commitment; those
fields are all covered by the same `vl.wal-intent.v1` digest. The artifact
content digest remains the semantic effect identity, so distinct caller
operations may converge on the same immutable object.

The implementation is in
[FileVisor PR #1](https://github.com/VL-utility/FileVisor/pull/1). Its current
CI API has not emitted a workflow run or status check, so its tests remain
unverified; the PR is kept in draft. This adapter does not claim exactly-once
behavior for arbitrary downstream file or remote effects.
## Continuity pipeline integration

`ContinuityStageSpec` now supports exactly one execution mechanism:

- `fn=...` for a pure deterministic transformation (the existing API); or
- `effect_executor=...` for an externally effectful stage with a durable
  effect owner.

An optional `effect_intent_builder(input, source_ground, target_ground)`
constructs the executor-specific intent mapping. This is important when the
pipeline operation ID differs from the resource's semantic effect ID. The
outer WAL hashes the full built payload with the outer operation ID; the
effect owner verifies that digest and separately enforces its own typed effect
identity. E-CPU's `PublishedGroundEffect` is one example: its claim ID is
derived from the resource/plan/stage, while the outer pipeline uses its own
pipeline/stage operation ID.

The `GenesisContinuityRunner` dispatches through the corresponding ledger
method. This lets a pipeline use the same stage identity and source/target
ground binding while avoiding the false assumption that a local pipeline WAL
can make an arbitrary external callback exactly-once.

A recovery test deliberately removes the pipeline checkpoint while retaining
the effect-owner database and receiver ledger. Re-running the same stage
reconstructs its continuity receipt from the already committed outcome and
does not increment the effect owner's application counter. Reusing the same
pipeline/stage identity with a different input is refused.

## Compatibility and limits

`EffectLedger.execute_idempotent` remains available for pure deterministic
workloads and callbacks that independently deduplicate by operation ID. Its
contract now says so explicitly. It cannot guarantee at-most-once execution
for an arbitrary external effect.

The protocol does not magically make every physical effect transactional.
The effect owner must genuinely control the side-effect boundary and atomically
persist the effect's outcome with its receipt. For an HTTP service, this
typically means a server-side idempotency key and durable result lookup. For a
database mutation, the mutation and receipt can be committed in one database
transaction. For a device or external process that provides no durable
idempotency or receipt facility, the receiver must treat the post-effect,
pre-receipt crash as **uncertain**, not claim exactly-once behavior.

The JSONL receiver WAL is locally fsynced and validates phase ordering and
receipt binding. This work does not by itself add a cryptographic predecessor
chain to that WAL, provide distributed consensus for the effect owner, detect
whole-volume rollback, or prove the effect owner's receipt verifier authentic.
Those remain explicit trust and deployment assumptions.
