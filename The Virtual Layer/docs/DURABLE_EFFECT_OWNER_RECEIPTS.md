# Durable Effect-Owner Receipts

## The crash boundary this contract closes

The receiver-owned `EffectLedger` previously used this sequence:

`INTENT` fsynced → invoke callback → `COMMIT` fsynced.

That ordering is necessary, but the outer WAL alone cannot guarantee at-most-once execution of an arbitrary external effect. A process can terminate after the effect owner has performed the effect but before the outer `COMMIT` is durable. Recovery then sees only `INTENT` and cannot tell whether the external effect happened. Calling the callback again may duplicate it.

The callback interface remains available for pure deterministic computation and callbacks that independently enforce the same idempotency identity at their effect owner. It is not, by itself, an exactly-once external-effect protocol.

## The new effect-owner boundary

For non-idempotent external effects, use:

```python
result, executed_now = ledger.execute_with_durable_effect_executor(
    operation_id,
    intent_payload,
    effect_executor,
)
```

The effect owner implements the exported `DurableEffectExecutor` protocol:

- `execute_or_replay(operation_id, intent_digest, intent_payload)` atomically executes or looks up the effect under the stable operation identity and intent digest;
- `verify_receipt(receipt)` verifies that the receipt, chosen result and operation identity match the effect owner's durable record.

The returned `EffectExecutionReceipt` binds the operation ID, intent digest, effect receipt digest and result. Its `executed_now` field describes this call's behavior; it is not part of the stable receipt identity and must not change the receipt verification result on replay.

The effect owner must refuse reuse of one operation ID with a different intent digest. The effect mutation and the effect owner's receipt/result record must be atomic within the authority that owns the effect. For a remote payment, device, service or other external resource, that usually means using that service's own idempotency key or queryable operation record. The outer WAL cannot manufacture atomicity that the effect owner does not provide.

## Receiver WAL phases

The outer ledger now records:

1. `INTENT`: the receiver has durably bound the operation ID to the intent digest.
2. `EFFECT_APPLIED`: the receiver has verified an effect-owner receipt and durably stored its digest and exact result.
3. `COMMIT`: the outer commit receipt is bound to the intent digest, effect receipt digest and result.

The v2 commit receipt is:

[
H(\text{opID},\text{intentDigest},\text{effectReceiptDigest},\text{result}).
]

Legacy pure-operation commits retain the v1 receipt form. WAL replay verifies that an effect-backed commit has a preceding matching `EFFECT_APPLIED` record with the same intent, receipt digest and result. A v1 commit cannot skip over an effect-applied record. The v2 commit receipt binds the operation ID, intent digest, effect receipt digest and selected result using the `vl.wal-commit.v2` domain.

## Recovery behavior at each failure cut

| Durable state after process termination | Recovery behavior |
| --- | --- |
| No `INTENT` | A new attempt may begin. |
| `INTENT` only | Ask the effect owner to execute-or-replay. If it already committed the effect, it must return the prior receipt without applying the effect again. |
| `INTENT` + `EFFECT_APPLIED` | Verify the stored receipt with the effect owner, then write the outer `COMMIT` without calling the effect again. |
| `INTENT` + `EFFECT_APPLIED` + `COMMIT` | Verify the committed receipt with the effect owner, then return the previously committed result. |

The tests inject real subprocess termination at four boundaries:

- after the effect owner transaction commits but before the outer `EFFECT_APPLIED` record is written;
- after the outer `EFFECT_APPLIED` record is fsynced but before the outer `COMMIT` is written;
- during a torn final `EFFECT_APPLIED` JSONL frame;
- during a torn final `COMMIT` JSONL frame.

A JSONL record is treated as durable only when its final LF delimiter is present. Recovery validates every complete prefix record, truncates only an incomplete final suffix, and then resumes from the last valid phase. The SQLite test effect owner atomically updates its application state and stores its operation receipt in one transaction. Recovery must observe exactly one application of the effect in all four scenarios, return the original result, and reject reuse of the operation ID with a different intent.

The test suite also checks protocol separation: a pure legacy commit cannot be replayed as an external effect, an effect-backed commit cannot be replayed through the legacy callback interface, and every committed external replay revalidates its receipt with the effect owner.

## Compatibility and limits

`execute_idempotent` remains available for existing pure/deterministic uses such as the continuity runner's deterministic stage transformations. Its documentation now states its real guarantee: it replays committed results, but external callbacks must independently be idempotent if they can have non-repeatable effects.

If the receiver finds an `EFFECT_APPLIED` record, the legacy callback path refuses to finish it. The caller must use `execute_with_durable_effect_executor` so the stored effect receipt can be checked by its issuing authority.

This design does not prove exactly-once behavior for an arbitrary physical or remote effect. It requires the effect owner to supply a durable, idempotent execute-or-replay operation and a verifier. It also does not provide cryptographic anti-rollback for the outer JSONL WAL or prove filesystem durability on every storage controller. Those are separate implementation, deployment and authority contracts.
