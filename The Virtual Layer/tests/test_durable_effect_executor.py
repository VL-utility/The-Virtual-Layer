from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from vl.authority import (
    AuthorityRefusedError,
    DurableEffectExecutor,
    ContinuityStageSpec,
    Ed25519Keypair,
    Ed25519QuorumCluster,
    EffectExecutionReceipt,
    EffectLedger,
    GenesisContinuityRunner,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


class ClaimCheckingSQLiteEffectExecutor:
    """Effect owner that asserts pipeline and resource operation identities remain distinct."""

    def __init__(self, path: Path) -> None:
        self.inner = SQLiteEffectExecutor(path)
        self.last_pipeline_operation_id: str | None = None
        self.last_resource_effect_id: str | None = None

    def execute_or_replay(self, *, operation_id, intent_digest, intent_payload):
        claim = intent_payload.get("claim") if isinstance(intent_payload, dict) else None
        if not isinstance(claim, dict) or not isinstance(claim.get("operation_id"), str):
            raise AuthorityRefusedError("pipeline builder omitted its resource effect claim")
        if operation_id == claim["operation_id"]:
            raise AuthorityRefusedError("pipeline and resource effect IDs must remain distinct")
        self.last_pipeline_operation_id = operation_id
        self.last_resource_effect_id = claim["operation_id"]
        return self.inner.execute_or_replay(
            operation_id=operation_id,
            intent_digest=intent_digest,
            intent_payload=intent_payload,
        )

    def verify_receipt(self, receipt):
        return self.inner.verify_receipt(receipt)

    def applied_count(self) -> int:
        return self.inner.applied_count()


class SQLiteEffectExecutor:
    """A durable effect owner: mutate application state and persist receipt in one transaction."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with sqlite3.connect(self.path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS effects (
                    operation_id TEXT PRIMARY KEY,
                    intent_digest TEXT NOT NULL,
                    receipt_digest TEXT NOT NULL,
                    result_json TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS application_state (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    applied_count INTEGER NOT NULL,
                    value INTEGER NOT NULL
                )
                """
            )
            db.execute(
                "INSERT OR IGNORE INTO application_state(singleton, applied_count, value) VALUES (1, 0, 0)"
            )

    def execute_or_replay(
        self, *, operation_id: str, intent_digest: str, intent_payload: object
    ) -> EffectExecutionReceipt:
        with sqlite3.connect(self.path, timeout=10) as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT intent_digest, receipt_digest, result_json FROM effects WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
            if existing is not None:
                stored_intent, receipt_digest, result_json = existing
                if stored_intent != intent_digest:
                    raise AuthorityRefusedError("effect owner refused operation identity reuse")
                result = json.loads(result_json)
                db.commit()
                return EffectExecutionReceipt(
                    operation_id, intent_digest, receipt_digest, result, False
                )

            amount = intent_payload.get("amount") if isinstance(intent_payload, dict) else None
            if amount is None and isinstance(intent_payload, dict):
                source = intent_payload.get("input")
                amount = source.get("amount") if isinstance(source, dict) else source
            if type(amount) is not int:
                raise ValueError("test executor requires an integer amount or integer pipeline input")
            row = db.execute(
                "SELECT value FROM application_state WHERE singleton = 1"
            ).fetchone()
            current_value = row[0]
            result = {"value": current_value + amount}
            result_json = json.dumps(result, sort_keys=True, separators=(",", ":"))
            receipt_material = json.dumps(
                {
                    "intent_digest": intent_digest,
                    "operation_id": operation_id,
                    "result": result,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            receipt_digest = hashlib.sha256(receipt_material).hexdigest()

            # The externalized state mutation and its receipt are one SQLite commit.
            db.execute(
                "UPDATE application_state SET applied_count = applied_count + 1, value = ? WHERE singleton = 1",
                (result["value"],),
            )
            db.execute(
                "INSERT INTO effects(operation_id, intent_digest, receipt_digest, result_json) VALUES (?, ?, ?, ?)",
                (operation_id, intent_digest, receipt_digest, result_json),
            )
            db.commit()
            return EffectExecutionReceipt(
                operation_id, intent_digest, receipt_digest, result, True
            )

    def verify_receipt(self, receipt: EffectExecutionReceipt) -> bool:
        with sqlite3.connect(self.path, timeout=10) as db:
            row = db.execute(
                "SELECT intent_digest, receipt_digest, result_json FROM effects WHERE operation_id = ?",
                (receipt.operation_id,),
            ).fetchone()
        if row is None:
            return False
        intent_digest, receipt_digest, result_json = row
        return (
            intent_digest == receipt.intent_digest
            and receipt_digest == receipt.effect_receipt_digest
            and json.loads(result_json) == receipt.result
        )

    def applied_count(self) -> int:
        with sqlite3.connect(self.path) as db:
            return db.execute(
                "SELECT applied_count FROM application_state WHERE singleton = 1"
            ).fetchone()[0]


def _crash_worker_script(
    *,
    wal_path: Path,
    effect_db: Path,
    crash_cut: str,
) -> str:
    # Inline a self-contained effect owner so the helper process has no pytest
    # object state and is a genuinely separate interpreter.
    return textwrap.dedent(
        f"""
        import hashlib, json, os, sqlite3, sys
        from pathlib import Path
        sys.path.insert(0, {str(WORKSPACE_ROOT / "python")!r})
        from vl.authority import EffectExecutionReceipt, EffectLedger

        wal_path = Path({str(wal_path)!r})
        effect_db = Path({str(effect_db)!r})

        class Executor:
            def __init__(self):
                with sqlite3.connect(effect_db) as db:
                    db.execute("PRAGMA journal_mode=WAL")
                    db.execute("PRAGMA synchronous=FULL")
                    db.execute("CREATE TABLE IF NOT EXISTS effects (operation_id TEXT PRIMARY KEY, intent_digest TEXT NOT NULL, receipt_digest TEXT NOT NULL, result_json TEXT NOT NULL)")
                    db.execute("CREATE TABLE IF NOT EXISTS application_state (singleton INTEGER PRIMARY KEY CHECK(singleton=1), applied_count INTEGER NOT NULL, value INTEGER NOT NULL)")
                    db.execute("INSERT OR IGNORE INTO application_state(singleton,applied_count,value) VALUES (1,0,0)")

            def execute_or_replay(self, *, operation_id, intent_digest, intent_payload):
                with sqlite3.connect(effect_db, timeout=10) as db:
                    db.execute("PRAGMA synchronous=FULL")
                    db.execute("BEGIN IMMEDIATE")
                    row = db.execute("SELECT intent_digest,receipt_digest,result_json FROM effects WHERE operation_id=?", (operation_id,)).fetchone()
                    if row is not None:
                        old_intent, receipt_digest, result_json = row
                        if old_intent != intent_digest:
                            raise RuntimeError("conflicting operation identity")
                        db.commit()
                        return EffectExecutionReceipt(operation_id,intent_digest,receipt_digest,json.loads(result_json),False)
                    current = db.execute("SELECT value FROM application_state WHERE singleton=1").fetchone()[0]
                    result = {{"value": current + intent_payload["amount"]}}
                    result_json = json.dumps(result,sort_keys=True,separators=(",",":"))
                    material = json.dumps({{"intent_digest":intent_digest,"operation_id":operation_id,"result":result}},sort_keys=True,separators=(",",":")).encode()
                    receipt_digest = hashlib.sha256(material).hexdigest()
                    db.execute("UPDATE application_state SET applied_count=applied_count+1,value=? WHERE singleton=1", (result["value"],))
                    db.execute("INSERT INTO effects VALUES (?,?,?,?)", (operation_id,intent_digest,receipt_digest,result_json))
                    db.commit()
                    return EffectExecutionReceipt(operation_id,intent_digest,receipt_digest,result,True)

            def verify_receipt(self, receipt):
                with sqlite3.connect(effect_db) as db:
                    row = db.execute("SELECT intent_digest,receipt_digest,result_json FROM effects WHERE operation_id=?", (receipt.operation_id,)).fetchone()
                return row is not None and row[0] == receipt.intent_digest and row[1] == receipt.effect_receipt_digest and json.loads(row[2]) == receipt.result

        ledger = EffectLedger(wal_path)
        original_append = ledger._append_record

        def crash_at_cut(record):
            phase = record.get("phase")
            if {crash_cut!r} == "after_effect_owner_commit" and phase == "EFFECT_APPLIED":
                os._exit(74)  # effect owner has committed; outer WAL has only INTENT
            if {crash_cut!r} == "after_outer_effect_applied" and phase == "COMMIT":
                os._exit(75)  # outer EFFECT_APPLIED is durable; outer COMMIT is absent
            if {crash_cut!r} == "torn_effect_applied" and phase == "EFFECT_APPLIED":
                with wal_path.open("ab") as stream:
                    stream.write(b'{{"phase":"EFFECT_APPLIED"')
                    stream.flush()
                    os.fsync(stream.fileno())
                os._exit(76)  # effect owner committed; the outer final frame is torn
            if {crash_cut!r} == "torn_commit" and phase == "COMMIT":
                with wal_path.open("ab") as stream:
                    stream.write(b'{{"phase":"COMMIT"')
                    stream.flush()
                    os.fsync(stream.fileno())
                os._exit(77)  # EFFECT_APPLIED is durable; the final COMMIT frame is torn
            original_append(record)

        ledger._append_record = crash_at_cut
        ledger.execute_with_durable_effect_executor(
            "operation-atomic-1", {{"amount": 17}}, Executor()
        )
        raise SystemExit("fault injection did not trigger")
        """
    )


@pytest.mark.parametrize(
    ("crash_cut", "expected_exit"),
    [
        ("after_effect_owner_commit", 74),
        ("after_outer_effect_applied", 75),
        ("torn_effect_applied", 76),
        ("torn_commit", 77),
    ],
)
def test_external_effect_recovery_does_not_reapply_committed_effect(
    tmp_path: Path, crash_cut: str, expected_exit: int
) -> None:
    wal_path = tmp_path / f"{crash_cut}.wal.jsonl"
    effect_db = tmp_path / f"{crash_cut}.effect.sqlite"
    helper = tmp_path / f"{crash_cut}.py"
    helper.write_text(
        _crash_worker_script(wal_path=wal_path, effect_db=effect_db, crash_cut=crash_cut),
        encoding="utf-8",
    )

    child = subprocess.run(
        [sys.executable, str(helper)],
        cwd=WORKSPACE_ROOT,
        capture_output=True,
        text=True,
    )
    assert child.returncode == expected_exit, child.stderr

    # Reconstruct the outer ledger and effect-owner client in a fresh interpreter
    # context. The effect owner is the durable source of truth for the result.
    ledger = EffectLedger(wal_path)
    executor = SQLiteEffectExecutor(effect_db)
    if crash_cut == "after_outer_effect_applied":
        assert "operation-atomic-1" in ledger._effect_applied
        assert not ledger.is_committed("operation-atomic-1")
        # The compatibility callback path has no authority to verify an
        # effect-owner receipt, so it must not complete this recovery cut.
        with pytest.raises(AuthorityRefusedError):
            ledger.execute_idempotent(
                "operation-atomic-1", {"amount": 17}, lambda: {"value": -1}
            )
    result, executed_now = ledger.execute_with_durable_effect_executor(
        "operation-atomic-1", {"amount": 17}, executor
    )

    assert result == {"value": 17}
    assert executed_now is False
    assert executor.applied_count() == 1
    assert ledger.is_committed("operation-atomic-1")
    assert ledger.get_committed_result("operation-atomic-1") == result

    # A committed external effect must use the effect-owner authority for every replay.
    with pytest.raises(AuthorityRefusedError):
        ledger.execute_idempotent(
            "operation-atomic-1", {"amount": 17}, lambda: {"value": -1}
        )
    replayed_result, replayed_now = ledger.execute_with_durable_effect_executor(
        "operation-atomic-1", {"amount": 17}, executor
    )
    assert replayed_result == result
    assert replayed_now is False
    assert wal_path.read_bytes().endswith(b"\n")

    # The same operation identity cannot be reinterpreted with another intent.
    with pytest.raises(AuthorityRefusedError):
        ledger.execute_with_durable_effect_executor(
            "operation-atomic-1", {"amount": 18}, executor
        )
    assert executor.applied_count() == 1


def test_durable_executor_receipt_replay_is_idempotent(tmp_path: Path) -> None:
    executor = SQLiteEffectExecutor(tmp_path / "effect.sqlite")
    first = executor.execute_or_replay(
        operation_id="standalone-op",
        intent_digest="a" * 64,
        intent_payload={"amount": 9},
    )
    replay = executor.execute_or_replay(
        operation_id="standalone-op",
        intent_digest="a" * 64,
        intent_payload={"amount": 9},
    )
    assert first.result == replay.result == {"value": 9}
    assert first.effect_receipt_digest == replay.effect_receipt_digest
    assert first.executed_now is True
    assert replay.executed_now is False
    assert executor.applied_count() == 1
    assert executor.verify_receipt(replay) is True
    forged = EffectExecutionReceipt(
        replay.operation_id,
        replay.intent_digest,
        "0" * 64,
        replay.result,
        False,
    )
    assert executor.verify_receipt(forged) is False


def test_legacy_callback_path_remains_explicitly_for_pure_operations(tmp_path: Path) -> None:
    ledger = EffectLedger(tmp_path / "pure.wal.jsonl")
    calls = []
    result, executed = ledger.execute_idempotent(
        "pure-op", {"kind": "deterministic", "input": 4},
        lambda: calls.append(1) or 8,
    )
    replay, replayed = ledger.execute_idempotent(
        "pure-op", {"kind": "deterministic", "input": 4},
        lambda: calls.append(2) or 99,
    )
    assert result == replay == 8
    assert executed is True
    assert replayed is False
    assert calls == [1]

    external_executor = SQLiteEffectExecutor(tmp_path / "external.sqlite")
    with pytest.raises(AuthorityRefusedError):
        ledger.execute_with_durable_effect_executor(
            "pure-op", {"kind": "deterministic", "input": 4}, external_executor
        )
    assert external_executor.applied_count() == 0
    


def _quorum_for_test() -> Ed25519QuorumCluster:
    signers = {
        f"node-{i}": Ed25519Keypair.from_seed(bytes([i * 17 + j for j in range(32)]))
        for i in range(1, 4)
    }
    return Ed25519QuorumCluster("lineage.durable-effect.test", signers)


def test_continuity_stage_can_use_durable_effect_owner_and_recover(tmp_path: Path) -> None:
    executor = ClaimCheckingSQLiteEffectExecutor(tmp_path / "pipeline-effect.sqlite")
    state_dir = tmp_path / "pipeline-state"
    initial_input = {"amount": 23}
    stage = ContinuityStageSpec(
        stage_id="external-write",
        target_ground_fingerprint="ground.external-write.v1",
        effect_executor=executor,
        effect_intent_builder=lambda value, source_fp, target_fp: {
            "amount": value["amount"],
            "claim": {"operation_id": "resource-effect:durable-pipeline:external-write"},
            "source_fp": source_fp,
            "target_fp": target_fp,
        },
    )

    first_runner = GenesisContinuityRunner(
        pipeline_id="durable-pipeline",
        initial_input=initial_input,
        quorum=_quorum_for_test(),
        state_dir=state_dir,
    )
    first = first_runner.run_stages(
        [stage], participating_voters=("node-1", "node-2", "node-3")
    )
    assert first["final_value"] == {"value": 23}
    assert executor.applied_count() == 1
    assert executor.last_pipeline_operation_id == "durable-pipeline:stage:0:external-write"
    assert executor.last_resource_effect_id == "resource-effect:durable-pipeline:external-write"
    assert executor.last_pipeline_operation_id != executor.last_resource_effect_id

    # Simulate a restored/rolled-back pipeline checkpoint while the effect and
    # effect-owner receipt remain durable. The same stage identity must replay
    # the existing result without repeating the application-state mutation.
    first_runner.checkpoint_path.unlink()
    recovered_runner = GenesisContinuityRunner(
        pipeline_id="durable-pipeline",
        initial_input=initial_input,
        quorum=_quorum_for_test(),
        state_dir=state_dir,
    )
    recovered = recovered_runner.run_stages(
        [stage], participating_voters=("node-1", "node-2", "node-3")
    )
    assert recovered["final_value"] == first["final_value"]
    assert executor.applied_count() == 1
    assert len(recovered["receipts"]) == 1

    # A changed request under the same stage identity is rejected, not replayed.
    conflicting_runner = GenesisContinuityRunner(
        pipeline_id="durable-pipeline",
        initial_input={"amount": 24},
        quorum=_quorum_for_test(),
        state_dir=tmp_path / "conflicting-state",
    )
    with pytest.raises(AuthorityRefusedError):
        conflicting_runner.run_stages(
            [stage], participating_voters=("node-1", "node-2", "node-3")
        )
    assert executor.applied_count() == 1


def test_continuity_stage_requires_exactly_one_execution_mechanism() -> None:
    with pytest.raises(ValueError):
        ContinuityStageSpec("invalid-none", "ground.none")
    with pytest.raises(ValueError):
        ContinuityStageSpec("invalid-both", "ground.both", lambda value: value, object())
    with pytest.raises(ValueError):
        ContinuityStageSpec(
            "invalid-builder", "ground.builder", lambda value: value,
            effect_intent_builder=lambda value, source, target: {"value": value},
        )


def test_effect_ledger_accepts_foreign_structural_receipt_type(tmp_path: Path) -> None:
    """A repository-local receipt dataclass can implement the protocol without importing this module."""
    effect_owner = SQLiteEffectExecutor(tmp_path / "foreign-effect.sqlite")

    class ForeignReceiptExecutor:
        def execute_or_replay(self, *, operation_id, intent_digest, intent_payload):
            encoded = json.dumps(
                {"intent": intent_payload, "op_id": operation_id},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            expected = hashlib.sha256(b"vl.wal-intent.v1\x00" + encoded).hexdigest()
            if intent_digest != expected:
                raise AuthorityRefusedError("foreign executor rejected an unbound intent digest")
            receipt = effect_owner.execute_or_replay(
                operation_id=operation_id,
                intent_digest=intent_digest,
                intent_payload=intent_payload,
            )
            return SimpleNamespace(
                operation_id=receipt.operation_id,
                intent_digest=receipt.intent_digest,
                effect_receipt_digest=receipt.effect_receipt_digest,
                result=receipt.result,
                executed_now=receipt.executed_now,
            )

        def verify_receipt(self, receipt):
            return effect_owner.verify_receipt(receipt)

    ledger = EffectLedger(tmp_path / "foreign-receipt.wal.jsonl")
    executor = ForeignReceiptExecutor()
    first, executed = ledger.execute_with_durable_effect_executor(
        "foreign-operation",
        {"amount": 31},
        executor,
    )
    replay, replayed = ledger.execute_with_durable_effect_executor(
        "foreign-operation",
        {"amount": 31},
        executor,
    )
    assert first == replay == {"value": 31}
    assert executed is True
    assert replayed is False
    assert effect_owner.applied_count() == 1
    assert ledger.is_committed("foreign-operation")
