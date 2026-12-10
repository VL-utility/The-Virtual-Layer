r"""Receiver-Owned Authority, Write-Ahead `EffectLedger`, M1 4 KiB Immutable `PageSpace`,
M4 CAS Epoch State, and M3 $2q > N$ Ed25519 Genesis-Bound Quorum Continuity (`vl.authority`).

Non-negotiable invariants:
1. $\mathrm{Persist}(\text{Intent}) \prec \mathrm{Execute}(\text{Effect}) \prec \mathrm{Commit}(\text{Receipt})$.
2. $2q_{\min} > N \implies |Q_1 \cap Q_2| \ge 1$ (strict quorum intersection).
3. Genesis lineage $g_0 = H_{\text{genesis}}(\text{pipeline\_id}, x_0)$, $R_k.\text{source\_fp} == g_k$.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Protocol

from vl.canonical import (
    GENESIS_DIGEST,
    Ed25519Keypair,
    canonical_bytes,
    domain_digest,
    ed25519_verify,
    parse_strict_json,
    sha256_hex,
)
from vl.ground import NavigationCostVector
from vl.triad import EpistemicAdmissionError, EpistemicStatus

PAGE_SIZE_BYTES: int = 4096


class AuthorityRefusedError(PermissionError):
    """Raised when ReceiverHypervisor, CAS register, Quorum, or Continuity Lineage refuses an action."""


class EffectExecutionReceiptLike(Protocol):
    """Structural receipt contract; effect owners need not import this package."""

    operation_id: str
    intent_digest: str
    effect_receipt_digest: str
    result: Any
    executed_now: bool


@dataclass(frozen=True)
class EffectExecutionReceipt:
    """Reference receipt implementation for local effect owners."""

    operation_id: str
    intent_digest: str
    effect_receipt_digest: str
    result: Any
    executed_now: bool


class DurableEffectExecutor(Protocol):
    """Effect owner that atomically executes-or-replays by operation identity.

    Implementations must persist the effect outcome and its receipt under the
    same idempotency identity. A repeated call with the same operation_id and
    intent_digest must return the exact prior result and receipt without
    applying the effect again. Reuse of operation_id with a different intent
    must be refused. verify_receipt must validate the receipt against that
    durable effect-owner record.
    """

    def execute_or_replay(
        self, *, operation_id: str, intent_digest: str, intent_payload: Any
    ) -> EffectExecutionReceiptLike: ...

    def verify_receipt(self, receipt: EffectExecutionReceiptLike) -> bool: ...


# ============================================================================
# 0. Cross-Platform Advisory File Lock (Windows `msvcrt` / POSIX `fcntl`)
# ============================================================================

class _PathLockEntry:
    __slots__ = ("depth", "fh", "refs", "rlock")

    def __init__(self) -> None:
        self.rlock = threading.RLock()
        self.refs: int = 0
        self.depth: int = 0
        self.fh: Any = None


_LOCK_REGISTRY_GUARD = threading.Lock()
_LOCK_REGISTRY: dict[str, _PathLockEntry] = {}


def _iter_jsonl_raw_lines(chunk: bytes) -> Iterator[bytes]:
    """Split LF-framed JSONL bytes strictly on ASCII LF (`0x0A`) so UTF-8 U+2028/U+2029/U+0085 never split a record."""
    for raw_line in chunk.split(b"\n"):
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        if raw_line.strip():
            yield raw_line


def _acquire_os_lock(fh: Any, lock_path: Path, deadline: float | None) -> None:
    sleep_s = 0.001
    if os.name == "nt":
        import msvcrt

        while True:
            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EDEADLK, errno.EAGAIN):
                    raise
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise TimeoutError(f"Timed out acquiring advisory file lock {lock_path!r}.") from exc
                delay = sleep_s if deadline is None else min(sleep_s, max(0.0, deadline - now))
                time.sleep(delay)
                sleep_s = min(sleep_s * 1.5, 0.02)
    else:
        import fcntl

        if deadline is None:
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    return
                except InterruptedError:
                    continue
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except InterruptedError:
                continue
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                    raise
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError(f"Timed out acquiring advisory file lock {lock_path!r}.") from exc
                time.sleep(min(sleep_s, max(0.0, deadline - now)))
                sleep_s = min(sleep_s * 1.5, 0.02)


def _release_os_lock(fh: Any) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


@contextmanager
def advisory_file_lock(lock_path: Path | str, *, timeout_seconds: float | None = 30.0) -> Iterator[None]:
    """Cross-platform re-entrant thread + cross-process exclusive advisory file lock.

    Uses `msvcrt.locking` on Windows and `fcntl.flock` on POSIX, paired with a per-path
    process-local `threading.RLock` so threads serialize cleanly and nested acquisitions
    on the same thread do not self-deadlock.
    """
    if timeout_seconds is not None:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
            raise ValueError("timeout_seconds must be None or a finite non-negative number.")
        timeout_val = float(timeout_seconds)
        if not math.isfinite(timeout_val) or timeout_val < 0.0:
            raise ValueError("timeout_seconds must be None or a finite non-negative number.")
        deadline: float | None = time.monotonic() + timeout_val
    else:
        deadline = None

    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = os.path.realpath(os.fspath(path))
    if os.name == "nt":
        key = os.path.normcase(key)

    with _LOCK_REGISTRY_GUARD:
        entry = _LOCK_REGISTRY.get(key)
        if entry is None:
            entry = _PathLockEntry()
            _LOCK_REGISTRY[key] = entry
        entry.refs += 1

    acquired_rlock = False
    try:
        if deadline is None:
            acquired_rlock = entry.rlock.acquire()
        else:
            remaining = max(0.0, deadline - time.monotonic())
            acquired_rlock = entry.rlock.acquire(timeout=remaining)
        if not acquired_rlock:
            raise TimeoutError(f"Timed out acquiring advisory file lock {path!r}.")
        if entry.depth == 0:
            fh = path.open("a+b")
            try:
                _acquire_os_lock(fh, path, deadline)
            except BaseException:
                fh.close()
                raise
            entry.fh = fh
        entry.depth += 1
        try:
            yield
        finally:
            entry.depth -= 1
            if entry.depth == 0:
                fh_to_close = entry.fh
                entry.fh = None
                if fh_to_close is not None:
                    _release_os_lock(fh_to_close)
    finally:
        if acquired_rlock:
            entry.rlock.release()
        with _LOCK_REGISTRY_GUARD:
            entry.refs -= 1
            if entry.refs == 0 and _LOCK_REGISTRY.get(key) is entry:
                del _LOCK_REGISTRY[key]


# ============================================================================
# 1. M1 4 KiB Content-Addressed Immutable PageSpace & M4 CAS Quantum State
# ============================================================================

class PageSpace:
    """M1 immutable content-addressed 4,096-byte page store."""

    def __init__(self) -> None:
        self._pages: dict[str, bytes] = {}

    def put_page(self, data: bytes) -> str:
        if type(data) is not bytes or len(data) > PAGE_SIZE_BYTES:
            raise AuthorityRefusedError(f"M1 page must be bytes of length <= {PAGE_SIZE_BYTES}.")
        padded = data + b"\x00" * (PAGE_SIZE_BYTES - len(data))
        dg = domain_digest("vl.m1-page.v1", {"len": len(data), "raw_sha256": sha256_hex(padded)})
        # Content-addressed immutability: identical digest guarantees identical bytes
        if dg in self._pages and self._pages[dg] != data:
            raise AuthorityRefusedError("M1 page collision or tamper detected.")
        self._pages[dg] = data
        return dg

    def get_page(self, page_digest: str, *, expected_digest: str | None = None) -> bytes:
        if expected_digest is not None and page_digest != expected_digest:
            raise AuthorityRefusedError("Tampered M1 page digest reference.")
        if page_digest not in self._pages:
            raise AuthorityRefusedError(f"Missing M1 page {page_digest!r}.")
        raw = self._pages[page_digest]
        padded = raw + b"\x00" * (PAGE_SIZE_BYTES - len(raw))
        recheck = domain_digest("vl.m1-page.v1", {"len": len(raw), "raw_sha256": sha256_hex(padded)})
        if recheck != page_digest:
            raise AuthorityRefusedError("Corrupted M1 page payload detected on read!")
        return raw

    def corrupt_for_adversarial_test(self, page_digest: str, bad_bytes: bytes) -> None:
        self._pages[page_digest] = bad_bytes


class CasQuantumRegister:
    """M4 Compare-And-Swap monotonically advancing epoch state register."""

    def __init__(self, initial_state_digest: str = GENESIS_DIGEST) -> None:
        self._epoch: int = 0
        self._state_digest: str = initial_state_digest

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def state_digest(self) -> str:
        return self._state_digest

    def cas_advance(self, *, expected_epoch: int, expected_state_digest: str, new_state_digest: str) -> int:
        if expected_epoch != self._epoch or expected_state_digest != self._state_digest:
            raise AuthorityRefusedError(
                f"M4 CAS stale write refused: expected ({expected_epoch}, {expected_state_digest[:12]}) "
                f"!= live ({self._epoch}, {self._state_digest[:12]})."
            )
        self._epoch += 1
        self._state_digest = new_state_digest
        return self._epoch


# ============================================================================
# 2. Write-Ahead EffectLedger (`Persist(Intent) < Execute(Effect) < Commit(Receipt)`)
# ============================================================================

class EffectLedger:
    """Durable intent/result ledger with an explicit effect-owner receipt boundary.

    The legacy execute_idempotent callback path is suitable for pure
    deterministic computations or callbacks that independently deduplicate
    their effects. It cannot, by itself, prevent a duplicate external effect if
    the process crashes after the callback performs the effect but before this
    ledger commits the result.

    For non-idempotent external effects, use
    execute_with_durable_effect_executor. Its effect owner must atomically
    persist the side effect and its operation-bound receipt, so recovery can
    request the same result without reapplying the effect.
    """

    def __init__(self, wal_path: Path) -> None:
        self.wal_path = Path(wal_path)
        self.wal_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._lock_path = self.wal_path.with_name(f".{self.wal_path.name}.lock")
        self._synced_offset: int = 0
        self._intents: dict[str, dict[str, Any]] = {}
        self._effect_applied: dict[str, dict[str, Any]] = {}
        self._committed: dict[str, dict[str, Any]] = {}
        if self.wal_path.is_file():
            self._replay_from_disk()

    @staticmethod
    def _valid_digest(value: Any) -> bool:
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
        )

    def _file_lock(self) -> Any:
        return advisory_file_lock(self._lock_path)

    def _sync_from_disk_locked(self) -> None:
        if not self.wal_path.is_file():
            if self._synced_offset > 0:
                self._intents.clear()
                self._effect_applied.clear()
                self._committed.clear()
                self._synced_offset = 0
            return
        size = self.wal_path.stat().st_size
        if size == self._synced_offset:
            return
        if size < self._synced_offset:
            self._intents.clear()
            self._effect_applied.clear()
            self._committed.clear()
            self._synced_offset = 0
        with self.wal_path.open("rb") as fh:
            fh.seek(self._synced_offset)
            chunk = fh.read()
        # A JSONL record is committed only when its trailing LF is present.
        # Discard a torn final suffix, but parse and validate every complete
        # prefix record before changing the file.
        torn_tail = bool(chunk) and not chunk.endswith(b"\n")
        if torn_tail:
            last_newline = chunk.rfind(b"\n")
            chunk = chunk[: last_newline + 1]
        new_end = self._synced_offset + len(chunk)
        new_intents: dict[str, dict[str, Any]] = {}
        new_effect_applied: dict[str, dict[str, Any]] = {}
        new_committed: dict[str, dict[str, Any]] = {}
        for raw_line in _iter_jsonl_raw_lines(chunk):
            rec = parse_strict_json(raw_line)
            if not isinstance(rec, Mapping):
                raise AuthorityRefusedError("WAL record must be an object")
            op_id = rec.get("op_id")
            phase = rec.get("phase")
            if not isinstance(op_id, str) or not op_id:
                raise AuthorityRefusedError("WAL record has an invalid operation identity")
            if phase == "INTENT":
                intent_digest = rec.get("intent_digest")
                if not self._valid_digest(intent_digest):
                    raise AuthorityRefusedError("WAL intent has an invalid digest")
                previous = new_intents.get(op_id) or self._intents.get(op_id)
                if previous is not None and previous.get("intent_digest") != intent_digest:
                    raise AuthorityRefusedError(f"Conflicting intent records for op_id={op_id!r}!")
                new_intents[op_id] = dict(rec)
            elif phase == "EFFECT_APPLIED":
                intent = new_intents.get(op_id) or self._intents.get(op_id)
                if intent is None or intent.get("intent_digest") != rec.get("intent_digest"):
                    raise AuthorityRefusedError(
                        f"WAL invariant violated: EFFECT_APPLIED without matching INTENT for {op_id!r}!"
                    )
                if not self._valid_digest(rec.get("effect_receipt_digest")):
                    raise AuthorityRefusedError("WAL effect receipt digest is invalid")
                previous = new_effect_applied.get(op_id) or self._effect_applied.get(op_id)
                if previous is not None:
                    raise AuthorityRefusedError(f"Duplicate EFFECT_APPLIED record for op_id={op_id!r}!")
                new_effect_applied[op_id] = dict(rec)
            elif phase == "COMMIT":
                intent = new_intents.get(op_id) or self._intents.get(op_id)
                if intent is None or intent.get("intent_digest") != rec.get("intent_digest"):
                    raise AuthorityRefusedError(f"WAL invariant violated: COMMIT without matching INTENT for {op_id!r}!")
                effect_receipt_digest = rec.get("effect_receipt_digest")
                if effect_receipt_digest is not None:
                    effect_record = new_effect_applied.get(op_id) or self._effect_applied.get(op_id)
                    if (
                        effect_record is None
                        or effect_record.get("intent_digest") != rec.get("intent_digest")
                        or effect_record.get("effect_receipt_digest") != effect_receipt_digest
                        or effect_record.get("result") != rec.get("result")
                    ):
                        raise AuthorityRefusedError(
                            f"WAL invariant violated: COMMIT does not match EFFECT_APPLIED for {op_id!r}!"
                        )
                    expected_receipt = domain_digest(
                        "vl.wal-commit.v2",
                        {
                            "effect_receipt_digest": effect_receipt_digest,
                            "intent_digest": rec["intent_digest"],
                            "op_id": op_id,
                            "result": rec.get("result"),
                        },
                    )
                else:
                    if op_id in new_effect_applied or op_id in self._effect_applied:
                        raise AuthorityRefusedError(
                            f"WAL v1 COMMIT cannot bypass EFFECT_APPLIED for {op_id!r}!"
                        )
                    expected_receipt = domain_digest(
                        "vl.wal-commit.v1",
                        {"intent_digest": rec["intent_digest"], "op_id": op_id, "result": rec.get("result")},
                    )
                if rec.get("receipt_digest") != expected_receipt:
                    raise AuthorityRefusedError(f"WAL COMMIT receipt mismatch for {op_id!r}!")
                if op_id in new_committed or op_id in self._committed:
                    raise AuthorityRefusedError(f"Duplicate COMMIT record for op_id={op_id!r}!")
                new_committed[op_id] = dict(rec)
        if torn_tail:
            with self.wal_path.open("r+b") as fh:
                fh.truncate(new_end)
                fh.flush()
                os.fsync(fh.fileno())
        self._intents.update(new_intents)
        self._effect_applied.update(new_effect_applied)
        self._committed.update(new_committed)
        self._synced_offset = new_end

    def _replay_from_disk(self) -> None:
        with self._lock, self._file_lock():
            self._sync_from_disk_locked()

    def _append_record(self, rec: Mapping[str, Any]) -> None:
        raw_line = canonical_bytes(rec) + b"\n"
        with self._lock, self._file_lock():
            self._sync_from_disk_locked()
            with self.wal_path.open("ab") as fh:
                fh.write(raw_line)
                fh.flush()
                os.fsync(fh.fileno())
                self._synced_offset = os.fstat(fh.fileno()).st_size

    def _ensure_intent_locked(self, op_id: str, intent_digest: str) -> None:
        existing = self._intents.get(op_id)
        if existing is not None:
            if existing.get("intent_digest") != intent_digest:
                raise AuthorityRefusedError(f"Conflicting uncommitted intent under op_id={op_id!r}!")
            return
        intent_rec = {"intent_digest": intent_digest, "op_id": op_id, "phase": "INTENT"}
        self._append_record(intent_rec)
        self._intents[op_id] = intent_rec

    def _commit_locked(
        self, op_id: str, intent_digest: str, result: Any, *, effect_receipt_digest: str | None = None
    ) -> dict[str, Any]:
        if effect_receipt_digest is None:
            receipt_digest = domain_digest(
                "vl.wal-commit.v1",
                {"intent_digest": intent_digest, "op_id": op_id, "result": result},
            )
            commit_rec = {
                "intent_digest": intent_digest,
                "op_id": op_id,
                "phase": "COMMIT",
                "receipt_digest": receipt_digest,
                "result": result,
            }
        else:
            receipt_digest = domain_digest(
                "vl.wal-commit.v2",
                {
                    "effect_receipt_digest": effect_receipt_digest,
                    "intent_digest": intent_digest,
                    "op_id": op_id,
                    "result": result,
                },
            )
            commit_rec = {
                "effect_receipt_digest": effect_receipt_digest,
                "intent_digest": intent_digest,
                "op_id": op_id,
                "phase": "COMMIT",
                "receipt_digest": receipt_digest,
                "result": result,
            }
        self._append_record(commit_rec)
        self._committed[op_id] = commit_rec
        return commit_rec

    def is_committed(self, op_id: str) -> bool:
        with self._lock, self._file_lock():
            self._sync_from_disk_locked()
            return op_id in self._committed

    def get_committed_result(self, op_id: str) -> Any:
        with self._lock, self._file_lock():
            self._sync_from_disk_locked()
            return self._committed[op_id]["result"]

    def execute_idempotent(self, op_id: str, intent_payload: Any, effect_fn: Callable[[], Any]) -> tuple[Any, bool]:
        """Run a pure/idempotent callback; arbitrary external effects need the durable executor API.

        This compatibility path records INTENT and COMMIT, but cannot close a
        crash after an external effect occurs and before COMMIT is fsynced.
        The callback must therefore be pure or independently idempotent under
        op_id. Use execute_with_durable_effect_executor for external effects.
        """
        intent_dg = domain_digest("vl.wal-intent.v1", {"intent": intent_payload, "op_id": op_id})
        with self._lock, self._file_lock():
            self._sync_from_disk_locked()
            if op_id in self._committed:
                committed = self._committed[op_id]
                if committed["intent_digest"] != intent_dg:
                    raise AuthorityRefusedError(f"Conflicting intent payload replayed under op_id={op_id!r}!")
                if committed.get("effect_receipt_digest") is not None:
                    raise AuthorityRefusedError(
                        f"Operation {op_id!r} was committed through a durable effect owner; "
                        "replay it through execute_with_durable_effect_executor."
                    )
                return committed["result"], False

            self._ensure_intent_locked(op_id, intent_dg)
            applied = self._effect_applied.get(op_id)
            if applied is not None:
                raise AuthorityRefusedError(
                    f"Operation {op_id!r} has an effect-owner receipt; "
                    "resume through execute_with_durable_effect_executor so its authority can verify the receipt."
                )

            result = effect_fn()
            self._commit_locked(op_id, intent_dg, result)
            return result, True

    def execute_with_durable_effect_executor(
        self,
        op_id: str,
        intent_payload: Any,
        executor: DurableEffectExecutor,
    ) -> tuple[Any, bool]:
        """Execute or replay an external effect through its own durable idempotency authority.

        The executor must atomically bind op_id, intent_digest, effect outcome,
        and receipt in its own durable store. If this process crashes after the
        effect owner commits but before this WAL records EFFECT_APPLIED, the
        executor must return the prior receipt on retry. If the WAL already has
        EFFECT_APPLIED but lacks COMMIT, this ledger commits the stored result
        without calling the executor again.
        """
        execute = getattr(executor, "execute_or_replay", None)
        verify = getattr(executor, "verify_receipt", None)
        if not callable(execute) or not callable(verify):
            raise TypeError("executor must implement execute_or_replay and verify_receipt")
        intent_dg = domain_digest("vl.wal-intent.v1", {"intent": intent_payload, "op_id": op_id})
        with self._lock, self._file_lock():
            self._sync_from_disk_locked()
            if op_id in self._committed:
                committed = self._committed[op_id]
                if committed["intent_digest"] != intent_dg:
                    raise AuthorityRefusedError(f"Conflicting intent payload replayed under op_id={op_id!r}!")
                receipt_digest = committed.get("effect_receipt_digest")
                if not self._valid_digest(receipt_digest):
                    raise AuthorityRefusedError(
                        f"Operation {op_id!r} was not committed with a durable effect-owner receipt."
                    )
                committed_receipt = EffectExecutionReceipt(
                    operation_id=op_id,
                    intent_digest=intent_dg,
                    effect_receipt_digest=receipt_digest,
                    result=committed["result"],
                    executed_now=False,
                )
                if verify(committed_receipt) is not True:
                    raise AuthorityRefusedError(
                        f"Effect owner rejected committed receipt replay for {op_id!r}!"
                    )
                return committed["result"], False

            self._ensure_intent_locked(op_id, intent_dg)
            applied = self._effect_applied.get(op_id)
            if applied is not None:
                receipt = EffectExecutionReceipt(
                    operation_id=op_id,
                    intent_digest=intent_dg,
                    effect_receipt_digest=applied["effect_receipt_digest"],
                    result=applied["result"],
                    executed_now=False,
                )
                if verify(receipt) is not True:
                    raise AuthorityRefusedError(f"Effect owner rejected recovered receipt for {op_id!r}!")
                self._commit_locked(
                    op_id, intent_dg, applied["result"],
                    effect_receipt_digest=applied["effect_receipt_digest"],
                )
                return applied["result"], False

            receipt = execute(
                operation_id=op_id, intent_digest=intent_dg, intent_payload=intent_payload
            )
            try:
                receipt_operation_id = receipt.operation_id
                receipt_intent_digest = receipt.intent_digest
                receipt_digest = receipt.effect_receipt_digest
                receipt_result = receipt.result
                receipt_executed_now = receipt.executed_now
            except AttributeError as exc:
                raise AuthorityRefusedError(
                    "Effect executor returned an object without the durable receipt fields"
                ) from exc
            if (
                receipt_operation_id != op_id
                or receipt_intent_digest != intent_dg
                or not self._valid_digest(receipt_digest)
                or type(receipt_executed_now) is not bool
                or verify(receipt) is not True
            ):
                raise AuthorityRefusedError(f"Effect executor returned an invalid or unverified receipt for {op_id!r}!")
            applied_rec = {
                "effect_receipt_digest": receipt_digest,
                "intent_digest": intent_dg,
                "op_id": op_id,
                "phase": "EFFECT_APPLIED",
                "result": receipt_result,
            }
            self._append_record(applied_rec)
            self._effect_applied[op_id] = applied_rec
            self._commit_locked(
                op_id, intent_dg, receipt_result,
                effect_receipt_digest=receipt_digest,
            )
            return receipt_result, receipt_executed_now


# ============================================================================
# 3. ReceiverHypervisor (`ALLOW` / `ESCALATE` / `REFUSE`)
# ============================================================================

@dataclass(frozen=True)
class HypervisorVerdict:
    decision: str  # "ALLOW" | "ESCALATE" | "REFUSE"
    reason: str
    receipt_digest: str


class ReceiverHypervisor:
    """Local receiver authority gate enforcing epistemic ground certification and Pareto ceilings."""

    def __init__(
        self,
        *,
        cost_ceiling: NavigationCostVector,
        admitted_ground_fingerprints: set[str] | None = None,
    ) -> None:
        self.cost_ceiling = cost_ceiling
        self.admitted_grounds: set[str] | None = (
            set(admitted_ground_fingerprints) if admitted_ground_fingerprints is not None else None
        )

    def evaluate(
        self,
        *,
        proposal_id: str,
        ground_fingerprint: str,
        epistemic_status: EpistemicStatus,
        cost: NavigationCostVector,
        ambiguous_margin: bool = False,
    ) -> HypervisorVerdict:
        if not epistemic_status.is_admissible_ground:
            dec, reason = "REFUSE", f"Uncertified epistemic status: {epistemic_status.value}"
        elif self.admitted_grounds is not None and ground_fingerprint not in self.admitted_grounds:
            dec, reason = "REFUSE", "Foreign/unadmitted ground fingerprint"
        elif not cost.within_ceilings(self.cost_ceiling):
            dec, reason = "REFUSE", "Cost vector exceeds receiver budget ceiling"
        elif ambiguous_margin:
            dec, reason = "ESCALATE", "AMBIGUOUS_MARGIN_ESCALATE"
        else:
            dec, reason = "ALLOW", "certified-within-budget"

        dg = domain_digest(
            "vl.hypervisor-verdict.v1",
            {
                "cost": cost.to_dict(),
                "decision": dec,
                "epistemic_status": epistemic_status.value,
                "ground_fingerprint": ground_fingerprint,
                "proposal_id": proposal_id,
                "reason": reason,
            },
        )
        return HypervisorVerdict(decision=dec, reason=reason, receipt_digest=dg)

    def require_allow(
        self,
        *,
        proposal_id: str,
        ground_fingerprint: str,
        epistemic_status: EpistemicStatus,
        cost: NavigationCostVector,
    ) -> HypervisorVerdict:
        verdict = self.evaluate(
            proposal_id=proposal_id,
            ground_fingerprint=ground_fingerprint,
            epistemic_status=epistemic_status,
            cost=cost,
        )
        if verdict.decision != "ALLOW":
            if not epistemic_status.is_admissible_ground:
                raise EpistemicAdmissionError(verdict.reason)
            raise AuthorityRefusedError(f"Hypervisor refused {proposal_id!r}: {verdict.reason}")
        return verdict


# ============================================================================
# 4. M3 2q > N Ed25519 Quorum Cluster & Genesis-Bound Resumable Continuity
# ============================================================================

class Ed25519QuorumCluster:
    """Strict-majority (`2q > N`) RFC 8032 Ed25519 quorum authority with anti-equivocation."""

    def __init__(self, lineage_id: str, signers: Mapping[str, Ed25519Keypair]) -> None:
        if not signers:
            raise ValueError("Quorum requires >= 1 member.")
        self.lineage_id = lineage_id
        self.member_ids = tuple(sorted(signers.keys()))
        self._signers = dict(signers)
        self.public_keys = {m: signers[m].public_key_hex for m in self.member_ids}
        self.quorum_size = (len(self.member_ids) // 2) + 1
        self._voted_slot_term: dict[tuple[str, int, int], str] = {}

        self.membership_digest = domain_digest(
            "vl.quorum-membership.v1",
            {
                "lineage_id": self.lineage_id,
                "member_ids": list(self.member_ids),
                "member_public_keys": self.public_keys,
                "signature_scheme": "ed25519-rfc8032",
            },
        )

    def certify_slot(
        self,
        *,
        slot: int,
        term: int,
        proposer_id: str,
        operation_id: str,
        predecessor_manifest_digest: str,
        state_manifest_digest: str,
        participating_voters: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        if proposer_id not in self.public_keys:
            raise AuthorityRefusedError(f"Unknown proposer {proposer_id!r}.")
        voters = list(self.member_ids[:self.quorum_size] if participating_voters is None else participating_voters)
        if len(set(voters)) != len(voters) or any(v not in self.public_keys for v in voters):
            raise AuthorityRefusedError("Invalid or duplicate participating voters.")
        if len(voters) < self.quorum_size:
            raise AuthorityRefusedError(f"Insufficient voters ({len(voters)} < {self.quorum_size}).")

        prop_body = {
            "lineage_id": self.lineage_id,
            "membership_digest": self.membership_digest,
            "operation_id": operation_id,
            "predecessor_manifest_digest": predecessor_manifest_digest,
            "proposer_id": proposer_id,
            "schema": "vl.quorum-proposal.v1",
            "slot": int(slot),
            "state_manifest_digest": state_manifest_digest,
            "term": int(term),
        }
        prop_dg = domain_digest("vl.quorum-proposal.v1", prop_body)
        proposal = {**prop_body, "proposal_digest": prop_dg}

        votes: list[dict[str, Any]] = []
        for vid in sorted(voters):
            key_st = (vid, int(slot), int(term))
            if key_st in self._voted_slot_term and self._voted_slot_term[key_st] != prop_dg:
                raise AuthorityRefusedError(
                    f"Equivocation refused: voter {vid!r} already signed conflicting digest at slot={slot}, term={term}!"
                )
            self._voted_slot_term[key_st] = prop_dg
            vote_msg = canonical_bytes(
                {
                    "domain": "vl.quorum-vote.v1",
                    "lineage_id": self.lineage_id,
                    "proposal_digest": prop_dg,
                    "slot": int(slot),
                    "term": int(term),
                    "voter_id": vid,
                }
            )
            sig = self._signers[vid].sign(vote_msg)
            if not ed25519_verify(self.public_keys[vid], vote_msg, sig):
                raise AuthorityRefusedError("Local Ed25519 self-verification failed.")
            votes.append(
                {
                    "lineage_id": self.lineage_id,
                    "proposal_digest": prop_dg,
                    "signature": sig,
                    "signature_scheme": "ed25519-rfc8032",
                    "slot": int(slot),
                    "term": int(term),
                    "voter_id": vid,
                }
            )

        cert_dg = domain_digest(
            "vl.quorum-certificate.v1",
            {
                "proposal_digest": prop_dg,
                "quorum_size": self.quorum_size,
                "schema": "vl.quorum-certificate.v1",
                "votes": votes,
            },
        )
        return {
            "certificate_digest": cert_dg,
            "membership": {
                "lineage_id": self.lineage_id,
                "member_ids": list(self.member_ids),
                "member_public_keys": self.public_keys,
                "membership_digest": self.membership_digest,
                "quorum_size": self.quorum_size,
                "signature_scheme": "ed25519-rfc8032",
            },
            "proposal": proposal,
            "quorum_size": self.quorum_size,
            "schema": "vl.quorum-certificate.v1",
            "votes": votes,
        }


@dataclass(frozen=True)
class ContinuityStageSpec:
    """One pipeline stage backed by exactly one pure function or durable effect owner."""

    stage_id: str
    target_ground_fingerprint: str
    fn: Callable[[Any], Any] | None = None
    effect_executor: DurableEffectExecutor | None = None
    effect_intent_builder: Callable[[Any, str, str], Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        if (self.fn is None) == (self.effect_executor is None):
            raise ValueError("a stage must provide exactly one of fn or effect_executor")
        if self.fn is not None and not callable(self.fn):
            raise TypeError("stage fn must be callable")
        if self.effect_intent_builder is not None:
            if self.effect_executor is None:
                raise ValueError("effect_intent_builder requires effect_executor")
            if not callable(self.effect_intent_builder):
                raise TypeError("effect_intent_builder must be callable")


class GenesisContinuityRunner:
    """Executes and crash-recovers multi-stage pipelines bound to `g_0 = H_genesis(pipeline_id, initial_input)`."""

    def __init__(
        self,
        *,
        pipeline_id: str,
        initial_input: Any,
        quorum: Ed25519QuorumCluster,
        state_dir: Path,
    ) -> None:
        self.pipeline_id = pipeline_id
        self.initial_input = initial_input
        self.quorum = quorum
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = EffectLedger(self.state_dir / "effect_wal.jsonl")
        self.checkpoint_path = self.state_dir / "continuity_checkpoint.json"
        self.genesis_fingerprint = domain_digest(
            "vl.pipeline-genesis.v1",
            {"initial_input": initial_input, "pipeline_id": pipeline_id},
        )

    def load_checkpoint(self) -> tuple[list[dict[str, Any]], Any]:
        if not self.checkpoint_path.is_file():
            return [], self.initial_input
        doc = parse_strict_json(self.checkpoint_path.read_bytes())
        if doc["pipeline_id"] != self.pipeline_id or doc["genesis_fingerprint"] != self.genesis_fingerprint:
            raise AuthorityRefusedError("Checkpoint genesis/pipeline identity mismatch!")
        return list(doc["receipts"]), doc["current_value"]

    def run_stages(
        self,
        stages: Sequence[ContinuityStageSpec],
        *,
        crash_after_stage: int | None = None,
        participating_voters: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        import os

        receipts, cur_val = self.load_checkpoint()
        prev_ground_fp = receipts[-1]["target_ground_fingerprint"] if receipts else self.genesis_fingerprint
        prev_cont_dg = receipts[-1]["continuity_digest"] if receipts else GENESIS_DIGEST
        prev_manifest_dg = (
            receipts[-1]["quorum_certificate"]["proposal"]["state_manifest_digest"] if receipts else GENESIS_DIGEST
        )

        # Verify already-committed prefix matches requested stage specs (reject forged stage specs on resume!)
        for idx in range(len(receipts)):
            if idx >= len(stages):
                raise AuthorityRefusedError("Checkpoint has more stages than supplied specification.")
            rcpt = receipts[idx]
            if (
                rcpt["stage_id"] != stages[idx].stage_id
                or rcpt["target_ground_fingerprint"] != stages[idx].target_ground_fingerprint
            ):
                raise AuthorityRefusedError(f"Forged/mismatched stage specification at resumed stage {idx}!")

        for idx in range(len(receipts), len(stages)):
            st = stages[idx]
            op_id = f"{self.pipeline_id}:stage:{idx}:{st.stage_id}"
            intent_payload = {
                "input": cur_val,
                "source_fp": prev_ground_fp,
                "target_fp": st.target_ground_fingerprint,
            }
            if st.effect_executor is not None:
                if st.effect_intent_builder is not None:
                    intent_payload = st.effect_intent_builder(
                        cur_val, prev_ground_fp, st.target_ground_fingerprint
                    )
                    if not isinstance(intent_payload, Mapping):
                        raise AuthorityRefusedError(
                            f"Stage {st.stage_id!r} effect intent builder must return a mapping."
                        )
                out_val, _ = self.ledger.execute_with_durable_effect_executor(
                    op_id, intent_payload, st.effect_executor
                )
            else:
                if st.fn is None:
                    raise AuthorityRefusedError(
                        f"Stage {st.stage_id!r} has neither a pure function nor a durable effect executor."
                    )
                out_val, _ = self.ledger.execute_idempotent(
                    op_id, intent_payload, lambda st_fn=st.fn, v=cur_val: st_fn(v)
                )
            out_dg = domain_digest("vl.stage-output.v1", out_val)
            manifest_dg = domain_digest(
                "vl.stage-manifest.v1",
                {
                    "output_digest": out_dg,
                    "pipeline_id": self.pipeline_id,
                    "prev_continuity_digest": prev_cont_dg,
                    "source_ground_fingerprint": prev_ground_fp,
                    "stage_id": st.stage_id,
                    "stage_index": idx,
                    "target_ground_fingerprint": st.target_ground_fingerprint,
                },
            )
            q_cert = self.quorum.certify_slot(
                slot=idx + 1,
                term=1,
                proposer_id=self.quorum.member_ids[0],
                operation_id=op_id,
                predecessor_manifest_digest=prev_manifest_dg,
                state_manifest_digest=manifest_dg,
                participating_voters=participating_voters,
            )
            cont_dg = domain_digest(
                "vl.continuity-receipt.v1",
                {
                    "certificate_digest": q_cert["certificate_digest"],
                    "manifest_digest": manifest_dg,
                    "pipeline_id": self.pipeline_id,
                    "stage_index": idx,
                },
            )
            rcpt = {
                "continuity_digest": cont_dg,
                "output_digest": out_dg,
                "pipeline_id": self.pipeline_id,
                "prev_continuity_digest": prev_cont_dg,
                "quorum_certificate": q_cert,
                "source_ground_fingerprint": prev_ground_fp,
                "stage_id": st.stage_id,
                "stage_index": idx,
                "target_ground_fingerprint": st.target_ground_fingerprint,
            }
            receipts.append(rcpt)
            cur_val = out_val
            prev_ground_fp = st.target_ground_fingerprint
            prev_cont_dg = cont_dg
            prev_manifest_dg = manifest_dg

            ckpt_bytes = canonical_bytes(
                {
                    "current_value": cur_val,
                    "genesis_fingerprint": self.genesis_fingerprint,
                    "pipeline_id": self.pipeline_id,
                    "receipts": receipts,
                }
            )
            tmp_ckpt = self.checkpoint_path.with_suffix(".tmp")
            tmp_ckpt.write_bytes(ckpt_bytes)
            tmp_ckpt.replace(self.checkpoint_path)

            if crash_after_stage is not None and idx == crash_after_stage:
                os._exit(73)

        return {
            "expected_stages": [
                {"stage_id": s.stage_id, "target_ground_fingerprint": s.target_ground_fingerprint}
                for s in stages
            ],
            "final_value": cur_val,
            "initial_input": self.initial_input,
            "pipeline_id": self.pipeline_id,
            "quorum_member_ids": list(self.quorum.member_ids),
            "quorum_member_public_keys": dict(self.quorum.public_keys),
            "receipts": receipts,
            "schema": "vl.continuity-bundle.v1",
        }
