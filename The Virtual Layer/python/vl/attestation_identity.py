"""Crash-safe local transport identity, key rotation, and monotonic signing sequence."""
from __future__ import annotations

import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any

from vl.authority import AuthorityRefusedError, advisory_file_lock
from vl.canonical import Ed25519Keypair, canonical_bytes, parse_strict_json

_NODE_RE = re.compile(r"^[a-z0-9][a-z0-9._:-]{7,127}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SCHEMA = "vl.transport-node-identity.v1"


class TransportIdentityError(AuthorityRefusedError):
    """Local transport signing identity is missing, corrupt, or unsafe."""


class PersistentTransportIdentity:
    """Persistent Ed25519 identity with file-protected seed and crash-safe sequences.

    The seed is stored as a 0600 file inside a 0700 directory on POSIX. Sequence
    allocation is SQLite-transactional and survives process restart. Key rotation
    preserves the stable peer_id and sequence but increments generation; every
    verifier must update the peer's public-key trust anchor out of band.
    """

    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.data_dir.is_symlink():
            raise TransportIdentityError("Transport identity directory symlink refused.")
        if os.name != "nt":
            os.chmod(self.data_dir, 0o700)
        self._identity_path = self.data_dir / "identity.json"
        self._lock_path = self.data_dir / ".identity.lock"
        self._sequence_path = self.data_dir / "sequences.sqlite3"
        self._thread_lock = threading.RLock()
        self._load_or_create()
        self._initialize_sequence_db()

    def _read_identity(self) -> dict[str, Any]:
        if self._identity_path.is_symlink():
            raise TransportIdentityError("Transport identity file symlink refused.")
        if not self._identity_path.is_file():
            raise TransportIdentityError("Transport identity file is missing.")
        try:
            doc = parse_strict_json(self._identity_path.read_bytes())
        except Exception as exc:
            raise TransportIdentityError(f"Transport identity file is malformed: {exc}") from exc
        expected = {"schema", "peer_id", "generation", "seed_hex"}
        if not isinstance(doc, dict) or set(doc) != expected or doc["schema"] != _SCHEMA:
            raise TransportIdentityError("Transport identity document has wrong schema or keys.")
        peer_id = doc["peer_id"]
        generation = doc["generation"]
        seed_hex = doc["seed_hex"]
        if type(peer_id) is not str or _NODE_RE.fullmatch(peer_id) is None:
            raise TransportIdentityError("Transport identity peer_id is malformed.")
        if type(generation) is not int or generation < 1:
            raise TransportIdentityError("Transport identity generation must be positive.")
        if type(seed_hex) is not str or _HEX64.fullmatch(seed_hex) is None:
            raise TransportIdentityError("Transport identity seed must be 32-byte lowercase hex.")
        return doc

    def _write_identity(self, doc: dict[str, Any]) -> None:
        raw = canonical_bytes(doc) + b"\n"
        tmp = self._identity_path.with_name(
            f".{self._identity_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        fd = os.open(os.fspath(tmp), flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            if os.name != "nt":
                os.chmod(tmp, 0o600)
            os.replace(tmp, self._identity_path)
            if os.name != "nt":
                os.chmod(self._identity_path, 0o600)
            try:
                dir_fd = os.open(os.fspath(self.data_dir), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _load_or_create(self) -> None:
        with self._thread_lock, advisory_file_lock(self._lock_path):
            if self._identity_path.exists() or self._identity_path.is_symlink():
                doc = self._read_identity()
            else:
                seed = os.urandom(32)
                # Stable random peer ID; it contains no filesystem path or user data.
                peer_id = "vl-node-" + os.urandom(16).hex()
                doc = {
                    "schema": _SCHEMA,
                    "peer_id": peer_id,
                    "generation": 1,
                    "seed_hex": seed.hex(),
                }
                self._write_identity(doc)
            self._apply(doc)

    def _apply(self, doc: dict[str, Any]) -> None:
        self.peer_id = str(doc["peer_id"])
        self.generation = int(doc["generation"])
        self._keypair = Ed25519Keypair.from_seed(bytes.fromhex(str(doc["seed_hex"])))

    @property
    def keypair(self) -> Ed25519Keypair:
        return self._keypair

    @property
    def public_key_hex(self) -> str:
        return self._keypair.public_key_hex

    def public_identity(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "peer_id": self.peer_id,
            "public_key_hex": self.public_key_hex,
            "schema": "vl.transport-public-identity.v1",
        }

    def _connect(self) -> sqlite3.Connection:
        if self._sequence_path.is_symlink():
            raise TransportIdentityError("Transport sequence database symlink refused.")
        return sqlite3.connect(self._sequence_path, timeout=30.0, isolation_level=None)

    def _initialize_sequence_db(self) -> None:
        existed = self._sequence_path.exists()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS signer_sequence (peer_id TEXT PRIMARY KEY, last_sequence INTEGER NOT NULL)"
            )
        if not existed and os.name != "nt":
            os.chmod(self._sequence_path, 0o600)

    def next_sequence(self) -> int:
        """Atomically reserve the next sequence for this stable peer identity."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT last_sequence FROM signer_sequence WHERE peer_id = ?", (self.peer_id,)
            ).fetchone()
            sequence = 1 if row is None else int(row[0]) + 1
            conn.execute(
                "INSERT INTO signer_sequence(peer_id,last_sequence) VALUES (?,?) "
                "ON CONFLICT(peer_id) DO UPDATE SET last_sequence=excluded.last_sequence",
                (self.peer_id, sequence),
            )
            conn.execute("COMMIT")
            return sequence
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def rotate_key(self) -> dict[str, Any]:
        """Rotate signing material without resetting identity or monotonic sequence."""
        with self._thread_lock, advisory_file_lock(self._lock_path):
            current = self._read_identity()
            old_public = self.public_key_hex
            updated = {
                "schema": _SCHEMA,
                "peer_id": current["peer_id"],
                "generation": int(current["generation"]) + 1,
                "seed_hex": os.urandom(32).hex(),
            }
            self._write_identity(updated)
            self._apply(updated)
            return {
                "generation": self.generation,
                "old_public_key_hex": old_public,
                "peer_id": self.peer_id,
                "public_key_hex": self.public_key_hex,
                "sequence_continues": True,
            }
