r"""Persistent Local Runtime Daemon (`VL-Daemon`) & Local HTTP JSON API (`vl.daemon`).

Owns one durable local workspace (`--data-dir`) uniting Wedge A and Wedge B:
- `DiskPageSpace` (crash-safe content-addressed 4 KiB M1 pages + persistent HTTP range index)
- `PersistentStructuralMemory` (E0-gated certified Grounds compounding across sessions)
- `EffectLedger` WAL (`Persist(Intent) < Execute(Effect) < Commit(Receipt)`)
- `PersistentCasRegister` (monotonic M4 epoch state)
- `VLRouter` (unified `VL-IR` automatic pocket lifter & Rust/CUDA/WASM router)
- `CognitiveSubstrate` (Ed25519-signed VI Ground claims, sheaf $H^1$ consensus, $2q>N$ quorum)
- Lazy `StreamingTransformerEngine` access for live open-model & MoE inference
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Callable, Mapping, Sequence
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from typing import Any

from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError, EffectLedger, ReceiverHypervisor, advisory_file_lock
from vl.attestation import (
    AttestationReplayStore,
    TransportAttestationError,
    build_remote_hop_receipt,
    build_signed_remote_hop_execution_claim,
)
from vl.attestation_identity import PersistentTransportIdentity
from vl.canonical import CanonicalError, domain_digest, parse_strict_json
from vl.capsule import CapsuleError
from vl.external_bus import (
    ActivePathComputeFabric,
    DEFAULT_ALLOWED_HOSTS,
    ExternalBusError,
    ExternalMemoryBus,
    HttpRangeSpaceMount,
    MemoryMapSpaceMount,
    ProceduralExternalSpaceMount,
    execute_local_path_stage,
)
from vl.ground import NavigationCostVector
from vl.ir import VLRouter, VLRouterError
from vl.net_guard import build_server_ssl_context, pinned_http_request
from vl.perception import inspect_raw_artifact
from vl.store import DiskPageSpace, PersistentCasRegister, PersistentStructuralMemory
from vl.triad import EpistemicAdmissionError, EpistemicStatus
from vl.vi_protocol import CognitiveSubstrate, build_signed_vi_claim

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
MAX_HTTP_BODY_BYTES: int = 16 * 1024 * 1024
_ASCII_UINT_RE = re.compile(r"\A[0-9]+\Z")
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _validate_auth_token(auth_token: str | None) -> str | None:
    if auth_token is None:
        return None
    if (
        type(auth_token) is not str
        or not auth_token
        or auth_token != auth_token.strip()
        or any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in auth_token)
    ):
        raise ValueError(
            "auth_token must be a non-empty printable ASCII string with no leading/trailing whitespace or control characters."
        )
    return auth_token


def _is_loopback_host(host: str) -> bool:
    return isinstance(host, str) and host.strip().lower() in _LOOPBACK_HOSTS


class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def _ensure_workspace_root() -> None:
    ws = str(WORKSPACE_ROOT)
    if ws not in sys.path:
        sys.path.insert(0, ws)


class VLDaemonRuntime:
    """Persistent single-node Virtual Layer runtime uniting Wedge A storage/routing and Wedge B VI protocol."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        cost_ceiling: NavigationCostVector | None = None,
        max_external_local_bytes: int = 262_144,
        allowed_external_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
        tls_ca_file: str | Path | None = None,
        tls_client_certfile: str | Path | None = None,
        tls_client_keyfile: str | Path | None = None,
        trusted_execution_peers: Mapping[str, Mapping[str, Any]] | None = None,
        require_remote_attestations: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = time.time()
        self.allowed_external_hosts: tuple[str, ...] = tuple(
            h.strip().lower() for h in allowed_external_hosts if isinstance(h, str) and h.strip()
        )
        self.tls_ca_file = tls_ca_file
        self.tls_client_certfile = tls_client_certfile
        self.tls_client_keyfile = tls_client_keyfile
        if type(require_remote_attestations) is not bool:
            raise ValueError("require_remote_attestations must be boolean.")
        self.require_remote_attestations = require_remote_attestations
        self.transport_identity = PersistentTransportIdentity(self.data_dir / "transport_identity")
        self.transport_replay_store = AttestationReplayStore(self.data_dir / "transport_attestations.sqlite3")
        self.trusted_execution_peers: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (trusted_execution_peers or {}).items()
        }
        self.transport_tls_cert_sha256: str | None = None

        self.page_space = DiskPageSpace(self.data_dir / "pagespace")
        self.memory = PersistentStructuralMemory(self.data_dir / "memory", page_space=self.page_space)
        self.cas_register = PersistentCasRegister(self.data_dir / "cas_epoch.json")
        self.effect_ledger = EffectLedger(self.data_dir / "effect_wal.jsonl")
        self.hypervisor = ReceiverHypervisor(
            cost_ceiling=(
                cost_ceiling
                if cost_ceiling is not None
                else NavigationCostVector(
                    latency_ms=120_000.0,
                    compute_ops=1e10,
                    bytes_moved=2e9,
                    verification_ops=1e7,
                    probe_count=1e6,
                    fallback_risk=1.0,
                )
            )
        )
        self.external_bus = ExternalMemoryBus(max_local_bytes=max_external_local_bytes)
        self.path_fabric = ActivePathComputeFabric(
            self.external_bus,
            allowed_peer_hosts=self.allowed_external_hosts,
            ca_file=self.tls_ca_file,
            client_certfile=self.tls_client_certfile,
            client_keyfile=self.tls_client_keyfile,
            transport_identity=self.transport_identity,
            trusted_reporters={self.transport_identity.peer_id: self.transport_identity.public_key_hex},
            trusted_peers=self.trusted_execution_peers,
            replay_store=self.transport_replay_store,
            require_remote_attestations=self.require_remote_attestations,
        )
        self.router = VLRouter(
            page_space=self.page_space,
            structural_memory=self.memory,
            hypervisor=self.hypervisor,
            effect_ledger=self.effect_ledger,
            external_bus=self.external_bus,
            path_fabric=self.path_fabric,
        )
        self.vi = CognitiveSubstrate(
            self.data_dir / "vi",
            page_space=self.page_space,
            structural_memory=self.memory,
            cas_register=self.cas_register,
            hypervisor=self.hypervisor,
        )
        self._nav_lock = threading.RLock()
        self._nav_manifest_path = self.data_dir / "raw_navigator_head.json"
        self._nav_lock_path = self.data_dir / ".raw_navigator_head.lock"
        self._raw_navigator: Any | None = None
        self._raw_navigator_digest: str | None = None

    def status(self) -> dict[str, Any]:
        _ensure_workspace_root()
        cuda_info: dict[str, Any] = {"available": False}
        try:
            from adapters.cuda import CUDA_BRIDGE

            cuda_info = CUDA_BRIDGE.device_info
        except (ImportError, OSError, RuntimeError):
            cuda_info = {"available": False}

        wasm_path = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
        return {
            "cas_register": self.cas_register.snapshot(),
            "cuda": cuda_info,
            "data_dir": str(self.data_dir),
            "external_bus": self.external_bus.stats(),
            "native_vl_core_loaded": BRIDGE.is_native_loaded,
            "page_space": self.page_space.stats(),
            "platform": sys.platform,
            "status": "OK",
            "structural_memory": self.memory.stats(),
            "transport_identity": self.transport_identity.public_identity(),
            "transport_tls_cert_sha256": self.transport_tls_cert_sha256,
            "uptime_seconds": round(time.time() - self.started_at, 3),
            "vi_substrate": self.vi.stats(),
            "wasm_built": wasm_path.is_file(),
        }

    def route_task(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return self.router.route(request).to_dict()

    def set_transport_tls_certificate_pin(self, certificate_sha256: str | None) -> None:
        """Bind the local peer identity to the TLS certificate configured by its HTTP server."""
        if certificate_sha256 is not None:
            if type(certificate_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", certificate_sha256) is None:
                raise ValueError("transport TLS certificate pin must be lowercase SHA-256 hex.")
        self.transport_tls_cert_sha256 = certificate_sha256

    def rotate_transport_identity(self) -> dict[str, Any]:
        """Rotate the persisted peer signing key; callers must update remote trust policy out of band."""
        rotated = self.transport_identity.rotate_key()
        self.path_fabric.trusted_reporters[self.transport_identity.peer_id] = self.transport_identity.public_key_hex
        return rotated

    def put_page_b64(self, data_b64: str) -> dict[str, Any]:
        raw = base64.b64decode(data_b64.encode("ascii"), validate=True)
        dg = self.page_space.put_page(raw)
        return {"byte_len": len(raw), "page_digest": dg}

    def get_page_b64(self, page_digest: str) -> dict[str, Any]:
        raw = self.page_space.get_page(page_digest)
        return {
            "byte_len": len(raw),
            "data_b64": base64.b64encode(raw).decode("ascii"),
            "page_digest": page_digest,
        }

    def list_grounds(self) -> dict[str, Any]:
        return {"grounds": self.memory.list_records(), "stats": self.memory.stats()}

    def register_vi_agent(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        ident, kp = self.vi.register_agent(
            str(payload["agent_id"]),
            agent_kind=str(payload.get("agent_kind", "mcp_external")),
            public_key_hex=payload.get("public_key_hex"),
            capabilities=tuple(payload.get("capabilities", [])),
            metadata=payload.get("metadata"),
        )
        return {"agent": ident.to_dict(), "managed_local_key": kp is not None}

    def publish_vi_claim(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        # Accept either a pre-signed `vl.vi-claim.v1` packet OR an unsigned convenience payload for a daemon-managed agent
        if payload.get("schema") == "vl.vi-claim.v1" and payload.get("signature_hex"):
            claim = dict(payload)
        else:
            aid = str(payload["agent_id"])
            kp = self.vi.get_local_keypair(aid)
            if kp is None:
                _, kp = self.vi.register_agent(
                    aid, agent_kind=str(payload.get("agent_kind", "mcp_external"))
                )
            assert kp is not None
            ep_raw = str(payload.get("epistemic_status", EpistemicStatus.OBSERVED.value)).strip().lower()
            ep = EpistemicStatus(ep_raw)
            claim = build_signed_vi_claim(
                agent_id=aid,
                keypair=kp,
                topic=str(payload["topic"]),
                value=payload["value"],
                epistemic_status=ep,
                ground_fingerprint=str(payload.get("ground_fingerprint", "")),
                receipt_digest=str(payload.get("receipt_digest", "")),
                page_refs=tuple(payload.get("page_refs", [])),
                parent_claim_digests=tuple(payload.get("parent_claim_digests", [])),
                claim_id=str(payload.get("claim_id", "")),
            )
        return self.vi.publish_claim(claim)

    def audit_vi_consensus(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.vi.audit_consensus_round(
            str(payload["topic"]),
            claim_digests=payload.get("claim_digests"),
            quarantine_dissenters=bool(payload.get("quarantine_dissenters", True)),
        )

    def list_vi_agents(self) -> dict[str, Any]:
        return {"agents": self.vi.list_agents(), "stats": self.vi.stats()}

    def get_vi_topic_claims(self, topic: str, *, lane: str | None = None) -> dict[str, Any]:
        return {"claims": self.vi.get_topic_claims(topic, lane=lane), "topic": topic}

    def run_vi_inference(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run real open-model or MoE inference backed by this daemon's persistent `DiskPageSpace`."""
        _ensure_workspace_root()
        from adapters.intelligence.inference import run_model_inference_live

        return run_model_inference_live(
            repo_id=str(payload.get("repo_id", "HuggingFaceTB/SmolLM2-135M-Instruct")),
            prompt=str(payload.get("prompt", "The capital of France is")),
            max_new_tokens=int(payload.get("max_new_tokens", 8)),
            max_layers=(None if payload.get("max_layers") is None else int(payload["max_layers"])),
            use_cuda=bool(payload.get("use_cuda", True)),
            adaptive_precision=bool(payload.get("adaptive_precision", True)),
            early_exit=bool(payload.get("early_exit", False)),
            page_space=self.page_space,
            mode=str(payload.get("mode", "dense")),
        )

    def observe_raw(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Observe raw internet/application data at face value (`vl.perception.inspect_raw_artifact`)."""
        if "data_b64" in payload and payload["data_b64"] is not None:
            raw: bytes | str = base64.b64decode(str(payload["data_b64"]).encode("ascii"), validate=True)
        elif "text" in payload and payload["text"] is not None:
            raw = str(payload["text"])
        else:
            raise VLRouterError("observe_raw requires 'text' or 'data_b64'.")
        dim = payload.get("dimension", 64)
        top_k = payload.get("top_k", 5)
        if isinstance(dim, bool) or not isinstance(dim, int) or not (1 <= dim <= 4096):
            raise VLRouterError("observe_raw 'dimension' must be an integer in [1, 4096].")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (0 <= top_k <= 256):
            raise VLRouterError("observe_raw 'top_k' must be an integer in [0, 256].")
        return inspect_raw_artifact(
            raw,
            source=str(payload.get("source", "daemon-raw")),
            modality=str(payload.get("modality", "auto")),
            dimension=dim,
            top_k=top_k,
        )

    def inspect_model(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Classify any HuggingFace model (or inline config) along the 5 orthogonal axes & 8 GB VRAM budget."""
        _ensure_workspace_root()
        from adapters.intelligence.inference import ShardedSafetensorsRangeMemory
        from adapters.intelligence.weight_store import inspect_model_architecture

        raw_vram_gb = payload.get("vram_gb", 6.8)
        if isinstance(raw_vram_gb, bool) or not isinstance(raw_vram_gb, (int, float)):
            raise VLRouterError("inspect_model 'vram_gb' must be a positive finite number.")
        vram_gb = float(raw_vram_gb)
        if not math.isfinite(vram_gb) or vram_gb <= 0.0:
            raise VLRouterError("inspect_model 'vram_gb' must be a positive finite number.")
        vram_cap = max(1, int(vram_gb * (1024**3)))
        if isinstance(payload.get("config"), Mapping):
            t_names = payload.get("tensor_names")
            if t_names is not None and (
                isinstance(t_names, (str, bytes))
                or not isinstance(t_names, list)
                or any(not isinstance(t, str) for t in t_names)
            ):
                raise VLRouterError("inspect_model 'tensor_names' must be a list of strings.")
            arch = inspect_model_architecture(
                payload["config"],
                tensor_names=t_names,
                total_model_bytes=payload.get("total_model_bytes"),
                vram_cap_bytes=vram_cap,
            )
            return {"architecture": arch, "mode": "inline_config", "status": "PASS"}
        repo_id = str(payload.get("repo_id", "")).strip()
        if not repo_id:
            raise VLRouterError("inspect_model requires 'repo_id' or inline 'config'.")
        fast_mode = bool(payload.get("fast", False))
        mem = ShardedSafetensorsRangeMemory(
            repo_id,
            page_space=self.page_space,
            revision=str(payload.get("revision", "main")),
            load_index=not fast_mode,
        )
        try:
            arch = inspect_model_architecture(
                mem.config,
                tensor_names=None if fast_mode else list(mem.weight_map.keys()),
                total_model_bytes=mem.total_model_bytes,
                vram_cap_bytes=vram_cap,
            )
            return {
                "architecture": arch,
                "mode": "remote_config_fast_probe" if fast_mode else "remote_header_probe",
                "range_memory_stats": mem.stats(),
                "repo_id": repo_id,
                "status": "PASS",
            }
        finally:
            mem.close()

    def synthesize_procedural(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Synthesize a zero-download `ProceduralModelGenome`, verify with `audit.py`, and optionally execute it."""
        _ensure_workspace_root()
        from adapters.intelligence.inference import StreamingTransformerEngine
        from adapters.intelligence.weight_store import synthesize_procedural_model_genome

        def _req_int(key: str, default: int, lo: int, hi: int) -> int:
            val = payload.get(key, default)
            if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
                raise VLRouterError(f"synthesize_procedural {key!r} must be an integer in [{lo}, {hi}].")
            return val

        model_id = str(payload.get("model_id", "vl-procedural/hybrid")).strip()
        if not model_id:
            raise VLRouterError("synthesize_procedural requires non-empty 'model_id'.")
        n_layers = _req_int("n_layers", 3, 1, 16)
        hidden_size = _req_int("hidden_size", 32, 4, 512)
        n_heads = _req_int("n_heads", 4, 1, 32)
        n_kv_heads = _req_int("n_kv_heads", min(2, n_heads), 1, n_heads)
        intermediate_size = _req_int("intermediate_size", hidden_size * 2, 4, 2048)
        vocab_size = _req_int("vocab_size", 64, 8, 4096)
        rank = _req_int("rank", 4, 1, 64)
        orbit_len = _req_int("orbit_len", 4, 0, 32)
        sparse_nnz = _req_int("sparse_nnz", 8, 0, 256)
        use_mhc = bool(payload.get("use_mhc", False))
        layer_types = payload.get("layer_types")
        if layer_types is not None:
            if (
                isinstance(layer_types, (str, bytes))
                or not isinstance(layer_types, list)
                or any(not isinstance(lt, str) for lt in layer_types)
            ):
                raise VLRouterError("synthesize_procedural 'layer_types' must be a list of strings.")

        genome = synthesize_procedural_model_genome(
            model_id,
            seed=str(payload.get("seed", "vl-procedural-2026")),
            n_layers=n_layers,
            hidden_size=hidden_size,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            intermediate_size=intermediate_size,
            vocab_size=vocab_size,
            layer_types=layer_types,
            use_mhc=use_mhc,
            rank=rank,
            orbit_len=orbit_len,
            sparse_nnz=sparse_nnz,
        )
        cert = genome.to_certificate()
        audit_res = self.audit_bundle(cert)

        gen_out: dict[str, Any] | None = None
        prompt = payload.get("prompt")
        if prompt is not None:
            max_new = _req_int("max_new_tokens", 4, 1, 16)
            prov = genome.to_provider()
            with StreamingTransformerEngine(prov, use_cuda=False) as eng:
                gen_out = eng.generate_dense(str(prompt), max_new_tokens=max_new, adaptive_precision=False)
                gen_out["structural_eval_calls"] = prov.structural_eval_calls

        return {
            "audit": audit_res,
            "certificate": cert,
            "compression_ratio": round(genome.compression_ratio, 4),
            "generation": gen_out,
            "genome_digest": genome.genome_digest,
            "model_id": genome.model_id,
            "status": "PASS",
        }

    def navigate_raw(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run receiver-governed `AutopoieticRawNavigator` step or multi-step raw workflow via `EffectLedger` WAL."""
        _ensure_workspace_root()
        from adapters.intelligence.lifting_and_distill import (
            AutopoieticRawNavigator,
            MultiModelTraceHarvester,
            RawFormatVLNavigator,
        )

        intention_tag = str(payload.get("intention_tag", "")).strip()
        if not intention_tag:
            raise VLRouterError("navigate_raw requires non-empty 'intention_tag'.")
        raw_hosts = payload.get("approved_hosts", ["127.0.0.1", "localhost"])
        if (
            isinstance(raw_hosts, (str, bytes))
            or not isinstance(raw_hosts, list)
            or any(not isinstance(h, str) or not h.strip() for h in raw_hosts)
        ):
            raise VLRouterError("navigate_raw 'approved_hosts' must be a list of non-empty hostnames.")
        approved_hosts = frozenset(h.strip().lower() for h in raw_hosts)

        min_conf_raw = payload.get("min_confidence", 0.55)
        if (
            isinstance(min_conf_raw, bool)
            or not isinstance(min_conf_raw, (int, float))
            or not math.isfinite(float(min_conf_raw))
            or not (0.0 <= float(min_conf_raw) <= 1.0)
        ):
            raise VLRouterError("navigate_raw 'min_confidence' must be a finite number in [0.0, 1.0].")
        min_conf = float(min_conf_raw)

        with self._nav_lock, advisory_file_lock(self._nav_lock_path):
            if self._raw_navigator is None:
                if self._nav_manifest_path.is_file():
                    raw_m = self._nav_manifest_path.read_bytes()
                    manifest = parse_strict_json(raw_m)
                    self._raw_navigator = RawFormatVLNavigator.load_from_page_space(self.page_space, manifest)
                    self._raw_navigator_digest = str(manifest["state_digest"])
                else:
                    self._raw_navigator = RawFormatVLNavigator(
                        obs_dim=32, intent_dim=12, hidden_dim=48, pointer_dim=24, seed=73
                    )
            nav = self._raw_navigator

            def _persist_nav() -> str:
                manifest = nav.save_to_page_space(self.page_space)
                raw_out = (json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
                tmp_p = self._nav_manifest_path.with_suffix(".json.tmp")
                with tmp_p.open("wb") as fh:
                    fh.write(raw_out)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_p, self._nav_manifest_path)
                self._raw_navigator_digest = str(manifest["state_digest"])
                return self._raw_navigator_digest

            # Optional supervised trace batch to train/adapt the persistent daemon navigator
            train_traces = payload.get("train_traces")
            train_summary: dict[str, Any] | None = None
            steps_before = int(nav.training_steps)
            if train_traces is not None:
                if not isinstance(train_traces, list) or not train_traces:
                    raise VLRouterError("navigate_raw 'train_traces' must be a non-empty list.")
                harvester = MultiModelTraceHarvester()
                for idx, item in enumerate(train_traces):
                    if not isinstance(item, Mapping):
                        raise VLRouterError(f"train_traces[{idx}] must be an object.")
                    if "data_b64" in item and item["data_b64"] is not None:
                        t_raw: bytes | str = base64.b64decode(str(item["data_b64"]).encode("ascii"), validate=True)
                    elif "text" in item and item["text"] is not None:
                        t_raw = str(item["text"])
                    else:
                        raise VLRouterError(f"train_traces[{idx}] requires 'text' or 'data_b64'.")
                    t_act = str(item.get("action", ""))
                    t_uid = item.get("target_unit_id")
                    t_intent = str(item.get("intention_tag", intention_tag))
                    harvester.harvest_round(
                        trace_id=f"daemon-tr-{idx}",
                        raw_payload=t_raw,
                        intention_tag=t_intent,
                        teacher_responses={"daemon_verified": {"action": t_act, "target_unit_id": t_uid}},
                        source=str(item.get("source", "daemon-train")),
                        modality=str(item.get("modality", "auto")),
                    )
                epochs_raw = payload.get("epochs", 40)
                if isinstance(epochs_raw, bool) or not isinstance(epochs_raw, int) or not (1 <= epochs_raw <= 200):
                    raise VLRouterError("navigate_raw 'epochs' must be an integer in [1, 200].")
                train_summary = nav.train_on_harvested_traces(harvester, epochs=epochs_raw, lr=0.02, lambda_cka=0.0)
                _persist_nav()

            auto = AutopoieticRawNavigator(
                nav,
                hypervisor=self.hypervisor,
                effect_ledger=self.effect_ledger,
                approved_hosts=approved_hosts,
                min_confidence=min_conf,
                page_space=self.page_space,
            )

            if payload.get("url"):
                max_steps_raw = payload.get("max_steps", 4)
                if isinstance(max_steps_raw, bool) or not isinstance(max_steps_raw, int) or not (1 <= max_steps_raw <= 12):
                    raise VLRouterError("navigate_raw 'max_steps' must be an integer in [1, 12].")
                wf = auto.navigate_workflow(
                    str(payload["url"]),
                    intention_tag=intention_tag,
                    max_steps=max_steps_raw,
                    online_adapt=bool(payload.get("online_adapt", False)),
                )
                if int(nav.training_steps) != steps_before:
                    _persist_nav()
                return {
                    **wf,
                    "navigator_state_digest": self._raw_navigator_digest,
                    "status": "PASS",
                    "train_summary": train_summary,
                }

            if "data_b64" in payload and payload["data_b64"] is not None:
                raw_in: bytes | str = base64.b64decode(str(payload["data_b64"]).encode("ascii"), validate=True)
            elif "text" in payload and payload["text"] is not None:
                raw_in = str(payload["text"])
            else:
                raise VLRouterError("navigate_raw requires 'url', 'text', or 'data_b64'.")

            step_res = auto.step_raw(
                raw_in,
                intention_tag=intention_tag,
                base_url=str(payload["base_url"]) if payload.get("base_url") else None,
                source=str(payload.get("source", "daemon-raw")),
                modality=str(payload.get("modality", "auto")),
                execute_network=bool(payload.get("execute_network", False)),
                online_adapt=bool(payload.get("online_adapt", False)),
            )
            step_res.pop("next_payload_bytes", None)
            if int(nav.training_steps) != steps_before:
                _persist_nav()
            return {
                **step_res,
                "navigator_state_digest": self._raw_navigator_digest,
                "status": "PASS",
                "train_summary": train_summary,
            }

    def audit_bundle(self, bundle: Mapping[str, Any]) -> dict[str, Any]:
        """Invoke the zero-import standalone auditor `verifiers/audit.py` on any supported bundle."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
            tf.write(json.dumps(bundle, allow_nan=False))
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(tmp_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                raise AuthorityRefusedError(f"Standalone audit.py failed: {(proc.stderr or proc.stdout).strip()}")
            return json.loads(proc.stdout)
        finally:
            tmp_path.unlink(missing_ok=True)

    # --- Stage 9: Universal External Memory Bus, Active Path Compute, Capsules, & Streaming Vision ---

    def list_external_spaces(self) -> dict[str, Any]:
        return {"spaces": self.external_bus.list_spaces(), "stats": self.external_bus.stats()}

    def read_external_window(self, space_id: str, offset: int, length: int) -> dict[str, Any]:
        raw, rcpt = self.external_bus.read_window(space_id, offset, length)
        return {
            "data_b64": base64.b64encode(raw).decode("ascii"),
            "receipt": rcpt.to_dict(),
            "sha256": rcpt.sha256,
        }

    def mount_external_space(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        kind = str(payload.get("kind", "")).strip().lower()
        space_id = payload.get("space_id")
        if type(space_id) is not str or not space_id.strip():
            raise VLRouterError("mount_external_space requires a non-empty string 'space_id'.")

        def _req_i(val: Any, label: str) -> int:
            if isinstance(val, bool) or not isinstance(val, int):
                raise VLRouterError(f"mount_external_space {label!r} must be an integer (not bool).")
            return val

        if kind == "procedural":
            tile_b64 = payload.get("tile_b64")
            tile = base64.b64decode(str(tile_b64).encode("ascii"), validate=True) if tile_b64 else None
            mount = ProceduralExternalSpaceMount(
                space_id=space_id,
                total_bytes=_req_i(payload["total_bytes"], "total_bytes"),
                tile=tile,
                stride_header=bool(payload.get("stride_header", False)),
                stride_step=_req_i(payload.get("stride_step", 37), "stride_step"),
                block_size=_req_i(payload.get("block_size", 512), "block_size"),
            )
        elif kind == "http":
            server_allow = set(self.allowed_external_hosts)
            raw_allow = payload.get("allowed_hosts")
            if raw_allow is not None:
                if (
                    isinstance(raw_allow, (str, bytes))
                    or not isinstance(raw_allow, list)
                    or any(type(h) is not str or not h.strip() for h in raw_allow)
                ):
                    raise VLRouterError("mount_external_space 'allowed_hosts' must be a list of non-empty hostnames.")
                req_hosts = tuple(h.strip().lower() for h in raw_allow)
                unauthorized = [h for h in req_hosts if h not in server_allow]
                if unauthorized:
                    raise AuthorityRefusedError(
                        f"Refused caller attempt to widen daemon allowed_external_hosts with {unauthorized!r} "
                        f"(daemon allows only {sorted(server_allow)})."
                    )
                effective_allow: tuple[str, ...] = req_hosts
            else:
                effective_allow = self.allowed_external_hosts
            raw_tb = payload.get("total_bytes")
            mount = HttpRangeSpaceMount(
                space_id=space_id,
                url=str(payload["url"]),
                allowed_hosts=effective_allow,
                total_bytes=(None if raw_tb is None else _req_i(raw_tb, "total_bytes")),
                ca_file=self.tls_ca_file,
                client_certfile=self.tls_client_certfile,
                client_keyfile=self.tls_client_keyfile,
            )
        elif kind == "bytes":
            raw_b64 = payload.get("data_b64")
            if type(raw_b64) is not str:
                raise VLRouterError("mount_external_space kind='bytes' requires string 'data_b64'.")
            raw = base64.b64decode(raw_b64.encode("ascii"), validate=True)
            mount = MemoryMapSpaceMount.from_buffer(space_id, raw)
        else:
            raise VLRouterError(f"Unsupported HTTP external mount kind {kind!r} (use procedural, http, or bytes).")
        return self.external_bus.mount(mount, replace=bool(payload.get("replace", True)))

    def execute_path_compute(
        self,
        payload: Mapping[str, Any],
        *,
        transport_is_tls: bool = False,
    ) -> dict[str, Any]:
        if "hops" in payload:
            if "attestation_challenge" in payload:
                raise AuthorityRefusedError("A remote-hop attestation challenge cannot wrap a nested path pipeline.")
            raw_hops = payload["hops"]
            if not isinstance(raw_hops, list):
                raise VLRouterError("execute_path_compute 'hops' must be a list.")
            for idx, h in enumerate(raw_hops):
                if isinstance(h, Mapping) and "ca_file" in h and h["ca_file"] is not None:
                    raise AuthorityRefusedError(
                        f"Caller-supplied hops[{idx}].ca_file is forbidden over HTTP; configure daemon tls_ca_file instead."
                    )
            return self.path_fabric.execute_pipeline(
                list(raw_hops),
                pipeline_id=str(payload.get("pipeline_id", "daemon.path")),
                initial_input=payload.get("initial_input"),
            )
        if "stage" in payload:
            challenge: Mapping[str, Any] | None = None
            if "attestation_challenge" in payload:
                challenge_raw = payload["attestation_challenge"]
                expected_challenge_keys = {
                    "schema", "request_id", "nonce", "hop_index", "hop_id", "stage_id",
                    "stage_digest", "input_digest", "parent_capsule_digest", "result_capsule_digest",
                }
                if not isinstance(challenge_raw, Mapping) or set(challenge_raw.keys()) != expected_challenge_keys:
                    raise AuthorityRefusedError("Malformed remote path execution challenge.")
                challenge = challenge_raw
                if transport_is_tls is not True:
                    raise AuthorityRefusedError("Remote execution claims are issued only over an observed HTTPS server session.")
                if self.transport_tls_cert_sha256 is None:
                    raise AuthorityRefusedError("Daemon has no configured TLS certificate pin for remote execution claims.")
                if challenge["schema"] != "vl.remote-path-execution-challenge.v1":
                    raise AuthorityRefusedError("Unsupported remote execution challenge schema.")
                stage = payload["stage"]
                if not isinstance(stage, Mapping):
                    raise VLRouterError("execute_path_compute 'stage' must be an object.")
                incoming = payload.get("incoming_payload")
                if incoming is not None and not isinstance(incoming, Mapping):
                    raise VLRouterError("execute_path_compute 'incoming_payload' must be an object or null.")
                hop_id = str(payload.get("hop_id", "daemon.hop"))
                stage_id = str(stage.get("stage_id", stage.get("op", ""))).strip()
                stage_digest = domain_digest("vl.path-stage.v1", dict(stage))
                input_digest = domain_digest(
                    "vl.path-payload.v1", dict(incoming) if incoming is not None else {}
                )
                expected = {
                    "hop_id": hop_id,
                    "stage_id": stage_id,
                    "stage_digest": stage_digest,
                    "input_digest": input_digest,
                }
                for field, expected_value in expected.items():
                    if challenge[field] != expected_value:
                        raise AuthorityRefusedError(f"Remote execution challenge {field} mismatch.")
                if type(challenge["hop_index"]) is not int or challenge["hop_index"] < 0:
                    raise AuthorityRefusedError("Remote execution challenge hop_index must be non-negative.")
                if type(challenge["request_id"]) is not str or not challenge["request_id"].strip():
                    raise AuthorityRefusedError("Remote execution challenge request_id is malformed.")
                if type(challenge["nonce"]) is not str or re.fullmatch(r"[0-9a-f]{64}", challenge["nonce"]) is None:
                    raise AuthorityRefusedError("Remote execution challenge nonce is malformed.")
                for field in ("parent_capsule_digest", "result_capsule_digest"):
                    val = challenge[field]
                    if val is not None and (
                        type(val) is not str or re.fullmatch(r"[0-9a-f]{64}", val) is None
                    ):
                        raise AuthorityRefusedError(f"Remote execution challenge {field} is malformed.")
                self.transport_replay_store.consume_peer_challenge(
                    nonce=str(challenge["nonce"]),
                    request_id=str(challenge["request_id"]),
                    peer_id=self.transport_identity.peer_id,
                )

            res = execute_local_path_stage(
                payload["stage"],
                external_bus=self.external_bus,
                incoming_payload=payload.get("incoming_payload"),
                hop_id=str(payload.get("hop_id", "daemon.hop")),
            )
            res["output_digest"] = domain_digest("vl.path-payload.v1", res["output"])
            if challenge is not None:
                stage = payload["stage"]
                stage_id = str(challenge["stage_id"])
                input_digest = str(challenge["input_digest"])
                output_digest = str(res["output_digest"])
                hop_receipt = build_remote_hop_receipt(
                    request_id=str(challenge["request_id"]),
                    nonce=str(challenge["nonce"]),
                    hop_index=int(challenge["hop_index"]),
                    hop_id=str(challenge["hop_id"]),
                    stage_id=stage_id,
                    stage_digest=str(challenge["stage_digest"]),
                    input_digest=input_digest,
                    output_digest=output_digest,
                    op=str(res["op"]),
                    role=str(res["role"]),
                    delta_ttl=res.get("delta_ttl"),
                    external_bytes_scanned=int(res["external_bytes_scanned"]),
                    emitted_bytes=int(res["emitted_bytes"]),
                )
                claim = build_signed_remote_hop_execution_claim(
                    peer_id=self.transport_identity.peer_id,
                    keypair=self.transport_identity.keypair,
                    request_id=str(challenge["request_id"]),
                    nonce=str(challenge["nonce"]),
                    hop_index=int(challenge["hop_index"]),
                    hop_id=str(challenge["hop_id"]),
                    stage_id=stage_id,
                    input_digest=input_digest,
                    output_digest=output_digest,
                    parent_capsule_digest=challenge["parent_capsule_digest"],
                    result_capsule_digest=challenge["result_capsule_digest"],
                    path_receipt_digest=hop_receipt["receipt_digest"],
                    tls_server_cert_sha256=self.transport_tls_cert_sha256,
                    sequence=self.transport_identity.next_sequence(),
                    hop_receipt=hop_receipt,
                )
                res["hop_receipt"] = hop_receipt
                res["execution_claim"] = claim
            return res
        raise VLRouterError("execute_path_compute requires 'hops' or 'stage'.")

    def navigate_capsule(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.router.route({"kind": "capsule_navigate", "payload": dict(payload)}).to_dict()

    def scan_stream(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.router.route({"kind": "stream_vision", "payload": dict(payload)}).to_dict()


# ============================================================================
# Local Threaded HTTP JSON Server & Client
# ============================================================================

class VLDaemonHTTPServer:
    """Threaded local HTTP/HTTPS JSON server exposing `VLDaemonRuntime` (loopback-only unless `auth_token` is set)."""

    def __init__(
        self,
        runtime: VLDaemonRuntime,
        *,
        host: str = "127.0.0.1",
        port: int = 7331,
        auth_token: str | None = None,
        ssl_certfile: str | Path | None = None,
        ssl_keyfile: str | Path | None = None,
        ssl_cafile: str | Path | None = None,
        require_client_cert: bool = False,
        ssl_context: ssl.SSLContext | None = None,
        attestation_tls_cert_sha256: str | None = None,
    ) -> None:
        if type(host) is not str:
            raise ValueError("host must be a string.")
        self.runtime = runtime
        self.host = host.strip()
        self.port = port
        self.auth_token: str | None = _validate_auth_token(auth_token)
        self._ssl_context: ssl.SSLContext | None
        if ssl_context is not None:
            self._ssl_context = ssl_context
        elif ssl_certfile is not None:
            self._ssl_context = build_server_ssl_context(
                ssl_certfile,
                ssl_keyfile,
                cafile=ssl_cafile,
                require_client_cert=require_client_cert,
            )
        else:
            if ssl_keyfile is not None or require_client_cert:
                raise ValueError("ssl_keyfile / require_client_cert requires ssl_certfile or ssl_context.")
            self._ssl_context = None

        if self._ssl_context is None:
            if attestation_tls_cert_sha256 is not None:
                raise ValueError("attestation_tls_cert_sha256 requires HTTPS server TLS.")
            effective_tls_pin = None
        elif ssl_context is not None:
            if attestation_tls_cert_sha256 is not None and re.fullmatch(
                r"[0-9a-f]{64}", attestation_tls_cert_sha256
            ) is None:
                raise ValueError("attestation_tls_cert_sha256 must be lowercase SHA-256 hex.")
            # A caller-supplied SSLContext may use an opaque certificate source; require its pin out of band.
            effective_tls_pin = attestation_tls_cert_sha256
        else:
            pem_text = Path(ssl_certfile).read_text(encoding="ascii")
            der_cert = ssl.PEM_cert_to_DER_cert(pem_text)
            calculated_pin = hashlib.sha256(der_cert).hexdigest()
            if attestation_tls_cert_sha256 is not None and attestation_tls_cert_sha256 != calculated_pin:
                raise AuthorityRefusedError("Configured attestation TLS pin does not match ssl_certfile.")
            effective_tls_pin = calculated_pin
        self.runtime.set_transport_tls_certificate_pin(effective_tls_pin)
        self._validate_bind_policy()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _validate_bind_policy(self) -> None:
        token = _validate_auth_token(self.auth_token)
        if not _is_loopback_host(self.host) and token is None:
            raise AuthorityRefusedError(
                f"Refusing to bind VLDaemonHTTPServer on non-loopback host {self.host!r} without auth_token. "
                "Configure auth_token (--auth-token / VL_DAEMON_TOKEN) or bind to a loopback host "
                "(127.0.0.1, localhost, ::1)."
            )

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        rt = self.runtime
        expected_token = self.auth_token

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep stdout/stderr clean during daemon & MCP operation

            def _send_json(
                self,
                status_code: int,
                payload: Mapping[str, Any],
                *,
                extra_headers: Mapping[str, str] | None = None,
            ) -> None:
                raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                if extra_headers is not None:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(raw)))
                if status_code == 401:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
                if status_code == 401:
                    # RFC 9112 §9.6 graceful tear-down: half-close write side and discard
                    # small unread POST bytes so Windows Winsock delivers 401 without TCP RST.
                    self.close_connection = True
                    try:
                        self.connection.shutdown(socket.SHUT_WR)
                        if self.command in ("POST", "PUT", "PATCH"):
                            self.connection.settimeout(0.05)
                            self.connection.recv(4096)
                    except OSError:
                        pass

            def _check_auth(self) -> bool:
                if expected_token is None:
                    return True
                auth_hdrs = self.headers.get_all("Authorization")
                if not auth_hdrs or len(auth_hdrs) != 1:
                    self._send_json(
                        401,
                        {"error": "Missing or duplicate Authorization: Bearer token."},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return False
                auth_hdr = auth_hdrs[0]
                if not isinstance(auth_hdr, str) or not auth_hdr.startswith("Bearer "):
                    self._send_json(
                        401,
                        {"error": "Missing or malformed Authorization: Bearer token."},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return False
                supplied = auth_hdr[len("Bearer "):]
                if not hmac.compare_digest(supplied.encode(), expected_token.encode()):
                    self._send_json(
                        401,
                        {"error": "Invalid Authorization: Bearer token."},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return False
                return True

            def _read_json_body(self) -> dict[str, Any]:
                if self.headers.get("Transfer-Encoding"):
                    raise VLRouterError("Transfer-Encoding is not supported; supply exact Content-Length.")
                cl_raw = self.headers.get("Content-Length")
                if cl_raw is None:
                    cl = 0
                else:
                    cl_str = cl_raw.strip()
                    if _ASCII_UINT_RE.fullmatch(cl_str) is None:
                        raise VLRouterError(f"Malformed Content-Length header {cl_raw!r}.")
                    cl = int(cl_str, 10)
                if cl > MAX_HTTP_BODY_BYTES:
                    raise VLRouterError(f"Request body {cl} bytes exceeds limit {MAX_HTTP_BODY_BYTES}.")
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                if cl > 0 and len(raw) != cl:
                    raise VLRouterError(f"Truncated request body: expected {cl} bytes, got {len(raw)}.")
                doc = parse_strict_json(raw)
                if not isinstance(doc, dict):
                    raise VLRouterError("HTTP JSON request body must be an object.")
                return doc

            def do_GET(self) -> None:  # noqa: N802
                try:
                    if not self._check_auth():
                        return
                    path = self.path.split("?", 1)[0]
                    if path in ("/health", "/status", "/v1/status"):
                        self._send_json(200, rt.status())
                    elif path == "/v1/memory/grounds":
                        self._send_json(200, rt.list_grounds())
                    elif path == "/v1/vi/agents":
                        self._send_json(200, rt.list_vi_agents())
                    elif path.startswith("/v1/pages/"):
                        dg = path[len("/v1/pages/"):]
                        self._send_json(200, rt.get_page_b64(dg))
                    elif path.startswith("/v1/vi/claims/"):
                        topic = urllib.parse.unquote(path[len("/v1/vi/claims/"):])
                        self._send_json(200, rt.get_vi_topic_claims(topic))
                    elif path == "/v1/ext/spaces":
                        self._send_json(200, rt.list_external_spaces())
                    elif path == "/v1/ext/window":
                        qs = urllib.parse.parse_qs(
                            self.path.split("?", 1)[1] if "?" in self.path else ""
                        )
                        sid = str((qs.get("space_id") or [""])[0])
                        off = int((qs.get("offset") or ["0"])[0])
                        ln = int((qs.get("length") or ["0"])[0])
                        self._send_json(200, rt.read_external_window(sid, off, ln))
                    else:
                        self._send_json(404, {"error": f"Unknown GET route {path!r}"})
                except (AuthorityRefusedError, EpistemicAdmissionError) as exc:
                    self._send_json(403, {"error": str(exc)})
                except (VLRouterError, CanonicalError, CapsuleError, ExternalBusError, ValueError, KeyError) as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001  # pragma: no cover
                    self._send_json(500, {"error": str(exc)})

            def do_POST(self) -> None:  # noqa: N802
                try:
                    if not self._check_auth():
                        return
                    path = self.path.split("?", 1)[0]
                    body = self._read_json_body()
                    if path == "/v1/route":
                        self._send_json(200, rt.route_task(body))
                    elif path == "/v1/pages":
                        self._send_json(200, rt.put_page_b64(str(body["data_b64"])))
                    elif path == "/v1/vi/register":
                        self._send_json(200, rt.register_vi_agent(body))
                    elif path == "/v1/vi/publish":
                        self._send_json(200, rt.publish_vi_claim(body))
                    elif path == "/v1/vi/consensus":
                        self._send_json(200, rt.audit_vi_consensus(body))
                    elif path == "/v1/vi/infer":
                        self._send_json(200, rt.run_vi_inference(body))
                    elif path == "/v1/observe":
                        self._send_json(200, rt.observe_raw(body))
                    elif path == "/v1/inspect-model":
                        self._send_json(200, rt.inspect_model(body))
                    elif path == "/v1/procedural/synthesize":
                        self._send_json(200, rt.synthesize_procedural(body))
                    elif path == "/v1/navigate/raw":
                        self._send_json(200, rt.navigate_raw(body))
                    elif path == "/v1/ext/mount":
                        self._send_json(200, rt.mount_external_space(body))
                    elif path == "/v1/path/execute":
                        self._send_json(
                            200,
                            rt.execute_path_compute(
                                body,
                                transport_is_tls=isinstance(self.connection, ssl.SSLSocket),
                            ),
                        )
                    elif path == "/v1/capsule/navigate":
                        self._send_json(200, rt.navigate_capsule(body))
                    elif path == "/v1/stream/scan":
                        self._send_json(200, rt.scan_stream(body))
                    elif path == "/v1/audit":
                        self._send_json(200, rt.audit_bundle(body))
                    else:
                        self._send_json(404, {"error": f"Unknown POST route {path!r}"})
                except (AuthorityRefusedError, EpistemicAdmissionError) as exc:
                    self._send_json(403, {"error": str(exc)})
                except (VLRouterError, CanonicalError, CapsuleError, ExternalBusError, ValueError, KeyError) as exc:
                    self._send_json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001  # pragma: no cover
                    self._send_json(500, {"error": str(exc)})

        return _Handler

    @property
    def bound_port(self) -> int:
        if self._httpd is None:
            return self.port
        return int(self._httpd.server_address[1])

    @property
    def tls_enabled(self) -> bool:
        return self._ssl_context is not None

    @property
    def base_url(self) -> str:
        scheme = "https" if self._ssl_context is not None else "http"
        host_fmt = f"[{self.host}]" if ":" in self.host else self.host
        return f"{scheme}://{host_fmt}:{self.bound_port}"

    def bind(self) -> str:
        self._validate_bind_policy()
        if self._httpd is None:
            base_cls = _IPv6ThreadingHTTPServer if ":" in self.host else ThreadingHTTPServer
            ssl_ctx = self._ssl_context

            class _QuietTLSServer(base_cls):  # type: ignore[valid-type,misc]
                def process_request_thread(self, request: Any, client_address: Any) -> None:
                    if ssl_ctx is not None:
                        sock_to_close: Any = request
                        try:
                            tls_sock = ssl_ctx.wrap_socket(
                                request, server_side=True, do_handshake_on_connect=False
                            )
                            sock_to_close = tls_sock
                            tls_sock.do_handshake()
                            request = tls_sock
                        except (ssl.SSLError, OSError):
                            try:
                                sock_to_close.shutdown(socket.SHUT_WR)
                                sock_to_close.settimeout(0.05)
                                drained = 0
                                while drained < 16384:
                                    chunk = socket.socket.recv(sock_to_close, 4096)
                                    if not chunk:
                                        break
                                    drained += len(chunk)
                            except OSError:
                                pass
                            self.shutdown_request(sock_to_close)
                            return
                    super().process_request_thread(request, client_address)

                def handle_error(self, request: Any, client_address: Any) -> None:
                    exc = sys.exc_info()[1]
                    if isinstance(exc, (ssl.SSLError, ConnectionResetError, BrokenPipeError)):
                        return
                    super().handle_error(request, client_address)

            self._httpd = _QuietTLSServer((self.host, self.port), self._build_handler())
        return self.base_url

    def start_background(self) -> str:
        if self._thread is not None and self._thread.is_alive():
            return self.base_url
        self.bind()
        assert self._httpd is not None
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def serve_forever(self) -> None:
        self.bind()
        httpd = self._httpd
        assert httpd is not None
        try:
            httpd.serve_forever()
        finally:
            httpd.server_close()
            if self._httpd is httpd:
                self._httpd = None

    def stop(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            if self._thread is not None and self._thread.is_alive():
                httpd.shutdown()
            httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


class VLDaemonClient:
    """Zero-dependency IP-pinned HTTP/HTTPS client for talking to a running `VL-Daemon`."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 60.0,
        auth_token: str | None = None,
        ca_file: str | Path | None = None,
        ssl_context: ssl.SSLContext | None = None,
        client_certfile: str | Path | None = None,
        client_keyfile: str | Path | None = None,
        allowed_hosts: Sequence[str] | None = None,
        resolver: Callable[..., list[Any]] | None = None,
        allow_private_dns_ips: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.auth_token: str | None = _validate_auth_token(auth_token)
        self.ca_file = ca_file
        self.ssl_context = ssl_context
        self.client_certfile = client_certfile
        self.client_keyfile = client_keyfile
        self.resolver = resolver
        self.allow_private_dns_ips = bool(allow_private_dns_ips)
        if allowed_hosts is not None:
            self._allowed_hosts = tuple(allowed_hosts)
        else:
            parsed = urllib.parse.urlparse(self.base_url)
            host = (parsed.hostname or "").strip().lower().strip("[]")
            self._allowed_hosts = (host,) if host else DEFAULT_ALLOWED_HOSTS

    def _req(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode()
        headers = {"User-Agent": "VLDaemonClient/0.2"}
        if self.auth_token is not None:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        try:
            resp = pinned_http_request(
                f"{self.base_url}{path}",
                method=method,
                headers=headers,
                body=data,
                allowed_hosts=self._allowed_hosts,
                timeout_seconds=self.timeout_seconds,
                refuse_redirects=True,
                ca_file=self.ca_file,
                ssl_context=self.ssl_context,
                client_certfile=self.client_certfile,
                client_keyfile=self.client_keyfile,
                resolver=self.resolver,
                allow_private_dns_ips=self.allow_private_dns_ips,
            )
        except AuthorityRefusedError:
            raise
        except ssl.SSLError as exc:
            raise AuthorityRefusedError(f"TLS verification failed for {self.base_url}: {exc}") from exc
        except (http.client.HTTPException, OSError) as exc:
            raise VLRouterError(f"Daemon transport error for {self.base_url}{path}: {exc}") from exc

        if 200 <= resp.status < 300:
            return json.loads(resp.body.decode("utf-8"))
        raw_err = resp.body.decode("utf-8", errors="replace")
        try:
            parsed_err = json.loads(raw_err)
            msg = parsed_err.get("error", raw_err) if isinstance(parsed_err, dict) else raw_err
        except (json.JSONDecodeError, TypeError, ValueError):
            msg = raw_err
        if resp.status == 401:
            raise AuthorityRefusedError(f"HTTP 401: {msg}")
        if resp.status == 403:
            raise AuthorityRefusedError(str(msg))
        raise VLRouterError(f"HTTP {resp.status}: {msg}")

    def status(self) -> dict[str, Any]:
        return self._req("GET", "/v1/status")

    def route_task(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/route", request)

    def list_grounds(self) -> dict[str, Any]:
        return self._req("GET", "/v1/memory/grounds")

    def put_page_b64(self, data_b64: str) -> dict[str, Any]:
        return self._req("POST", "/v1/pages", {"data_b64": data_b64})

    def get_page_b64(self, page_digest: str) -> dict[str, Any]:
        return self._req("GET", f"/v1/pages/{page_digest}")

    def register_vi_agent(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/vi/register", payload)

    def publish_vi_claim(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/vi/publish", payload)

    def audit_vi_consensus(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/vi/consensus", payload)

    def list_vi_agents(self) -> dict[str, Any]:
        return self._req("GET", "/v1/vi/agents")

    def get_vi_topic_claims(self, topic: str) -> dict[str, Any]:
        return self._req("GET", f"/v1/vi/claims/{urllib.parse.quote(topic, safe='')}")

    def run_vi_inference(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/vi/infer", payload)

    def observe_raw(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/observe", payload)

    def inspect_model(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/inspect-model", payload)

    def synthesize_procedural(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/procedural/synthesize", payload)

    def navigate_raw(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/navigate/raw", payload)

    def list_external_spaces(self) -> dict[str, Any]:
        return self._req("GET", "/v1/ext/spaces")

    def read_external_window(self, space_id: str, offset: int, length: int) -> dict[str, Any]:
        q = urllib.parse.urlencode({"length": length, "offset": offset, "space_id": space_id})
        return self._req("GET", f"/v1/ext/window?{q}")

    def mount_external_space(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/ext/mount", payload)

    def execute_path_compute(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/path/execute", payload)

    def navigate_capsule(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/capsule/navigate", payload)

    def scan_stream(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/stream/scan", payload)

    def audit_bundle(self, bundle: Mapping[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/v1/audit", bundle)
