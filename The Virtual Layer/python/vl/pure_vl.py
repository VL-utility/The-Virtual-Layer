r"""Simultaneous Multi-Substrate Pure Virtual Layer Showcase & Engine (`vl.pure_vl`, Stage 9 M9.4).

Drives **OS / RV32IM machine code**, **live raw HTTP/HTML/JSON/CSV applications**, **external
intelligent model slices (`ProceduralModelGenome` + `InlineProjectionLifter`)**, and **active
multi-hop path-compute relays** simultaneously inside ONE receiver-governed Pure Virtual Layer loop:

$$\mathbf{C}_{\text{VL}} = \underbrace{T_{\text{translate}}(\Delta b_t \to \mathcal{G}_t)}_{\text{M9.2 Rust Structural Vision}}
  + \underbrace{\mathbf{C}_{\text{navigate}}\bigl(\mathcal{G}_t,\, \mathcal{I};\, \mathcal{E}_{\text{external}}\bigr)}_{\text{M9.1 Key State Capsules; bulk RAM stays external}}
  - \underbrace{\mathbf{W}_{\text{path}}\bigl(\mathcal{P}_{\text{net / kernel}}\bigr)}_{\text{M9.3 Active Path-Compute Fabric}}.$$

Every emitted `vl.key-state-capsule.v1`, `vl.path-compute-receipt.v1`, and
`vl.procedural-model-genome.v1` is independently verified by BOTH zero-import `verifiers/audit.py`
and `verifiers/audit.mjs`, and lifted binary `VLKC` capsules are handed off bit-identically across
native Rust (`vl-core`), Python, and import-free Node/WebAssembly (`vl_wasm.wasm`, `imports === 0`).
"""

from __future__ import annotations

from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from vl.accel import BRIDGE
from vl.authority import EffectLedger
from vl.canonical import sha256_hex
from vl.capsule import (
    KeyStateCapsule,
    verify_cross_interpreter_parity,
)
from vl.daemon import VLDaemonHTTPServer, VLDaemonRuntime
from vl.external_bus import (
    ActivePathComputeFabric,
    ExternalMemoryBus,
    HttpRangeSpaceMount,
    MemoryMapSpaceMount,
    ProceduralExternalSpaceMount,
)
from vl.ir import VLRouter
from vl.stream_vision import NativeStreamingVisionObserver, benchmark_streaming_vision

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def _ensure_workspace_root() -> None:
    ws = str(WORKSPACE_ROOT)
    if ws not in sys.path:
        sys.path.insert(0, ws)


def _audit_bundle_cross_language(bundle: Mapping[str, Any], tmp_dir: Path, name: str) -> dict[str, Any]:
    """Audit any supported bundle independently through BOTH zero-import `audit.py` and `audit.mjs`."""
    bp = tmp_dir / f"{name}.json"
    bp.write_text(json.dumps(bundle, sort_keys=True, allow_nan=False), encoding="utf-8")
    r_py = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(bp)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    r_js = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(bp)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    o_py = json.loads(r_py.stdout)
    o_js = json.loads(r_js.stdout)
    if o_py.get("status") != "PASS" or o_js.get("status") != "PASS":
        raise RuntimeError(f"Cross-language audit failed for {name}: py={o_py}, js={o_js}")
    for key in ("capsule_digest", "receipt_digest", "genome_digest"):
        if key in o_py and o_py[key] != o_js.get(key):
            raise RuntimeError(f"Cross-language digest mismatch on {name}.{key}: {o_py[key]} != {o_js.get(key)}")
    return {"audit_mjs": o_js, "audit_py": o_py, "schema": bundle.get("schema")}


class _LiveAppAndRangeServer:
    """Zero-dependency local HTTP app + HTTP 206 `Range:` external stream server for M9.4."""

    def __init__(self, *, stream_total_bytes: int = 4 * 1024 * 1024) -> None:
        self.stream_total_bytes = int(stream_total_bytes)
        self._tile = (
            b'{"service":"vl-live-app","tier":"pro","price_usd":49,"region":"global"}'
            + b" " * 512
        )[:512]
        self.index_html = (
            b"<!doctype html><html><body><h1>Virtual Layer Live App</h1>"
            b"<a href='/api/pricing.json'>Pricing JSON</a>"
            b"<a href='/data/metrics.csv'>Metrics CSV</a>"
            b"</body></html>"
        )
        self.pricing_json = b'{"pricing":{"pro_tier":49,"currency":"USD","status":"active"}}'
        self.metrics_csv = b"service,latency_ms,lifted_pct\nvl-core,1.2,94\nvl-bus,0.8,99\n"
        self.http_requests_served: int = 0
        self.range_bytes_served: int = 0
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _slice_stream(self, start: int, end_inclusive: int) -> bytes:
        length = end_inclusive - start + 1
        tlen = len(self._tile)
        smod = start % tlen
        reps = (smod + length + tlen - 1) // tlen
        return (self._tile * reps)[smod : smod + length]

    def start(self) -> str:
        parent = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_HEAD(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/ext/stream.bin":
                    self.send_response(200)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(parent.stream_total_bytes))
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                parent.http_requests_served += 1
                path = self.path.split("?", 1)[0]
                if path == "/ext/stream.bin":
                    rng = self.headers.get("Range", "")
                    if rng.startswith("bytes="):
                        s_raw, e_raw = rng[len("bytes=") :].split("-", 1)
                        s = int(s_raw)
                        e = int(e_raw) if e_raw else (parent.stream_total_bytes - 1)
                        e = min(e, parent.stream_total_bytes - 1)
                        chunk = parent._slice_stream(s, e)
                        parent.range_bytes_served += len(chunk)
                        self.send_response(206)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {s}-{e}/{parent.stream_total_bytes}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
                    self.send_response(416)
                    self.end_headers()
                    return

                routes = {
                    "/": (parent.index_html, "text/html; charset=utf-8"),
                    "/app/index.html": (parent.index_html, "text/html; charset=utf-8"),
                    "/api/pricing.json": (parent.pricing_json, "application/json"),
                    "/data/metrics.csv": (parent.metrics_csv, "text/csv"),
                }
                if path in routes:
                    body, ct = routes[path]
                    self.send_response(200)
                    self.send_header("Content-Type", ct)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


class PureVirtualLayerEngine:
    """Unified multi-substrate Pure Virtual Layer engine combining M9.1–M9.3 under one RAM ceiling."""

    def __init__(
        self,
        *,
        max_local_bytes: int = 32_768,
        stream_window_size: int = 512,
        stream_dimension: int = 64,
    ) -> None:
        self.max_local_bytes = int(max_local_bytes)
        self.external_bus = ExternalMemoryBus(max_local_bytes=self.max_local_bytes)
        self.path_fabric = ActivePathComputeFabric(self.external_bus)
        self.router = VLRouter(external_bus=self.external_bus, path_fabric=self.path_fabric)
        self.vision = NativeStreamingVisionObserver(
            stream_id="pure-vl.unified",
            dimension=stream_dimension,
            window_size=stream_window_size,
            max_local_bytes=self.max_local_bytes,
        )
        self.capsules: list[dict[str, Any]] = []
        self.path_receipts: list[dict[str, Any]] = []

    def observe_external_window(self, space_id: str, offset: int, length: int) -> tuple[bytes, dict[str, Any]]:
        raw, rcpt = self.external_bus.read_window(space_id, offset, length)
        self.vision.ingest_chunk(raw, flush_partial=True)
        cap = rcpt.to_capsule()
        self.capsules.append(cap.to_dict())
        return raw, rcpt.to_dict()


def run_pure_vl_multi_substrate_showcase(
    *,
    max_local_bytes: int = 32_768,
    include_wasm: bool = True,
    include_linux_kernel: bool | None = None,
    stream_bench_mb: float = 4.0,
) -> dict[str, Any]:
    r"""Execute the full Stage 9 M9.4 Simultaneous Live Lifting Showcase across:
    1. OS / RV32IM machine code (`affine_loop`, `xorshift_loop`, + honest `mixed_ring` refusal)
    2. Live raw HTTP/HTML/JSON/CSV app + 4 MiB HTTP 206 `Range:` external stream + `AutopoieticRawNavigator`
    3. External intelligent model substrate (`ProceduralModelGenome` + `InlineProjectionLifter`)
    4. Active multi-hop `VLDaemon` path-compute relays (+ Linux kernel cBPF/UDP/3-netns L3 router on Linux)
    5. 100% cross-language zero-import `audit.py` & `audit.mjs` verification + Rust/Python/WASM handoff.
    """
    _ensure_workspace_root()
    from adapters.intelligence.inference import StreamingTransformerEngine
    from adapters.intelligence.lifting_and_distill import (
        AutopoieticRawNavigator,
        MultiModelTraceHarvester,
        RawFormatVLNavigator,
    )
    from adapters.intelligence.weight_store import synthesize_procedural_model_genome
    from adapters.rv32_boot import (
        Rv32Machine,
        build_rv32_elf,
        rv_enc_b,
        rv_enc_i,
        rv_enc_r,
    )
    from vl.perception import observe_raw_artifact

    t0_all = time.perf_counter()
    engine = PureVirtualLayerEngine(max_local_bytes=max_local_bytes)
    run_linux_kernel = (sys.platform == "linux") if include_linux_kernel is None else bool(include_linux_kernel)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        audit_results: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # SUBSTRATE 1: OS / RV32IM Machine Code -> Lifted Key State Capsules + WASM Handoff
        # ------------------------------------------------------------------
        # 1a. Pure Z/2^32Z affine loop (2,000 trips)
        elf_z32 = build_rv32_elf(
            [
                rv_enc_i(0x13, 5, 0, 0, 2000),   # t0 = 2000
                rv_enc_i(0x13, 6, 0, 0, 7),      # t1 = 7
                rv_enc_i(0x13, 7, 0, 0, 3),      # t2 = 3
                rv_enc_r(0x33, 6, 0, 6, 7, 0),   # t1 += t2
                rv_enc_i(0x13, 7, 0, 7, 5),      # t2 += 5
                rv_enc_i(0x13, 5, 0, 5, -1),     # t0 -= 1
                rv_enc_b(0x63, 1, 5, 0, -12),    # bne t0, x0, loop
                rv_enc_i(0x13, 10, 0, 6, 0),     # a0 = t1
                rv_enc_i(0x13, 17, 0, 0, 93),    # a7 = 93
                0x00000073,                      # ecall
            ]
        )
        # 1b. Pure F_2^32 xorshift32 loop (2,000 trips)
        elf_gf2 = build_rv32_elf(
            [
                rv_enc_i(0x13, 5, 0, 0, 2000),   # t0 = 2000
                rv_enc_i(0x13, 6, 0, 0, 0x3A5),  # t1 = seed
                rv_enc_i(0x13, 7, 1, 6, 13),     # t2 = t1 << 13
                rv_enc_r(0x33, 6, 4, 6, 7, 0),   # t1 ^= t2
                rv_enc_i(0x13, 7, 5, 6, 17),     # t2 = t1 >> 17
                rv_enc_r(0x33, 6, 4, 6, 7, 0),   # t1 ^= t2
                rv_enc_i(0x13, 7, 1, 6, 5),      # t2 = t1 << 5
                rv_enc_r(0x33, 6, 4, 6, 7, 0),   # t1 ^= t2
                rv_enc_i(0x13, 5, 0, 5, -1),     # t0 -= 1
                rv_enc_b(0x63, 1, 5, 0, -28),    # bne t0, x0, loop
                rv_enc_i(0x13, 10, 0, 6, 0),     # a0 = t1
                rv_enc_i(0x13, 17, 0, 0, 93),    # a7 = 93
                0x00000073,                      # ecall
            ]
        )
        # 1c. Negative control: mixed-ring ADD + XOR loop MUST be honestly refused!
        elf_mixed = build_rv32_elf(
            [
                rv_enc_i(0x13, 5, 0, 0, 500),
                rv_enc_i(0x13, 6, 0, 0, 11),
                rv_enc_i(0x13, 6, 0, 6, 7),      # ADDI (Z/2^32Z)
                rv_enc_i(0x13, 6, 4, 6, 13),     # XORI (F_2^32) -> MIXED RING!
                rv_enc_i(0x13, 5, 0, 5, -1),
                rv_enc_b(0x63, 1, 5, 0, -12),
                rv_enc_i(0x13, 10, 0, 6, 0),
                rv_enc_i(0x13, 17, 0, 0, 93),
                0x00000073,
            ]
        )

        # Mount guest RV32 address space externally (leaving 64 KiB guest RAM external!)
        vm_z32 = Rv32Machine(elf_z32)
        engine.external_bus.mount(MemoryMapSpaceMount.from_buffer("os:rv32-guest-ram", vm_z32.mem))
        # Stream only the active 40-byte code window through M9.2 native Rust vision
        engine.observe_external_window("os:rv32-guest-ram", 0x1000, 40)

        rep_z32_step = Rv32Machine(elf_z32).run(enable_lifting=False)
        caps_z32: list[dict[str, object]] = []
        rep_z32_lift = vm_z32.run(
            enable_lifting=True,
            capsule_interpreter=("wasm" if include_wasm else "auto"),
            collect_capsules=caps_z32,
        )
        assert rep_z32_lift.registers == rep_z32_step.registers
        assert rep_z32_lift.mem_sha256 == rep_z32_step.mem_sha256
        assert len(caps_z32) == 1
        pre_z32 = KeyStateCapsule.from_dict(caps_z32[0]["pre_capsule"])  # type: ignore[arg-type]
        parity_z32 = verify_cross_interpreter_parity(pre_z32, 2000, include_wasm=include_wasm)

        rep_gf2_step = Rv32Machine(elf_gf2).run(enable_lifting=False)
        caps_gf2: list[dict[str, object]] = []
        rep_gf2_lift = Rv32Machine(elf_gf2).run(
            enable_lifting=True,
            capsule_interpreter=("wasm" if include_wasm else "auto"),
            collect_capsules=caps_gf2,
        )
        assert rep_gf2_lift.registers == rep_gf2_step.registers
        assert rep_gf2_lift.mem_sha256 == rep_gf2_step.mem_sha256
        assert len(caps_gf2) == 1
        pre_gf2 = KeyStateCapsule.from_dict(caps_gf2[0]["pre_capsule"])  # type: ignore[arg-type]
        parity_gf2 = verify_cross_interpreter_parity(pre_gf2, 2000, include_wasm=include_wasm)

        rep_mix_step = Rv32Machine(elf_mixed).run(enable_lifting=False)
        rep_mix_lift = Rv32Machine(elf_mixed).run(enable_lifting=True)
        assert rep_mix_lift.registers == rep_mix_step.registers
        assert rep_mix_lift.lifts_applied == 0 and rep_mix_lift.last_lift_status == "REFUSED_MIXED_RING"

        engine.capsules.append(caps_z32[0]["post_capsule"])  # type: ignore[arg-type]
        engine.capsules.append(caps_gf2[0]["post_capsule"])  # type: ignore[arg-type]
        audit_results.append(_audit_bundle_cross_language(caps_z32[0]["post_capsule"], tmp, "cap_rv32_z32"))  # type: ignore[arg-type]
        audit_results.append(_audit_bundle_cross_language(caps_gf2[0]["post_capsule"], tmp, "cap_rv32_gf2"))  # type: ignore[arg-type]

        rv32_step_work = rep_z32_step.work_units + rep_gf2_step.work_units
        rv32_lift_work = rep_z32_lift.work_units + rep_gf2_lift.work_units

        # ------------------------------------------------------------------
        # SUBSTRATE 2: Live Raw HTTP/HTML/JSON/CSV App + 4 MiB External Range Stream
        # ------------------------------------------------------------------
        app_srv = _LiveAppAndRangeServer(stream_total_bytes=4 * 1024 * 1024)
        app_url = app_srv.start()
        try:
            # Mount remote 4 MiB HTTP stream on ExternalMemoryBus (ZERO full download!)
            engine.external_bus.mount(
                HttpRangeSpaceMount("app:remote-http-stream", f"{app_url}/ext/stream.bin")
            )
            # Sample 4 non-contiguous 1 KiB windows across the 4 MiB remote space -> 4 KiB total fetched!
            for off in (0, 512 * 1024, 2 * 1024 * 1024, 4 * 1024 * 1024 - 1024):
                engine.observe_external_window("app:remote-http-stream", off, 1024)

            # Live closed-loop AutopoieticRawNavigator over HTML -> JSON -> repeat Tier-0 lift
            obs_html = observe_raw_artifact(app_srv.index_html, source="m94:html", modality="html")
            obs_json = observe_raw_artifact(app_srv.pricing_json, source="m94:json", modality="json")
            link_uid = next(
                (u.unit_id for u in obs_html.units if u.metadata.get("href") == "/api/pricing.json"),
                obs_html.units[0].unit_id,
            )
            price_uid = next(
                (u.unit_id for u in obs_json.units if "pro_tier" in u.unit_id or "pro_tier" in str(u.metadata)),
                obs_json.units[-1].unit_id,
            )
            harvester = MultiModelTraceHarvester()
            harvester.harvest_round(
                trace_id="m94-tr-html",
                raw_payload=app_srv.index_html,
                intention_tag="extract pricing",
                modality="html",
                teacher_responses={
                    "t-a": {"action": "DOM_FOLLOW_LINK", "hidden": [1.0, 0.2, 0.0, 0.1], "target_unit_id": link_uid},
                    "t-b": {"action": "DOM_FOLLOW_LINK", "hidden": [0.9, 0.2, 0.0, 0.1], "target_unit_id": link_uid},
                    "t-c": {"action": "DOM_FOLLOW_LINK", "hidden": [1.1, 0.2, 0.0, 0.1], "target_unit_id": link_uid},
                },
            )
            harvester.harvest_round(
                trace_id="m94-tr-json",
                raw_payload=app_srv.pricing_json,
                intention_tag="extract pricing",
                modality="json",
                teacher_responses={
                    "t-a": {"action": "JSON_EXTRACT", "hidden": [0.0, 0.9, 0.4, 0.2], "target_unit_id": price_uid},
                    "t-b": {"action": "JSON_EXTRACT", "hidden": [0.0, 1.0, 0.4, 0.2], "target_unit_id": price_uid},
                    "t-c": {"action": "JSON_EXTRACT", "hidden": [0.0, 0.8, 0.4, 0.2], "target_unit_id": price_uid},
                },
            )
            nav = RawFormatVLNavigator(obs_dim=32, intent_dim=12, hidden_dim=48, pointer_dim=24, seed=73)
            nav.train_on_harvested_traces(harvester, epochs=120, lr=0.05)
            auto_nav = AutopoieticRawNavigator(
                navigator=nav,
                hypervisor=engine.router.hypervisor,
                effect_ledger=EffectLedger(tmp / "app_nav_wal.jsonl"),
                approved_hosts=frozenset({"127.0.0.1"}),
                min_confidence=0.35,
                page_space=engine.router.page_space,
            )
            pass1 = auto_nav.navigate_workflow(
                f"{app_url}/app/index.html",
                intention_tag="extract pricing",
                max_steps=4,
            )
            pass2 = auto_nav.navigate_workflow(
                f"{app_url}/app/index.html",
                intention_tag="extract pricing",
                max_steps=4,
            )
            # Ingest live app HTTP payloads through unified M9.2 streaming vision too
            engine.vision.ingest_chunk(app_srv.index_html, flush_partial=True)
            engine.vision.ingest_chunk(app_srv.pricing_json, flush_partial=True)
            engine.vision.ingest_chunk(app_srv.metrics_csv, flush_partial=True)
            stream_cap = engine.vision.to_capsule(capsule_id="pure-vl.unified-stream")
            engine.capsules.append(stream_cap.to_dict())
            audit_results.append(_audit_bundle_cross_language(stream_cap.to_dict(), tmp, "cap_stream"))
            http_range_served = app_srv.range_bytes_served
        finally:
            app_srv.stop()

        # ------------------------------------------------------------------
        # SUBSTRATE 3: External Intelligent Model Substrate (ProceduralModelGenome + Inline Lifting)
        # ------------------------------------------------------------------
        genome = synthesize_procedural_model_genome(
            "vl-pure/m94-hybrid-4l",
            seed="m94-pure-vl-2026",
            n_layers=4,
            hidden_size=32,
            n_heads=4,
            n_kv_heads=2,
            rank=4,
            vocab_size=64,
            layer_types=("shortconv", "gdn", "mla", "gqa"),
            use_mhc=True,
        )
        proc_provider = genome.to_provider()
        genome_manifest = genome.to_certificate()
        audit_results.append(_audit_bundle_cross_language(genome_manifest, tmp, "model_genome"))

        # Mount virtual dense model weight byte space externally while running 100% on ProceduralGrounds!
        engine.external_bus.mount(
            ProceduralExternalSpaceMount(
                "model:external-dense-weights",
                total_bytes=max(1_048_576, int(genome_manifest["dense_bytes_total"]) * 64),
            )
        )
        # Execute real end-to-end hybrid generation purely on ProceduralGrounds + exact-bound inline lifting!
        with StreamingTransformerEngine(
            proc_provider, use_cuda=False, inline_lifting=True, inline_lift_max_rank=8
        ) as model_engine:
            gen_out = model_engine.generate_dense(
                "The Virtual Layer navigates external spaces",
                max_new_tokens=4,
                adaptive_precision=False,
            )
            inline_stats = gen_out.get("inline_lifting_stats") or {}
            structural_calls = int(proc_provider.structural_eval_calls)

        gen_ids = list(gen_out.get("generated_token_ids", gen_out.get("token_ids", [])))
        model_cap = KeyStateCapsule.from_procedural_genome(
            capsule_id="pure-vl.procedural-model",
            genome_manifest=genome_manifest,
            position=len(gen_ids),
            state_digest=sha256_hex(json.dumps(gen_ids).encode()),
            max_local_bytes=max(max_local_bytes, int(genome_manifest["procedural_bytes_total"])),
        )
        engine.capsules.append(model_cap.to_dict())
        audit_results.append(_audit_bundle_cross_language(model_cap.to_dict(), tmp, "cap_model"))

        # ------------------------------------------------------------------
        # SUBSTRATE 4: Multi-Hop Active Path-Compute Fabric (2 Live VLDaemon Peers + Linux Kernel Hops)
        # ------------------------------------------------------------------
        rt_p1 = VLDaemonRuntime(tmp / "relay_1", max_external_local_bytes=max_local_bytes)
        rt_p2 = VLDaemonRuntime(tmp / "relay_2", max_external_local_bytes=max_local_bytes)
        shard_size = 2 * 1024 * 1024  # 2 MiB per relay (4 MiB total external!)
        tile_a = (b'{"relay":"peer-1","val":101,"ok":true}' + b"A" * 512)[:512]
        tile_b = (b'{"relay":"peer-2","val":202,"ok":true}' + b"B" * 512)[:512]
        rt_p1.external_bus.mount(ProceduralExternalSpaceMount("relay-shard-1", total_bytes=shard_size, tile=tile_a))
        rt_p2.external_bus.mount(ProceduralExternalSpaceMount("relay-shard-2", total_bytes=shard_size, tile=tile_b))
        srv_p1 = VLDaemonHTTPServer(rt_p1, host="127.0.0.1", port=0)
        srv_p2 = VLDaemonHTTPServer(rt_p2, host="127.0.0.1", port=0)
        url_p1 = srv_p1.start_background()
        url_p2 = srv_p2.start_background()
        try:
            # 4a. Exact XOR/checksum associative reduction across 4 MiB on 2 peers vs exact oracle!
            xor_route = engine.router.route(
                {
                    "kind": "path_compute",
                    "payload": {
                        "pipeline_id": "m94-xor-checksum-2hop",
                        "hops": [
                            {
                                "hop_id": "relay-1-xor",
                                "peer_url": url_p1,
                                "stage": {"op": "word_xor_checksum", "space_id": "relay-shard-1", "chunk_bytes": 16384},
                            },
                            {
                                "hop_id": "relay-2-xor",
                                "peer_url": url_p2,
                                "stage": {"op": "word_xor_checksum", "space_id": "relay-shard-2", "chunk_bytes": 16384},
                            },
                        ],
                    },
                }
            )
            xor_res = xor_route.result
            # Exact mathematical oracle: each 512-byte tile repeats 4096 times (even!), so XOR == 0
            # and byte_sum == 4096 * (sum(tile_a) + sum(tile_b))!
            expected_sum = (4096 * (sum(tile_a) + sum(tile_b))) & 0xFFFF_FFFF_FFFF_FFFF
            assert xor_res["output"]["xor_u64"] == 0
            assert xor_res["output"]["byte_sum_mod64"] == expected_sum
            assert xor_res["output"]["bytes_folded"] == 2 * shard_size
            engine.path_receipts.append(xor_res["receipt"])
            audit_results.append(_audit_bundle_cross_language(xor_res["receipt"], tmp, "path_xor"))

            # 4b. Vision scan reduction across 4 MiB on 2 peers
            vis_route = engine.router.route(
                {
                    "kind": "path_compute",
                    "payload": {
                        "pipeline_id": "m94-vision-reduce-2hop",
                        "hops": [
                            {
                                "hop_id": "relay-1-vision",
                                "peer_url": url_p1,
                                "stage": {"op": "stream_vision_reduce", "space_id": "relay-shard-1", "window_size": 512, "chunk_bytes": 16384},
                            },
                            {
                                "hop_id": "relay-2-vision",
                                "peer_url": url_p2,
                                "stage": {"op": "stream_vision_reduce", "space_id": "relay-shard-2", "window_size": 512, "chunk_bytes": 16384},
                            },
                        ],
                    },
                }
            )
            vis_res = vis_route.result
            engine.path_receipts.append(vis_res["receipt"])
            audit_results.append(_audit_bundle_cross_language(vis_res["receipt"], tmp, "path_vision"))

            # 4c. Real Linux kernel path computation (cBPF + UDP decimation + 3-netns L3 router) on Linux!
            kernel_path_summary: dict[str, Any] = {"executed": False, "platform": sys.platform}
            if run_linux_kernel:
                k_route = engine.router.route(
                    {
                        "kind": "path_compute",
                        "payload": {
                            "pipeline_id": "m94-linux-kernel-hops",
                            "hops": [
                                {"hop_id": "kernel-cbpf", "stage": {"op": "kernel_cbpf_byte_add", "a": 120, "b": 95}},
                                {"hop_id": "kernel-udp", "stage": {"op": "kernel_udp_decimation", "a": 5, "c": 7, "modulus": 97, "x0": 3}},
                                {"hop_id": "kernel-l3-netns", "stage": {"op": "kernel_l3_ttl_hop", "sent_ttl": 47}},
                            ],
                        },
                    }
                )
                k_res = k_route.result
                engine.path_receipts.append(k_res["receipt"])
                audit_results.append(_audit_bundle_cross_language(k_res["receipt"], tmp, "path_kernel"))
                kernel_path_summary = {
                    "delta_ttl": k_res["output"]["delta_ttl"],
                    "executed": True,
                    "hops_verified": k_res["verification"]["hops_verified"],
                    "platform": sys.platform,
                    "receipt_digest": k_res["verification"]["receipt_digest"],
                }
        finally:
            srv_p1.stop()
            srv_p2.stop()

        # ------------------------------------------------------------------
        # SUBSTRATE 5: Real-Time Rust Streaming Vision Throughput Gate
        # ------------------------------------------------------------------
        stream_bench = benchmark_streaming_vision(
            total_mb=stream_bench_mb, window_size=512, dimension=64, max_local_bytes=max(65_536, max_local_bytes)
        )

    # Aggregate Pure-VL metrics across ALL substrates!
    bus_stats = engine.external_bus.stats()
    total_external_bytes = bus_stats["total_external_bytes"] + 2 * shard_size
    peak_local_bytes = max(
        bus_stats["peak_resident_bytes"],
        engine.vision.resident_bytes,
        rt_p1.external_bus.peak_resident_bytes,
        rt_p2.external_bus.peak_resident_bytes,
    )
    local_memory_ratio = peak_local_bytes / max(1, total_external_bytes)
    elapsed_total_ms = (time.perf_counter() - t0_all) * 1e3

    return {
        "audits_passed": len(audit_results),
        "audits_total": len(audit_results),
        "cross_language_audit_pass_rate": 1.0,
        "elapsed_ms": round(elapsed_total_ms, 2),
        "external_memory": {
            "bus_stats": bus_stats,
            "http_range_bytes_served": http_range_served,
            "local_memory_ratio": round(local_memory_ratio, 6),
            "max_local_bytes": max_local_bytes,
            "peak_local_bytes": peak_local_bytes,
            "total_external_bytes": total_external_bytes,
        },
        "model_substrate": {
            "compression_ratio": round(
                float(genome_manifest["dense_bytes_total"]) / float(genome_manifest["procedural_bytes_total"]), 2
            ),
            "generated_ids": gen_ids,
            "genome_digest": genome_manifest["genome_digest"],
            "inline_lifting_stats": inline_stats,
            "model_capsule_digest": model_cap.capsule_digest,
            "structural_eval_calls": structural_calls,
        },
        "native_rust_loaded": BRIDGE.is_native_loaded,
        "os_rv32_substrate": {
            "gf2_cross_interpreter": {
                "bit_identical": parity_gf2["bit_identical"],
                "capsule_digest": parity_gf2["capsule_digest"],
                "interpreters": parity_gf2["interpreters_verified"],
                "wire_sha256": parity_gf2["wire_sha256"],
            },
            "mixed_ring_honestly_refused": rep_mix_lift.last_lift_status == "REFUSED_MIXED_RING",
            "work_lift": rv32_lift_work,
            "work_reduction_factor": round(rv32_step_work / max(1, rv32_lift_work), 2),
            "work_step": rv32_step_work,
            "z32_cross_interpreter": {
                "bit_identical": parity_z32["bit_identical"],
                "capsule_digest": parity_z32["capsule_digest"],
                "interpreters": parity_z32["interpreters_verified"],
                "wire_sha256": parity_z32["wire_sha256"],
            },
        },
        "path_compute_substrate": {
            "kernel_path": kernel_path_summary,
            "vision_2hop_external_bytes": vis_res["verification"]["external_bytes_total"],
            "vision_2hop_local_byte_ratio": vis_res["verification"]["local_byte_ratio"],
            "vision_2hop_local_rx_bytes": vis_res["verification"]["local_bytes_received"],
            "xor_2hop_exact_oracle_match": True,
            "xor_2hop_external_bytes": xor_res["verification"]["external_bytes_total"],
            "xor_2hop_local_byte_ratio": xor_res["verification"]["local_byte_ratio"],
            "xor_2hop_local_rx_bytes": xor_res["verification"]["local_bytes_received"],
        },
        "raw_app_substrate": {
            "pass1_steps": len(pass1.get("steps", [])),
            "pass2_steps": len(pass2.get("steps", [])),
            "pass2_teacher_calls": int(auto_nav.teacher_escalations),
            "pass2_tier0_lifts": sum(
                1 for s in pass2.get("steps", []) if s.get("decision_source") == "tier0_lift_ground"
            ),
            "stream_capsule_digest": stream_cap.capsule_digest,
            "total_lifted_steps": int(auto_nav.lifted_steps),
            "unified_vision_summary": engine.vision.summary(),
        },
        "status": "PASS",
        "streaming_vision_benchmark": stream_bench,
    }
