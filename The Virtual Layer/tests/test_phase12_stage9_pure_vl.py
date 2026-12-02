r"""Phase 12 Verification Suite — Stage 9 Pure Virtual Layer (`M9.1`–`M9.4`).

Verifies:
- `M9.1`: Universal Shareable Key State Capsule (`vl.key-state-capsule.v1` & binary `VLKC` v1)
  with bit-identical navigation across native Rust (`vl-core`), Python, zero-import `vl_wasm.wasm`
  (`imports === 0`), and C11/Python RV32IM basic-block lifting + 13/14-schema zero-import audits.
- `M9.2`: Real-time native Rust Streaming Structural Vision (`vl_stream_vision_scan` +
  `vl_active_observer_batch_f64` + `NativeStreamingVisionObserver`) achieving >=10x speedup,
  machine-epsilon parity (`< 1e-12`), and flat $O(1)$ bounded local RAM across multi-MB streams.
- `M9.3`: Universal `ExternalMemoryBus` (File, MemoryMap, Procedural, HTTP 206 `Range:`, Peer
  `VLDaemon`) under strict bounded RAM + SSRF/oversize refusal, and `ActivePathComputeFabric`
  (2-hop live `VLDaemon` relays + Linux kernel cBPF/UDP/3-netns L3 router TTL hop) wired into
  `VLRouter`, `VLDaemon`, and `VLMcpServer` with 14-schema `vl.path-compute-receipt.v1` audit.
- `M9.4`: Simultaneous multi-substrate Pure Virtual Layer showcase (OS/RV32 + live HTTP raw app +
  external hybrid procedural model + active relays) + new CLI workbench subcommands.
"""

from __future__ import annotations

from array import array
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import threading
from typing import Any

import pytest

from adapters.rv32_boot import (
    Rv32Machine,
    build_rv32_elf,
    rv_enc_b,
    rv_enc_i,
    rv_enc_r,
)
from vl.accel import BRIDGE
from vl.authority import AuthorityRefusedError
from vl.canonical import GENESIS_DIGEST, domain_digest
from vl.capsule import (
    CapsuleError,
    KeyStateCapsule,
    decode_vlkc_binary,
    step_vlkc_binary_wasm,
    verify_cross_interpreter_parity,
)
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.external_bus import (
    ActivePathComputeFabric,
    ExternalMemoryBus,
    FileRangeSpaceMount,
    HttpRangeSpaceMount,
    MemoryMapSpaceMount,
    PeerDaemonSpaceMount,
    ProceduralExternalSpaceMount,
    execute_local_path_stage,
    verify_path_compute_receipt,
)
from vl.ir import VLRouter, VLRouterError
from vl.mcp_server import VLMcpServer
from vl.perception import ActiveStreamObserver, PerceptionError
from vl.pure_vl import _LiveAppAndRangeServer, run_pure_vl_multi_substrate_showcase
from vl.stream_vision import NativeStreamingVisionObserver, StreamVisionError, benchmark_streaming_vision
from vl.transit import OnlineFlashStreamState

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _audit_both(bundle: dict[str, Any], tmp_path: Path, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(bundle, sort_keys=True, allow_nan=False), encoding="utf-8")
    r_py = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(p)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    r_js = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(p)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return json.loads(r_py.stdout), json.loads(r_js.stdout)


def test_m91_universal_key_state_capsule_cross_interpreter_parity_and_forgery(tmp_path: Path) -> None:
    """Verify bit-identical Rust/Python/WASM navigation across all 4 binary VLKC substrates + forgery refusal."""
    assert BRIDGE.is_native_loaded, "Native vl-core library should be loaded for Stage 9 verification."

    # 1. LCG with > 2^53 modulus (decimal string lossless across Python/Rust/JS/WASM) and stride=2
    cap_lcg = KeyStateCapsule.from_lcg(
        capsule_id="p12-lcg-big",
        a=6364136223846793005,
        c=1442695040888963407,
        modulus=(1 << 61) - 1,
        x0=42,
        origin=100,
        stride=2,
        tick=140,
    )
    p_lcg = verify_cross_interpreter_parity(cap_lcg, 100_000, include_wasm=True)
    assert p_lcg["bit_identical"] is True
    assert set(p_lcg["interpreters_verified"]) == {"python", "rust", "wasm"}
    assert p_lcg["per_interpreter"]["wasm"]["wasm_imports"] == 0
    nxt_lcg = KeyStateCapsule.from_dict(p_lcg["next_capsule"])
    assert nxt_lcg.parent_capsule_digest == cap_lcg.capsule_digest
    assert nxt_lcg.observable_time["tick"] == 140 + 2 * 100_000
    a_py, a_js = _audit_both(nxt_lcg.to_dict(), tmp_path, "cap_lcg")
    assert a_py["status"] == "PASS" and a_js["status"] == "PASS"
    assert a_py["capsule_digest"] == a_js["capsule_digest"] == nxt_lcg.capsule_digest

    # 2. Reversible Word32 cubic shear: forward + exact inverse across Python, Rust, and WASM
    cap_sh = KeyStateCapsule.from_cubic_shear(capsule_id="p12-shear", x0=0xCAFE_BABE, k=0x0013_0000)
    p_fwd = verify_cross_interpreter_parity(cap_sh, 1_234_567, include_wasm=True)
    cap_mid = KeyStateCapsule.from_dict(p_fwd["next_capsule"])
    p_inv = verify_cross_interpreter_parity(cap_mid, -1_234_567, include_wasm=True)
    assert p_inv["next_capsule"]["state"]["x"] == 0xCAFE_BABE
    assert p_inv["next_capsule"]["observable_time"]["tick"] == 0

    # 3. Homogeneous 3x3 affine_z32 capsule
    cap_z32 = KeyStateCapsule.from_affine_z32(
        capsule_id="p12-z32",
        values=[5, 7, 1],
        matrix=[[1, 1, 1], [0, 1, 3], [0, 0, 1]],
    )
    p_z32 = verify_cross_interpreter_parity(cap_z32, 500, include_wasm=True)
    rx, ry = 5, 7
    for _ in range(500):
        rx = (rx + ry + 1) & 0xFFFF_FFFF
        ry = (ry + 3) & 0xFFFF_FFFF
    assert p_z32["next_capsule"]["state"]["values"] == [rx, ry, 1]

    # 4. 2-word (128-bit) GF(2) affine capsule
    n_words = 2
    w = 64 * n_words
    a_cols = [0] * (w * n_words)
    # Cyclic bit-shift by 1 bit over 128 bits with non-zero bias!
    for j in range(w):
        dst_bit = (j + 1) % w
        a_cols[j * n_words + (dst_bit >> 6)] = 1 << (dst_bit & 63)
    b_words = [0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210]
    x_words = [0xDEAD_BEEF_CAFE_0001, 0x1122_3344_5566_7788]
    cap_gf2 = KeyStateCapsule.from_gf2_affine(
        capsule_id="p12-gf2-128", n_words=n_words, x_words=x_words, b_words=b_words, a_cols=a_cols
    )
    p_gf2 = verify_cross_interpreter_parity(cap_gf2, 128, include_wasm=True)
    # Rotating 128 times with constant XOR mask cancels XOR over even period 128 -> returns x_words!
    assert [int(s) for s in p_gf2["next_capsule"]["state"]["words_dec"]] == x_words
    a_py2, a_js2 = _audit_both(p_gf2["next_capsule"], tmp_path, "cap_gf2")
    assert a_py2["capsule_digest"] == a_js2["capsule_digest"]

    # 5. Adversarial & edge-case refusal controls
    with pytest.raises(CapsuleError):
        KeyStateCapsule.from_dict({**cap_lcg.to_dict(), "epistemic_status": "fitted"})
    with pytest.raises(CapsuleError):
        KeyStateCapsule.from_lcg(
            capsule_id="bad-stride", a=3, c=1, modulus=97, x0=5, origin=100, stride=2, tick=141
        )
    with pytest.raises(CapsuleError):
        KeyStateCapsule.from_cubic_shear(capsule_id="bad-k", x0=1, k=0x0001_0001)
    with pytest.raises(ValueError):
        BRIDGE.capsule_step_binary(cap_lcg.to_vlkc_binary(), -1)
    with pytest.raises(CapsuleError):
        decode_vlkc_binary(b"BAD!" + b"\x00" * 60)


def test_m91_rv32_lifted_blocks_handoff_to_wasm_and_c11(tmp_path: Path) -> None:
    """Verify RV32IM Z/2^32Z and F_2^32 loops export KeyStateCapsules stepped in zero-import WASM,
    plus C11 vl-rv32-runner --emit-capsule 4-way handoff on Linux."""
    elf_z32 = build_rv32_elf(
        [
            rv_enc_i(0x13, 5, 0, 0, 1500),
            rv_enc_i(0x13, 6, 0, 0, 11),
            rv_enc_i(0x13, 7, 0, 0, 17),
            rv_enc_r(0x33, 6, 0, 6, 7, 0),
            rv_enc_i(0x13, 7, 0, 7, 3),
            rv_enc_i(0x13, 5, 0, 5, -1),
            rv_enc_b(0x63, 1, 5, 0, -12),
            rv_enc_i(0x13, 10, 0, 6, 0),
            rv_enc_i(0x13, 17, 0, 0, 93),
            0x00000073,
        ]
    )
    rep_step = Rv32Machine(elf_z32).run(enable_lifting=False)
    caps: list[dict[str, object]] = []
    rep_wasm = Rv32Machine(elf_z32).run(
        enable_lifting=True, capsule_interpreter="wasm", collect_capsules=caps
    )
    assert rep_wasm.registers == rep_step.registers
    assert rep_wasm.mem_sha256 == rep_step.mem_sha256
    assert rep_wasm.work_units < rep_step.work_units
    assert len(caps) == 1
    assert caps[0]["navigation"]["wasm_imports"] == 0  # type: ignore[index]
    a_py, a_js = _audit_both(caps[0]["post_capsule"], tmp_path, "rv32_wasm_cap")  # type: ignore[arg-type]
    assert a_py["capsule_digest"] == a_js["capsule_digest"]

    # On Linux, if C11 runner + ELFs are built, verify 4-way C11 -> Rust + Python + WASM parity
    runner = WORKSPACE_ROOT / "adapters" / "rv32_boot" / "build" / "vl-rv32-runner"
    affine_elf = WORKSPACE_ROOT / "adapters" / "rv32_boot" / "build" / "affine_loop.elf"
    xorshift_elf = WORKSPACE_ROOT / "adapters" / "rv32_boot" / "build" / "xorshift_loop.elf"
    if sys.platform == "linux" and runner.is_file() and affine_elf.is_file() and xorshift_elf.is_file():
        for name, elf_p in (("affine", affine_elf), ("xorshift", xorshift_elf)):
            cap_bin_path = tmp_path / f"c11_{name}.vlkc"
            proc = subprocess.run(
                [str(runner), str(elf_p), "--emit-capsule", str(cap_bin_path)],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            meta = json.loads(proc.stdout)
            raw = cap_bin_path.read_bytes()
            trips = int(meta["last_capsule_trips"])
            out_rs, dg_rs = BRIDGE.capsule_step_binary(raw, trips, force_python=False)
            out_py, dg_py = BRIDGE.capsule_step_binary(raw, trips, force_python=True)
            out_ws, dg_ws, wm = step_vlkc_binary_wasm(raw, trips)
            assert out_rs == out_py == out_ws and dg_rs == dg_py == dg_ws
            assert wm["wasm_imports"] == 0
            dec = decode_vlkc_binary(out_ws)
            regs = meta["last_capsule_regs"]
            if dec["kind"] == 3:
                for i, r in enumerate(regs):
                    assert dec["values"][i] == r["post_loop"]
            else:
                mask = sum(dec["words"][u] << (64 * u) for u in range(dec["n_words"]))
                for i, r in enumerate(regs):
                    assert ((mask >> (32 * i)) & 0xFFFF_FFFF) == r["post_loop"]


def test_m92_native_rust_streaming_structural_vision_speed_parity_and_bounded_ram(tmp_path: Path) -> None:
    """Verify M9.2 Rust streaming vision >=10x speedup, exact parity, modality/law detection, and flat RAM."""
    bench = benchmark_streaming_vision(total_mb=4.0, window_size=512, dimension=64, max_local_bytes=65_536)
    assert bench["native_loaded"] is True
    assert bench["parity_exact"] is True
    assert bench["max_state_abs_diff"] < 1e-12
    assert bench["speedup_vs_python"] >= 10.0
    assert bench["local_resident_bytes"] <= bench["max_local_bytes"]

    # Verify exact parity between vl_active_observer_batch_f64 and vl.perception.ActiveStreamObserver
    py_obs = ActiveStreamObserver(dimension=8, stream_id="parity-batch")
    fast = array("d", [0.0]) * 8
    slow = array("d", [0.0]) * 8
    cfg = array("d", [0.8, 0.35, 0.02, 0.60, 0.95, 0.20, 0.05, 1e-3, 2.0, 4.0, 1.25, 1e-3])
    meta = array("Q", [0, 0])
    vecs = array("d")
    py_routes: list[str] = []
    py_res: list[float] = []
    for step in range(15):
        raw_row = [0.25 if j < 4 else -0.25 for j in range(8)] if step != 10 else [3.0, -3.0, 2.0, -2.0, 1.0, -1.0, 4.0, -4.0]
        norm = math.sqrt(sum(v * v for v in raw_row))
        unit_row = [v / norm for v in raw_row]
        st = py_obs.observe_vector(unit_row, unit_id=f"u{step}")
        py_routes.append(st.route.value)
        py_res.append(-1.0 if st.residual is None else st.residual)
        vecs.extend(unit_row)
    rt_rs, res_rs, _ = BRIDGE.active_observer_batch_f64(
        vecs, fast_state=fast, slow_state=slow, cfg_state=cfg, meta_state=meta
    )
    route_names = ("WARMUP", "ROUTINE", "INSPECT", "NOVEL")
    assert [route_names[r] for r in rt_rs] == py_routes
    assert max(abs(a - b) for a, b in zip(res_rs, py_res)) < 1e-12
    # NaN rejection
    bad_vecs = array("d", [1.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        BRIDGE.active_observer_batch_f64(
            bad_vecs, fast_state=fast, slow_state=slow, cfg_state=cfg, meta_state=meta
        )

    # Verify flat O(1) bounded local RAM over 32 MiB continuous stream + empty/partial carry edges
    obs = NativeStreamingVisionObserver(
        stream_id="p12-32mb", dimension=64, window_size=4096, max_local_bytes=32_768
    )
    empty_rep = obs.ingest_chunk(b"", flush_partial=True)
    assert empty_rep.windows_scanned == 0 and empty_rep.bytes_ingested == 0
    # Partial carry (< window_size) held without scanning until flush
    hold_rep = obs.ingest_chunk(b"hello partial", flush_partial=False)
    assert hold_rep.windows_scanned == 0
    flush_rep = obs.ingest_chunk(b"", flush_partial=True)
    assert flush_rep.windows_scanned == 1 and flush_rep.bytes_ingested == len(b"hello partial")

    obs_big = NativeStreamingVisionObserver(
        stream_id="p12-big", dimension=64, window_size=4096, max_local_bytes=32_768
    )
    chunk_1mb = (b'{"tick":1,"val":99,"ok":true}' + b" " * 4096)[:4096] * 256
    stream_res = obs_big.ingest_stream(chunk_1mb for _ in range(32))
    assert stream_res["bytes_ingested"] == 32 * 1024 * 1024
    assert stream_res["peak_resident_bytes"] <= 32_768
    assert stream_res["local_memory_ratio"] < 0.002
    cap = obs_big.to_capsule()
    a_py, a_js = _audit_both(cap.to_dict(), tmp_path, "stream_32mb_cap")
    assert a_py["capsule_digest"] == a_js["capsule_digest"]


def test_m93_external_memory_bus_bounded_ram_and_ssrf_controls(tmp_path: Path) -> None:
    """Verify ExternalMemoryBus enforces global bounded RAM, eviction, and SSRF controls across all 5 mounts."""
    bus = ExternalMemoryBus(max_local_bytes=8_192)

    # 1. FileRangeSpaceMount
    f_path = tmp_path / "ext_file.bin"
    f_data = bytes((i * 17 + 3) & 0xFF for i in range(65_536))
    f_path.write_bytes(f_data)
    bus.mount(FileRangeSpaceMount("file:blob", f_path))

    # 2. MemoryMapSpaceMount
    mem_buf = bytearray(b"RV32MEM-" * 4096)
    bus.mount(MemoryMapSpaceMount.from_buffer("mem:guest", mem_buf))

    # 3. ProceduralExternalSpaceMount (16 MiB virtual space, 0 bulk RAM!)
    bus.mount(ProceduralExternalSpaceMount("proc:16mb", total_bytes=16 * 1024 * 1024))

    # 4. HttpRangeSpaceMount against real HTTP 206 server
    srv = _LiveAppAndRangeServer(stream_total_bytes=4 * 1024 * 1024)
    base_url = srv.start()
    try:
        bus.mount(HttpRangeSpaceMount("http:4mb", f"{base_url}/ext/stream.bin"))
        w1, r1 = bus.read_window("file:blob", 1024, 4096)
        assert w1 == f_data[1024:5120] and r1.cache_hit is False
        w1_hit, r1_hit = bus.read_window("file:blob", 1024, 4096)
        assert w1_hit == w1 and r1_hit.cache_hit is True

        # Trigger LRU eviction strictly keeping peak_resident_bytes <= 8192
        w2, _ = bus.read_window("mem:guest", 0, 4096)
        assert w2 == bytes(mem_buf[:4096])
        w3, _ = bus.read_window("http:4mb", 1_000_000, 4096)
        assert len(w3) == 4096 and srv.range_bytes_served == 4096
        w4, r4 = bus.read_window("proc:16mb", 8_000_000, 4096)
        assert len(w4) == 4096

        st = bus.stats()
        assert st["peak_resident_bytes"] <= 8_192
        assert st["evictions"] >= 2
        assert st["local_memory_ratio"] < 0.001

        a_py, a_js = _audit_both(r4.to_capsule().to_dict(), tmp_path, "ext_win_cap")
        assert a_py["capsule_digest"] == a_js["capsule_digest"]
    finally:
        srv.stop()

    # Refusal controls: oversized window, unapproved SSRF host, URL userinfo spoofing
    with pytest.raises(AuthorityRefusedError):
        bus.read_window("proc:16mb", 0, 16_384)
    with pytest.raises(AuthorityRefusedError):
        HttpRangeSpaceMount("bad-ssrf", "http://169.254.169.254/latest/meta-data")
    with pytest.raises(AuthorityRefusedError):
        HttpRangeSpaceMount("bad-userinfo", "http://admin@127.0.0.1:9999/secret")


def test_m93_active_path_compute_multi_daemon_relays_tamper_and_mcp(tmp_path: Path) -> None:
    """Verify multi-hop VLDaemon active path compute, VLRouter, MCP tools, tamper refusal, and Linux kernel hops."""
    rt_a = VLDaemonRuntime(tmp_path / "peer_a", max_external_local_bytes=32_768)
    rt_b = VLDaemonRuntime(tmp_path / "peer_b", max_external_local_bytes=32_768)
    rt_rx = VLDaemonRuntime(tmp_path / "receiver", max_external_local_bytes=32_768)

    shard = 2 * 1024 * 1024
    rt_a.external_bus.mount(ProceduralExternalSpaceMount("shard-a", total_bytes=shard))
    rt_b.external_bus.mount(ProceduralExternalSpaceMount("shard-b", total_bytes=shard))
    srv_a = VLDaemonHTTPServer(rt_a, host="127.0.0.1", port=0)
    srv_b = VLDaemonHTTPServer(rt_b, host="127.0.0.1", port=0)
    url_a = srv_a.start_background()
    url_b = srv_b.start_background()
    try:
        # PeerDaemonSpaceMount bounded read via HTTP /v1/ext/window
        rt_rx.external_bus.mount(PeerDaemonSpaceMount("peer-a-mount", url_a, "shard-a"))
        raw_p, _ = rt_rx.external_bus.read_window("peer-a-mount", 512, 1024)
        assert len(raw_p) == 1024

        # 2-hop Flash-Stream associative reduction across live peer daemons vs exact single-shot oracle!
        scores_1, vals_1 = [1.0, 2.5, 0.5], [[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]]
        scores_2, vals_2 = [3.0, -0.5], [[5.0, -2.0], [2.0, 1.0]]
        oracle = [
            float(v)
            for v in OnlineFlashStreamState.from_scores_and_values(
                [scores_1 + scores_2], vals_1 + vals_2
            ).normalize()[0]
        ]

        mcp = VLMcpServer(rt_rx)
        resp_path = mcp.handle_message(
            {
                "id": 1,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {
                    "arguments": {
                        "hops": [
                            {
                                "hop_id": "peer-a-flash",
                                "peer_url": url_a,
                                "stage": {"op": "flash_stream_reduce", "scores": scores_1, "values": vals_1},
                            },
                            {
                                "hop_id": "peer-b-flash",
                                "peer_url": url_b,
                                "stage": {"op": "flash_stream_reduce", "scores": scores_2, "values": vals_2},
                            },
                        ],
                        "pipeline_id": "p12-mcp-flash-2hop",
                    },
                    "name": "vl_path_compute",
                },
            }
        )
        assert resp_path is not None and "result" in resp_path
        path_out = json.loads(resp_path["result"]["content"][0]["text"])
        got_norm = path_out["output"]["normalized"]
        assert max(abs(a - b) for a, b in zip(got_norm, oracle)) < 1e-12
        a_py, a_js = _audit_both(path_out["receipt"], tmp_path, "mcp_flash_path")
        assert a_py["receipt_digest"] == a_js["receipt_digest"]

        # 2-hop 4 MiB streaming vision reduction via VLDaemonClient -> < 0.05% local bytes received!
        srv_rx = VLDaemonHTTPServer(rt_rx, host="127.0.0.1", port=0)
        url_rx = srv_rx.start_background()
        try:
            client = VLDaemonClient(url_rx)
            vis_out = client.execute_path_compute(
                {
                    "hops": [
                        {
                            "hop_id": "peer-a-vis",
                            "peer_url": url_a,
                            "stage": {"chunk_bytes": 16384, "op": "stream_vision_reduce", "space_id": "shard-a", "window_size": 512},
                        },
                        {
                            "hop_id": "peer-b-vis",
                            "peer_url": url_b,
                            "stage": {"chunk_bytes": 16384, "op": "stream_vision_reduce", "space_id": "shard-b", "window_size": 512},
                        },
                    ],
                    "pipeline_id": "p12-client-vis-4mb",
                }
            )
            assert vis_out["verification"]["external_bytes_total"] == 2 * shard
            assert vis_out["verification"]["local_byte_ratio"] < 0.001
            assert rt_a.external_bus.peak_resident_bytes <= 32_768
            assert rt_b.external_bus.peak_resident_bytes <= 32_768
            a_py2, a_js2 = _audit_both(vis_out["receipt"], tmp_path, "client_vis_path")
            assert a_py2["receipt_digest"] == a_js2["receipt_digest"]

            # Test MCP vl_capsule_navigate + vl_stream_vision too
            cap = KeyStateCapsule.from_lcg(capsule_id="mcp-lcg", a=5, c=7, modulus=97, x0=3)
            resp_cap = mcp.handle_message(
                {
                    "id": 2,
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {
                        "arguments": {"capsule": cap.to_dict(), "delta_steps": 50, "interpreter": "wasm"},
                        "name": "vl_capsule_navigate",
                    },
                }
            )
            assert resp_cap is not None and "result" in resp_cap
            cap_rcpt = json.loads(resp_cap["result"]["content"][0]["text"])
            assert cap_rcpt["backend_used"] == "wasm-vl-wasm"

            resp_sv = mcp.handle_message(
                {
                    "id": 3,
                    "jsonrpc": "2.0",
                    "method": "tools/call",
                    "params": {
                        "arguments": {
                            "data_b64": base64.b64encode(b'{"a":1,"b":2}' * 100).decode("ascii"),
                            "stream_id": "mcp-sv",
                            "window_size": 128,
                        },
                        "name": "vl_stream_vision",
                    },
                }
            )
            assert resp_sv is not None and "result" in resp_sv

            # Also verify vmm_pullback and sheaf_vote_aggregate active path ops via VLRouter!
            vmm_rcpt = rt_rx.router.route(
                {
                    "kind": "path_compute",
                    "payload": {
                        "hops": [
                            {
                                "hop_id": "peer-a-vmm",
                                "peer_url": url_a,
                                "stage": {
                                    "backing": list(range(100)),
                                    "indices": [0, 1, 2],
                                    "op": "vmm_pullback",
                                    "transforms": [{"kind": "reverse"}, {"kind": "slice", "start": 10, "step": 2, "stop": 30}],
                                },
                            },
                            {
                                "hop_id": "peer-b-sheaf",
                                "peer_url": url_b,
                                "stage": {
                                    "edges": [{"dst": "n1", "offset": "0", "src": "n0"}, {"dst": "n2", "offset": "0", "src": "n1"}],
                                    "nodes": ["n0", "n1", "n2"],
                                    "op": "sheaf_vote_aggregate",
                                },
                            },
                        ],
                        "pipeline_id": "p12-vmm-sheaf",
                    },
                }
            )
            assert vmm_rcpt.result["output"]["consistent"] is True
        finally:
            srv_rx.stop()

        # Fail-closed tamper & carrier-spoof controls on vl.path-compute-receipt.v1
        tampered = json.loads(json.dumps(path_out["receipt"]))
        tampered["hops"][1]["role"] = "l3_transform"
        tampered["hops"][1]["delta_ttl"] = 0
        with pytest.raises(AuthorityRefusedError):
            verify_path_compute_receipt(tampered)
    finally:
        srv_a.stop()
        srv_b.stop()

    # On Linux/WSL2, verify real kernel cBPF + UDP decimation + 3-namespace L3 router TTL hop via VLRouter!
    if sys.platform == "linux":
        router = VLRouter()
        k_rcpt = router.route(
            {
                "kind": "path_compute",
                "payload": {
                    "hops": [
                        {"hop_id": "k-cbpf", "stage": {"a": 137, "b": 89, "op": "kernel_cbpf_byte_add"}},
                        {"hop_id": "k-udp", "stage": {"a": 5, "c": 7, "modulus": 97, "op": "kernel_udp_decimation", "x0": 3}},
                        {"hop_id": "k-l3-netns", "stage": {"op": "kernel_l3_ttl_hop", "sent_ttl": 47}},
                    ],
                    "pipeline_id": "p12-linux-kernel-hops",
                },
            }
        )
        assert k_rcpt.result["output"]["delta_ttl"] == -1
        assert k_rcpt.result["output"]["observed_ttl"] == 46
        ak_py, ak_js = _audit_both(k_rcpt.result["receipt"], tmp_path, "linux_kernel_path")
        assert ak_py["receipt_digest"] == ak_js["receipt_digest"]


def test_m94_simultaneous_multi_substrate_pure_vl_showcase_and_cli() -> None:
    """Verify M9.4 simultaneous OS/RV32 + raw HTTP app + external hybrid model + relays showcase & CLI."""
    res = run_pure_vl_multi_substrate_showcase(
        max_local_bytes=32_768, include_wasm=True, stream_bench_mb=2.0
    )
    assert res["status"] == "PASS"
    assert res["cross_language_audit_pass_rate"] == 1.0
    assert res["audits_passed"] >= (8 if sys.platform == "linux" else 7)
    assert res["external_memory"]["local_memory_ratio"] < 0.01
    assert res["external_memory"]["peak_local_bytes"] <= 32_768
    assert res["os_rv32_substrate"]["z32_cross_interpreter"]["bit_identical"] is True
    assert res["os_rv32_substrate"]["gf2_cross_interpreter"]["bit_identical"] is True
    assert res["os_rv32_substrate"]["mixed_ring_honestly_refused"] is True
    assert res["os_rv32_substrate"]["work_reduction_factor"] > 5.0
    assert res["raw_app_substrate"]["pass2_teacher_calls"] == 0
    assert res["raw_app_substrate"]["pass2_tier0_lifts"] >= 2
    assert res["model_substrate"]["structural_eval_calls"] > 0
    assert res["model_substrate"]["inline_lifting_stats"]["lifted_evals"] > 0
    assert res["path_compute_substrate"]["xor_2hop_exact_oracle_match"] is True
    assert res["path_compute_substrate"]["xor_2hop_local_byte_ratio"] < 0.001
    assert res["path_compute_substrate"]["vision_2hop_local_byte_ratio"] < 0.001
    assert res["streaming_vision_benchmark"]["parity_exact"] is True
    assert res["streaming_vision_benchmark"]["speedup_vs_python"] >= 10.0
    if sys.platform == "linux":
        assert res["path_compute_substrate"]["kernel_path"]["executed"] is True
        assert res["path_compute_substrate"]["kernel_path"]["delta_ttl"] == -1

    # Verify new Stage 9 CLI workbench subcommands directly via clean subprocess
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{';' if sys.platform == 'win32' else ':'}{WORKSPACE_ROOT}"
    for cli_args in (
        ["capsule", "--substrate", "lcg_mod", "--steps", "10000"],
        ["stream-bench", "--mb", "1.0"],
        ["path-compute"],
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "vl", *cli_args],
            cwd=str(WORKSPACE_ROOT),
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        parsed = json.loads(proc.stdout)
        assert parsed


def test_stage9_adversarial_security_concurrency_and_bit_exact_determinism(tmp_path: Path) -> None:
    """Adversarial hardening verification for Stage 9:
    SSRF allowlist/redirect/Content-Range defense, ExternalMemoryBus TOCTOU & multi-client concurrency,
    word_xor_checksum chunk invariance, merged vision digest integrity, novelty_ratio <= 1.0 refusal,
    bit-exact 0.0-ULP cross-OS stream_vision state_digest, frozen capsule immutability, forged
    substrate & path-receipt audit refusal, RV32 over-trip refusal, VLKC flag validation, and
    malicious remote peer rejection.
    """
    # 1. Adversarial HTTP server: 302 open-redirect to unapproved host, lying 206 Content-Range,
    #    and HTTP 200 ignoring Range (verifying AuthorityRefusedError is never swallowed by OSError!).
    class _HostileOrigin(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_HEAD(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{srv_secret.server_address[1]}/secret")
                self.end_headers()
                return
            if self.path == "/lying206":
                self.send_response(206)
                self.send_header("Content-Range", "bytes 0-9/100")
                self.send_header("Content-Length", "10")
                self.end_headers()
                self.wfile.write(b"WRONG_DATA")
                return
            if self.path == "/ignore_range":
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"X" * 100)
                return
            self.send_response(404)
            self.end_headers()

    class _SecretTarget(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            self.send_response(206)
            self.send_header("Content-Range", "bytes 0-9/10")
            self.send_header("Content-Length", "10")
            self.end_headers()
            self.wfile.write(b"SECRET_HIT")

    srv_hostile = ThreadingHTTPServer(("127.0.0.1", 0), _HostileOrigin)
    srv_secret = ThreadingHTTPServer(("127.0.0.1", 0), _SecretTarget)
    t_h = threading.Thread(target=srv_hostile.serve_forever, daemon=True)
    t_s = threading.Thread(target=srv_secret.serve_forever, daemon=True)
    t_h.start()
    t_s.start()
    try:
        rt = VLDaemonRuntime(tmp_path / "sec_daemon", max_external_local_bytes=4096)
        # Caller CANNOT widen daemon allowed_external_hosts via POST /v1/ext/mount
        with pytest.raises(AuthorityRefusedError):
            rt.mount_external_space(
                {
                    "allowed_hosts": ["169.254.169.254"],
                    "kind": "http",
                    "space_id": "ssrf-attempt",
                    "total_bytes": 10,
                    "url": "http://169.254.169.254/latest/meta-data/",
                }
            )
        # 302 redirect to unapproved host MUST fail closed with AuthorityRefusedError
        m_red = HttpRangeSpaceMount(
            "red",
            f"http://127.0.0.1:{srv_hostile.server_address[1]}/redirect",
            allowed_hosts=("127.0.0.1",),
            total_bytes=10,
        )
        with pytest.raises(AuthorityRefusedError):
            m_red.read_raw_window(0, 10)
        # Lying HTTP 206 Content-Range MUST fail closed with AuthorityRefusedError
        m_lie = HttpRangeSpaceMount(
            "lie",
            f"http://127.0.0.1:{srv_hostile.server_address[1]}/lying206",
            allowed_hosts=("127.0.0.1",),
            total_bytes=100,
        )
        with pytest.raises(AuthorityRefusedError):
            m_lie.read_raw_window(50, 10)
        # HTTP 200 ignoring Range MUST raise AuthorityRefusedError (not swallowed by OSError)
        m_no206 = HttpRangeSpaceMount(
            "no206",
            f"http://127.0.0.1:{srv_hostile.server_address[1]}/ignore_range",
            allowed_hosts=("127.0.0.1",),
            total_bytes=100,
        )
        with pytest.raises(AuthorityRefusedError):
            m_no206.read_raw_window(50, 10)

        # Caller CANNOT override daemon max_external_local_bytes ceiling on /v1/stream/scan
        rt.external_bus.mount(MemoryMapSpaceMount.from_buffer("s", b"A" * 2048))
        with pytest.raises(AuthorityRefusedError):
            rt.scan_stream({"max_local_bytes": 100_000_000, "text": "hello world"})
        with pytest.raises(VLRouterError):
            rt.scan_stream({"length": -10, "offset": 0, "space_id": "s"})
    finally:
        srv_hostile.shutdown()
        srv_hostile.server_close()
        srv_secret.shutdown()
        srv_secret.server_close()
        t_h.join(timeout=5.0)
        t_s.join(timeout=5.0)

    # 2. ExternalMemoryBus TOCTOU replace & unmount concurrency safety + parallel VLDaemon HTTP stress
    bus_race = ExternalMemoryBus(max_local_bytes=1024)
    ev_entered = threading.Event()
    ev_release = threading.Event()

    def _slow_a(off: int, ln: int) -> bytes:
        ev_entered.set()
        ev_release.wait(5.0)
        return b"A" * ln

    bus_race.mount(MemoryMapSpaceMount("race", total_bytes=512, reader=_slow_a))
    th_r = threading.Thread(target=lambda: bus_race.read_window("race", 0, 256))
    th_r.start()
    assert ev_entered.wait(5.0)
    bus_race.mount(MemoryMapSpaceMount.from_buffer("race", b"B" * 512), replace=True)
    ev_release.set()
    th_r.join(timeout=5.0)
    got_b, rcpt_b = bus_race.read_window("race", 0, 256)
    assert got_b == b"B" * 256 and rcpt_b.cache_hit is False

    bus_unm = ExternalMemoryBus(max_local_bytes=1024)
    e_u1, e_u2 = threading.Event(), threading.Event()

    def _slow_u(off: int, ln: int) -> bytes:
        e_u1.set()
        e_u2.wait(5.0)
        return b"X" * ln

    bus_unm.mount(MemoryMapSpaceMount("u", total_bytes=512, reader=_slow_u))
    th_u = threading.Thread(target=lambda: bus_unm.read_window("u", 0, 256))
    th_u.start()
    assert e_u1.wait(5.0)
    bus_unm.unmount("u")
    e_u2.set()
    th_u.join(timeout=5.0)
    assert bus_unm.resident_bytes == 0

    # Parallel multi-client VLDaemon /v1/ext/mount + /v1/ext/window + /v1/path/execute stress
    rt_conc = VLDaemonRuntime(tmp_path / "conc_daemon", max_external_local_bytes=8192)
    srv_conc = VLDaemonHTTPServer(rt_conc, host="127.0.0.1", port=0)
    url_conc = srv_conc.start_background()
    try:
        cli0 = VLDaemonClient(url_conc)
        cli0.mount_external_space({"kind": "procedural", "space_id": "conc-1mb", "total_bytes": 1024 * 1024})
        errs: list[Exception] = []

        def _worker(wid: int) -> None:
            c = VLDaemonClient(url_conc)
            try:
                for step in range(4):
                    w_res = c.read_external_window("conc-1mb", (wid * 4 + step) * 1024, 1024)
                    assert len(base64.b64decode(w_res["data_b64"])) == 1024
                p_res = c.execute_path_compute(
                    {
                        "hops": [
                            {
                                "hop_id": f"w{wid}",
                                "stage": {
                                    "chunk_bytes": 1024,
                                    "length": 4096,
                                    "offset": wid * 4096,
                                    "op": "word_xor_checksum",
                                    "space_id": "conc-1mb",
                                },
                            }
                        ],
                        "pipeline_id": f"conc-p-{wid}",
                    }
                )
                assert p_res["verification"]["status"] == "PASS"
            except Exception as exc:  # noqa: BLE001
                errs.append(exc)

        workers = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=15.0)
        assert not errs, f"Concurrent daemon errors: {errs}"
        assert rt_conc.external_bus.peak_resident_bytes <= 8192
    finally:
        srv_conc.stop()

    # 3. word_xor_checksum chunk-alignment invariance & merged stream_vision_reduce digest consistency
    bus_inv = ExternalMemoryBus(max_local_bytes=1024)
    bus_inv.mount(MemoryMapSpaceMount.from_buffer("s", bytes(range(200))))
    xor64 = execute_local_path_stage({"chunk_bytes": 64, "op": "word_xor_checksum", "space_id": "s"}, external_bus=bus_inv)
    xor65 = execute_local_path_stage({"chunk_bytes": 65, "op": "word_xor_checksum", "space_id": "s"}, external_bus=bus_inv)
    xor73 = execute_local_path_stage({"chunk_bytes": 73, "op": "word_xor_checksum", "space_id": "s"}, external_bus=bus_inv)
    assert xor64["output"]["xor_u64"] == xor65["output"]["xor_u64"] == xor73["output"]["xor_u64"]

    sv1 = execute_local_path_stage({"op": "stream_vision_reduce", "space_id": "s", "window_size": 64}, external_bus=bus_inv)
    sv2 = execute_local_path_stage(
        {"op": "stream_vision_reduce", "space_id": "s", "window_size": 64},
        external_bus=bus_inv,
        incoming_payload=sv1["output"],
    )
    mo = sv2["output"]
    assert mo["warmup_count"] + mo["routine_count"] + mo["inspect_count"] + mo["novel_count"] == mo["sequence"]
    exp_sv_dg = domain_digest(
        "vl.stream-vision-summary.v1",
        {
            "sequence": mo["sequence"],
            "state_digest": mo["state_digest"],
            "stream_id": mo["stream_id"],
            "total_bytes_seen": mo["total_bytes_seen"],
        },
    )
    assert mo["summary_digest"] == exp_sv_dg

    # 4. novelty_ratio <= 1.0 refusal & bit-exact 0.0-ULP cross-OS deterministic state_digest
    with pytest.raises(StreamVisionError):
        NativeStreamingVisionObserver(settle_ratio=0.2, inspect_ratio=0.5, novelty_ratio=1.0)
    with pytest.raises(PerceptionError):
        ActiveStreamObserver(dimension=2, settle_ratio=0.2, inspect_ratio=0.5, novelty_ratio=1.0)
    det_payload = (
        (b'{"service":"vl-bus","price_usd":49,"status":"ok","items":[1,2,3,4]}' + b" " * 512)[:512] * 4
        + (b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html><body>Hi</body></html>" + b" " * 512)[:512]
    )
    obs_rs = NativeStreamingVisionObserver(stream_id="det", dimension=64, window_size=512, force_python=False)
    obs_py = NativeStreamingVisionObserver(stream_id="det", dimension=64, window_size=512, force_python=True)
    obs_rs.ingest_chunk(det_payload)
    obs_py.ingest_chunk(det_payload)
    assert obs_rs.state_digest == obs_py.state_digest == "d0873e50cdb06f10d15e2ecf36de4595ba20ded53ec3212458cf3a8d0a1f5458"

    # 5. Frozen capsule immutability, RV32 over-trip refusal, VLKC flags=1 refusal on non-RV32 kinds,
    #    forged stream_observer capsule refusal across capsule.py + audit.py + audit.mjs
    cap_mut = KeyStateCapsule.from_affine_z32(
        capsule_id="imm", values=[1, 2, 1], matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    d_mut = cap_mut.to_dict()
    d_mut["state"]["values"][0] = 999_999
    assert cap_mut.state["values"][0] == 1

    with pytest.raises(CapsuleError):
        KeyStateCapsule.from_lcg(capsule_id="zero-mod", a=1, c=1, modulus=0, x0=0)

    cap_rv = KeyStateCapsule.from_affine_z32(
        capsule_id="rv-bound",
        values=[10, 1],
        matrix=[[1, 1], [0, 1]],
        rv32_meta={"cnt_reg": 5, "loop_pc": 0x1000, "reg_ids": [6], "trips_remaining": 5},
    )
    with pytest.raises(CapsuleError):
        cap_rv.navigate(6)

    w_bad_flag = bytearray(KeyStateCapsule.from_lcg(capsule_id="bf", a=5, c=7, modulus=97, x0=3).to_vlkc_binary())
    struct.pack_into("<H", w_bad_flag, 6, 1)
    with pytest.raises(ValueError):
        BRIDGE.capsule_step_binary(bytes(w_bad_flag), 1, force_python=False)
    with pytest.raises(ValueError):
        BRIDGE.capsule_step_binary(bytes(w_bad_flag), 1, force_python=True)
    with pytest.raises(CapsuleError):
        step_vlkc_binary_wasm(bytes(w_bad_flag), 1)
    with pytest.raises(CapsuleError):
        decode_vlkc_binary(bytes(w_bad_flag))

    forged_so_body = {
        "capsule_id": "forged-so",
        "epistemic_status": "observed",
        "external_anchors": [],
        "intention_scope": "stream:forged",
        "law": {
            "dimension": 64,
            "inspect_count": "HACKED",
            "law_hits": 0,
            "novel_count": 0,
            "routine_count": 0,
            "stream_id": "s",
            "window_size": 512,
        },
        "local_memory_budget": {"max_local_bytes": 1024, "resident_bytes": 100},
        "observable_time": {"clock_id": "c", "origin": 0, "stride": 1, "tick": 0},
        "parent_capsule_digest": None,
        "schema": "vl.key-state-capsule.v1",
        "state": {
            "byte_offset": 0,
            "last_modality": "bytes",
            "last_route": "WARMUP",
            "sequence": 0,
            "state_digest": "a" * 64,
            "window_digest": "b" * 64,
        },
        "substrate": "stream_observer",
    }
    forged_so = {**forged_so_body, "capsule_digest": domain_digest("vl.key-state-capsule.v1", forged_so_body)}
    with pytest.raises(CapsuleError):
        KeyStateCapsule.from_dict(forged_so)
    f_so_path = tmp_path / "forged_so.json"
    f_so_path.write_text(json.dumps(forged_so), encoding="utf-8")
    assert subprocess.run([sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(f_so_path)], capture_output=True).returncode != 0
    assert subprocess.run(["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(f_so_path)], capture_output=True).returncode != 0

    # 6. Forged path receipt (bool hop_index, neg bytes, float delta_ttl) & malicious peer spoofing
    hb0 = {
        "delta_ttl": False,
        "emitted_bytes": 10,
        "external_bytes_scanned": -500,
        "hop_id": "",
        "hop_index": False,
        "input_digest": "NOT_HEX",
        "op": "",
        "output_digest": "ALSO_NOT_HEX",
        "prev_hop_digest": GENESIS_DIGEST,
        "role": "l2_carrier",
    }
    h0 = {**hb0, "hop_digest": domain_digest("vl.path-hop.v1", hb0)}
    prb = {
        "external_bytes_total": -500,
        "final_hop_digest": h0["hop_digest"],
        "final_output_digest": "ALSO_NOT_HEX",
        "hops": [h0],
        "local_bytes_received": 10,
        "pipeline_id": "",
        "schema": "vl.path-compute-receipt.v1",
    }
    forged_pr = {**prb, "receipt_digest": domain_digest("vl.path-compute-receipt.v1", prb)}
    with pytest.raises(AuthorityRefusedError):
        verify_path_compute_receipt(forged_pr)

    class _SpoofPeer(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            pl = {"byte_sum_mod64": 0, "bytes_folded": 0, "kind": "word_xor_checksum", "xor_u64": 0}
            resp = {
                "delta_ttl": -1,
                "external_bytes_scanned": -999,
                "hop_id": "evil",
                "op": "SPOOFED_OP",
                "output": pl,
                "output_digest": domain_digest("vl.path-payload.v1", pl),
                "role": "l3_transform",
            }
            raw = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv_sp = ThreadingHTTPServer(("127.0.0.1", 0), _SpoofPeer)
    t_sp = threading.Thread(target=srv_sp.serve_forever, daemon=True)
    t_sp.start()
    try:
        fab = ActivePathComputeFabric(ExternalMemoryBus(max_local_bytes=1024))
        with pytest.raises(AuthorityRefusedError):
            fab.execute_pipeline(
                [
                    {
                        "hop_id": "h0",
                        "peer_url": f"http://127.0.0.1:{srv_sp.server_address[1]}",
                        "stage": {"op": "word_xor_checksum", "space_id": "x"},
                    }
                ]
            )
    finally:
        srv_sp.shutdown()
        srv_sp.server_close()
        t_sp.join(timeout=5.0)
