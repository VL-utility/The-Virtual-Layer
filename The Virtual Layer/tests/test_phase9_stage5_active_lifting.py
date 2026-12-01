r"""Phase 9 — Stage 5 Active Structural Perception, M5.1 4-Bit CUDA Kernels & LRU VRAM Pool,
Universal Wire Codecs & 2026 Frontier Primitives, Five-Tier Model-to-VL Lifting,
and Stage 6 Sheaf-Audited Multi-Model Distillation into a Raw-Format Native VL Student.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

try:
    import torch as _torch
except ImportError:
    _torch = None

from adapters.cuda import (
    CUDA_BRIDGE,
    VramResidentPool,
    quantize_fp4_e2m1_grouped,
    quantize_i4_grouped,
)
from adapters.intelligence import IntelligenceError, pack_safetensors_bytes
from adapters.intelligence.inference import (
    ShardedSafetensorsRangeMemory,
    build_precision_enclosure_bundle,
)
from adapters.intelligence.lifting_and_distill import (
    MultiModelTraceHarvester,
    RawFormatVLStudent,
    VirtualLayerModelLifter,
    verify_student_action_admissibility,
)
from adapters.intelligence.weight_store import (
    ProceduralGroundWeightProvider,
    StructuralLinearOperator,
    UniversalHttpWeightProvider,
    decode_wire_tensor,
    inspect_model_architecture,
    realize_causal_conv1d_step,
    realize_gated_deltanet_step,
    realize_mhc_residual,
    realize_shortconv_step,
)
from vl.authority import EffectLedger, ReceiverHypervisor
from vl.canonical import sha256_hex
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.ground import NavigationCostVector
from vl.mcp_server import VLMcpServer
from vl.perception import (
    ActiveStreamObserver,
    CausalModelStateJournal,
    ModelGroundContract,
    ModelStateRefusedError,
    ModelStateSnapshotV2,
    ModelStateTensorRef,
    PerceptionError,
    StreamRoute,
    check_action_sufficiency,
    check_fiber_factorization,
    inspect_raw_artifact,
    observe_raw_artifact,
)
from vl.store import DiskPageSpace

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# 1. Raw-Format Face-Value Structural Perception & Active Stream Observer
# ============================================================================


def test_raw_format_perception_and_security_controls() -> None:
    # Raw HTTP wire response containing inert HTML + script tag + interactive link
    raw_http_html = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n"
        b"X-VL-Trace: active\r\n\r\n"
        b"<!doctype html><html><body>"
        b"<script>alert('must_never_run')</script>"
        b"<a href='https://example.com/next'>Next Page</a>"
        b"<form action='/submit' method='POST'><input name='q'/><button>Go</button></form>"
        b"</body></html>"
    )
    obs_http = observe_raw_artifact(raw_http_html, source="wire://example.com/")
    assert obs_http.modality == "http"
    assert obs_http.metadata["status_code"] == 200
    assert obs_http.metadata["body_modality"] == "html"
    assert any(u.features.get("html.is_interactive", 0.0) == 1.0 for u in obs_http.units)
    assert any(u.features.get("html.is_script_inert", 0.0) == 1.0 for u in obs_http.units)

    # Raw HTML directly verifies inert metadata guarantees
    obs_html = observe_raw_artifact(
        "<html><body><a href='https://example.com'>Link</a><script>bad()</script></body></html>",
        source="page.html",
    )
    assert obs_html.modality == "html"
    assert obs_html.metadata["scripts_executed"] is False
    assert obs_html.metadata["resources_fetched"] is False

    # Raw JSON, CSV table, plain text, and opaque/empty binary
    obs_json = observe_raw_artifact(b'{"status":"ok","items":[1,2,3]}', source="api.json")
    assert obs_json.modality == "json"
    assert len(obs_json.units) >= 6

    obs_csv = observe_raw_artifact(b"id,score,label\n1,0.95,alpha\n2,0.12,beta\n", source="data.csv")
    assert obs_csv.modality == "table"
    assert obs_csv.metadata["row_count"] == 3

    obs_text = observe_raw_artifact(b"line one normal\nline two normal\nERR: CRITICAL 99999!!!\n", source="app.log")
    assert obs_text.modality == "text"

    obs_bin = observe_raw_artifact(bytes(range(256)) * 3, source="blob.bin")
    assert obs_bin.modality == "bytes"
    assert len(obs_bin.units) == 2

    obs_empty = observe_raw_artifact(b"", source="empty.bin")
    assert obs_empty.modality == "bytes"
    assert len(obs_empty.units) == 1

    # Negative controls: strict JSON refuses NaN and duplicate keys
    with pytest.raises(PerceptionError):
        observe_raw_artifact(b'{"a": NaN}', modality="json")
    with pytest.raises(PerceptionError):
        observe_raw_artifact(b'{"k": 1, "k": 2}', modality="json")

    # End-to-end active attention inspection prioritizes structural deviation
    report = inspect_raw_artifact(raw_http_html, source="wire://example.com/", dimension=32, top_k=4)
    assert report["modality"] == "http"
    assert len(report["attention"]["targets"]) == 4


def test_active_stream_observer_routing_settlement_and_snapshot_guards() -> None:
    obs = ActiveStreamObserver(dimension=16, stream_id="layer-hidden-stream", min_observations=5, settle_after=4)
    base_vec = [1.0 if i % 2 == 0 else -0.5 for i in range(16)]
    first = obs.observe_vector(base_vec, unit_id="t0")
    assert first.route == StreamRoute.WARMUP
    assert first.settled is False

    # Feed stable sequence -> must transition to ROUTINE and settle
    for t in range(1, 10):
        perturbed = [v + 1e-4 * ((t + i) % 3 - 1) for i, v in enumerate(base_vec)]
        st = obs.observe_vector(perturbed, unit_id=f"t{t}")
    assert st.route == StreamRoute.ROUTINE
    assert st.settled is True

    # Save snapshot before abrupt regime shift
    snap = obs.state_dict()
    obs_clone = ActiveStreamObserver(dimension=16, stream_id="layer-hidden-stream", min_observations=5, settle_after=4)
    obs_clone.load_state_dict(snap)

    # Abrupt orthogonal shift -> MUST route NOVEL and unsettle identically on original & restored clone
    novel_vec = [-1.0 if i >= 8 else 0.0 for i in range(16)]
    step_orig = obs.observe_vector(novel_vec, unit_id="shift")
    step_clone = obs_clone.observe_vector(novel_vec, unit_id="shift")
    assert step_orig.route == StreamRoute.NOVEL
    assert step_orig.settled is False
    assert step_orig.residual == pytest.approx(step_clone.residual, rel=0.0, abs=1e-12)

    # Negative controls: snapshot tampering refused
    bad_stream = {**snap, "stream_id": "hijacked"}
    with pytest.raises(PerceptionError):
        obs_clone.load_state_dict(bad_stream)
    bad_nan = {**snap, "fast_state": [float("nan")] * 16}
    with pytest.raises(PerceptionError):
        obs_clone.load_state_dict(bad_nan)


def test_causal_model_state_v2_cas_lineage_and_corruption_refusal(tmp_path: Path) -> None:
    ps = DiskPageSpace(tmp_path / "pagespace")
    contract = ModelGroundContract(
        model_id="Qwen/Qwen3.8-Flash-Next-FP8",
        revision="pinned-abc123",
        architecture={"model_type": "qwen4_exp"},
        tensor_descriptors={"layers.0.linear_attn": {"dtype": "F8_E4M3", "shape": [2560, 2560]}},
    )
    journal = CausalModelStateJournal(ps)

    s0_arr = np.linspace(-1.0, 1.0, 16 * 16, dtype=np.float64).reshape(16, 16)
    c0_arr = np.zeros((3, 32), dtype=np.float64)
    t_rec0 = ModelStateTensorRef.from_bytes("layer0.gdn.recurrent", "F64", (16, 16), s0_arr.tobytes(), ps)
    t_conv0 = ModelStateTensorRef.from_bytes("layer0.gdn.conv_hist", "F64", (3, 32), c0_arr.tobytes(), ps)

    snap0 = ModelStateSnapshotV2(
        model_ground_digest=contract.ground_digest,
        sequence_id="seq-01",
        state_kind="recurrent",
        position=0,
        input_prefix_digest=sha256_hex(b"tok:1"),
        realizer_id="vl.gdn.realizer.v1",
        tensors=(t_rec0, t_conv0),
        parent_snapshot_digest=None,
        runtime_cursor={"head_id": 0, "step": 0},
    )
    dg0 = journal.put_snapshot(snap0, expected_head_digest=None)
    assert journal.head_digest(contract.ground_digest, "seq-01", "recurrent") == dg0

    # Child snapshot pos=1 advances CAS cleanly
    s1_arr = s0_arr * 0.9 + 0.1
    t_rec1 = ModelStateTensorRef.from_bytes("layer0.gdn.recurrent", "F64", (16, 16), s1_arr.tobytes(), ps)
    snap1 = ModelStateSnapshotV2(
        model_ground_digest=contract.ground_digest,
        sequence_id="seq-01",
        state_kind="recurrent",
        position=1,
        input_prefix_digest=sha256_hex(b"tok:1,2"),
        realizer_id="vl.gdn.realizer.v1",
        tensors=(t_rec1, t_conv0),
        parent_snapshot_digest=dg0,
        runtime_cursor={"head_id": 0, "step": 1},
    )
    dg1 = journal.put_snapshot(snap1, expected_head_digest=dg0)

    # Restore & bounded range / chunk streaming parity
    restored = journal.restore(dg1)
    rebuilt = b"".join(restored.iter_tensor_chunks("layer0.gdn.recurrent", chunk_size=512))
    assert rebuilt == s1_arr.tobytes()
    assert restored.read_tensor_range("layer0.gdn.recurrent", 16, 64) == s1_arr.tobytes()[16:80]

    # Negative controls: stale CAS head, oversized range read, and CAS page tamper refused!
    with pytest.raises(ModelStateRefusedError):
        journal.put_snapshot(snap1, expected_head_digest=dg0)
    with pytest.raises(ModelStateRefusedError):
        restored.read_tensor_range("layer0.gdn.recurrent", 0, 65_537)
    # Tamper a physical on-disk page -> restore MUST fail closed!
    bad_page = t_rec1.page_digests[0]
    page_path = ps.pages_dir / bad_page[:2] / f"{bad_page}.vlpage"
    raw_file = bytearray(page_path.read_bytes())
    raw_file[-1] ^= 0xFF
    page_path.write_bytes(bytes(raw_file))
    ps._lru.clear()
    with pytest.raises(Exception):  # AuthorityRefusedError / ModelStateRefusedError
        journal.restore(dg1)


def test_causal_model_state_range_reads_and_streaming_never_materialize_full_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vl.perception as perception_module
    from vl.authority import PAGE_SIZE_BYTES

    page_space = DiskPageSpace(tmp_path / "large-causal-pages", max_cache_pages=0)
    model = ModelGroundContract(
        model_id="test/large-causal-state",
        revision="pinned-large-state",
        architecture={"model_type": "causal-state-fixture"},
        tensor_descriptors={},
    )
    journal = CausalModelStateJournal(page_space)
    raw = bytes((index * 37 + 11) & 0xFF for index in range(PAGE_SIZE_BYTES * 128 + 173))
    tensor = ModelStateTensorRef.from_bytes(
        "layer0.recurrent.large", "U8", (len(raw),), raw, page_space
    )
    snapshot = ModelStateSnapshotV2(
        model_ground_digest=model.ground_digest,
        sequence_id="large-range-seq",
        state_kind="recurrent",
        position=0,
        input_prefix_digest=sha256_hex(b"large-state-genesis"),
        realizer_id="vl.causal.range-test.v1",
        tensors=(tensor,),
        parent_snapshot_digest=None,
        runtime_cursor={"position": 0, "fixture": "bounded-page-read"},
    )
    snapshot_digest = journal.put_snapshot(snapshot, expected_head_digest=None)
    restored = journal.restore(snapshot_digest)

    # Any regression to the former join-all-pages helper must fail this test.
    def refuse_full_materialization(*_args, **_kwargs):
        raise AssertionError("bounded state access attempted full-blob materialization")

    monkeypatch.setattr(perception_module, "_pagespace_get_blob", refuse_full_materialization)

    offset = PAGE_SIZE_BYTES * 47 + 401
    length = PAGE_SIZE_BYTES * 3 + 17
    page_space.disk_reads = 0
    actual = restored.read_tensor_range("layer0.recurrent.large", offset, length)
    assert actual == raw[offset : offset + length]
    assert page_space.disk_reads == 4  # only the four intersecting pages were touched

    page_space.disk_reads = 0
    chunks = list(restored.iter_tensor_chunks("layer0.recurrent.large", chunk_size=8191))
    assert b"".join(chunks) == raw
    assert chunks and max(map(len, chunks)) <= 8191
    assert all(len(chunk) == 8191 for chunk in chunks[:-1])
    assert page_space.disk_reads == len(tensor.page_digests)

    # Full verification is still available, but now hashes incrementally.
    page_space.disk_reads = 0
    assert restored.verify_tensor("layer0.recurrent.large") == tensor.content_sha256
    assert page_space.disk_reads == len(tensor.page_digests)


def test_causal_model_state_page_manifest_rejects_missing_or_extra_pages() -> None:
    from dataclasses import replace
    from vl.authority import PageSpace

    tensor = ModelStateTensorRef.from_bytes("empty", "U8", (0,), b"", PageSpace())
    with pytest.raises(ModelStateRefusedError, match="page manifest"):
        replace(tensor, page_digests=())
    with pytest.raises(ModelStateRefusedError, match="page manifest"):
        replace(tensor, page_digests=tensor.page_digests * 2)


def test_lean_grounded_fiber_factorization_and_action_sufficiency() -> None:
    states = list(range(8))
    # Factorable: f(s) = s % 2 factors through q(s) = s % 4
    pos = check_fiber_factorization(states, lambda s: s % 4, lambda s: s % 2)
    assert pos["sufficient"] is True
    assert pos["fiber_count"] == 4
    for s in states:
        assert pos["factored_map"][s % 4] == s % 2

    # Non-factorable: f(s) = s % 4 does NOT factor through q(s) = s % 2 -> emits exact counterexample!
    neg = check_fiber_factorization(states, lambda s: s % 2, lambda s: s % 4)
    assert neg["sufficient"] is False
    cx = neg["counterexample"]
    assert cx["state_a"] % 2 == cx["state_b"] % 2
    assert cx["target_a"] != cx["target_b"]

    # Action sufficiency positive vs negative
    act_pos = check_action_sufficiency(
        states,
        lambda s: s % 2,
        lambda s: ("act_even", "act_shared") if s % 2 == 0 else ("act_odd", "act_shared"),
    )
    assert act_pos["sufficient"] is True
    assert act_pos["policy"][0] in ("act_even", "act_shared")

    act_neg = check_action_sufficiency(
        states,
        lambda s: s % 2,
        lambda s: ("act_a",) if s < 4 else ("act_b",),
    )
    assert act_neg["sufficient"] is False
    assert act_neg["failing_observation"] in (0, 1)


# ============================================================================
# 2. M5.1 Group-128 INT4 & Native FP4 (E2M1) CUDA Kernels + VramResidentPool
# ============================================================================


def test_cuda_m51_int4_g128_and_fp4_e2m1_parity_abi_bounds_and_vram_lru_stress() -> None:
    rng = np.random.default_rng(2026)
    # Include odd non-multiple-of-128 K=263 AND standard K=512!
    for k_in in (263, 512):
        n_out = 96
        w = (rng.standard_normal((n_out, k_in)) * 0.4).astype(np.float32)
        x_gemv = rng.standard_normal((3, k_in)).astype(np.float32)    # M <= 4 warp GEMV
        x_tiled = rng.standard_normal((19, k_in)).astype(np.float32)  # M > 4 tiled GEMM

        _, _, deq_i4, _, _ = quantize_i4_grouped(w, group_size=128)
        p_fp4, s_fp4, deq_fp4_16, _, _ = quantize_fp4_e2m1_grouped(w, group_size=16)
        _, _, deq_fp4_32, _, _ = quantize_fp4_e2m1_grouped(w, group_size=32)

        for use_cuda in (False, True) if CUDA_BRIDGE.supports_resident_4bit else (False,):
            with VramResidentPool(max_vram_bytes=4 * 1024 * 1024, use_cuda=use_cuda) as pool:
                for mode, gs, deq_ref in (
                    ("int4", 128, deq_i4),
                    ("fp4", 16, deq_fp4_16),
                    ("mxfp4", 32, deq_fp4_32),
                ):
                    key = f"w_{mode}_{k_in}"
                    y1 = pool.linear(key, x_gemv, w, quant_mode=mode, group_size=gs)
                    y2 = pool.linear(key, x_tiled, w, quant_mode=mode, group_size=gs)
                    ref1 = x_gemv.astype(np.float64) @ deq_ref.astype(np.float64).T
                    ref2 = x_tiled.astype(np.float64) @ deq_ref.astype(np.float64).T
                    assert float(np.max(np.abs(y1.astype(np.float64) - ref1))) < 1e-4
                    assert float(np.max(np.abs(y2.astype(np.float64) - ref2))) < 1e-4

        # Also verify zero-copy raw wire NVFP4 upload + ABI bounds & NaN guards on real CUDA GPU
        if CUDA_BRIDGE.supports_resident_4bit:
            base_vram = CUDA_BRIDGE.vram_usage_bytes()
            h_raw, _, _, vram_b = CUDA_BRIDGE.upload_weight_fp4_raw(p_fp4, s_fp4, k_in=k_in, group_size=16)
            try:
                assert CUDA_BRIDGE.vram_usage_bytes() == base_vram + vram_b
                y_raw = CUDA_BRIDGE.linear_resident(h_raw, n_out, x_gemv)
                ref_raw = x_gemv.astype(np.float64) @ deq_fp4_16.astype(np.float64).T
                assert float(np.max(np.abs(y_raw.astype(np.float64) - ref_raw))) < 1e-4
                # Wrong K or N rejected cleanly by C ABI!
                with pytest.raises(ValueError):
                    CUDA_BRIDGE.linear_resident(h_raw, n_out + 1, x_gemv)
                bad_x = x_gemv.copy()
                bad_x[0, 0] = float("nan")
                with pytest.raises(ValueError):
                    CUDA_BRIDGE.linear_resident(h_raw, n_out, bad_x)
            finally:
                CUDA_BRIDGE.free_weight(h_raw)
            assert CUDA_BRIDGE.vram_usage_bytes() == base_vram

    # Tight LRU VRAM eviction stress + 6-thread concurrent execution (0 DMA corruptions!)
    w_small = [rng.standard_normal((64, 256)).astype(np.float32) for _ in range(8)]
    # Each INT4-g128 64x256 weight takes 64*128 + 64*2*4 = 8,704 bytes. Cap at 30,000 B -> holds <= 3 weights!
    with VramResidentPool(max_vram_bytes=30_000, use_cuda=CUDA_BRIDGE.supports_resident_4bit) as pool:
        x_q = rng.standard_normal((2, 256)).astype(np.float32)
        pool.put_or_get("pinned_router", w_small[0], quant_mode="int4", pinned=True)
        for i in range(1, 8):
            y = pool.linear(f"exp_{i}", x_q, w_small[i], quant_mode="int4")
            assert np.isfinite(y).all()
        st = pool.stats()
        assert st["evictions"] >= 4
        assert st["vram_used_bytes"] <= 30_000
        # Pinned weight MUST still be resident (hit, not reloaded!)
        hits_before = st["hits"]
        _ = pool.linear("pinned_router", x_q)
        assert pool.stats()["hits"] == hits_before + 1

    # Concurrent 6-thread GPU resident 4-bit stress
    if CUDA_BRIDGE.supports_resident_4bit:
        with VramResidentPool(max_vram_bytes=8 * 1024 * 1024, use_cuda=True) as pool:
            w_conc = rng.standard_normal((128, 256)).astype(np.float32)
            _, _, deq_c, _, _ = quantize_i4_grouped(w_conc, group_size=128)
            x_c = rng.standard_normal((2, 256)).astype(np.float32)
            ref_c = x_c.astype(np.float64) @ deq_c.astype(np.float64).T
            pool.put_or_get("shared_c", w_conc, quant_mode="int4", pinned=True)

            def _worker(_: int) -> float:
                y = pool.linear("shared_c", x_c)
                return float(np.max(np.abs(y.astype(np.float64) - ref_c)))

            with ThreadPoolExecutor(max_workers=6) as ex:
                errs = list(ex.map(_worker, range(24)))
            assert max(errs) < 1e-4
        assert CUDA_BRIDGE.vram_usage_bytes() == 0


# ============================================================================
# 3. Universal Wire Codecs, Fused 3D MoE Slicing, 2026 Primitives, & Procedural Seam
# ============================================================================


def test_universal_wire_codecs_fused_3d_moe_and_2026_primitives_torch_f64_parity() -> None:
    rng = np.random.default_rng(1337)

    # 1. FP8 E4M3 (both 32x32 UE8M0 Rust path & 128x128 FP32 weight_scale_inv path)
    q_u8 = np.full((32, 32), 0x38, dtype=np.uint8)  # 0x38 in E4M3 = +1.0
    sc_ue8 = np.array([[129]], dtype=np.uint8)      # 2^(129-127) = 4.0
    dec_fp8_ue8 = decode_wire_tensor(q_u8.tobytes(), "F8_E4M3", (32, 32), scales=sc_ue8, scale_dtype="UE8M0", block_rows=32, block_cols=32)
    assert np.allclose(dec_fp8_ue8, 4.0, atol=1e-6)

    sc_f32 = np.array([[0.25]], dtype=np.float32)
    dec_fp8_f32 = decode_wire_tensor(q_u8.tobytes(), "F8_E4M3", (32, 32), scales=sc_f32, scale_dtype="F32", block_rows=128, block_cols=128)
    assert np.allclose(dec_fp8_f32, 0.25, atol=1e-6)

    # Negative control: 0x7F NaN FP8 byte refused!
    bad_fp8 = np.array([[0x7F]], dtype=np.uint8)
    with pytest.raises(IntelligenceError):
        decode_wire_tensor(bad_fp8.tobytes(), "F8_E4M3", (1, 1))

    # 2. NVFP4 & MXFP4 wire decoding
    w_src = rng.standard_normal((16, 64)).astype(np.float32)
    p16, s16, deq16, _, _ = quantize_fp4_e2m1_grouped(w_src, group_size=16)
    dec_nvfp4 = decode_wire_tensor(p16.tobytes(), "NVFP4", (16, 64), scales=s16, scale_dtype="F32", group_size=16)
    assert np.allclose(dec_nvfp4, deq16, atol=1e-6)

    # 3. Packed AWQ INT4 wire decoding (8 4-bit nibbles per int32 word)
    n_awq, k_awq = 4, 16
    nib_vals = rng.integers(0, 16, size=(n_awq, k_awq), dtype=np.uint32)
    packed_i32 = np.zeros((n_awq, k_awq // 8), dtype=np.uint32)
    for j in range(8):
        packed_i32 |= (nib_vals[:, j::8] << np.uint32(4 * j))
    sc_awq = np.full((n_awq, 1), 0.125, dtype=np.float32)
    dec_awq = decode_wire_tensor(packed_i32.view(np.int32).tobytes(), "AWQ_INT4", (n_awq, k_awq), scales=sc_awq, group_size=16)
    expected_awq = (nib_vals.astype(np.float32) - 8.0) * 0.125
    assert np.allclose(dec_awq, expected_awq, atol=1e-6)

    # 4. Fused 3D MoE tensor expert byte slicing via UniversalHttpWeightProvider!
    fused_3d = rng.standard_normal((8, 12, 16)).astype(np.float32)
    shard_bytes = pack_safetensors_bytes({"model.layers.0.mlp.experts.gate_up_proj": fused_3d})
    cfg_bytes = json.dumps(
        {"model_type": "qwen4_exp", "num_hidden_layers": 2, "hidden_size": 16, "num_experts": 8, "num_experts_per_tok": 2}
    ).encode("utf-8")

    def _mock_file(fname: str) -> bytes:
        if fname == "config.json":
            return cfg_bytes
        raise FileNotFoundError(fname)

    def _mock_range(_shard: str, lo: int, hi: int) -> tuple[bytes, int]:
        return shard_bytes[lo:hi], len(shard_bytes)

    mem = ShardedSafetensorsRangeMemory(
        "mock/fused-moe", file_fetcher=_mock_file, shard_range_fetcher=_mock_range
    )
    provider = UniversalHttpWeightProvider(mem)
    try:
        exp5, meta5 = provider.fetch_expert_slice("model.layers.0.mlp.experts.gate_up_proj", 5)
        assert np.allclose(exp5, fused_3d[5], atol=0.0)
        assert meta5["bytes"] == fused_3d[5].nbytes
        assert meta5["full_tensor_bytes"] == fused_3d.nbytes
        assert meta5["evidence_scope"] == "OBSERVED_RANGE"
        # Active stream observer routes hidden state cleanly
        route0 = provider.observe_activation_step(rng.standard_normal(16).tolist(), unit_id="h0")
        assert route0 == StreamRoute.WARMUP
    finally:
        provider.close()

    # 5. 5-Axis classifier across ALL 6 late-2026 flagship model families!
    flagship_configs = {
        "qwen3.8": (
            {"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp", "num_hidden_layers": 48, "hidden_size": 2560, "num_attention_heads": 24, "num_key_value_heads": 2, "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 512, "quantization_config": {"quant_method": "fp8"}}},
            ("multimodal_text_config", "fp8_block", "hybrid_gdn_gqa", "standard", "ultra_sparse_moe"),
        ),
        "glm5.3": (
            {"model_type": "glm5_next", "text_config": {"model_type": "glm5_next", "num_hidden_layers": 45, "hidden_size": 4096, "kv_lora_rank": 512, "num_experts": 288, "num_experts_per_tok": 8, "use_mhc": True, "quantization_config": {"quant_method": "fp8"}}},
            ("multimodal_text_config", "fp8_block", "mla", "mhc_birkhoff", "ultra_sparse_moe"),
        ),
        "deepseek_v41": (
            {"model_type": "deepseek_v41", "num_hidden_layers": 40, "hidden_size": 5120, "kv_lora_rank": 512, "num_experts": 384, "num_experts_per_tok": 6, "quantization_config": {"quant_method": "fp8"}},
            ("standard_text", "fp8_block", "mla", "standard", "ultra_sparse_moe"),
        ),
        "lfm3": (
            {"model_type": "lfm3", "num_hidden_layers": 24, "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 4, "torch_dtype": "bfloat16"},
            ("standard_text", "bf16", "hybrid_shortconv_gqa", "standard", "dense_swiglu"),
        ),
        "nvfp4_qwen": (
            {"model_type": "qwen4_exp", "num_hidden_layers": 48, "hidden_size": 5120, "quantization_config": {"quant_method": "nvfp4"}},
            ("standard_text", "nvfp4", "hybrid_gdn_gqa", "standard", "dense_swiglu"),
        ),
    }
    for label, (cfg, expected_axes) in flagship_configs.items():
        info = inspect_model_architecture(cfg)
        ax = info["axes"]
        got = (ax["container"], ax["wire_quant"], ax["token_mixer"], ax["residual"], ax["ffn"])
        assert got == expected_axes, f"Axis mismatch for {label}: {got} != {expected_axes}"
        assert info["vram_budget_8gb"]["safe_cap_gib"] == 6.8

    # 6. Differential parity of 2026 composable primitives vs independent torch.float64 oracles!
    h_n, dk, dv = 4, 16, 12
    q_np = rng.standard_normal((h_n, dk)).astype(np.float32)
    k_np = (rng.standard_normal((h_n, dk)) * 0.2).astype(np.float32)
    v_np = rng.standard_normal((h_n, dv)).astype(np.float32)
    a_np = np.array([0.92, 0.85, 0.99, 0.78], dtype=np.float32)
    b_np = np.array([0.15, 0.25, 0.10, 0.30], dtype=np.float32)
    s0_np = rng.standard_normal((h_n, dv, dk)).astype(np.float32)
    y_gdn, s1_gdn = realize_gated_deltanet_step(q_np, k_np, v_np, a_np, b_np, s0_np)

    # Independent float64 oracle (torch.float64 when available, else independent np.float64 matrix form)
    if _torch is not None:
        q_t = _torch.tensor(q_np, dtype=_torch.float64)
        k_t = _torch.tensor(k_np, dtype=_torch.float64)
        v_t = _torch.tensor(v_np, dtype=_torch.float64)
        a_t = _torch.tensor(a_np, dtype=_torch.float64)
        b_t = _torch.tensor(b_np, dtype=_torch.float64)
        s0_t = _torch.tensor(s0_np, dtype=_torch.float64)
        eye = _torch.eye(dk, dtype=_torch.float64).unsqueeze(0)
        kk = _torch.einsum("hi,hj->hij", k_t, k_t)
        vk = _torch.einsum("hv,hk->hvk", v_t, k_t)
        s1_ref = (a_t[:, None, None] * _torch.matmul(s0_t, eye - b_t[:, None, None] * kk) + b_t[:, None, None] * vk).numpy()
        y_ref = _torch.einsum("hvk,hk->hv", _torch.tensor(s1_ref, dtype=_torch.float64), q_t).numpy()
    else:
        eye_np = np.eye(dk, dtype=np.float64)[None, :, :]
        kk_np = k_np.astype(np.float64)[:, :, None] * k_np.astype(np.float64)[:, None, :]
        vk_np = v_np.astype(np.float64)[:, :, None] * k_np.astype(np.float64)[:, None, :]
        s1_ref = (
            a_np.astype(np.float64)[:, None, None]
            * np.matmul(s0_np.astype(np.float64), eye_np - b_np.astype(np.float64)[:, None, None] * kk_np)
            + b_np.astype(np.float64)[:, None, None] * vk_np
        )
        y_ref = np.matmul(s1_ref, q_np.astype(np.float64)[:, :, None])[:, :, 0]
    assert float(np.max(np.abs(y_gdn - y_ref))) < 1e-5
    assert float(np.max(np.abs(s1_gdn - s1_ref))) < 1e-5

    # Causal depthwise conv1d + ShortConv vs independent float64 oracle
    c_dim, k_conv = 16, 4
    xc = rng.standard_normal(c_dim).astype(np.float32)
    wc = rng.standard_normal((c_dim, k_conv)).astype(np.float32)
    hc = rng.standard_normal((k_conv - 1, c_dim)).astype(np.float32)
    yc, hc_next = realize_causal_conv1d_step(xc, wc, hc)
    win64 = np.vstack([hc.astype(np.float64), xc.astype(np.float64)[None, :]])
    if _torch is not None:
        yc_ref = _torch.sum(_torch.tensor(win64, dtype=_torch.float64).T * _torch.tensor(wc, dtype=_torch.float64), dim=1).numpy()
    else:
        yc_ref = np.sum(win64.T * wc.astype(np.float64), axis=1)
    assert float(np.max(np.abs(yc - yc_ref))) < 1e-5
    assert hc_next.shape == hc.shape

    w_in_sc = rng.standard_normal((3 * c_dim, c_dim)).astype(np.float32)
    w_out_sc = rng.standard_normal((c_dim, c_dim)).astype(np.float32)
    y_sc, _ = realize_shortconv_step(xc, w_in_sc, wc, w_out_sc, hc)
    assert y_sc.shape == (c_dim,) and np.isfinite(y_sc).all()

    # mHC Birkhoff residual (`vl-core` Sinkhorn-Knopp)
    streams = rng.standard_normal((4, 32)).astype(np.float32)
    hp = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    hq = np.array([0.5, 0.2, 0.2, 0.1], dtype=np.float32)
    logits_mhc = rng.standard_normal((4, 4)).astype(np.float32)
    out_mhc, h_res = realize_mhc_residual(streams, hp, hq, logits_mhc, lambda v: v * 0.5)
    assert out_mhc.shape == (4, 32)
    assert np.all(h_res > 0.0) and np.all(np.sum(h_res, axis=0) <= 1.0001)

    # 7. M5.6 ProceduralGroundWeightProvider (`StructuralLinearOperator`) bit-exact parity + ErrorEnclosureCertificate!
    op = StructuralLinearOperator(
        rows=32,
        cols=48,
        alpha=0.1,
        beta=-0.005,
        gamma=0.002,
        delta=0.0003,
        orbit=(0.2, -0.1, 0.05, 0.15),
        stride=1,
        u_mat=rng.standard_normal((32, 3)).astype(np.float32) * 0.2,
        v_mat=rng.standard_normal((48, 3)).astype(np.float32) * 0.2,
        sparse_delta=((0, 1, 2.5), (7, 4, -1.75)),
    )
    proc_prov = ProceduralGroundWeightProvider({"lm_head": op})
    x_probe = rng.standard_normal((4, 48)).astype(np.float32)
    y_struct = proc_prov.eval_structural("lm_head", x_probe)
    w_dense, w_meta = proc_prov.fetch_weight("lm_head")
    assert w_meta["provenance"] == "PROCEDURAL_GROUND_SYNTHESIS"
    assert proc_prov.stats()["network_bytes_fetched"] == 0
    with VramResidentPool(max_vram_bytes=2 * 1024 * 1024, use_cuda=CUDA_BRIDGE.supports_resident_weights) as pool:
        y_gpu = pool.linear("proc_head", x_probe, w_dense, quant_mode="fp32")
    assert float(np.max(np.abs(y_struct - y_gpu))) < 1e-4

    # Certify top-1 invariance of procedural head via ErrorEnclosureCertificate!
    cert = build_precision_enclosure_bundle(
        trajectory_id="proc-m56-check",
        approx_logits=y_struct[0],
        lm_head_weight=w_dense,
        initial_eps=Fraction(0),
        hidden_l2_norm=float(np.linalg.norm(x_probe[0])),
    )
    assert cert["schema"] == "vl.precision-enclosure.v1"
    assert cert["decision"] in ("CERTIFIED_TOP1_INVARIANT", "AMBIGUOUS_MARGIN_ESCALATE")


# ============================================================================
# 4. Five-Tier Practical Model-to-Virtual-Layer Lifting + Nonlinear Honesty
# ============================================================================


def test_five_tier_virtual_layer_model_lifter_and_nonlinear_honesty() -> None:
    # A. Tier 0 (CAS Pin) + Tier 1 (Fiber Quotient) + Tier 2 (Exact Hankel)
    lifter_disc = VirtualLayerModelLifter(model_id="teacher-a", intention_id="parity-task")
    calls = {"n": 0}

    def discrete_teacher(s: int) -> int:
        calls["n"] += 1
        return s % 2

    # Non-factorable registration refused with counterexample
    bad_reg = lifter_disc.register_fiber_quotient(list(range(8)), lambda s: s % 2, lambda s: s % 4)
    assert bad_reg["sufficient"] is False
    assert bad_reg["counterexample"] is not None

    # Factorable registration succeeds -> Tier 1 lifts with ZERO teacher calls!
    ok_reg = lifter_disc.register_fiber_quotient(list(range(8)), lambda s: s % 4, lambda s: s % 2)
    assert ok_reg["sufficient"] is True
    val_t1, r_t1 = lifter_disc.eval_discrete(103, discrete_teacher)  # unseen state in known fiber 103 % 4 == 3!
    assert val_t1 == 1
    assert r_t1.tier_used == 1 and r_t1.lifted is True and r_t1.teacher_called is False
    assert calls["n"] == 0

    # Tier 2 Exact Rational Hankel lift
    def true_hankel_oracle(w: str) -> Fraction:
        # Exact rank-2 rational weighted automaton: counts 'a' + 2 * count('b') + 1
        return Fraction(1 + w.count("a") + 2 * w.count("b"), 1)

    law = lifter_disc.register_hankel_law(("a", "b"), true_hankel_oracle, max_depth=2, max_rank=6)
    assert law.rank == 2
    pred_h, r_t2 = lifter_disc.eval_word_hankel("aabbaab", true_hankel_oracle)
    assert pred_h == true_hankel_oracle("aabbaab")
    assert r_t2.tier_used == 2 and r_t2.lifted is True and r_t2.teacher_called is False

    # Symbol outside alphabet honestly falls back to Tier 4
    fallback_h, r_t4 = lifter_disc.eval_word_hankel("az", lambda w: Fraction(99, 1))
    assert fallback_h == Fraction(99, 1) and r_t4.tier_used == 4 and r_t4.teacher_called is True

    # B. Tier 3 Certified Orthonormal Subspace Lifting on a linear teacher operator
    rng = np.random.default_rng(42)
    w_lin = rng.standard_normal((12, 20)).astype(np.float64)
    lin_calls = {"n": 0}

    def linear_teacher(x: np.ndarray) -> np.ndarray:
        lin_calls["n"] += 1
        return (w_lin @ x.astype(np.float64)).astype(np.float32)

    lifter_lin = VirtualLayerModelLifter(model_id="lin-sublayer", intention_id="subspace-lift", max_subspace_rank=8)
    basis_inputs = [rng.standard_normal(20).astype(np.float32) for _ in range(3)]
    # 3 independent inputs build rank-3 orthonormal span via Tier 4
    for v in basis_inputs:
        y_v, r_v = lifter_lin.eval_vector(v, linear_teacher, allow_tier0_pin=False)
        assert r_v.tier_used == 4 and r_v.refusal_reason == "LIFT_REFUSED_OFF_SUBSPACE"
    assert lifter_lin.summary()["subspace_rank"] == 3

    # First unseen in-span combination calibrates linearity witness against teacher
    v_cal = 0.5 * basis_inputs[0] - 0.3 * basis_inputs[1] + 0.8 * basis_inputs[2]
    y_cal, r_cal = lifter_lin.eval_vector(v_cal, linear_teacher, allow_tier0_pin=False)
    assert r_cal.tier_used == 4 and lifter_lin.summary()["linear_witnesses_verified"] == 1
    assert np.allclose(y_cal, w_lin @ v_cal.astype(np.float64), atol=1e-4)

    # Next 10 distinct unseen combinations inside span -> MUST lift at Tier 3 with ZERO teacher calls!
    calls_before_lift = lin_calls["n"]
    for i in range(10):
        c0, c1, c2 = 0.1 * (i + 1), -0.05 * (i + 2), 0.25
        v_in = (c0 * basis_inputs[0] + c1 * basis_inputs[1] + c2 * basis_inputs[2]).astype(np.float32)
        y_lifted, r_lift = lifter_lin.eval_vector(v_in, linear_teacher, allow_tier0_pin=False)
        assert r_lift.tier_used == 3 and r_lift.lifted is True and r_lift.teacher_called is False
        assert float(np.max(np.abs(y_lifted - (w_lin @ v_in.astype(np.float64))))) < 1e-4
    assert lin_calls["n"] == calls_before_lift
    assert lifter_lin.summary()["amortized_lift_ratio"] > 0.65

    # Off-subspace vector MUST be honestly refused (`LIFT_REFUSED_OFF_SUBSPACE`) & expand basis to rank 4!
    v_off = rng.standard_normal(20).astype(np.float32)
    _, r_off = lifter_lin.eval_vector(v_off, linear_teacher, allow_tier0_pin=False)
    assert r_off.tier_used == 4 and r_off.refusal_reason == "LIFT_REFUSED_OFF_SUBSPACE"
    assert lifter_lin.summary()["subspace_rank"] == 4

    # C. Negative Control: Nonlinear teacher MUST trigger `LIFT_REFUSED_NONLINEAR_SUBSPACE` and NEVER fake-lift!
    def nonlinear_teacher(x: np.ndarray) -> np.ndarray:
        z = w_lin @ x.astype(np.float64)
        return (z * z + np.sin(z)).astype(np.float32)

    lifter_nl = VirtualLayerModelLifter(model_id="nonlin-layer", intention_id="subspace-lift", max_subspace_rank=8)
    for v in basis_inputs[:2]:
        lifter_nl.eval_vector(v, nonlinear_teacher, allow_tier0_pin=False)
    v_mix = (0.7 * basis_inputs[0] + 0.7 * basis_inputs[1]).astype(np.float32)
    y_nl, r_nl = lifter_nl.eval_vector(v_mix, nonlinear_teacher, allow_tier0_pin=False)
    assert r_nl.tier_used == 4 and r_nl.refusal_reason == "LIFT_REFUSED_NONLINEAR_SUBSPACE"
    assert lifter_nl.summary()["subspace_linearity_refused"] is True
    assert np.allclose(y_nl, nonlinear_teacher(v_mix), atol=1e-5)
    # Subsequent in-span call MUST also refuse lifting cleanly (0 fabricated lifts!)
    _, r_nl2 = lifter_nl.eval_vector((0.2 * basis_inputs[0] + 0.4 * basis_inputs[1]).astype(np.float32), nonlinear_teacher, allow_tier0_pin=False)
    assert r_nl2.tier_used == 4 and r_nl2.lifted is False


# ============================================================================
# 5. Stage 6 Multi-Model Sheaf Trace Harvesting + Raw-Format VL Student Training
# ============================================================================


def _make_raw_internet_dataset(seed: int, per_class: int = 8) -> list[tuple[bytes, str, str, np.ndarray]]:
    """Build synthetic raw internet/application artifacts across 5 raw modalities + canonical task embedding."""
    rng = np.random.default_rng(seed)
    # 5 orthogonal semantic class prototypes in R^12 (shared relational geometry across heterogeneous teachers!)
    protos = np.eye(5, 12, dtype=np.float64)
    samples: list[tuple[bytes, str, str, np.ndarray]] = []
    for k in range(per_class):
        def noise() -> np.ndarray:
            return rng.standard_normal(12) * 0.08
        # 0: Raw HTML page with navigation link -> DOM_FOLLOW_LINK
        html_link = (
            f"<!doctype html><html><body><h1>Page {seed}-{k}</h1>"
            f"<a href='https://example.com/item/{k}'>Open Item {k}</a></body></html>"
        ).encode()
        samples.append((html_link, "browse_link", "DOM_FOLLOW_LINK", protos[0] + noise()))

        # 1: Raw JSON API response -> JSON_EXTRACT
        json_api = json.dumps(
            {"id": k, "status": "active", "payload": {"price": 10 + k, "currency": "USD"}}
        ).encode()
        samples.append((json_api, "read_api", "JSON_EXTRACT", protos[1] + noise()))

        # 2: Raw CSV application table -> TABLE_QUERY
        csv_tab = f"row,metric,value\n{k},latency,{12.5 + k}\n{k+1},throughput,{99.1 + k}\n".encode()
        samples.append((csv_tab, "query_sheet", "TABLE_QUERY", protos[2] + noise()))

        # 3: Raw HTTP 503/200 wire response -> HTTP_HANDLE_STATUS
        http_wire = (
            f"HTTP/1.1 {200 if k % 2 == 0 else 503} OK\r\n"
            f"Content-Type: text/plain\r\nX-Req-Id: {seed}-{k}\r\n\r\n"
            f"service-status-code-{k}"
        ).encode()
        samples.append((http_wire, "inspect_http", "HTTP_HANDLE_STATUS", protos[3] + noise()))

        # 4: Raw binary frame -> ZOOM_BYTE_RANGE
        raw_bin = struct.pack("<4I", 0xDEADBEEF, seed, k, 0xCAFEBABE) + bytes([(i * 17 + k) % 256 for i in range(64)])
        samples.append((raw_bin, "inspect_binary", "ZOOM_BYTE_RANGE", protos[4] + noise()))
    return samples


def test_multimodel_trace_harvesting_byzantine_quarantine_and_raw_format_vl_student_training(tmp_path: Path) -> None:
    rng = np.random.default_rng(999)
    # Two heterogeneous honest teachers with completely different hidden widths (d=48 vs d=80) & random orthogonal projections!
    proj_qwen = rng.standard_normal((12, 48))
    proj_deepseek = rng.standard_normal((12, 80))

    train_items = _make_raw_internet_dataset(seed=10, per_class=6)  # 30 raw samples
    test_items = _make_raw_internet_dataset(seed=99, per_class=4)   # 20 unseen held-out raw samples

    harvester = MultiModelTraceHarvester()
    sample_sheaf_bundle = None
    for idx, (raw_bytes, intent, true_action, latent_12) in enumerate(train_items):
        # Byzantine teacher corrupts every 3rd sample with wrong action & random hidden vector!
        byz_action = "REFUSE" if (idx % 3 == 0) else true_action
        tr = harvester.harvest_round(
            trace_id=f"tr-{idx}",
            raw_payload=raw_bytes,
            intention_tag=intent,
            teacher_responses={
                "teacher-qwen-gdn": {"action": true_action, "hidden_vec": latent_12 @ proj_qwen},
                "teacher-deepseek-mla": {"action": true_action, "hidden_vec": latent_12 @ proj_deepseek},
                "teacher-byzantine": {"action": byz_action, "hidden_vec": rng.standard_normal(64)},
            },
        )
        assert tr.consensus_action == true_action
        if idx % 3 == 0:
            assert tr.sheaf_consistent is False
            assert "teacher-byzantine" in tr.quarantined_teachers
            assert "teacher-byzantine" not in tr.honest_teachers
            sample_sheaf_bundle = tr.sheaf_bundle
        else:
            assert tr.sheaf_consistent is True

    assert harvester.quarantined_counts["teacher-byzantine"] == 10
    assert sample_sheaf_bundle is not None

    # Verify the emitted CellularSheaf H^1 obstruction bundle passes zero-import standalone `audit.py`!
    bundle_file = tmp_path / "harvest_sheaf.json"
    bundle_file.write_text(json.dumps(sample_sheaf_bundle), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(bundle_file)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # Compute basis-invariant averaged honest-teacher Gram target (combining d=48 and d=80 teachers!)
    gram_target = harvester.compute_honest_teacher_gram_target(harvester.admitted_traces)
    assert gram_target is not None and gram_target.shape == (len(train_items), len(train_items))

    # Train RawFormatVLStudent jointly on raw-format actions + analytical Linear CKA + predictive residual!
    student = RawFormatVLStudent(obs_dim=48, intent_dim=16, hidden_dim=48, seed=73)
    report = student.train_on_harvested_traces(
        harvester.admitted_traces,
        target_teacher_gram=gram_target,
        epochs=90,
        lr=0.02,
        lambda_cka=0.5,
        lambda_pred=0.2,
    )
    assert report["final_loss"] < report["initial_loss"] * 0.25
    assert report["final_cka"] > report["initial_cka"]
    assert report["final_cka"] >= 0.80
    assert report["train_accuracy"] >= 0.95

    # Evaluate on UNSEEN held-out raw internet/application artifacts at face value!
    heldout_correct = 0
    for raw_bytes, intent, true_action, _ in test_items:
        pred = student.predict_raw(raw_bytes, intention_tag=intent)
        if pred["action"] == true_action:
            heldout_correct += 1
    heldout_acc = heldout_correct / float(len(test_items))
    assert heldout_acc >= 0.90, f"Held-out raw-format accuracy too low: {heldout_acc}"

    # Mount trained student directly into VramResidentPool (`int4`)!
    with VramResidentPool(max_vram_bytes=4 * 1024 * 1024, use_cuda=CUDA_BRIDGE.supports_resident_4bit) as pool:
        keys = student.mount_into_vram_pool(pool, quant_mode="int4")
        assert len(keys) == 4
        assert pool.stats()["resident_count"] == 4

    # ReceiverHypervisor + Inert-HTML + WAL Action Security Gate Controls (`PGT-001` discipline)
    hv = ReceiverHypervisor(
        cost_ceiling=NavigationCostVector(
            latency_ms=1000.0, compute_ops=1e7, bytes_moved=1e6, verification_ops=1e5, probe_count=100.0, fallback_risk=1.0
        )
    )
    wal = EffectLedger(tmp_path / "student_wal.jsonl")

    # 1. Valid approved-host HTML link action -> ALLOW + WAL committed!
    good_prop = {
        "action": "DOM_FOLLOW_LINK",
        "confidence": 0.96,
        "observation_digest": sha256_hex(b"ok"),
        "target_metadata": {"href": "https://example.com/item/1", "tag": "a"},
        "target_unit_id": "element:2",
    }
    res_good = verify_student_action_admissibility(good_prop, hypervisor=hv, effect_ledger=wal)
    assert res_good["admitted"] is True and res_good["decision"] == "ALLOW"

    # 2. Low-confidence ambiguous proposal -> ESCALATE_TEACHER (never guesses side effects!)
    low_conf = {**good_prop, "confidence": 0.35}
    res_esc = verify_student_action_admissibility(low_conf, hypervisor=hv, effect_ledger=wal)
    assert res_esc["admitted"] is False and res_esc["decision"] == "ESCALATE_TEACHER"

    # 3. Malicious XSS `javascript:` href, `<script>` node, and unapproved host -> REFUSE!
    xss_prop = {**good_prop, "target_metadata": {"href": "javascript:alert(1)", "tag": "a"}}
    assert verify_student_action_admissibility(xss_prop, hypervisor=hv)["decision"] == "REFUSE"

    script_prop = {**good_prop, "target_metadata": {"href": "https://example.com/x", "tag": "script"}}
    assert verify_student_action_admissibility(script_prop, hypervisor=hv)["decision"] == "REFUSE"

    evil_host = {**good_prop, "target_metadata": {"href": "https://evil.attacker.invalid/pwn", "tag": "a"}}
    assert verify_student_action_admissibility(evil_host, hypervisor=hv)["decision"] == "REFUSE"


# ============================================================================
# 6. Daemon HTTP, MCP JSON-RPC, & CLI Wiring (`vl observe` & `vl inspect-model`)
# ============================================================================


def test_daemon_mcp_and_cli_observe_and_inspect_model(tmp_path: Path) -> None:
    rt = VLDaemonRuntime(tmp_path / "daemon_data")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0)
    base_url = srv.start_background()
    try:
        client = VLDaemonClient(base_url)
        raw_html_b64 = base64.b64encode(b"<html><body><a href='/docs'>Docs</a></body></html>").decode("ascii")
        obs_res = client.observe_raw({"data_b64": raw_html_b64, "modality": "auto", "top_k": 3})
        assert obs_res["modality"] == "html"
        assert obs_res["metadata"]["scripts_executed"] is False

        arch_res = client.inspect_model(
            {
                "config": {
                    "model_type": "qwen4_exp",
                    "text_config": {
                        "hidden_size": 2560,
                        "model_type": "qwen4_exp",
                        "num_experts": 512,
                        "num_experts_per_tok": 10,
                        "num_hidden_layers": 48,
                        "quantization_config": {"quant_method": "fp8"},
                    },
                }
            }
        )
        assert arch_res["status"] == "PASS"
        assert arch_res["architecture"]["axes"]["token_mixer"] == "hybrid_gdn_gqa"
        assert arch_res["architecture"]["active_expert_pct"] == pytest.approx(1.953, abs=0.01)

        # Verify MCP server exposes both new tools cleanly
        mcp = VLMcpServer(client)
        r_obs = mcp.handle_message(
            {
                "id": 101,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"arguments": {"text": '{"x": 1, "y": 2}'}, "name": "vl_observe_raw"},
            }
        )
        assert r_obs is not None and r_obs["result"]["isError"] is False
        assert r_obs["result"]["structuredContent"]["modality"] == "json"

        r_im = mcp.handle_message(
            {
                "id": 102,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {
                    "arguments": {"config": {"model_type": "lfm3", "num_hidden_layers": 24, "hidden_size": 2048}},
                    "name": "vl_inspect_model",
                },
            }
        )
        assert r_im is not None and r_im["result"]["isError"] is False
        assert r_im["result"]["structuredContent"]["architecture"]["axes"]["token_mixer"] == "hybrid_shortconv_gqa"
    finally:
        srv.stop()

    # CLI `python -m vl observe --text ...` smoke check
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"
    proc = subprocess.run(
        [sys.executable, "-m", "vl", "observe", "--text", "a,b\n1,2\n3,4\n"],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(WORKSPACE_ROOT),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    cli_out = json.loads(proc.stdout)
    assert cli_out["modality"] == "table"


# ============================================================================
# 7. Hardening, Concurrency, Persistence, Security, & End-to-End 4-Bit Wiring
# ============================================================================


def test_phase9_adversarial_concurrency_perception_and_security_hardening(tmp_path: Path) -> None:
    import time
    import warnings

    from vl.authority import PageSpace

    # 1. Subnormal float32 quantization produces 0 divide-by-zero warnings and finite scales
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always")
        w_tiny = np.full((2, 8), np.nextafter(np.float32(0), np.float32(1)), dtype=np.float32)
        _, s_i4, deq_i4, _, _ = quantize_i4_grouped(w_tiny, group_size=8)
        _, s_fp4, deq_fp4, _, _ = quantize_fp4_e2m1_grouped(w_tiny, group_size=8)
        assert len(wlog) == 0
        assert np.isfinite(s_i4).all() and np.isfinite(deq_i4).all()
        assert np.isfinite(s_fp4).all() and np.isfinite(deq_fp4).all()

    # 2. Odd non-power-of-two group_size (1, 3, 12) & K=1 parity on CUDA GPU (GEMV + tiled GEMM)
    rng = np.random.default_rng(707)
    if CUDA_BRIDGE.supports_resident_4bit:
        base_vram = CUDA_BRIDGE.vram_usage_bytes()
        for k_in, gs in ((1, 1), (1, 16), (7, 3), (33, 12), (64, 12)):
            w = rng.standard_normal((16, k_in)).astype(np.float32)
            x1 = rng.standard_normal((2, k_in)).astype(np.float32)
            x2 = rng.standard_normal((17, k_in)).astype(np.float32)
            for fn, qfn in (
                (CUDA_BRIDGE.upload_weight_i4_g128, quantize_i4_grouped),
                (CUDA_BRIDGE.upload_weight_fp4, quantize_fp4_e2m1_grouped),
            ):
                _, _, deq, _, _ = qfn(w, group_size=gs)
                h, n_o, _, _, _, _ = fn(w, group_size=gs)
                try:
                    y1 = CUDA_BRIDGE.linear_resident(h, n_o, x1)
                    y2 = CUDA_BRIDGE.linear_resident(h, n_o, x2)
                    assert float(np.max(np.abs(y1.astype(np.float64) - x1.astype(np.float64) @ deq.astype(np.float64).T))) < 1e-4
                    assert float(np.max(np.abs(y2.astype(np.float64) - x2.astype(np.float64) @ deq.astype(np.float64).T))) < 1e-4
                finally:
                    CUDA_BRIDGE.free_weight(h)
        assert CUDA_BRIDGE.vram_usage_bytes() == base_vram

    # 3. VramResidentPool concurrent same-key upload (0 leaked VRAM), group_size isolation, & 8-thread tight thrash
    w_dup = rng.standard_normal((64, 256)).astype(np.float32)
    with VramResidentPool(max_vram_bytes=1024 * 1024, use_cuda=CUDA_BRIDGE.supports_resident_4bit) as pool:
        def _slow_loader() -> np.ndarray:
            time.sleep(0.03)
            return w_dup

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(lambda _: pool.put_or_get("dup_k", _slow_loader, quant_mode="INT4"), range(6)))
        st = pool.stats()
        assert st["resident_count"] == 1
        assert st["vram_used_bytes"] == 8704
        if CUDA_BRIDGE.supports_resident_4bit:
            assert st["cuda_vram_reported_bytes"] == 8704
    assert CUDA_BRIDGE.vram_usage_bytes() == 0

    w_gs = rng.standard_normal((16, 128)).astype(np.float32)
    x_gs = rng.standard_normal((1, 128)).astype(np.float32)
    with VramResidentPool(max_vram_bytes=1024 * 1024, use_cuda=CUDA_BRIDGE.supports_resident_4bit) as pool:
        _ = pool.linear("gs_k", x_gs, w_gs, quant_mode="int4", group_size=128)
        y16 = pool.linear("gs_k", x_gs, w_gs, quant_mode="int4", group_size=16)
        _, _, deq16, _, _ = quantize_i4_grouped(w_gs, group_size=16)
        assert float(np.max(np.abs(y16.astype(np.float64) - x_gs.astype(np.float64) @ deq16.astype(np.float64).T))) < 1e-4

    ws_thrash = [rng.standard_normal((64, 256)).astype(np.float32) for _ in range(6)]
    x_thrash = rng.standard_normal((1, 256)).astype(np.float32)
    with VramResidentPool(max_vram_bytes=13_500, use_cuda=CUDA_BRIDGE.supports_resident_4bit) as pool:
        def _thrash(i: int) -> np.ndarray:
            return pool.linear(f"t_{i % 6}", x_thrash, ws_thrash[i % 6], quant_mode="int4")

        with ThreadPoolExecutor(max_workers=8) as ex:
            outs = list(ex.map(_thrash, range(48)))
        assert len(outs) == 48 and all(np.isfinite(o).all() for o in outs)
        assert pool.stats()["vram_used_bytes"] <= 13_500
    assert CUDA_BRIDGE.vram_usage_bytes() == 0

    # 4. Perception adversarial inputs: giant int, strict max_nodes, PARTIAL_CAPTURE scope, HTML stack, CSV >128KB
    obs_giant = observe_raw_artifact(('{"x":' + "9" * 400 + "}").encode(), modality="json")
    assert obs_giant.modality == "json"
    obs_j_trunc = observe_raw_artifact(b"[1,2,3,4,5,6,7,8,9]", modality="json", max_nodes=3)
    assert obs_j_trunc.metadata["truncated"] is True and obs_j_trunc.source_ref.scope == "PARTIAL_CAPTURE"
    obs_t_trunc = observe_raw_artifact(b"hello\n" * 100, modality="text", max_bytes=20)
    assert obs_t_trunc.metadata["truncated"] is True and obs_t_trunc.source_ref.scope == "PARTIAL_CAPTURE"
    obs_csv_cap = observe_raw_artifact(("a,b,c,d\n" + "1,2,3,4\n" * 40).encode(), modality="table", max_nodes=16)
    assert len(obs_csv_cap.units) <= 16 and obs_csv_cap.source_ref.scope == "PARTIAL_CAPTURE"
    http_hdrs = b"HTTP/1.1 200 OK\r\n" + b"".join(f"X-H-{i}: v\r\n".encode() for i in range(40)) + b"\r\nbody"
    obs_http_cap = observe_raw_artifact(http_hdrs, modality="http", max_nodes=10)
    assert len(obs_http_cap.units) <= 10 and obs_http_cap.source_ref.scope == "PARTIAL_CAPTURE"
    obs_html_cap = observe_raw_artifact(b"<div><span><p>inside</p></span><div/>AFTER</div>", modality="html", max_nodes=4)
    assert len(obs_html_cap.units) <= 4 and obs_html_cap.units[0].metadata["text_preview"] == ""
    with pytest.raises(PerceptionError):
        observe_raw_artifact(b"a,b\n1," + b"x" * 200_000 + b"\n", modality="table")
    assert observe_raw_artifact(b"a,b\n1," + b"x" * 200_000 + b"\n", modality="auto").modality == "text"

    # 5. ModelStateTensorRef rejects negative dims & durable CausalModelStateJournal survives restart + refuses tamper
    with pytest.raises(ModelStateRefusedError):
        ModelStateTensorRef.from_bytes("neg", "F32", (-2, -2), b"\x00" * 16, PageSpace())

    ps_disk = DiskPageSpace(tmp_path / "durable_ps")
    j_path = tmp_path / "state_journal.jsonl"
    j1 = CausalModelStateJournal(ps_disk, journal_path=j_path)
    t_ref = ModelStateTensorRef.from_bytes("gdn.s", "F32", (2, 2), np.arange(4, dtype=np.float32).tobytes(), ps_disk)
    g_dg = ModelGroundContract("m/test", "rev1", {"k": 1}, {"t": {"shape": [2, 2]}}).ground_digest
    s0 = ModelStateSnapshotV2(g_dg, "seq-p", "recurrent", 0, sha256_hex(b"p0"), "r1", (t_ref,), None, {"step": 0})
    dg0 = j1.put_snapshot(s0, expected_head_digest=None)

    # Fresh journal instance reloads state durably from disk!
    j2 = CausalModelStateJournal(DiskPageSpace(tmp_path / "durable_ps"), journal_path=j_path)
    assert j2.head_digest(g_dg, "seq-p", "recurrent") == dg0
    assert j2.restore(dg0).read_tensor_range("gdn.s", 0, 16) == np.arange(4, dtype=np.float32).tobytes()

    # Tampering the journal file MUST fail closed on reload!
    tampered = j_path.read_text(encoding="utf-8").replace('"step":0', '"step":9')
    j_path.write_text(tampered, encoding="utf-8")
    with pytest.raises(ModelStateRefusedError):
        CausalModelStateJournal(DiskPageSpace(tmp_path / "durable_ps"), journal_path=j_path)

    # 6. StructuralLinearOperator digest distinctness + FP8 fused-3D _scale_inv + mHC torch.float64 parity
    op_a = StructuralLinearOperator(rows=4, cols=4, u_mat=np.ones((4, 1), dtype=np.float32), v_mat=np.ones((4, 1), dtype=np.float32))
    op_b = StructuralLinearOperator(rows=4, cols=4, u_mat=np.full((4, 1), 9.0, dtype=np.float32), v_mat=np.ones((4, 1), dtype=np.float32))
    assert op_a.ground_digest != op_b.ground_digest
    with pytest.raises(IntelligenceError):
        StructuralLinearOperator(rows=4, cols=4, sparse_delta=((9, 0, 1.0),))

    q_3d = np.full((4, 8, 8), 0x38, dtype=np.uint8)
    sc_3d = np.array([[[2.0]], [[4.0]], [[8.0]], [[16.0]]], dtype=np.float32)
    hdr = {
        "model.layers.0.mlp.experts.gate_up_proj": {"dtype": "F8_E4M3", "shape": [4, 8, 8], "data_offsets": [0, q_3d.nbytes]},
        "model.layers.0.mlp.experts.gate_up_proj_scale_inv": {"dtype": "F32", "shape": [4, 1, 1], "data_offsets": [q_3d.nbytes, q_3d.nbytes + sc_3d.nbytes]},
    }
    hb = json.dumps(hdr).encode()
    sb = struct.pack("<Q", len(hb)) + hb + q_3d.tobytes() + sc_3d.tobytes()
    cfg_b = json.dumps({"model_type": "qwen4_exp", "num_hidden_layers": 1, "hidden_size": 8, "num_experts": 4}).encode()
    mem_fp8 = ShardedSafetensorsRangeMemory(
        "mock/fp8-3d",
        file_fetcher=lambda f: cfg_b if f == "config.json" else (_ for _ in ()).throw(FileNotFoundError(f)),
        shard_range_fetcher=lambda _s, lo, hi: (sb[lo:hi], len(sb)),
    )
    prov_fp8 = UniversalHttpWeightProvider(mem_fp8)
    try:
        arr_e2, _ = prov_fp8.fetch_expert_slice("model.layers.0.mlp.experts.gate_up_proj", 2)
        assert np.allclose(arr_e2, 8.0, atol=1e-6)
    finally:
        prov_fp8.close()

    streams = rng.standard_normal((4, 16)).astype(np.float32)
    hp = rng.standard_normal(4).astype(np.float32)
    hq = rng.standard_normal(4).astype(np.float32)
    lg = rng.standard_normal((4, 4)).astype(np.float32)
    out_vl, hres_vl = realize_mhc_residual(streams, hp, hq, lg, lambda v: v * 0.5, sinkhorn_iters=20, eps=1e-6)
    if _torch is not None:
        hp_t = _torch.sigmoid(_torch.tensor(hp, dtype=_torch.float64)) + 1e-6
        hq_t = 2.0 * _torch.sigmoid(_torch.tensor(hq, dtype=_torch.float64))
        z2 = _torch.tensor(lg, dtype=_torch.float64)
        z2 = _torch.exp(z2 - z2.max(dim=-1, keepdim=True).values)
        z2 = z2 / (z2.sum(dim=-1, keepdim=True) + 1e-6)
        for _ in range(20):
            z2 = z2 / (z2.sum(dim=-1, keepdim=True) + 1e-6)
            z2 = z2 / (z2.sum(dim=-2, keepdim=True) + 1e-6)
        out_ref_np = (z2 @ _torch.tensor(streams, dtype=_torch.float64) + _torch.outer(hq_t, 0.5 * (hp_t @ _torch.tensor(streams, dtype=_torch.float64)))).numpy()
        z2_np = z2.numpy()
    else:
        hp64 = 1.0 / (1.0 + np.exp(-hp.astype(np.float64))) + 1e-6
        hq64 = 2.0 / (1.0 + np.exp(-hq.astype(np.float64)))
        z2_np = lg.astype(np.float64)
        z2_np = np.exp(z2_np - np.max(z2_np, axis=-1, keepdims=True))
        z2_np = z2_np / (np.sum(z2_np, axis=-1, keepdims=True) + 1e-6)
        for _ in range(20):
            z2_np = z2_np / (np.sum(z2_np, axis=-1, keepdims=True) + 1e-6)
            z2_np = z2_np / (np.sum(z2_np, axis=-2, keepdims=True) + 1e-6)
        out_ref_np = z2_np @ streams.astype(np.float64) + np.outer(hq64, 0.5 * (hp64 @ streams.astype(np.float64)))
    assert float(np.max(np.abs(out_vl - out_ref_np))) < 1e-5
    assert float(np.max(np.abs(hres_vl - z2_np))) < 1e-5


def test_phase9_lifter_soundness_security_bypasses_and_pool_student_inference(tmp_path: Path) -> None:
    from adapters.intelligence.lifting_and_distill import LiftingError, _linear_cka_and_grad
    from vl.triad import EpistemicStatus

    # 1. Attack 7a: repeating same basis input cannot spoof Tier 3 linearity witness for f(x) = x^2!
    lifter_sq = VirtualLayerModelLifter(model_id="sq", intention_id="t")
    x1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    lifter_sq.eval_vector(x1, lambda x: (x * x).astype(np.float32), allow_tier0_pin=False)
    _, r_dup = lifter_sq.eval_vector(x1, lambda x: (x * x).astype(np.float32), allow_tier0_pin=False)
    assert r_dup.refusal_reason == "TRIVIAL_BASIS_DUPLICATE_NOT_WITNESS"
    assert lifter_sq.summary()["linear_witnesses_verified"] == 0
    y2, r_nl = lifter_sq.eval_vector(2.0 * x1, lambda x: (x * x).astype(np.float32), allow_tier0_pin=False)
    assert r_nl.tier_used == 4 and r_nl.lifted is False and r_nl.refusal_reason == "LIFT_REFUSED_NONLINEAR_SUBSPACE"
    assert np.allclose(y2, (2.0 * x1) ** 2)

    # 2. Attack 7b: partially nonlinear f(x1, x2) = (x1, x2^2) refused after rank expansion!
    lifter_p = VirtualLayerModelLifter(model_id="part", intention_id="t")

    def p_fn(x: np.ndarray) -> np.ndarray:
        return np.array([x[0], x[1] ** 2], dtype=np.float32)
    lifter_p.eval_vector(np.array([1.0, 0.0], dtype=np.float32), p_fn, allow_tier0_pin=False)
    lifter_p.eval_vector(np.array([2.0, 0.0], dtype=np.float32), p_fn, allow_tier0_pin=False)
    lifter_p.eval_vector(np.array([0.0, 1.0], dtype=np.float32), p_fn, allow_tier0_pin=False)
    yp, rp = lifter_p.eval_vector(np.array([0.0, 2.0], dtype=np.float32), p_fn, allow_tier0_pin=False)
    assert rp.tier_used == 4 and rp.lifted is False and rp.refusal_reason == "LIFT_REFUSED_NONLINEAR_SUBSPACE"
    assert np.allclose(yp, np.array([0.0, 4.0], dtype=np.float32))

    # 3. Finite-difference gradient check on _linear_cka_and_grad
    rng = np.random.default_rng(55)
    x_mat = rng.standard_normal((5, 6))
    y_mat = rng.standard_normal((5, 9))
    g_y = y_mat @ y_mat.T
    _, grad_ana = _linear_cka_and_grad(x_mat, g_y)  # also tests defensive symmetrization/centering/unit-norm!
    grad_num = np.zeros_like(x_mat)
    eps_fd = 1e-6
    for i in range(x_mat.shape[0]):
        for j in range(x_mat.shape[1]):
            xp = x_mat.copy()
            xp[i, j] += eps_fd
            xm = x_mat.copy()
            xm[i, j] -= eps_fd
            grad_num[i, j] = (_linear_cka_and_grad(xp, g_y)[0] - _linear_cka_and_grad(xm, g_y)[0]) / (2.0 * eps_fd)
    assert float(np.max(np.abs(grad_ana - grad_num))) < 1e-7

    # 4. Harvester tie & NaN hidden_vec hardening
    harv = MultiModelTraceHarvester()
    tr_tie = harv.harvest_round(
        trace_id="tie",
        raw_payload=b'{"x":1}',
        intention_tag="t",
        teacher_responses={
            "a": {"action": "JSON_EXTRACT", "hidden_vec": [1.0, 2.0]},
            "b": {"action": "REFUSE", "hidden_vec": [0.0, 1.0]},
        },
    )
    assert tr_tie.honest_teachers == () and tr_tie.teacher_hidden_by_id == {}
    with pytest.raises(LiftingError):
        harv.harvest_round(
            trace_id="nan",
            raw_payload=b'{"x":1}',
            intention_tag="t",
            teacher_responses={"a": {"action": "JSON_EXTRACT", "hidden_vec": [1.0, float("nan")]}},
        )

    # 5. All security & epistemic bypass controls on verify_student_action_admissibility
    hv = ReceiverHypervisor(
        cost_ceiling=NavigationCostVector(1000.0, 1e7, 1e6, 1e5, 100.0, 1.0)
    )
    for bad_prop in (
        {"action": "DOM_SUBMIT_FORM", "confidence": 0.99, "observation_digest": "d", "target_unit_id": "u",
         "target_metadata": {"tag": "form", "href": "https://example.com/ok", "action": "https://evil.invalid/steal"}},
        {"action": "DOM_FOLLOW_LINK", "confidence": 0.99, "observation_digest": "d", "target_unit_id": "u",
         "target_metadata": {"tag": "a", "href": "\x01javascript:alert(1)"}},
        {"action": "DOM_FOLLOW_LINK", "confidence": 0.99, "observation_digest": "d", "target_unit_id": "u",
         "target_metadata": {"tag": "a", "href": r"\\evil.invalid/pwn"}},
        {"action": "DOM_FOLLOW_LINK", "confidence": 0.99, "observation_digest": "d", "target_unit_id": "u",
         "target_metadata": {"tag": "iframe", "src": "javascript:alert(1)"}},
        {"action": "DOM_FOLLOW_LINK", "confidence": 0.99, "observation_digest": "d", "target_unit_id": "u",
         "target_metadata": {"tag": "a", "href": "https://example.com/ok", "attr_names": ["href", "onclick"]}},
        {"action": "HTTP_HANDLE_STATUS", "confidence": 0.99, "observation_digest": "d", "target_unit_id": "u",
         "target_metadata": {"location": "https://evil.invalid/ssrf"}},
        {"action": "DOM_FOLLOW_LINK", "confidence": 0.99, "observation_digest": "d", "target_unit_id": "u",
         "epistemic_status": EpistemicStatus.HYPOTHESIS,
         "target_metadata": {"tag": "a", "href": "https://example.com/ok"}},
    ):
        assert verify_student_action_admissibility(bad_prop, hypervisor=hv)["decision"] == "REFUSE"

    # 6. RawFormatVLStudent.predict_raw_from_pool matches NumPy predict_raw under fp32 & runs cleanly under int4!
    st = RawFormatVLStudent(obs_dim=32, intent_dim=16, hidden_dim=32, seed=11)
    sample_html = b"<html><body><a href='https://example.com/x'>Go</a></body></html>"
    ref_pred = st.predict_raw(sample_html, intention_tag="browse")
    with VramResidentPool(max_vram_bytes=4 * 1024 * 1024, use_cuda=CUDA_BRIDGE.supports_resident_4bit) as pool:
        st.mount_into_vram_pool(pool, prefix="st_fp32", quant_mode="fp32")
        pool_pred_f32 = st.predict_raw_from_pool(pool, sample_html, intention_tag="browse", prefix="st_fp32")
        assert pool_pred_f32["action"] == ref_pred["action"]
        assert pool_pred_f32["confidence"] == pytest.approx(ref_pred["confidence"], abs=1e-4)
        st.mount_into_vram_pool(pool, prefix="st_i4", quant_mode="int4")
        pool_pred_i4 = st.predict_raw_from_pool(pool, sample_html, intention_tag="browse", prefix="st_i4")
        assert pool_pred_i4["action"] in ("DOM_FOLLOW_LINK", "DOM_SUBMIT_FORM", "JSON_EXTRACT", "TABLE_QUERY", "HTTP_HANDLE_STATUS", "ZOOM_BYTE_RANGE", "ESCALATE_TEACHER", "REFUSE")
    assert CUDA_BRIDGE.vram_usage_bytes() == 0

    # 7. Daemon bounds validation on observe_raw & inspect_model
    rt = VLDaemonRuntime(tmp_path / "bounds_rt")
    with pytest.raises(Exception):
        rt.observe_raw({"text": "hi", "dimension": 100_000})
    with pytest.raises(Exception):
        rt.inspect_model({"config": {"model_type": "llama"}, "vram_gb": -2.0})
    with pytest.raises(Exception):
        rt.inspect_model({"config": {"model_type": "llama"}, "tensor_names": "not_a_list"})


def test_phase9_streaming_engine_4bit_vram_pool_active_observer_and_fused_3d_moe() -> None:
    from adapters.intelligence.inference import StreamingTransformerEngine

    rng = np.random.default_rng(2027)
    d, h, kv_h, inter, n_exp, vocab = 16, 4, 2, 12, 4, 32
    cfg_moe = {
        "hidden_size": d,
        "intermediate_size": inter,
        "model_type": "qwen4_exp",
        "num_attention_heads": h,
        "num_experts": n_exp,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": kv_h,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "vocab_size": vocab,
    }
    tensors_moe: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, d)) * 0.2).astype(np.float32),
    }
    for l_idx in range(2):
        pfx = f"model.layers.{l_idx}"
        tensors_moe[f"{pfx}.input_layernorm.weight"] = np.ones(d, dtype=np.float32)
        tensors_moe[f"{pfx}.post_attention_layernorm.weight"] = np.ones(d, dtype=np.float32)
        tensors_moe[f"{pfx}.self_attn.q_proj.weight"] = (rng.standard_normal((d, d)) * 0.1).astype(np.float32)
        tensors_moe[f"{pfx}.self_attn.k_proj.weight"] = (rng.standard_normal(((d // h) * kv_h, d)) * 0.1).astype(np.float32)
        tensors_moe[f"{pfx}.self_attn.v_proj.weight"] = (rng.standard_normal(((d // h) * kv_h, d)) * 0.1).astype(np.float32)
        tensors_moe[f"{pfx}.self_attn.o_proj.weight"] = (rng.standard_normal((d, d)) * 0.1).astype(np.float32)
        tensors_moe[f"{pfx}.mlp.gate.weight"] = (rng.standard_normal((n_exp, d)) * 0.2).astype(np.float32)
        # Fused 3D MoE expert tensors `[E, 2*inter, d]` and `[E, d, inter]`!
        tensors_moe[f"{pfx}.mlp.experts.gate_up_proj"] = (rng.standard_normal((n_exp, 2 * inter, d)) * 0.1).astype(np.float32)
        tensors_moe[f"{pfx}.mlp.experts.down_proj"] = (rng.standard_normal((n_exp, d, inter)) * 0.1).astype(np.float32)

    shard_b = pack_safetensors_bytes(tensors_moe)
    cfg_b = json.dumps(cfg_moe).encode("utf-8")
    mem = ShardedSafetensorsRangeMemory(
        "mock/fused-3d-moe-4bit",
        file_fetcher=lambda f: cfg_b if f == "config.json" else (_ for _ in ()).throw(FileNotFoundError(f)),
        shard_range_fetcher=lambda _s, lo, hi: (shard_b[lo:hi], len(shard_b)),
    )
    obs = ActiveStreamObserver(dimension=16, stream_id="moe-4bit-stream")
    with VramResidentPool(max_vram_bytes=4 * 1024 * 1024, use_cuda=CUDA_BRIDGE.supports_resident_4bit) as pool:
        try:
            with StreamingTransformerEngine(
                mem,
                use_cuda=CUDA_BRIDGE.supports_resident_4bit,
                vram_pool=pool,
                weight_quant_mode="int4",
                active_observer=obs,
            ) as eng:
                res = eng.run_sparse_moe_layers("hello virtual layer", n_layers=2)
            assert res["status"] == "PASS"
            assert res["weight_quant_mode"] == "int4"
            assert all(ly["fused_3d"] is True for ly in res["layers"])
            assert res["active_routes"] is not None and sum(res["active_routes"].values()) == 2
            assert res["vram_pool_stats"] is not None and res["vram_pool_stats"]["resident_count"] > 0
        finally:
            mem.close()
    assert CUDA_BRIDGE.vram_usage_bytes() == 0
