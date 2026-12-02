"""Phase 11 Verification Suite — Stage 8 Hardening & 2026 Frontier Progression:
1. Adversarial Soundness & Security Regressions (InlineProjectionLifter FP4 triangle bound & NaN guard,
   InlineMoERouterLifter exact Top-K softmax weights, atomic VramResidentPool replacement, URL/SSRF/IPv6/Location
   guards, EffectLedger POST idempotency & PageSpace CAS replay, root JSON arrays, genome frob/rel forgery parity,
   exact _rational_upper_bound, MLA even-RoPE synthesis, LocalModelVIAgent epistemic honesty).
2. Stage 8.1: Lexical unit-intention cross-features (5/5 unseen exact pointers), real HTML form URL-encoding
   (GET/POST with password exclusion), and CAS-verified DiskPageSpace persistence across daemon/CLI restarts.
3. Stage 8.2: Exact 2026 fused Qwen3.5/Qwen3.8 Gated DeltaNet (`in_proj_qkv` + `A_log`/`dt_bias` + `in_proj_z`
   + `norm` + key-head grouping) FP64 oracle parity, CAS state resume, and hybrid GDN + Shared-Expert sparse MoE.
4. Stage 8.3: Activation-Weighted Procedural Genome compilation (`W @ Sigma_X^{1/2}` SVD) with exact worst-case
   Frobenius certificates audited by BOTH `audit.py` and `audit.mjs`.
"""

from __future__ import annotations

from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
from typing import Any

import numpy as np
import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "python"))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from adapters.cuda import VramResidentPool  # noqa: E402
from adapters.intelligence import IntelligenceError  # noqa: E402
from adapters.intelligence.inference import (  # noqa: E402
    InlineMoERouterLifter,
    InlineProjectionLifter,
    LocalModelVIAgent,
    ShardedSafetensorsRangeMemory,
    StreamingTransformerEngine,
    _PooledWeightSlot,
)
from adapters.intelligence.lifting_and_distill import (  # noqa: E402
    AutopoieticRawNavigator,
    MultiModelTraceHarvester,
    RawFormatVLNavigator,
    _check_safe_url,
    _extract_raw_action_value,
    verify_student_action_admissibility,
)
from adapters.intelligence.weight_store import (  # noqa: E402
    _rational_upper_bound,
    compile_procedural_genome_from_weights,
    compile_structural_operator_from_matrix,
    compute_activation_weighted_error,
    inspect_model_architecture,
    realize_causal_conv1d_step,
    realize_gated_deltanet_step,
    synthesize_procedural_model_genome,
)
from vl.authority import AuthorityRefusedError, EffectLedger, ReceiverHypervisor  # noqa: E402
from vl.canonical import domain_digest  # noqa: E402
from vl.daemon import VLDaemonRuntime  # noqa: E402
from vl.ground import NavigationCostVector  # noqa: E402
from vl.ir import VLRouterError  # noqa: E402
from vl.perception import CausalModelStateJournal, observe_raw_artifact  # noqa: E402
from vl.store import DiskPageSpace  # noqa: E402
from vl.triad import EpistemicStatus  # noqa: E402


def _build_safetensors_bytes(tensors: dict[str, np.ndarray]) -> bytes:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = arr.tobytes()
        header[name] = {"data_offsets": [offset, offset + len(raw)], "dtype": "F32", "shape": list(arr.shape)}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)


def _run_both_auditors(tmp_path: Path, payload: dict[str, Any], name: str, *, expect_pass: bool) -> None:
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    for tag, cmd in (
        ("audit.py", [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(p)]),
        ("audit.mjs", ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(p)]),
    ):
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if expect_pass:
            assert res.returncode == 0, f"{tag} rejected valid {name}: {res.stderr or res.stdout}"
            assert json.loads(res.stdout)["status"] == "PASS"
        else:
            assert res.returncode != 0, f"{tag} unexpectedly accepted forged {name}!"


# ============================================================================
# 1. Soundness Regressions: FP4 Triangle Bound, Exact MoE Router Weights,
#    Exact Rational Upper Bound, MLA Even-RoPE, Genome Forgery Parity, Epistemic Honesty
# ============================================================================


def test_inline_lifter_fp4_triangle_bound_moe_router_weights_and_genome_audit_hardening(tmp_path: Path) -> None:
    # 1. Exact integer rational upper bound NEVER underestimates large floats > 2^53 / 1e9!
    for v_big in (1e8 + 0.123456789, 1e12 + 0.5, 1.0 / 3.0, 1e-15):
        n, d = _rational_upper_bound(v_big)
        assert Fraction(n, d) >= Fraction.from_float(v_big)

    # 2. InlineProjectionLifter with adversarial FP4 rounding-inflated matrix (||W_q||_F = 16 > 1.05 * ||W||_F)
    w_adv = np.full((16, 16), 0.84, dtype=np.float32)
    w_adv[:, 0] = 1.0
    with VramResidentPool(max_vram_bytes=16 * 1024 * 1024, use_cuda=False) as pool:
        slot = _PooledWeightSlot(pool, "adv_fp4", w_adv, quant_mode="fp4")
        frob_w = float(np.linalg.norm(w_adv.astype(np.float64), ord="fro"))
        # Triangle-inequality bound ||W_q||_F <= ||W||_F + ||W - W_q||_F MUST strictly dominate actual error!
        lifter = InlineProjectionLifter(
            slot,
            n_out=16,
            k_in=16,
            weight_frob_norm=frob_w + slot.frob_err,
            max_rank=4,
            rel_tol=0.1,
            abs_tol=10.0,
            name="adv.fp4",
        )
        e0 = np.zeros((1, 16), dtype=np.float32)
        e0[0, 0] = 1.0
        _ = lifter.linear_f32(e0)
        u_orth = np.ones(16, dtype=np.float32)
        u_orth[0] = 0.0
        u_orth /= np.linalg.norm(u_orth)
        h_test = (e0[0] + 0.05 * u_orth)[None, :]
        y_lift = lifter.linear_f32(h_test)[0]
        y_true = slot.linear_f32(h_test)[0]
        true_err = float(np.linalg.norm(y_true.astype(np.float64) - y_lift.astype(np.float64)))
        assert lifter.lifted_evals == 1
        assert true_err <= lifter.max_certified_error

        # Non-finite input MUST NOT poison orthonormal basis!
        _ = lifter.linear_f32(np.array([[np.nan] + [0.0] * 15], dtype=np.float32))
        assert lifter._q_basis is not None and np.isfinite(lifter._q_basis).all()
        assert lifter._y_basis is not None and np.isfinite(lifter._y_basis).all()

    # 3. InlineMoERouterLifter: exact Top-K softmax weights & bounded k_eff == n_experts
    r_mat = np.zeros((4, 8), dtype=np.float64)
    r_mat[0, 0], r_mat[1, 0] = 10.0, 10.0
    r_mat[0, 1], r_mat[1, 1] = 8.0, -8.0
    r_mat[2, 0], r_mat[3, 0] = -10.0, -10.0
    rl = InlineMoERouterLifter(r_mat, max_rank=4, logit_tol=1e-3)
    h0 = np.zeros((1, 8))
    h0[0, 0] = 1.0
    _ = rl.route_scores(h0, top_k=2, norm_topk_only=True)
    h1 = np.zeros((1, 8))
    h1[0, 0], h1[0, 1] = 1.0, 0.4
    s_lift, st = rl.route_scores(h1, top_k=2, norm_topk_only=True)
    assert st["lifted_now"] == 1 and st["refined_topk_tokens"] == 1
    s_true = h1 @ r_mat.T
    p_lift = np.exp(s_lift[0, :2] - np.max(s_lift[0, :2]))
    p_lift /= np.sum(p_lift)
    p_true = np.exp(s_true[0, :2] - np.max(s_true[0, :2]))
    p_true /= np.sum(p_true)
    assert float(np.max(np.abs(p_lift - p_true))) < 1e-12
    # k_eff == n_experts MUST NOT lift with unbounded off-subspace residual!
    rl_all = InlineMoERouterLifter(r_mat, max_rank=1, logit_tol=1e-3)
    _ = rl_all.route_scores(h0, top_k=4)
    _, st_all = rl_all.route_scores(h1, top_k=4)
    assert st_all["lifted_now"] == 0

    # 4. MLA odd-half head_dim=6 synthesis & invalid param guards
    g_mla = synthesize_procedural_model_genome(
        "vl-proc/mla-hd6", n_layers=1, hidden_size=24, n_heads=4, n_kv_heads=2, layer_types=["mla"]
    )
    assert g_mla.config["qk_rope_head_dim"] == 2
    with StreamingTransformerEngine(g_mla.to_provider(), use_cuda=False) as eng:
        assert eng.generate_dense("hi", max_new_tokens=2, adaptive_precision=False)["status"] == "PASS"
    with pytest.raises(IntelligenceError):
        synthesize_procedural_model_genome("bad", n_heads=0)
    with pytest.raises(IntelligenceError):
        synthesize_procedural_model_genome("bad", hidden_size=12, n_heads=4)  # head_dim=3 odd!

    # 5. Cross-language auditors reject forged genome with frob_err > 0 & rel_frob_err == 0!
    rng = np.random.default_rng(7)
    w_r = rng.standard_normal((16, 16)).astype(np.float32)
    comp = compile_procedural_genome_from_weights("forge-frob-rel", {"hidden_size": 16}, {"w": w_r}, max_rank=2, max_sparse_outliers=0)
    forged = comp.to_certificate()
    forged["tensors"][0]["frob_err_num"] = 999
    forged["tensors"][0]["frob_err_den"] = 1
    forged["tensors"][0]["rel_frob_err_num"] = 0
    forged["tensors"][0]["rel_frob_err_den"] = 1
    forged["max_rel_frob_error_num"] = 0
    forged["max_rel_frob_error_den"] = 1
    body = {k: v for k, v in forged.items() if k != "genome_digest"}
    forged["genome_digest"] = domain_digest("vl.procedural-model-genome.v1", body)
    _run_both_auditors(tmp_path, forged, "forged_frob_nonzero_rel_zero", expect_pass=False)

    # 6. Qwen3.8 config-only hc_count/hc_lowrank detection (no tensor_names required!)
    q38 = inspect_model_architecture(
        {"model_type": "qwen4_exp", "text_config": {"hc_count": 4, "hc_lowrank": 320, "hidden_size": 2560, "num_hidden_layers": 48}}
    )
    assert q38["axes"]["residual"] == "mhc_birkhoff"

    # 7. Epistemic honesty: LocalModelVIAgent demotes inline-lifted/quantized-body runs to HYPOTHESIS!
    sub = VLDaemonRuntime(tmp_path / "vi_sub").vi
    g_tiny = synthesize_procedural_model_genome("vl-proc/epistemic", n_layers=1, hidden_size=16, n_heads=2, n_kv_heads=2, vocab_size=32, layer_types=["full_attention"])
    with StreamingTransformerEngine(g_tiny.to_provider(), use_cuda=False, inline_lifting=True) as eng_l:
        agent = LocalModelVIAgent("lifted-agent", eng_l, sub)
        out_c = agent.infer_and_publish_claim(topic="epistemic-test", prompt="hello hello", max_new_tokens=2, adaptive_precision=False)
        assert out_c["inference"]["end_to_end_exact_body"] is False
        assert out_c["published"]["lane"] == "hypothesis"
        assert out_c["published"]["claim"]["epistemic_status"] == EpistemicStatus.HYPOTHESIS.value

    # 8. Regression: ShardedSafetensorsRangeMemory.prefetch_tensors MUST prefetch raw F8_E4M3 bytes without crashing!
    raw_fp8_w = np.full((16, 16), 0x38, dtype=np.uint8)  # +1.0 in FP8 E4M3
    raw_fp8_s = np.full((1, 1), 0.5, dtype=np.float32)
    hdr_fp8 = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": {"data_offsets": [0, raw_fp8_w.nbytes], "dtype": "F8_E4M3", "shape": [16, 16]},
        "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": {"data_offsets": [raw_fp8_w.nbytes, raw_fp8_w.nbytes + raw_fp8_s.nbytes], "dtype": "F32", "shape": [1, 1]},
    }
    hdr_b = json.dumps(hdr_fp8, separators=(",", ":")).encode("utf-8")
    blob_fp8 = struct.pack("<Q", len(hdr_b)) + hdr_b + raw_fp8_w.tobytes() + raw_fp8_s.tobytes()
    cfg_fp8 = json.dumps({"model_type": "qwen4_exp", "hidden_size": 16, "num_hidden_layers": 1, "quantization_config": {"quant_method": "fp8"}}).encode("utf-8")
    mem_fp8 = ShardedSafetensorsRangeMemory(
        "synthetic/fp8-prefetch",
        page_space=DiskPageSpace(tmp_path / "fp8_pf_ps"),
        file_fetcher=lambda fn: cfg_fp8 if fn == "config.json" else (_ for _ in ()).throw(FileNotFoundError(fn)),
        shard_range_fetcher=lambda _sh, lo, hi: (blob_fp8[lo:hi], len(blob_fp8)),
    )
    try:
        mem_fp8._prefetch_tensor_bytes("model.layers.0.mlp.experts.0.gate_proj.weight")
        mem_fp8._prefetch_tensor_bytes("model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv")
        from adapters.intelligence.weight_store import UniversalHttpWeightProvider

        prov_fp8 = UniversalHttpWeightProvider(mem_fp8)
        net_before = mem_fp8.network_bytes_fetched
        arr_fp8, _ = prov_fp8.fetch_weight("model.layers.0.mlp.experts.0.gate_proj.weight")
        assert mem_fp8.network_bytes_fetched == net_before  # 0 extra network bytes after raw prefetch!
        assert np.allclose(arr_fp8, 0.5, atol=1e-6)
    finally:
        mem_fp8.close()


# ============================================================================
# 2. Security & Reliability Regressions: URL/SSRF/IPv6/Location, POST WAL
#    Idempotency, VRAM Atomic Replace, Root JSON Arrays, Table Cell Query
# ============================================================================


def test_security_ssrf_post_wal_idempotency_vram_sync_and_json_array_extract(tmp_path: Path) -> None:
    app = frozenset({"127.0.0.1", "::1"})
    for bad_u in (
        "http:evil.com",
        "http:///evil.com",
        "https:evil.com/path",
        "http://evil.com@127.0.0.1:8080/x",
        "http://127.0.0.1:99999/x",
        "http://127.0.0.1:abc/x",
    ):
        assert _check_safe_url(bad_u, app) is not None, f"Failed to block {bad_u!r}"
    assert _check_safe_url("http://[::1]:8080/ok", app) is None

    hyp = ReceiverHypervisor(cost_ceiling=NavigationCostVector(1000.0, 1e8, 1e8, 1e6, 100.0, 1.0))
    obs_http = observe_raw_artifact(b"HTTP/1.1 302 Found\r\nLocation: http://evil.invalid/steal\r\n\r\n", source="h")
    loc_u = next(u for u in obs_http.units if u.metadata.get("name", "").lower() == "location")
    gate_loc = verify_student_action_admissibility(
        {
            "action": "HTTP_HANDLE_STATUS",
            "confidence": 0.99,
            "observation_digest": obs_http.observation_digest,
            "target_metadata": dict(loc_u.metadata),
            "target_unit_id": loc_u.unit_id,
        },
        hypervisor=hyp,
        approved_hosts=frozenset({"127.0.0.1"}),
    )
    assert gate_loc["admitted"] is False and gate_loc["decision"] == "REFUSE"

    # Root JSON array & nested 2D array extraction + table_cell query
    raw_arr = b'[{"price":42,"matrix":[[1,2],[3,4]]},{"price":99}]'
    obs_arr = observe_raw_artifact(raw_arr, source="arr")
    u_p = next(u for u in obs_arr.units if u.metadata.get("path") == "$[0].price")
    assert _extract_raw_action_value("JSON_EXTRACT", obs_arr, raw_arr, u_p.unit_id)["extracted"] == 42
    u_m = next(u for u in obs_arr.units if u.metadata.get("path") == "$[0].matrix[1][0]")
    assert _extract_raw_action_value("JSON_EXTRACT", obs_arr, raw_arr, u_m.unit_id)["extracted"] == 3

    raw_csv = b"node,status\nalpha,up\nbeta,down\n"
    obs_csv = observe_raw_artifact(raw_csv, source="csv")
    u_cell = next(u for u in obs_csv.units if u.kind == "table_cell" and u.metadata.get("preview") == "beta")
    ex_cell = _extract_raw_action_value("TABLE_QUERY", obs_csv, raw_csv, u_cell.unit_id)
    assert ex_cell["cell_value"] == "beta" and ex_cell["row"]["status"] == "down"

    # Atomic VramResidentPool weight replacement on online_adapt!
    with VramResidentPool(max_vram_bytes=16 * 1024 * 1024, use_cuda=False) as pool:
        nav = RawFormatVLNavigator(obs_dim=16, intent_dim=8, hidden_dim=16, pointer_dim=8, seed=11)
        nav.mount_to_vram_pool(pool, prefix="sync_nav", quant_mode="fp32")
        obs_j = observe_raw_artifact(b'{"a":1,"b":2}', source="j")
        tgt_b = next(u.unit_id for u in obs_j.units if u.metadata.get("path") == "$.b")
        wal = EffectLedger(tmp_path / "sync_wal.jsonl")
        auto_v = AutopoieticRawNavigator(
            nav,
            hypervisor=hyp,
            effect_ledger=wal,
            approved_hosts=frozenset({"127.0.0.1"}),
            teacher_fleet_fn=lambda o, _i: {"t1": {"action": "JSON_EXTRACT", "target_unit_id": tgt_b}},
            vram_pool=pool,
            vram_prefix="sync_nav",
            vram_quant_mode="fp32",
        )
        _ = auto_v.step_raw(b'{"a":1,"b":2}', intention_tag="extract b", online_adapt=True)
        p_cpu = nav.predict_raw(obs_j, intention_tag="extract b")
        p_pool = nav.predict_raw_from_pool(pool, obs_j, intention_tag="extract b", prefix="sync_nav")
        assert abs(p_cpu["confidence"] - p_pool["confidence"]) < 1e-5

    # EffectLedger WAL prevents POST double-execution across restart & recovers payload from DiskPageSpace CAS!
    ps = DiskPageSpace(tmp_path / "post_ps")
    ledger = EffectLedger(tmp_path / "post_wal.jsonl")
    html_post = b'<html><body><form action="/pay" method="POST"><input name="amt" value="100"></form></body></html>'
    obs_f = observe_raw_artifact(html_post, source="f")
    f_uid = next(u.unit_id for u in obs_f.units if u.metadata.get("tag") == "form")
    net_calls: list[tuple[str, str, bytes | None]] = []

    def _mock_http(url: str, *, method: str = "GET", body: bytes | None = None, **_: Any) -> tuple[int, dict[str, str], bytes]:
        net_calls.append((method, url, body))
        return 200, {"content-type": "application/json"}, b'{"receipt":"ok"}'

    nav_p = RawFormatVLNavigator(obs_dim=16, intent_dim=8, hidden_dim=16, pointer_dim=8, seed=3)
    auto1 = AutopoieticRawNavigator(
        nav_p,
        hypervisor=hyp,
        effect_ledger=ledger,
        approved_hosts=frozenset({"hosta", "hostb"}),
        teacher_fleet_fn=lambda _o, _i: {"t1": {"action": "DOM_SUBMIT_FORM", "target_unit_id": f_uid}},
        http_fetcher=_mock_http,
        page_space=ps,
    )
    r1 = auto1.step_raw(html_post, intention_tag="pay", base_url="http://hosta/checkout", online_adapt=False)
    assert r1["admitted"] and len(net_calls) == 1 and net_calls[0] == ("POST", "http://hosta/pay", b"amt=100")

    # Simulated restart: fresh AutopoieticRawNavigator sharing DiskPageSpace + EffectLedger -> ZERO second POST!
    auto2 = AutopoieticRawNavigator(
        nav_p,
        hypervisor=hyp,
        effect_ledger=ledger,
        approved_hosts=frozenset({"hosta", "hostb"}),
        teacher_fleet_fn=lambda _o, _i: {"t1": {"action": "DOM_SUBMIT_FORM", "target_unit_id": f_uid}},
        http_fetcher=_mock_http,
        page_space=ps,
    )
    r2 = auto2.step_raw(html_post, intention_tag="pay", base_url="http://hosta/checkout", online_adapt=False)
    assert r2["admitted"] and len(net_calls) == 1 and r2["next_payload_bytes"] == b'{"receipt":"ok"}'

    # Same relative HTML on hostb MUST NOT collide with hosta intent_id!
    r3 = auto2.step_raw(html_post, intention_tag="pay", base_url="http://hostb/checkout", online_adapt=False)
    assert r3["admitted"] and len(net_calls) == 2 and net_calls[1][1] == "http://hostb/pay"


# ============================================================================
# 3. Stage 8.1: 5/5 Unseen Lexical Pointer Generalization, Live Form URL-Encoding,
#    DiskPageSpace Persistence & Tamper Refusal, and CLI `vl navigate-raw`
# ============================================================================


def test_stage81_unseen_lexical_pointers_live_form_encoding_and_disk_persistence_cli(tmp_path: Path) -> None:
    harv = MultiModelTraceHarvester()
    train_cases = [
        (b'<html><body><a href="/docs">Docs</a><a href="/about">About</a></body></html>', "open docs", "DOM_FOLLOW_LINK", lambda o: next(u.unit_id for u in o.units if u.metadata.get("href") == "/docs")),
        (b'<html><body><a href="/shop">Shop</a><a href="/pricing">Pricing</a></body></html>', "open pricing", "DOM_FOLLOW_LINK", lambda o: next(u.unit_id for u in o.units if u.metadata.get("href") == "/pricing")),
        (b'{"metrics":{"latency_ms":12,"uptime":99}}', "extract latency_ms", "JSON_EXTRACT", lambda o: next(u.unit_id for u in o.units if u.metadata.get("path") == "$.metrics.latency_ms")),
        (b'{"billing":{"pro_price":49,"trial_days":14}}', "extract trial_days", "JSON_EXTRACT", lambda o: next(u.unit_id for u in o.units if u.metadata.get("path") == "$.billing.trial_days")),
        (b"node,status\nalpha,up\nbeta,down\n", "query beta row", "TABLE_QUERY", lambda o: next(u.unit_id for u in o.units if u.kind == "table_row" and u.metadata.get("row_index") == 2)),
        (b"gpu,state\nrtx4060,ready\ncpu,idle\n", "query rtx4060 row", "TABLE_QUERY", lambda o: next(u.unit_id for u in o.units if u.kind == "table_row" and u.metadata.get("row_index") == 1)),
    ]
    for i, (raw, intent, act, fn) in enumerate(train_cases):
        obs = observe_raw_artifact(raw, source=f"tr{i}")
        harv.harvest_round(trace_id=f"tr-{i}", raw_payload=raw, intention_tag=intent, teacher_responses={"t1": {"action": act, "target_unit_id": fn(obs)}})

    nav = RawFormatVLNavigator(obs_dim=32, intent_dim=12, hidden_dim=48, pointer_dim=24, seed=73)
    nav.train_on_harvested_traces(harv, epochs=120, lr=0.02, lambda_ptr=1.0, lambda_cka=0.0)

    unseen = [
        (b'{"billing":{"trial_days":14,"enterprise_usd":499}}', "extract enterprise_usd", "JSON_EXTRACT", lambda o: next(u.unit_id for u in o.units if u.metadata.get("path") == "$.billing.enterprise_usd")),
        (b'{"config":{"max_tokens":8192,"timeout_sec":30}}', "extract timeout_sec", "JSON_EXTRACT", lambda o: next(u.unit_id for u in o.units if u.metadata.get("path") == "$.config.timeout_sec")),
        (b'<html><body><a href="/careers">Careers</a><a href="/changelog">Changelog</a></body></html>', "open changelog", "DOM_FOLLOW_LINK", lambda o: next(u.unit_id for u in o.units if u.metadata.get("href") == "/changelog")),
        (b"service,region\nauth,us-west\nsearch,eu-central\n", "query search row", "TABLE_QUERY", lambda o: next(u.unit_id for u in o.units if u.kind == "table_row" and u.metadata.get("row_index") == 2)),
        (b'<html><body><a href="/telemetry">Telemetry</a><a href="/contact">Contact</a></body></html>', "open telemetry", "DOM_FOLLOW_LINK", lambda o: next(u.unit_id for u in o.units if u.metadata.get("href") == "/telemetry")),
    ]
    for raw, intent, exp_act, fn in unseen:
        obs = observe_raw_artifact(raw, source="unseen")
        pred = nav.predict_raw(obs, intention_tag=intent)
        assert pred["action"] == exp_act
        assert pred["target_unit_id"] == fn(obs)

    # CAS persistence round-trip + tamper refusal
    ps_nav = DiskPageSpace(tmp_path / "nav_cas")
    manifest = nav.save_to_page_space(ps_nav)
    nav_restored = RawFormatVLNavigator.load_from_page_space(ps_nav, manifest)
    for k in nav.params:
        assert np.array_equal(nav.params[k], nav_restored.params[k])
    with pytest.raises(AuthorityRefusedError):
        RawFormatVLNavigator.load_from_page_space(ps_nav, {**manifest, "state_digest": "0" * 64})

    # Live HTTP server form POST + GET URL-encoding (excluding type="password")
    received: list[tuple[str, str, str, str]] = []

    class _FormSrv(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def do_POST(self) -> None:
            cl = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(cl).decode("utf-8")
            received.append(("POST", self.path, str(self.headers.get("Content-Type", "")), body))
            resp = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def do_GET(self) -> None:
            received.append(("GET", self.path, "", ""))
            resp = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FormSrv)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        hyp = ReceiverHypervisor(cost_ceiling=NavigationCostVector(1000.0, 1e8, 1e8, 1e6, 100.0, 1.0))
        auto = AutopoieticRawNavigator(
            nav,
            hypervisor=hyp,
            effect_ledger=EffectLedger(tmp_path / "form_wal.jsonl"),
            approved_hosts=frozenset({"127.0.0.1"}),
            page_space=ps_nav,
            teacher_fleet_fn=lambda o, _i: {
                "t1": {"action": "DOM_SUBMIT_FORM", "target_unit_id": next(u.unit_id for u in o.units if u.metadata.get("tag") == "form")}
            },
        )
        html_post = b'<html><body><form action="/checkout" method="POST"><input name="plan" value="pro"><input type="hidden" name="qty" value="2"><input type="password" name="pw" value="secret"></form></body></html>'
        html_get = b'<html><body><form action="/search" method="GET"><input name="q" value="virtual layer"></form></body></html>'
        auto.step_raw(html_post, intention_tag="submit checkout", base_url=f"http://127.0.0.1:{port}/", online_adapt=False)
        auto.step_raw(html_get, intention_tag="submit search", base_url=f"http://127.0.0.1:{port}/", online_adapt=False)
        assert received[0] == ("POST", "/checkout", "application/x-www-form-urlencoded", "plan=pro&qty=2")
        assert received[1] == ("GET", "/search?q=virtual+layer", "", "")
    finally:
        srv.shutdown()
        srv.server_close()

    # Daemon DiskPageSpace persistence -> cold CLI `python -m vl navigate-raw` subprocess on unseen JSON!
    rt_dir = tmp_path / "daemon_nav_persist"
    rt = VLDaemonRuntime(rt_dir)
    # Invalid min_confidence rejected cleanly
    with pytest.raises(VLRouterError):
        rt.navigate_raw({"intention_tag": "x", "min_confidence": -0.5, "text": "{}"})
    # synthesize_procedural with n_heads=1 works cleanly
    syn1 = rt.synthesize_procedural({"hidden_size": 16, "n_heads": 1, "n_layers": 1, "rank": 2})
    assert syn1["status"] == "PASS"

    j1 = '{"metrics":{"latency_ms":12,"uptime":99}}'
    j2 = '{"billing":{"pro_price":49,"trial_days":14}}'
    u1 = next(u.unit_id for u in observe_raw_artifact(j1, source="d1").units if u.metadata.get("path") == "$.metrics.latency_ms")
    u2 = next(u.unit_id for u in observe_raw_artifact(j2, source="d2").units if u.metadata.get("path") == "$.billing.pro_price")
    r_tr = rt.navigate_raw(
        {
            "epochs": 60,
            "intention_tag": "extract latency_ms",
            "text": j1,
            "train_traces": [
                {"action": "JSON_EXTRACT", "intention_tag": "extract latency_ms", "target_unit_id": u1, "text": j1},
                {"action": "JSON_EXTRACT", "intention_tag": "extract pro_price", "target_unit_id": u2, "text": j2},
            ],
        }
    )
    assert r_tr["admitted"] is True and r_tr["navigator_state_digest"] is not None

    unseen_f = tmp_path / "unseen_cli.json"
    unseen_f.write_text('{"billing":{"trial_days":14,"enterprise_usd":499}}', encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vl",
            "navigate-raw",
            "--intent",
            "extract enterprise_usd",
            "--file",
            str(unseen_f),
            "--data-dir",
            str(rt_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        timeout=30,
    )
    cli_res = json.loads(proc.stdout)
    assert cli_res["status"] == "PASS" and cli_res["admitted"] is True
    assert cli_res["action"] == "JSON_EXTRACT" and cli_res["extracted"]["extracted"] == 499


# ============================================================================
# 4. Stage 8.2: Exact 2026 Fused Qwen3.5/Qwen3.8 Gated DeltaNet FP64 Parity,
#    CAS Resume, and Hybrid Fused-GDN + Shared-Expert Sparse MoE Execution
# ============================================================================


def test_stage82_fused_qwen38_gdn_exact_f64_parity_cas_resume_and_shared_expert_moe(tmp_path: Path) -> None:
    rng = np.random.default_rng(3800)
    d = 16
    n_k_heads = 2
    n_v_heads = 4
    dk = 4
    dv = 4
    q_dim = n_k_heads * dk
    k_dim = n_k_heads * dk
    v_dim = n_v_heads * dv
    qkv_dim = q_dim + k_dim + v_dim
    k_conv = 4
    inter = 20
    vocab = 32
    eps = 1e-6

    cfg = {
        "head_dim": 4,
        "hidden_size": d,
        "intermediate_size": inter,
        "layer_types": ["linear_attention"],
        "linear_conv_kernel_dim": k_conv,
        "linear_key_head_dim": dk,
        "linear_num_key_heads": n_k_heads,
        "linear_num_value_heads": n_v_heads,
        "linear_value_head_dim": dv,
        "model_type": "qwen4_exp_text",
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "num_key_value_heads": 2,
        "rms_norm_eps": eps,
        "tie_word_embeddings": True,
        "vocab_size": vocab,
    }
    w: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, d)) * 0.2).astype(np.float32),
        "model.norm.weight": (1.0 + rng.standard_normal(d) * 0.05).astype(np.float32),
        "model.layers.0.input_layernorm.weight": (1.0 + rng.standard_normal(d) * 0.05).astype(np.float32),
        "model.layers.0.post_attention_layernorm.weight": (1.0 + rng.standard_normal(d) * 0.05).astype(np.float32),
        "model.layers.0.linear_attn.in_proj_qkv.weight": (rng.standard_normal((qkv_dim, d)) * 0.15).astype(np.float32),
        "model.layers.0.linear_attn.in_proj_a.weight": (rng.standard_normal((n_v_heads, d)) * 0.15).astype(np.float32),
        "model.layers.0.linear_attn.in_proj_b.weight": (rng.standard_normal((n_v_heads, d)) * 0.15).astype(np.float32),
        "model.layers.0.linear_attn.in_proj_z.weight": (rng.standard_normal((v_dim, d)) * 0.15).astype(np.float32),
        "model.layers.0.linear_attn.A_log": (rng.standard_normal(n_v_heads) * 0.2 - 1.0).astype(np.float32),
        "model.layers.0.linear_attn.dt_bias": (rng.standard_normal(n_v_heads) * 0.1).astype(np.float32),
        "model.layers.0.linear_attn.conv1d.weight": (rng.standard_normal((qkv_dim, 1, k_conv)) * 0.15).astype(np.float32),
        "model.layers.0.linear_attn.norm.weight": (1.0 + rng.standard_normal(dv) * 0.05).astype(np.float32),
        "model.layers.0.linear_attn.out_proj.weight": (rng.standard_normal((d, v_dim)) * 0.15).astype(np.float32),
        "model.layers.0.mlp.gate_proj.weight": (rng.standard_normal((inter, d)) * 0.1).astype(np.float32),
        "model.layers.0.mlp.up_proj.weight": (rng.standard_normal((inter, d)) * 0.1).astype(np.float32),
        "model.layers.0.mlp.down_proj.weight": (rng.standard_normal((d, inter)) * 0.1).astype(np.float32),
    }

    blob = _build_safetensors_bytes(w)
    cfg_b = json.dumps(cfg).encode("utf-8")
    ps = DiskPageSpace(tmp_path / "gdn_ps")
    mem = ShardedSafetensorsRangeMemory(
        "synthetic/qwen38-fused-gdn",
        page_space=ps,
        file_fetcher=lambda fn: cfg_b if fn == "config.json" else (_ for _ in ()).throw(FileNotFoundError(fn)),
        shard_range_fetcher=lambda _sh, lo, hi: (blob[lo:hi], len(blob)),
    )

    # Independent FP64 oracle for fused Qwen3.8 Gated DeltaNet
    def _rms64(x_in: np.ndarray, nw: np.ndarray) -> np.ndarray:
        x64 = x_in.astype(np.float64)
        return (x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)) * nw.astype(np.float64)

    toks = [2, 7, 11, 19]
    x_ref = w["model.embed_tokens.weight"][toks].astype(np.float64)
    h = _rms64(x_ref, w["model.layers.0.input_layernorm.weight"])
    qkv_all = h @ w["model.layers.0.linear_attn.in_proj_qkv.weight"].astype(np.float64).T
    a_all = h @ w["model.layers.0.linear_attn.in_proj_a.weight"].astype(np.float64).T
    b_all = h @ w["model.layers.0.linear_attn.in_proj_b.weight"].astype(np.float64).T
    z_all = h @ w["model.layers.0.linear_attn.in_proj_z.weight"].astype(np.float64).T
    conv_w = w["model.layers.0.linear_attn.conv1d.weight"][:, 0, :]
    conv_hist = np.zeros((k_conv - 1, qkv_dim), dtype=np.float32)
    gdn_st = np.zeros((n_v_heads, dv, dk), dtype=np.float32)
    a_log = w["model.layers.0.linear_attn.A_log"].astype(np.float64)
    dt_bias = w["model.layers.0.linear_attn.dt_bias"].astype(np.float64)
    nw_gdn = w["model.layers.0.linear_attn.norm.weight"].astype(np.float64)
    gdn_outs = []
    for t in range(len(toks)):
        c_out, conv_hist = realize_causal_conv1d_step(qkv_all[t].astype(np.float32), conv_w, conv_hist)
        c64 = c_out.astype(np.float64)
        c_silu = c64 / (1.0 + np.exp(-c64))
        qh = c_silu[:q_dim].reshape(n_k_heads, dk)
        kh = c_silu[q_dim : q_dim + k_dim].reshape(n_k_heads, dk)
        vh = c_silu[q_dim + k_dim :].reshape(n_v_heads, dv)
        qh = np.repeat(qh / (np.linalg.norm(qh, axis=-1, keepdims=True) + 1e-6), n_v_heads // n_k_heads, axis=0)
        kh = np.repeat(kh / (np.linalg.norm(kh, axis=-1, keepdims=True) + 1e-6), n_v_heads // n_k_heads, axis=0)
        a_in = a_all[t] + dt_bias
        alpha = np.exp(-np.exp(a_log) * np.log1p(np.exp(a_in)))
        beta = 1.0 / (1.0 + np.exp(-b_all[t]))
        yh, gdn_st = realize_gated_deltanet_step(
            qh.astype(np.float32), kh.astype(np.float32), vh.astype(np.float32), alpha.astype(np.float32), beta.astype(np.float32), gdn_st
        )
        yh_n = _rms64(yh, nw_gdn).reshape(-1)
        z_silu = z_all[t] / (1.0 + np.exp(-z_all[t]))
        gdn_outs.append(yh_n * z_silu)
    x_ref = x_ref + (np.stack(gdn_outs, axis=0) @ w["model.layers.0.linear_attn.out_proj.weight"].astype(np.float64).T)
    hf = _rms64(x_ref, w["model.layers.0.post_attention_layernorm.weight"])
    g1 = hf @ w["model.layers.0.mlp.gate_proj.weight"].astype(np.float64).T
    u1 = hf @ w["model.layers.0.mlp.up_proj.weight"].astype(np.float64).T
    x_ref = x_ref + (((g1 / (1.0 + np.exp(-g1))) * u1) @ w["model.layers.0.mlp.down_proj.weight"].astype(np.float64).T)

    journal = CausalModelStateJournal(ps, journal_path=tmp_path / "gdn_journal.jsonl")
    with StreamingTransformerEngine(mem, use_cuda=False) as eng:
        x_eng = eng._forward_layer_stateful(0, eng._lookup_embeddings(toks), np.arange(len(toks), dtype=np.int64))
        assert float(np.max(np.abs(x_eng.astype(np.float64) - x_ref))) < 1e-5
        unint = eng.generate_dense("qwen38", max_new_tokens=6, adaptive_precision=False)

    with StreamingTransformerEngine(mem, use_cuda=False) as eng_a:
        p1 = eng_a.generate_dense("qwen38", max_new_tokens=3, adaptive_precision=False)
        ck = eng_a.checkpoint_causal_state(journal, sequence_id="gdn-fused-split")
        assert ck["tensor_count"] == 2  # gdn_state + gdn_conv_hist
    with StreamingTransformerEngine(mem, use_cuda=False) as eng_b:
        eng_b.restore_causal_state(journal, snapshot_digest=ck["snapshot_digest"])
        p2 = eng_b.generate_dense("", max_new_tokens=3, adaptive_precision=False, continue_from_state=True)
    assert p1["generated_token_ids"] + p2["generated_token_ids"] == unint["generated_token_ids"]
    mem.close()

    # Hybrid Fused-GDN + Shared-Expert + Sparse Top-2-of-4 MoE inside run_sparse_moe_layers!
    cfg_moe = {**cfg, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 12, "shared_expert_intermediate_size": 12}
    w_moe = {k: v for k, v in w.items() if ".mlp." not in k}
    w_moe["model.layers.0.mlp.gate.weight"] = (rng.standard_normal((4, d)) * 0.2).astype(np.float32)
    w_moe["model.layers.0.mlp.shared_expert.gate_proj.weight"] = (rng.standard_normal((12, d)) * 0.1).astype(np.float32)
    w_moe["model.layers.0.mlp.shared_expert.up_proj.weight"] = (rng.standard_normal((12, d)) * 0.1).astype(np.float32)
    w_moe["model.layers.0.mlp.shared_expert.down_proj.weight"] = (rng.standard_normal((d, 12)) * 0.1).astype(np.float32)
    w_moe["model.layers.0.mlp.shared_expert_gate.weight"] = (rng.standard_normal((1, d)) * 0.1).astype(np.float32)
    for e in range(4):
        w_moe[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = (rng.standard_normal((12, d)) * 0.1).astype(np.float32)
        w_moe[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = (rng.standard_normal((12, d)) * 0.1).astype(np.float32)
        w_moe[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = (rng.standard_normal((d, 12)) * 0.1).astype(np.float32)
    blob_m = _build_safetensors_bytes(w_moe)
    cfg_mb = json.dumps(cfg_moe).encode("utf-8")
    mem_m = ShardedSafetensorsRangeMemory(
        "synthetic/qwen38-gdn-moe",
        file_fetcher=lambda fn: cfg_mb if fn == "config.json" else (_ for _ in ()).throw(FileNotFoundError(fn)),
        shard_range_fetcher=lambda _sh, lo, hi: (blob_m[lo:hi], len(blob_m)),
    )
    try:
        with StreamingTransformerEngine(mem_m, use_cuda=False, max_layers=1) as eng_m:
            res_m = eng_m.run_sparse_moe_layers("hybrid moe", n_layers=1, verify_layer0_f64=True)
            assert res_m["status"] == "PASS"
            assert res_m["layers"][0]["mixer"] == "gdn"
            assert res_m["layers"][0]["has_shared_expert"] is True
            assert res_m["layer0_moe_f64_max_diff"] is not None and res_m["layer0_moe_f64_max_diff"] < 1e-5
    finally:
        mem_m.close()


# ============================================================================
# 5. Stage 8.3: Activation-Weighted Procedural Genome Compilation
# ============================================================================


def test_stage83_activation_weighted_procedural_genome_compilation_and_audit(tmp_path: Path) -> None:
    rng = np.random.default_rng(803)
    # High-entropy full-rank weight matrix W (64x64) operating on a rank-8 activation manifold!
    w_dense = (rng.standard_normal((64, 64)) * 0.25).astype(np.float32)
    u_act = rng.standard_normal((8, 64))
    xs = rng.standard_normal((128, 8)) @ u_act + rng.standard_normal((128, 64)) * 1e-3
    cov_x = (xs.T @ xs) / float(xs.shape[0])

    op_unw, _, _ = compile_structural_operator_from_matrix(w_dense, max_rank=8, max_sparse_outliers=16)
    op_aw, _, _ = compile_structural_operator_from_matrix(
        w_dense, max_rank=8, max_sparse_outliers=16, activation_cov=cov_x, ridge=1e-6
    )
    err_unw = compute_activation_weighted_error(w_dense, op_unw, cov_x)
    err_aw = compute_activation_weighted_error(w_dense, op_aw, cov_x)
    # Activation-weighted SVD + Sigma_X-metric sparse descent achieves > 100x lower output error at <= byte budget!
    assert op_aw.procedural_bytes <= op_unw.procedural_bytes
    assert err_aw < 0.005 and err_unw > 0.5 and err_aw < err_unw * 0.01

    # Full ProceduralModelGenome certificate STILL carries exact worst-case Frobenius bound & passes BOTH auditors!
    gen = compile_procedural_genome_from_weights(
        "vl-compiled/act-weighted-64",
        {"hidden_size": 64, "num_hidden_layers": 1},
        {"layer.0.proj": w_dense},
        max_rank=8,
        max_sparse_outliers=16,
        activation_covs={"layer.0.proj": cov_x},
        ridge=1e-6,
    )
    _run_both_auditors(tmp_path, gen.to_certificate(), "act_weighted_genome", expect_pass=True)
    rec = gen.records[0]
    frob_ub = rec.frob_err_num / rec.frob_err_den
    for _ in range(16):
        xv = rng.standard_normal(64).astype(np.float32)
        diff_n = float(np.linalg.norm(w_dense.astype(np.float64) @ xv.astype(np.float64) - gen.operators["layer.0.proj"].matvec(xv).astype(np.float64)))
        assert diff_n <= frob_ub * float(np.linalg.norm(xv.astype(np.float64))) + 1e-5
