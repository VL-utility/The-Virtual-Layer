"""Phase 10 Verification Suite — Stage 7: 2026 Hybrid Frontier Primitives (LFM3/Qwen3.8),
Procedural Model Genomes (12-Schema Cross-Language Audit), Inline Projection & MoE-Router Lifting,
Dual-Head Relational Graph-Attention RawFormatVLNavigator, Closed-Loop AutopoieticRawNavigator,
and Persistent VL-Daemon / MCP / CLI Integration.
"""

from __future__ import annotations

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
from adapters.intelligence import IntelligenceError, apply_rotary_emb  # noqa: E402
from adapters.intelligence.inference import (  # noqa: E402
    InlineMoERouterLifter,
    InlineProjectionLifter,
    ShardedSafetensorsRangeMemory,
    StreamingTransformerEngine,
)
from adapters.intelligence.lifting_and_distill import (  # noqa: E402
    AutopoieticRawNavigator,
    MultiModelTraceHarvester,
    RawFormatVLNavigator,
    _double_center_gram,
)
from adapters.intelligence.weight_store import (  # noqa: E402
    compile_procedural_genome_from_weights,
    inspect_model_architecture,
    realize_shortconv_step,
    synthesize_procedural_model_genome,
)
from vl.authority import AuthorityRefusedError, EffectLedger, ReceiverHypervisor  # noqa: E402
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime  # noqa: E402
from vl.ground import NavigationCostVector  # noqa: E402
from vl.mcp_server import VLMcpServer  # noqa: E402
from vl.perception import CausalModelStateJournal, observe_raw_artifact  # noqa: E402
from vl.store import DiskPageSpace  # noqa: E402
from vl.vi_protocol import CenteredGramRelationalSketch, compare_relational_sketches  # noqa: E402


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


def _run_both_auditors(tmp_path: Path, payload: dict[str, Any], name: str, *, expect_pass: bool) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    outs: list[dict[str, Any] | None] = []
    for tag, cmd in (
        ("audit.py", [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(p)]),
        ("audit.mjs", ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(p)]),
    ):
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if expect_pass:
            assert res.returncode == 0, f"{tag} rejected valid {name}: {res.stderr or res.stdout}"
            parsed = json.loads(res.stdout)
            assert parsed["status"] == "PASS"
            outs.append(parsed)
        else:
            assert res.returncode != 0, f"{tag} unexpectedly accepted forged {name}!"
            outs.append(None)
    return outs[0], outs[1]


# ============================================================================
# 1. Exact LFM3 2026 Hybrid Architecture (ShortConv + Full/Sliding GQA + Gate
#    + Partial RoPE + Sandwich Norm + feed_forward.w1/w2/w3) & CAS State Resume
# ============================================================================


def test_lfm3_2026_hybrid_exact_primitives_and_cas_resume(tmp_path: Path) -> None:
    """Verify exact LFM3 hybrid forward equations against independent FP64 oracle and bit-exact CAS resume."""
    rng = np.random.default_rng(2026)
    d = 16
    n_heads = 4
    n_kv_heads = 2
    head_dim = 4
    inter = 24
    vocab = 32
    k_conv = 7
    eps = 1e-5
    cfg = {
        "conv_L_cache": k_conv,
        "head_dim": head_dim,
        "hidden_size": d,
        "intermediate_size": inter,
        "layer_types": ["conv", "full_attention", "sliding_attention"],
        "model_type": "lfm3",
        "norm_eps": eps,
        "num_attention_heads": n_heads,
        "num_hidden_layers": 3,
        "num_key_value_heads": n_kv_heads,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0},
            "sliding_attention": {"rope_theta": 10000.0},
        },
        "sliding_window": 2,
        "tie_word_embeddings": True,
        "use_sandwich_norm": True,
        "vocab_size": vocab,
    }
    weights: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, d)) * 0.2).astype(np.float32),
        "model.embedding_norm.weight": (1.0 + rng.standard_normal(d) * 0.05).astype(np.float32),
    }
    for li, lt in enumerate(cfg["layer_types"]):
        pfx = f"model.layers.{li}"
        weights[f"{pfx}.operator_norm.weight"] = (1.0 + rng.standard_normal(d) * 0.05).astype(np.float32)
        weights[f"{pfx}.post_operator_norm.weight"] = (1.0 + rng.standard_normal(d) * 0.05).astype(np.float32)
        weights[f"{pfx}.ffn_norm.weight"] = (1.0 + rng.standard_normal(d) * 0.05).astype(np.float32)
        weights[f"{pfx}.post_ffn_norm.weight"] = (1.0 + rng.standard_normal(d) * 0.05).astype(np.float32)
        weights[f"{pfx}.feed_forward.w1.weight"] = (rng.standard_normal((inter, d)) * 0.1).astype(np.float32)
        weights[f"{pfx}.feed_forward.w3.weight"] = (rng.standard_normal((inter, d)) * 0.1).astype(np.float32)
        weights[f"{pfx}.feed_forward.w2.weight"] = (rng.standard_normal((d, inter)) * 0.1).astype(np.float32)
        if lt == "conv":
            weights[f"{pfx}.conv.in_proj.weight"] = (rng.standard_normal((3 * d, d)) * 0.1).astype(np.float32)
            weights[f"{pfx}.conv.conv.weight"] = (rng.standard_normal((d, 1, k_conv)) * 0.1).astype(np.float32)
            weights[f"{pfx}.conv.out_proj.weight"] = (rng.standard_normal((d, d)) * 0.1).astype(np.float32)
        else:
            weights[f"{pfx}.self_attn.q_proj.weight"] = (rng.standard_normal((n_heads * head_dim, d)) * 0.1).astype(np.float32)
            weights[f"{pfx}.self_attn.k_proj.weight"] = (rng.standard_normal((n_kv_heads * head_dim, d)) * 0.1).astype(np.float32)
            weights[f"{pfx}.self_attn.v_proj.weight"] = (rng.standard_normal((n_kv_heads * head_dim, d)) * 0.1).astype(np.float32)
            weights[f"{pfx}.self_attn.o_proj.weight"] = (rng.standard_normal((d, n_heads * head_dim)) * 0.1).astype(np.float32)
            weights[f"{pfx}.self_attn.q_norm.weight"] = (1.0 + rng.standard_normal(head_dim) * 0.05).astype(np.float32)
            weights[f"{pfx}.self_attn.k_norm.weight"] = (1.0 + rng.standard_normal(head_dim) * 0.05).astype(np.float32)
            weights[f"{pfx}.self_attn.gate_proj.weight"] = (rng.standard_normal((n_heads, d)) * 0.15).astype(np.float32)

    blob = _build_safetensors_bytes(weights)
    cfg_bytes = json.dumps(cfg).encode("utf-8")

    def _file_fetcher(fn: str) -> bytes:
        if fn == "config.json":
            return cfg_bytes
        raise FileNotFoundError(fn)

    def _range_fetcher(_sh: str, lo: int, hi: int) -> tuple[bytes, int | None]:
        return blob[lo:hi], len(blob)

    ps = DiskPageSpace(tmp_path / "lfm3_ps")
    mem = ShardedSafetensorsRangeMemory(
        "synthetic/lfm3-mini",
        page_space=ps,
        file_fetcher=_file_fetcher,
        shard_range_fetcher=_range_fetcher,
    )

    # Independent FP64 oracle for all 3 LFM3 hybrid layers over a 5-token sequence
    def _rms64(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        x64 = x.astype(np.float64)
        rms = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
        return (x64 / rms) * w.astype(np.float64)

    toks = [1, 5, 9, 13, 17]
    pos_all = np.arange(len(toks), dtype=np.int64)
    x_ref = weights["model.embed_tokens.weight"][toks].astype(np.float64)

    for li, lt in enumerate(cfg["layer_types"]):
        pfx = f"model.layers.{li}"
        h = _rms64(x_ref, weights[f"{pfx}.operator_norm.weight"])
        if lt == "conv":
            hist = np.zeros((k_conv - 1, d), dtype=np.float32)
            cw = weights[f"{pfx}.conv.conv.weight"][:, 0, :]
            outs = []
            for t in range(len(toks)):
                yt, hist = realize_shortconv_step(
                    h[t].astype(np.float32),
                    weights[f"{pfx}.conv.in_proj.weight"],
                    cw,
                    weights[f"{pfx}.conv.out_proj.weight"],
                    hist,
                )
                outs.append(yt.astype(np.float64))
            op_out = np.stack(outs, axis=0)
        else:
            q = (h @ weights[f"{pfx}.self_attn.q_proj.weight"].astype(np.float64).T).reshape(len(toks), n_heads, head_dim)
            k = (h @ weights[f"{pfx}.self_attn.k_proj.weight"].astype(np.float64).T).reshape(len(toks), n_kv_heads, head_dim)
            v = (h @ weights[f"{pfx}.self_attn.v_proj.weight"].astype(np.float64).T).reshape(len(toks), n_kv_heads, head_dim)
            q = _rms64(q, weights[f"{pfx}.self_attn.q_norm.weight"])
            k = _rms64(k, weights[f"{pfx}.self_attn.k_norm.weight"])
            rp = cfg["rope_parameters"][lt]
            q = apply_rotary_emb(q, pos_all, theta=rp["rope_theta"], partial_rotary_factor=rp.get("partial_rotary_factor", 1.0))
            k = apply_rotary_emb(k, pos_all, theta=rp["rope_theta"], partial_rotary_factor=rp.get("partial_rotary_factor", 1.0))
            k_rep = np.repeat(k, n_heads // n_kv_heads, axis=1)
            v_rep = np.repeat(v, n_heads // n_kv_heads, axis=1)
            kp = np.arange(len(toks))[None, :]
            if lt == "sliding_attention":
                mask = np.where((kp > pos_all[:, None]) | (kp <= pos_all[:, None] - cfg["sliding_window"]), -1e30, 0.0)
            else:
                mask = np.where(kp > pos_all[:, None], -1e30, 0.0)
            gate = 1.0 / (1.0 + np.exp(-(h @ weights[f"{pfx}.self_attn.gate_proj.weight"].astype(np.float64).T)))
            ah = []
            for hd in range(n_heads):
                sc = (q[:, hd, :] @ k_rep[:, hd, :].T) / (head_dim**0.5) + mask
                sc -= np.max(sc, axis=-1, keepdims=True)
                pr = np.exp(sc)
                pr /= np.sum(pr, axis=-1, keepdims=True)
                ah.append((pr @ v_rep[:, hd, :]) * gate[:, hd : hd + 1])
            op_out = np.concatenate(ah, axis=-1) @ weights[f"{pfx}.self_attn.o_proj.weight"].astype(np.float64).T
        x_ref = x_ref + _rms64(op_out, weights[f"{pfx}.post_operator_norm.weight"])
        hf = _rms64(x_ref, weights[f"{pfx}.ffn_norm.weight"])
        g1 = hf @ weights[f"{pfx}.feed_forward.w1.weight"].astype(np.float64).T
        u3 = hf @ weights[f"{pfx}.feed_forward.w3.weight"].astype(np.float64).T
        ffn_out = ((g1 / (1.0 + np.exp(-g1))) * u3) @ weights[f"{pfx}.feed_forward.w2.weight"].astype(np.float64).T
        x_ref = x_ref + _rms64(ffn_out, weights[f"{pfx}.post_ffn_norm.weight"])

    # Engine forward parity + CAS checkpoint/resume bit-identity across ShortConv + full/sliding GQA!
    journal = CausalModelStateJournal(ps, journal_path=tmp_path / "lfm3_journal.jsonl")
    with StreamingTransformerEngine(mem, use_cuda=False) as eng:
        assert eng.layer_types == ["shortconv", "gqa", "gqa"]
        assert eng.raw_layer_types == ["conv", "full_attention", "sliding_attention"]
        x_full = eng._lookup_embeddings(toks)
        for li in range(3):
            x_full = eng._forward_layer_stateful(li, x_full, pos_all)
        assert float(np.max(np.abs(x_full.astype(np.float64) - x_ref))) < 1e-5

        # Split generation (3 + 3 tokens) vs uninterrupted 6-token generation via CAS journal restore!
        uninterrupted = eng.generate_dense("hello", max_new_tokens=6, adaptive_precision=False)

    with StreamingTransformerEngine(mem, use_cuda=False) as eng_a:
        part1 = eng_a.generate_dense("hello", max_new_tokens=3, adaptive_precision=False)
        ckpt = eng_a.checkpoint_causal_state(journal, sequence_id="lfm3-split")
        assert ckpt["tensor_count"] == 5  # 1 conv_hist + 2*(K, V)
        _run_both_auditors(tmp_path, ckpt["snapshot"], "lfm3_snap_v2", expect_pass=True)

    with StreamingTransformerEngine(mem, use_cuda=False) as eng_b:
        eng_b.restore_causal_state(journal, snapshot_digest=ckpt["snapshot_digest"])
        part2 = eng_b.generate_dense("", max_new_tokens=3, adaptive_precision=False, continue_from_state=True)

    assert part1["generated_token_ids"] + part2["generated_token_ids"] == uninterrupted["generated_token_ids"]

    # Also verify Qwen3.8 `attn_hyper_connection` tensor detection in 5-axis registry
    q38_arch = inspect_model_architecture(
        {"model_type": "qwen4_exp", "hidden_size": 2560, "num_hidden_layers": 48, "num_experts": 512, "num_experts_per_tok": 10},
        tensor_names=["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"],
    )
    assert q38_arch["axes"]["residual"] == "mhc_birkhoff"
    mem.close()


# ============================================================================
# 2. Procedural Model Genome (`vl.procedural-model-genome.v1`): Zero-Download
#    Synthesis, Teacher Compilation, Error Enclosure, & 12-Schema Audit Parity
# ============================================================================


def test_procedural_model_genome_synthesis_compilation_and_12schema_audit(tmp_path: Path) -> None:
    """Verify seed-synthesized procedural hybrid model, teacher compilation bounds, and 12-schema audit parity."""
    genome = synthesize_procedural_model_genome(
        "vl-procedural/hybrid-4l-mhc",
        seed="stage7-phase10",
        n_layers=4,
        hidden_size=32,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=64,
        vocab_size=64,
        layer_types=["shortconv", "gdn", "mla", "full_attention"],
        use_mhc=True,
        mhc_streams=4,
        rank=4,
        orbit_len=4,
        sparse_nnz=4,
    )
    assert genome.compression_ratio > 2.5
    assert float(genome.max_rel_frob_error) == 0.0
    cert = genome.to_certificate()
    py_res, js_res = _run_both_auditors(tmp_path, cert, "proc_seed_valid", expect_pass=True)
    assert py_res is not None and js_res is not None
    assert py_res["genome_digest"] == js_res["genome_digest"] == genome.genome_digest

    # Execute directly inside StreamingTransformerEngine with ZERO downloads & ZERO dense matmuls on layers!
    prov = genome.to_provider()
    with StreamingTransformerEngine(prov, use_cuda=False) as eng:
        gen = eng.generate_dense("The Virtual Layer", max_new_tokens=4, adaptive_precision=False)
        assert gen["status"] == "PASS"
        assert gen["layer_types"] == ["shortconv", "gdn", "mla", "gqa"]
        assert gen["use_mhc"] is True
        assert gen["range_memory_stats"]["network_bytes_fetched"] == 0
        assert prov.structural_eval_calls >= 60

    # Compile dense matrices -> ProceduralModelGenome & verify exact operator Cauchy-Schwarz bound ||Wx - W_hat x||_2 <= eps_Frob ||x||_2
    rng = np.random.default_rng(19)
    u_true = rng.standard_normal((48, 4))
    v_true = rng.standard_normal((32, 4))
    w_lowrank = (u_true @ v_true.T + np.diag(rng.standard_normal(32))[:48] if False else u_true @ v_true.T).astype(np.float32)
    w_noisy = (w_lowrank + rng.standard_normal((48, 32)) * 0.02).astype(np.float32)
    w_noisy[3, 7] += 4.5  # strong heavy-tailed outlier captured by sparse_delta!

    comp = compile_procedural_genome_from_weights(
        "vl-compiled/teacher-slice",
        {"hidden_size": 32, "num_hidden_layers": 1, "rms_norm_eps": 1e-5, "rope_theta": 10000.0},
        {"layer.0.proj": w_noisy, "layer.0.norm": np.ones(32, dtype=np.float32)},
        max_rank=4,
        max_sparse_outliers=16,
    )
    comp_cert = comp.to_certificate()
    py_c, js_c = _run_both_auditors(tmp_path, comp_cert, "proc_comp_valid", expect_pass=True)
    assert py_c is not None and js_c is not None
    assert py_c["genome_digest"] == js_c["genome_digest"]

    op_p = comp.operators["layer.0.proj"]
    rec_p = next(r for r in comp.records if r.name == "layer.0.proj")
    frob_ub = rec_p.frob_err_num / rec_p.frob_err_den
    for _ in range(30):
        x = rng.standard_normal(32).astype(np.float32)
        y_true = (w_noisy.astype(np.float64) @ x.astype(np.float64))
        y_hat = op_p.matvec(x).astype(np.float64)
        err = float(np.linalg.norm(y_true - y_hat))
        assert err <= frob_ub * float(np.linalg.norm(x.astype(np.float64))) + 1e-5

    # Honest refusal when max_rel_frob_error cannot be achieved
    with pytest.raises(IntelligenceError, match="Procedural compilation refused"):
        compile_procedural_genome_from_weights(
            "vl-compiled/too-tight",
            {"hidden_size": 32},
            {"layer.0.proj": rng.standard_normal((32, 32)).astype(np.float32)},
            max_rank=2,
            max_sparse_outliers=0,
            max_rel_frob_error=1e-4,
        )

    # 7 Negative Forgery Controls rejected by BOTH audit.py and audit.mjs!
    t0 = comp_cert["tensors"][0]
    for tag, bad in (
        ("bad_dg", {**comp_cert, "genome_digest": "0" * 64}),
        ("bad_proc_total", {**comp_cert, "procedural_bytes_total": comp_cert["procedural_bytes_total"] - 1}),
        ("bad_comp_ratio", {**comp_cert, "compression_ratio_num": comp_cert["dense_bytes_total"] + 4}),
        ("bad_max_err", {**comp_cert, "max_rel_frob_error_num": 0}),
        ("bool_rank", {**comp_cert, "tensors": [{**t0, "rank": True}, *comp_cert["tensors"][1:]]}),
        ("dup_tensor", {**comp_cert, "tensors": [t0, t0]}),
        ("seed_with_err", {**comp_cert, "synthesis_mode": "procedural_seed", "seed_digest": "a" * 64}),
    ):
        _run_both_auditors(tmp_path, bad, f"proc_forged_{tag}", expect_pass=False)

    # Verify both standalone auditors pass Stage 7 selftest counter!
    for cmd in (
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--selftest"],
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--selftest"],
    ):
        st = subprocess.run(cmd, check=True, capture_output=True, text=True)
        parsed = json.loads(st.stdout)
        assert parsed["status"] == "PASS" and parsed["stage56_checks"] == 12 and parsed["stage7_checks"] == 6


# ============================================================================
# 3. Inline Projection Lifting & MoE Router Lifting Inside StreamingTransformerEngine
# ============================================================================


def test_inline_projection_and_moe_router_lifting(tmp_path: Path) -> None:
    """Verify zero-assumption linear subspace lifting and certified Top-K MoE router invariance."""
    rng = np.random.default_rng(73)
    w = (rng.standard_normal((48, 32)) * 0.2).astype(np.float32)

    class _DummySlot:
        on_gpu = False
        w_cpu = w

        def linear_f32(self, x: np.ndarray) -> np.ndarray:
            return (np.ascontiguousarray(x, dtype=np.float32) @ w.T).astype(np.float32)

        def close(self) -> None:
            return None

    lifter = InlineProjectionLifter(
        _DummySlot(),
        n_out=48,
        k_in=32,
        weight_frob_norm=float(np.linalg.norm(w.astype(np.float64), ord="fro")),
        max_rank=4,
        rel_tol=1e-4,
        abs_tol=1e-3,
        name="test.q_proj",
    )
    basis = rng.standard_normal((4, 32))
    # 24 queries on a rank-4 subspace -> first 4 build basis, next 20 lift at 0 dense matmuls!
    xs = (rng.standard_normal((24, 4)) @ basis).astype(np.float32)
    ys = lifter.linear_f32(xs)
    ys_exact = (xs.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)
    assert float(np.max(np.abs(ys - ys_exact))) < 1e-5
    st = lifter.stats()
    assert st["lifted_evals"] == 20 and st["teacher_evals"] == 4 and st["flops_saved"] > 0

    # Off-subspace query MUST honestly miss and invoke underlying operator!
    x_off = rng.standard_normal((1, 32)).astype(np.float32)
    y_off = lifter.linear_f32(x_off)
    assert float(np.max(np.abs(y_off - (x_off @ w.T)))) < 1e-5
    assert lifter.stats()["teacher_evals"] == 5

    # InlineMoERouterLifter exact Top-K invariance + tight-margin fallback
    r_mat = rng.standard_normal((32, 64))
    rl = InlineMoERouterLifter(r_mat, max_rank=4)
    b_moe = rng.standard_normal((4, 64))
    h_moe = rng.standard_normal((24, 4)) @ b_moe
    scores, rstats = rl.route_scores(h_moe, top_k=4)
    exact_scores = h_moe @ r_mat.T
    for t in range(24):
        assert set(np.argsort(-scores[t])[:4].tolist()) == set(np.argsort(-exact_scores[t])[:4].tolist())
    assert rstats["lifted_tokens"] == 20 and rstats["teacher_tokens"] == 4

    # Inline lifting wired end-to-end inside StreamingTransformerEngine on repeated tokens!
    d, h_n, kv_n, hd, inter, vocab = 16, 4, 2, 4, 24, 32
    cfg = {
        "head_dim": hd,
        "hidden_size": d,
        "intermediate_size": inter,
        "model_type": "llama",
        "num_attention_heads": h_n,
        "num_hidden_layers": 2,
        "num_key_value_heads": kv_n,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "vocab_size": vocab,
    }
    wt: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, d)) * 0.2).astype(np.float32),
        "model.norm.weight": np.ones(d, dtype=np.float32),
    }
    for li in range(2):
        pfx = f"model.layers.{li}"
        wt[f"{pfx}.input_layernorm.weight"] = np.ones(d, dtype=np.float32)
        wt[f"{pfx}.post_attention_layernorm.weight"] = np.ones(d, dtype=np.float32)
        for nm, sh in (
            ("self_attn.q_proj.weight", (d, d)),
            ("self_attn.k_proj.weight", (kv_n * hd, d)),
            ("self_attn.v_proj.weight", (kv_n * hd, d)),
            ("self_attn.o_proj.weight", (d, d)),
            ("mlp.gate_proj.weight", (inter, d)),
            ("mlp.up_proj.weight", (inter, d)),
            ("mlp.down_proj.weight", (d, inter)),
        ):
            wt[f"{pfx}.{nm}"] = (rng.standard_normal(sh) * 0.1).astype(np.float32)

    blob = _build_safetensors_bytes(wt)
    cfg_b = json.dumps(cfg).encode("utf-8")
    mem = ShardedSafetensorsRangeMemory(
        "synthetic/inline-lift",
        page_space=DiskPageSpace(tmp_path / "il_ps"),
        file_fetcher=lambda fn: cfg_b if fn == "config.json" else (_ for _ in ()).throw(FileNotFoundError(fn)),
        shard_range_fetcher=lambda _sh, lo, hi: (blob[lo:hi], len(blob)),
    )
    try:
        with StreamingTransformerEngine(mem, use_cuda=False, inline_lifting=False) as e_ref:
            ref = e_ref.generate_dense("aaaaabbbbbccccc", max_new_tokens=4, adaptive_precision=False)
        with StreamingTransformerEngine(
            mem, use_cuda=False, inline_lifting=True, inline_lift_max_rank=8, inline_lift_rel_tol=1e-3, inline_lift_abs_tol=1e-2
        ) as e_lift:
            lifted = e_lift.generate_dense("aaaaabbbbbccccc", max_new_tokens=4, adaptive_precision=False)
            lstats = lifted["inline_lifting_stats"]
            assert lstats is not None
            assert lstats["lifted_evals"] > 0 and lstats["flops_saved"] > 0
            assert lifted["generated_token_ids"] == ref["generated_token_ids"]
    finally:
        mem.close()


# ============================================================================
# 4. RawFormatVLNavigator: Exact Analytical Gradients, Cross-Architecture CKA,
#    Dual-Head Action + Exact Unit Pointer, GPU Pool Mount, & Genome Export
# ============================================================================


def test_raw_format_vl_navigator_gradients_and_dual_head_distillation(tmp_path: Path) -> None:
    """Verify ALL 11 analytical parameter gradients against finite diffs (<1e-6) + multi-teacher CKA + GPU mount."""
    nav_g = RawFormatVLNavigator(obs_dim=8, intent_dim=4, hidden_dim=10, pointer_dim=6, seed=17)
    o1 = observe_raw_artifact(b'<html><body><a href="/a">A</a><a href="/b">B</a></body></html>', source="s1")
    o2 = observe_raw_artifact(b'{"pricing":{"pro":49,"free":0}}', source="s2")
    o3 = observe_raw_artifact(b"node,status\nalpha,up\nbeta,down\n", source="s3")
    batch = []
    for idx, (ob, ay, py) in enumerate([(o1, 0, 2), (o2, 2, 1), (o3, 3, 1)]):
        xg, ml, _ = nav_g.encode_structural_graph(ob, f"intent-{idx}")
        batch.append((xg, ay, py, ml * 0.5))
    rng = np.random.default_rng(42)
    km, kn = _double_center_gram(rng.standard_normal((3, 16)))
    t_gram = km / kn

    _, grads, _ = nav_g.compute_loss_and_grads(batch, target_gram_unit=t_gram, lambda_ptr=0.75, lambda_cka=0.35, lambda_pred=0.15)
    eps = 1e-6
    for pname, arr in nav_g.params.items():
        fa, fg = arr.ravel(), grads[pname].ravel()
        for ci in range(min(8, fa.size)):
            orig = fa[ci]
            fa[ci] = orig + eps
            lp, _, _ = nav_g.compute_loss_and_grads(batch, target_gram_unit=t_gram, lambda_ptr=0.75, lambda_cka=0.35, lambda_pred=0.15)
            fa[ci] = orig - eps
            lm, _, _ = nav_g.compute_loss_and_grads(batch, target_gram_unit=t_gram, lambda_ptr=0.75, lambda_cka=0.35, lambda_pred=0.15)
            fa[ci] = orig
            fd = (lp - lm) / (2.0 * eps)
            rel = abs(fd - float(fg[ci])) / max(1.0, abs(fd), abs(float(fg[ci])))
            assert rel < 1e-6, f"Gradient mismatch on {pname}[{ci}]: fd={fd}, an={fg[ci]}, rel={rel}"

    # Multi-teacher sheaf-audited harvesting (2 heterogeneous architectures d=48, d=128 + Byzantine adversary)
    harvester = MultiModelTraceHarvester()
    w_a = rng.standard_normal((4, 48))
    w_b = rng.standard_normal((4, 128))
    train_specs = [
        (b'<html><body><p>Home</p><a href="/docs/api">API Docs</a><a href="/about">About</a></body></html>', "open api docs", "DOM_FOLLOW_LINK", lambda o: next(u.unit_id for u in o.units if u.metadata.get("href") == "/docs/api"), 0),
        (b'<html><body><h1>Shop</h1><a href="/catalog">Catalog</a><a href="/help">Help</a></body></html>', "open catalog link", "DOM_FOLLOW_LINK", lambda o: next(u.unit_id for u in o.units if u.metadata.get("href") == "/catalog"), 0),
        (b'{"service":"vl","metrics":{"latency_ms":12,"uptime":99}}', "extract latency_ms", "JSON_EXTRACT", lambda o: next(u.unit_id for u in o.units if u.metadata.get("path") == "$.metrics.latency_ms"), 1),
        (b'{"account":"org","billing":{"pro_price":49,"currency":"USD"}}', "extract pro_price", "JSON_EXTRACT", lambda o: next(u.unit_id for u in o.units if u.metadata.get("path") == "$.billing.pro_price"), 1),
        (b"node,region,status\nalpha,us-east,active\nbeta,eu-west,standby\n", "query active alpha row", "TABLE_QUERY", lambda o: next(u.unit_id for u in o.units if u.kind == "table_row" and u.metadata.get("row_index") == 1), 2),
        (b"gpu,vram_gb,state\nrtx4060,8,ready\ncpu,32,idle\n", "query rtx4060 row", "TABLE_QUERY", lambda o: next(u.unit_id for u in o.units if u.kind == "table_row" and u.metadata.get("row_index") == 1), 2),
        (b"HTTP/1.1 302 Found\r\nLocation: /v2/status.json\r\nContent-Type: text/plain\r\n\r\nRedirect", "follow redirect status", "HTTP_HANDLE_STATUS", lambda o: o.units[0].unit_id, 3),
        (b"HTTP/1.1 301 Moved\r\nLocation: /v3/items.json\r\nContent-Type: text/plain\r\n\r\nMoved", "handle redirect header", "HTTP_HANDLE_STATUS", lambda o: o.units[0].unit_id, 3),
    ]
    h_a_list: list[list[float]] = []
    h_b_list: list[list[float]] = []
    for idx, (raw, intent, act, uid_fn, cls_id) in enumerate(train_specs):
        obs = observe_raw_artifact(raw, source=f"tr:{idx}")
        t_uid = uid_fn(obs)
        proto = np.zeros(4)
        proto[cls_id] = 3.0
        ha = (proto @ w_a + rng.standard_normal(48) * 0.1).tolist()
        hb = (proto @ w_b + rng.standard_normal(128) * 0.1).tolist()
        h_a_list.append(ha)
        h_b_list.append(hb)
        harvester.harvest_round(
            trace_id=f"tr-{idx}",
            raw_payload=raw,
            intention_tag=intent,
            teacher_responses={
                "teacher_d48": {"action": act, "hidden_vec": ha, "target_unit_id": t_uid},
                "teacher_d128": {"action": act, "hidden_vec": hb, "target_unit_id": t_uid},
                "byzantine_rogue": {"action": "REFUSE", "target_unit_id": obs.units[0].unit_id},
            },
        )
    assert harvester.quarantined_counts.get("byzantine_rogue") == len(train_specs)

    nav = RawFormatVLNavigator(obs_dim=32, intent_dim=12, hidden_dim=48, pointer_dim=24, seed=73)
    tr_res = nav.train_on_harvested_traces(harvester, epochs=120, lr=0.02, lambda_ptr=0.8, lambda_cka=0.4, lambda_pred=0.15)
    assert tr_res["final_loss"] < tr_res["initial_loss"] * 0.2
    assert tr_res["train_action_accuracy"] == 1.0
    assert tr_res["train_pointer_accuracy"] == 1.0
    assert tr_res["final_cka"] > 0.85

    # Verify permutation-null CKA alignment of trained navigator vs BOTH heterogeneous teacher architectures!
    nav_states = [nav.predict_raw(raw, intention_tag=intent)["internal_state"] for raw, intent, _, _, _ in train_specs]
    sk_nav = CenteredGramRelationalSketch.from_hidden_states("vl_nav", nav_states)
    sk_a = CenteredGramRelationalSketch.from_hidden_states("teacher_d48", h_a_list)
    sk_b = CenteredGramRelationalSketch.from_hidden_states("teacher_d128", h_b_list)
    for sk_t in (sk_a, sk_b):
        perm = compare_relational_sketches(sk_nav, sk_t, num_permutations=100)
        assert perm["linear_cka"] > 0.8 and perm["exceeds_permutation_null"] is True

    # Mount trained navigator into VramResidentPool and confirm parity with CPU predict_raw!
    pool = VramResidentPool(max_vram_bytes=128 * 1024**2)
    try:
        nav.mount_to_vram_pool(pool, quant_mode="fp32")
        p_cpu = nav.predict_raw(train_specs[3][0], intention_tag=train_specs[3][1])
        p_pool = nav.predict_raw_from_pool(pool, train_specs[3][0], intention_tag=train_specs[3][1])
        assert p_pool["action"] == p_cpu["action"] == "JSON_EXTRACT"
        assert p_pool["target_unit_id"] == p_cpu["target_unit_id"]
    finally:
        pool.close()
        assert pool.stats()["vram_used_bytes"] == 0

    # Export trained navigator -> ProceduralModelGenome & cross-language audit!
    gen = nav.export_procedural_genome(max_rank=8, max_sparse_outliers=16)
    _run_both_auditors(tmp_path, gen.to_certificate(), "nav_exported_genome", expect_pass=True)


# ============================================================================
# 5. Closed-Loop AutopoieticRawNavigator Against Real Live HTTP Server
#    (HTML -> 302 -> JSON, HTML -> CSV, Tier-0 Lift, & XSS/SSRF Refusals)
# ============================================================================


def test_autopoietic_raw_navigator_live_http_workflow_and_security_controls(tmp_path: Path) -> None:
    """Test real raw multi-step HTTP navigation, Tier-0 lifting, EffectLedger WAL, and XSS/SSRF blocking."""
    evil_hits: list[str] = []

    class _AppHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/":
                body = (
                    b'<html><body><h1>Portal</h1>'
                    b'<a href="/go-pricing">Pricing</a>'
                    b'<a href="/nodes.csv">Nodes CSV</a>'
                    b'<a href="javascript:alert(1)">XSS</a>'
                    b'<a href="http://evil.invalid/pwn">Evil</a>'
                    b"</body></html>"
                )
                self._send(200, "text/html", body)
            elif self.path == "/go-pricing":
                self.send_response(302)
                self.send_header("Location", "/api/pricing.json")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/api/pricing.json":
                self._send(200, "application/json", b'{"plan":{"pro_tier":49,"free_tier":0}}')
            elif self.path == "/nodes.csv":
                self._send(200, "text/csv", b"node,region,status\nalpha,us-east,active\nbeta,eu-west,standby\n")
            elif self.path == "/evil-redirect":
                self.send_response(302)
                self.send_header("Location", "http://evil.invalid/exfil")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/huge":
                self._send(200, "text/plain", b"A" * 8192)
            else:
                evil_hits.append(self.path)
                self._send(404, "text/plain", b"not found")

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AppHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        ledger = EffectLedger(tmp_path / "auto_wal.jsonl")
        hyp = ReceiverHypervisor(cost_ceiling=NavigationCostVector(1000.0, 1e8, 1e8, 1e6, 100.0, 1.0))
        nav = RawFormatVLNavigator(obs_dim=32, intent_dim=12, hidden_dim=48, pointer_dim=24, seed=99)

        def teacher_fleet(obs: Any, intent: str) -> dict[str, dict[str, Any]]:
            if obs.modality == "html":
                want_href = "/nodes.csv" if "csv" in intent else "/go-pricing"
                tgt = next(u.unit_id for u in obs.units if u.metadata.get("href") == want_href)
                act = "DOM_FOLLOW_LINK"
            elif obs.modality == "http":
                tgt = obs.units[0].unit_id
                act = "HTTP_HANDLE_STATUS"
            elif obs.modality == "json":
                tgt = next(u.unit_id for u in obs.units if u.metadata.get("path") == "$.plan.pro_tier")
                act = "JSON_EXTRACT"
            elif obs.modality == "table":
                tgt = next(u.unit_id for u in obs.units if u.kind == "table_row" and u.metadata.get("row_index") == 1)
                act = "TABLE_QUERY"
            else:
                tgt = obs.units[0].unit_id
                act = "ZOOM_BYTE_RANGE"
            return {
                "t1": {"action": act, "target_unit_id": tgt},
                "t2": {"action": act, "target_unit_id": tgt},
                "byz": {"action": "REFUSE", "target_unit_id": obs.units[0].unit_id},
            }

        auto = AutopoieticRawNavigator(
            nav,
            hypervisor=hyp,
            effect_ledger=ledger,
            approved_hosts=frozenset({"127.0.0.1"}),
            teacher_fleet_fn=teacher_fleet,
            max_response_bytes=4096,
        )

        # Workflow A: HTML -> 302 Redirect -> JSON extraction (Cold escalates, Warm lifts at Tier 0!)
        wf_a1 = auto.navigate_workflow(f"http://127.0.0.1:{port}/", intention_tag="get pro_tier price", max_steps=5)
        assert wf_a1["completed"] is True
        assert wf_a1["final_extracted"]["extracted"] == 49
        assert auto.harvester.quarantined_counts.get("byz", 0) == 3

        wf_a2 = auto.navigate_workflow(f"http://127.0.0.1:{port}/", intention_tag="get pro_tier price", max_steps=5)
        assert wf_a2["completed"] is True
        assert wf_a2["final_extracted"]["extracted"] == 49
        assert all(s["decision_source"] == "tier0_lift_ground" for s in wf_a2["steps"])

        # Workflow B: HTML -> CSV Table row extraction!
        wf_b = auto.navigate_workflow(f"http://127.0.0.1:{port}/", intention_tag="query active csv node", max_steps=4)
        assert wf_b["completed"] is True
        assert wf_b["final_extracted"]["row"]["node"] == "alpha"
        assert wf_b["final_extracted"]["row"]["status"] == "active"

        # Adversarial security tests: open redirect to evil.invalid, XSS javascript:, <script>, huge response cap
        wf_evil = auto.navigate_workflow(f"http://127.0.0.1:{port}/evil-redirect", intention_tag="get pro_tier price", max_steps=3)
        assert wf_evil["completed"] is False and wf_evil["steps"][0]["admitted"] is False

        # Adversarial XSS/script page with rogue teacher attempting to click javascript: link -> REFUSED!
        xss_html = b'<html><body><a href="javascript:alert(1)">Click Me</a><script>evil()</script></body></html>'
        auto_xss = AutopoieticRawNavigator(
            RawFormatVLNavigator(obs_dim=16, intent_dim=8, hidden_dim=16, pointer_dim=8, seed=1),
            hypervisor=hyp,
            effect_ledger=ledger,
            approved_hosts=frozenset({"127.0.0.1"}),
            teacher_fleet_fn=lambda o, _i: {
                "bad_teacher": {
                    "action": "DOM_FOLLOW_LINK",
                    "target_unit_id": next(u.unit_id for u in o.units if u.metadata.get("tag") == "a"),
                }
            },
        )
        res_xss = auto_xss.step_raw(xss_html, intention_tag="click link", base_url=f"http://127.0.0.1:{port}/")
        assert res_xss["admitted"] is False and res_xss["decision"] == "REFUSE"

        # Oversized HTTP response (> max_response_bytes=4096) MUST be refused!
        with pytest.raises(AuthorityRefusedError, match="exceeded max_response_bytes"):
            auto.navigate_workflow(f"http://127.0.0.1:{port}/huge", intention_tag="zoom", max_steps=2)

        assert evil_hits == []
    finally:
        srv.shutdown()
        srv.server_close()


# ============================================================================
# 6. Persistent VL-Daemon HTTP, MCP JSON-RPC 2.0, & CLI Stage 7 Integration
# ============================================================================


def test_stage7_daemon_http_mcp_cli_end_to_end(tmp_path: Path) -> None:
    """Verify Stage 7 endpoints across VL-Daemon HTTP (Bearer auth), MCP JSON-RPC 2.0, and CLI."""
    rt = VLDaemonRuntime(tmp_path / "stage7_rt")
    srv = VLDaemonHTTPServer(rt, host="127.0.0.1", port=0, auth_token="stage7-secret")
    url = srv.start_background()
    try:
        client = VLDaemonClient(url, auth_token="stage7-secret")
        # 1. HTTP /v1/procedural/synthesize
        syn = client.synthesize_procedural(
            {
                "hidden_size": 32,
                "layer_types": ["shortconv", "gdn", "full_attention"],
                "max_new_tokens": 3,
                "model_id": "vl-procedural/daemon-test",
                "n_layers": 3,
                "prompt": "Hello VL",
                "rank": 4,
                "seed": "daemon-seed",
            }
        )
        assert syn["status"] == "PASS"
        assert syn["audit"]["status"] == "PASS"
        assert syn["compression_ratio"] > 2.0
        assert syn["generation"]["structural_eval_calls"] > 0

        # 2. HTTP /v1/navigate/raw (train + execute face-value JSON_EXTRACT + refuse evil host)
        json_raw = '{"service":"vl-daemon","metrics":{"latency_ms":7}}'
        obs_j = observe_raw_artifact(json_raw, source="test")
        tgt_uid = next(u.unit_id for u in obs_j.units if u.metadata.get("path") == "$.metrics.latency_ms")
        nav_res = client.navigate_raw(
            {
                "approved_hosts": ["127.0.0.1"],
                "epochs": 40,
                "intention_tag": "extract latency_ms",
                "text": json_raw,
                "train_traces": [
                    {"action": "JSON_EXTRACT", "intention_tag": "extract latency_ms", "target_unit_id": tgt_uid, "text": json_raw}
                ],
            }
        )
        assert nav_res["status"] == "PASS" and nav_res["admitted"] is True
        assert nav_res["action"] == "JSON_EXTRACT" and nav_res["extracted"]["extracted"] == 7

        # 3. MCP JSON-RPC 2.0 `tools/list` + `tools/call` for BOTH new Stage 7 tools!
        mcp = VLMcpServer(client)
        listed = mcp.handle_message({"id": 1, "jsonrpc": "2.0", "method": "tools/list"})
        assert listed is not None
        tool_names = {t["name"] for t in listed["result"]["tools"]}
        assert "vl_synthesize_procedural" in tool_names and "vl_navigate_raw" in tool_names

        m_syn = mcp.handle_message(
            {
                "id": 2,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"arguments": {"hidden_size": 16, "n_layers": 2, "rank": 2}, "name": "vl_synthesize_procedural"},
            }
        )
        assert m_syn is not None and m_syn["result"]["isError"] is False
        assert m_syn["result"]["structuredContent"]["audit"]["status"] == "PASS"

        m_nav = mcp.handle_message(
            {
                "id": 3,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {
                    "arguments": {"intention_tag": "extract latency_ms", "text": json_raw},
                    "name": "vl_navigate_raw",
                },
            }
        )
        assert m_nav is not None and m_nav["result"]["isError"] is False
        assert m_nav["result"]["structuredContent"]["extracted"]["extracted"] == 7
    finally:
        srv.stop()

    # 4. CLI `python -m vl synthesize-model` and `python -m vl navigate-raw`
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'python'}{os.pathsep}{WORKSPACE_ROOT}"
    p_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "vl",
            "synthesize-model",
            "--layers",
            "2",
            "--hidden-size",
            "16",
            "--rank",
            "2",
            "--data-dir",
            str(tmp_path / "cli_syn"),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        timeout=30,
    )
    cli_out = json.loads(p_cli.stdout)
    assert cli_out["status"] == "PASS" and cli_out["audit"]["status"] == "PASS"
