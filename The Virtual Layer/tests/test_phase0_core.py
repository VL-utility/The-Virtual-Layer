r"""Phase 0 Verification Suite — Core Scaffolding, Zero-Copy Native Nucleus & Cross-Language Verifiers."""

from __future__ import annotations

import ast
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from vl.accel import BRIDGE
from vl.canonical import (
    CanonicalError,
    Ed25519Keypair,
    TemporalCoordinateV2,
    decode_binary64_hex,
    decode_canonical_metadata_v1,
    decode_temporal_int,
    ed25519_verify,
    encode_binary64_hex,
    encode_canonical_metadata_v1,
    validate_chemical_tau_hex,
    validate_chronon_phase_hex,
)
from vl.data_ground import DataGroundRefused, admit_byte_window, apply_lens, build_ipv4_datagram
from vl.triad import AmbiguousGuardError, EpistemicAdmissionError, EpistemicStatus, K3, MooreMachine, minimize_moore_quotient

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKSPACE_ROOT.parent


def test_zero_import_auditors_ast_isolation() -> None:
    """`verifiers/audit.py` and `verifiers/audit.mjs` must share ZERO imports with `vl`."""
    audit_py = WORKSPACE_ROOT / "verifiers" / "audit.py"
    tree = ast.parse(audit_py.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("vl", "adapters")), f"Forbidden import {alias.name} in audit.py"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("vl", "adapters")), f"Forbidden from-import {mod} in audit.py"

    audit_mjs = (WORKSPACE_ROOT / "verifiers" / "audit.mjs").read_text(encoding="utf-8")
    assert "fileURLToPath" in audit_mjs
    assert "from \"vl" not in audit_mjs and "from '../python" not in audit_mjs


def test_strict_acyclic_dependency_dag() -> None:
    """Verify `python/vl/*.py` forms a strict DAG with zero cyclic module dependencies
    and ZERO top-level imports of Ring-3 `adapters` or optional third-party libraries (`numpy`, `torch`)."""
    vl_dir = WORKSPACE_ROOT / "python" / "vl"
    graph: dict[str, set[str]] = {}
    for py_file in sorted(vl_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        # Enforce zero top-level imports of `adapters`, `numpy`, or `torch` in Ring-2 `python/vl/*.py`
        for top_node in tree.body:
            if isinstance(top_node, ast.Import):
                for al in top_node.names:
                    assert not al.name.startswith(("adapters", "numpy", "torch")), (
                        f"Forbidden top-level import {al.name!r} in {py_file.name}"
                    )
            elif isinstance(top_node, ast.ImportFrom) and top_node.module:
                assert not top_node.module.startswith(("adapters", "numpy", "torch")), (
                    f"Forbidden top-level from-import {top_node.module!r} in {py_file.name}"
                )

        if py_file.name in ("__init__.py", "__main__.py"):
            continue
        mod_name = f"vl.{py_file.stem}"
        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if al.name.startswith("vl.") and al.name != mod_name:
                        deps.add(".".join(al.name.split(".")[:2]))
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("vl.") and node.module != mod_name:
                    deps.add(".".join(node.module.split(".")[:2]))
        graph[mod_name] = deps

    # Kahn / DFS check for zero cycles
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(u: str) -> None:
        assert u not in visiting, f"Import cycle detected involving {u}!"
        if u in visited:
            return
        visiting.add(u)
        for v in graph.get(u, ()):
            if v in graph:
                _dfs(v)
        visiting.remove(u)
        visited.add(u)

    for m in graph:
        _dfs(m)
    assert len(visited) == len(graph)

    # Prove `import vl` succeeds in a clean subprocess with ONLY `python/` on PYTHONPATH (no `.`!)
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(WORKSPACE_ROOT / "python")
    proc = subprocess.run(
        [sys.executable, "-c", "import vl; assert vl.__version__ == '0.1.0'"],
        cwd=str(WORKSPACE_ROOT / "python"),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_canonical_metadata_v1_30_vectors_python_and_node() -> None:
    """Verify all 30 `canonical-metadata-v1` conformance vectors across `vl.canonical`, `audit.py`, and `audit.mjs`."""
    vectors_file = REPO_ROOT / "In-Formation-Space-main" / "formats" / "canonical-metadata-v1" / "vectors.json"
    args_extra = [str(vectors_file)] if vectors_file.is_file() else []

    res_py = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--selftest", *args_extra],
        check=True,
        capture_output=True,
        text=True,
    )
    out_py = json.loads(res_py.stdout)
    assert out_py["status"] == "PASS"

    res_node = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--selftest", *args_extra],
        check=True,
        capture_output=True,
        text=True,
    )
    out_node = json.loads(res_node.stdout)
    assert out_node["status"] == "PASS"
    assert out_node["script_dir_exists"] is True

    if vectors_file.is_file():
        assert out_py["checks"] == 32  # 30 canonical vectors + 2 RFC 8032 checks
        assert out_node["checks"] == 32
        spec = json.loads(vectors_file.read_text(encoding="utf-8"))
        for vec in spec["vectors"]:
            body = vec["input_json"].encode("utf-8")
            le = vec["line_ending"]
            suffix = b"\n" if le == "lf" else (b"\n\n" if le == "double_lf" else (b"\r\n" if le == "crlf" else b""))
            prefix = b"\xef\xbb\xbf" if vec.get("prefix_bom") else b""
            raw = prefix + body + suffix
            if vec["accept"]:
                doc = decode_canonical_metadata_v1(raw)
                assert encode_canonical_metadata_v1(doc) == raw
            else:
                with pytest.raises(CanonicalError):
                    decode_canonical_metadata_v1(raw)


def test_temporal_coordinate_v2_vectors() -> None:
    tvec_file = REPO_ROOT / "In-Formation-Space-main" / "formats" / "temporal-coordinate-v2" / "vectors.json"
    if tvec_file.is_file():
        spec = json.loads(tvec_file.read_text(encoding="utf-8"))
        for item in spec["integers"]:
            v = decode_temporal_int(item["decimal"])
            assert str(v) == item["decimal"]
        for bad_tok in spec["invalid_integer_tokens"]:
            with pytest.raises(CanonicalError):
                decode_temporal_int(bad_tok)
        for b64 in spec["binary64"]:
            val = decode_binary64_hex(b64["be_hex"])
            assert encode_binary64_hex(val) == b64["be_hex"]
        for bad_b64 in spec["invalid_binary64_tokens"]:
            with pytest.raises(CanonicalError):
                decode_binary64_hex(bad_b64["be_hex"])
        for ctau in spec["chemical_tau_cases"]:
            if ctau["accepted"]:
                validate_chemical_tau_hex(ctau["be_hex"])
            else:
                with pytest.raises(CanonicalError):
                    validate_chemical_tau_hex(ctau["be_hex"])
        for cph in spec["chronon_phase_cases"]:
            if cph["accepted"]:
                validate_chronon_phase_hex(cph["real_be_hex"], cph["imag_be_hex"])
            else:
                with pytest.raises(CanonicalError):
                    validate_chronon_phase_hex(cph["real_be_hex"], cph["imag_be_hex"])

    tc = TemporalCoordinateV2("sched.main", origin=100, stride=2, tick=140)
    assert tc.step_index == 20
    assert TemporalCoordinateV2.from_dict(tc.to_dict()) == tc
    with pytest.raises(CanonicalError):
        TemporalCoordinateV2("sched.main", origin=100, stride=2, tick=141)


def test_ed25519_cross_language_parity() -> None:
    kp = Ed25519Keypair.from_seed(bytes(range(32)))
    msg = b"The Virtual Layer Phase 0 Cross-Language Ed25519 Receipt"
    sig = kp.sign(msg)
    assert ed25519_verify(kp.public_key_hex, msg, sig) is True
    assert ed25519_verify(kp.public_key_hex, msg + b"!", sig) is False


def test_data_ground_lenses_and_negative_controls() -> None:
    # Multi-view ambiguity preserved (`interpretation_selected is None`)
    raw_json = b'{"rate":0.125,"count":7}'
    env = admit_byte_window(raw_json)
    assert env.interpretation_selected is None
    assert "opaque" in env.candidate_views
    assert "utf8" in env.candidate_views
    assert "json" in env.candidate_views
    assert env.candidate_views["json"].value["rate"] == Fraction(1, 8)

    # Valid IPv4 datagram accepted; corrupted checksum rejected
    pkt = build_ipv4_datagram(b"hello", ttl=57)
    ipv4_view = apply_lens(pkt, "ipv4-datagram")
    assert ipv4_view.value["ttl"] == 57
    bad_pkt = bytearray(pkt)
    bad_pkt[10] ^= 0x01
    with pytest.raises(DataGroundRefused):
        apply_lens(bytes(bad_pkt), "ipv4-datagram")

    # Negative controls: duplicate JSON keys, NaN, lone UTF-16 surrogates, > MAX_WINDOW
    with pytest.raises(DataGroundRefused):
        apply_lens(b'{"a":1,"a":2}', "json")
    with pytest.raises(DataGroundRefused):
        apply_lens(b'{"a":NaN}', "json")
    with pytest.raises(DataGroundRefused):
        apply_lens(b'{"a":"\\ud800"}', "json")
    with pytest.raises(DataGroundRefused):
        apply_lens(b"\xed\xa0\x80", "utf8")  # raw CESU-8 lone surrogate
    with pytest.raises(DataGroundRefused):
        admit_byte_window(b"\x00" * 65_537)


def test_triad_k3_epistemic_and_moore_quotient() -> None:
    assert (K3.TRUE & K3.UNKNOWN) is K3.UNKNOWN
    assert (K3.FALSE & K3.UNKNOWN) is K3.FALSE
    assert (K3.TRUE | K3.UNKNOWN) is K3.TRUE
    with pytest.raises(AmbiguousGuardError):
        K3.guard_interval(0.45, 0.55, 0.50).require_decided()

    with pytest.raises(EpistemicAdmissionError):
        EpistemicStatus.FITTED.require_certified()
    EpistemicStatus.CERTIFIED_GROUND.require_certified()

    # 4-state counter mod 4 where observer only watches parity (mod 2) -> collapses to 2 states (1 bit)
    m = MooreMachine(
        states=("s0", "s1", "s2", "s3"),
        actions=("inc",),
        transitions=((1,), (2,), (3,), (0,)),
        observations=(0, 1, 0, 1),
    )
    qr = minimize_moore_quotient(m, audit=True)
    assert len(qr.quotient.states) == 2
    assert qr.register_bits == 1
    assert qr.minimality_verified is True


def test_zero_copy_rms_norm_crossover_beats_numpy() -> None:
    """Phase 0 Crossover Gate: zero-copy `vl-core` `rms_norm_f32` beats NumPy at 32x4096 with max diff <= 1e-6."""
    if sys.platform == "win32":
        assert BRIDGE.is_native_loaded, "vl_core.dll must be loaded on Windows host"
    rng = np.random.default_rng(73)
    x = rng.standard_normal((32, 4096)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(4096,)).astype(np.float32)
    eps = 1e-6

    def numpy_rms_norm(arr: np.ndarray, wt: np.ndarray) -> np.ndarray:
        ms = np.mean(arr * arr, axis=-1, keepdims=True)
        return (arr * (1.0 / np.sqrt(ms + np.float32(eps)))) * wt

    out_vl = BRIDGE.rms_norm_f32(x, w, eps)
    out_np = numpy_rms_norm(x, w)
    max_diff = float(np.max(np.abs(out_vl - out_np)))
    assert max_diff <= 1e-6, f"Max diff {max_diff} exceeds 1e-6"

    if BRIDGE.is_native_loaded:
        out_prealloc = np.empty_like(x)
        # Warmup
        for _ in range(10):
            BRIDGE.rms_norm_f32(x, w, eps, out=out_prealloc)
            numpy_rms_norm(x, w)

        iters = 80
        t0 = time.perf_counter()
        for _ in range(iters):
            BRIDGE.rms_norm_f32(x, w, eps, out=out_prealloc)
        dt_vl = (time.perf_counter() - t0) / iters

        t1 = time.perf_counter()
        for _ in range(iters):
            numpy_rms_norm(x, w)
        dt_np = (time.perf_counter() - t1) / iters

        speedup = dt_np / dt_vl
        assert speedup >= 1.0, f"Expected vl-core zero-copy RMSNorm >= 1.0x NumPy, got {speedup:.2f}x ({dt_vl*1e3:.3f}ms vs {dt_np*1e3:.3f}ms)"

    # NaN, aliasing, short-buffer, extreme-magnitude, and pure-Python fallback parity controls
    x_bad = x.copy()
    x_bad[3, 17] = np.nan
    with pytest.raises(ValueError):
        BRIDGE.rms_norm_f32(x_bad, w, eps)
    with pytest.raises(ValueError):
        BRIDGE.rms_norm_f32(x, w, eps, out=x)
    with pytest.raises(ValueError):
        BRIDGE.rms_norm_f32(x[0], w, eps, out=w)

    from array import array
    with pytest.raises(ValueError):
        BRIDGE.rms_norm_f32(array("f", [1.0, 2.0, 3.0, 4.0]), array("f", [1.0, 1.0, 1.0, 1.0]), eps, out=array("f", [0.0]))

    # Extreme finite f32 magnitudes (1e20 overflow & 1e-23/1e-40 underflow in naive f32 squaring, plus zero eps=0.0)
    w16 = np.ones(16, dtype=np.float32)
    for mag, e_val, expected in ((1e20, 1e-6, 1.0), (1e-23, 0.0, 1.0), (1e-40, 0.0, 1.0), (0.0, 0.0, 0.0)):
        xm = np.full((2, 16), mag, dtype=np.float32)
        ym = BRIDGE.rms_norm_f32(xm, w16, e_val)
        assert float(np.max(np.abs(ym - expected))) <= 1e-5

    # Pure-Python fallback parity under -W error::RuntimeWarning (large negative Sinkhorn, NaN rejection, F8 overflow)
    from vl.accel import NativeCoreBridge
    fb = NativeCoreBridge()
    fb._lib = None
    pre_fb, post_fb, comb_fb = fb.sinkhorn_birkhoff_f32(
        np.full((1, 24), -1000.0, dtype=np.float32),
        np.ones(3, dtype=np.float32),
        np.zeros(24, dtype=np.float32),
        hc=4,
    )
    assert np.isfinite(pre_fb).all() and np.isfinite(post_fb).all() and np.isfinite(comb_fb).all()
    with pytest.raises(ValueError):
        fb.sinkhorn_birkhoff_f32(
            np.full((1, 24), np.nan, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            np.zeros(24, dtype=np.float32),
            hc=4,
        )
    with pytest.raises(ValueError):
        fb.dequant_f8_e4m3_ue8m0_f32(np.array([[0x7E]], dtype=np.uint8), np.array([[254]], dtype=np.uint8), 1, 1)
    assert float(np.max(np.abs(fb.rms_norm_f32(np.zeros((2, 16), dtype=np.float32), w16, 0.0)))) == 0.0
    assert float(np.max(np.abs(fb.centered_rms_norm_f32(np.full((2, 16), 5.0, dtype=np.float32), w16, 0.0)))) == 0.0

    # 3D batch tensor parity on both rms_norm_f32 and centered_rms_norm_f32 (regression for 3D row-count bug!)
    x3 = rng.standard_normal((3, 5, 64)).astype(np.float32)
    w3 = rng.uniform(0.6, 1.4, size=(64,)).astype(np.float32)
    out3_rms = BRIDGE.rms_norm_f32(x3, w3, eps)
    ref3_rms = numpy_rms_norm(x3, w3)
    assert out3_rms.shape == (3, 5, 64)
    assert float(np.max(np.abs(out3_rms - ref3_rms))) <= 1e-6

    out3_crms = BRIDGE.centered_rms_norm_f32(x3, w3, eps, unit_offset=True)
    x3_64 = x3.astype(np.float64)
    c3_64 = x3_64 - np.mean(x3_64, axis=-1, keepdims=True)
    ref3_crms = (c3_64 / np.sqrt(np.mean(c3_64 * c3_64, axis=-1, keepdims=True) + eps) * (1.0 + w3.astype(np.float64))).astype(np.float32)
    assert out3_crms.shape == (3, 5, 64)
    assert float(np.max(np.abs(out3_crms - ref3_crms))) <= 1e-6

    # Negative steps on gf2_affine_pow_u64 must raise ValueError (never wrap -1 to 2^64-1!)
    with pytest.raises(ValueError):
        BRIDGE.gf2_affine_pow_u64(array("Q", [1] + [0] * 63), array("Q", [1]), array("Q", [0]), 1, -1)

    # OnlineFlashStreamState.merge shape-mismatch and NaN/malformed-identity rejection
    from vl.transit import OnlineFlashStreamState, TransitSubstrateError
    st_a = OnlineFlashStreamState.identity(2, 4)
    st_mismatch = OnlineFlashStreamState.identity(1, 4)
    with pytest.raises(TransitSubstrateError):
        st_a.merge(st_mismatch)
    st_bad_o = OnlineFlashStreamState(np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.full((2, 4), np.nan))
    with pytest.raises(TransitSubstrateError):
        st_a.merge(st_bad_o)

    # Supplementary Unicode key code-point sort parity between Python and Node (U+FF00 < U+10000)
    from vl.canonical import domain_digest
    supp_payload = {"\U00010000": 1, "\uff00": 2}
    py_supp_dg = domain_digest("vl.unicode-sort.v1", supp_payload)
    node_js = (
        f"import {{ domainDigest }} from {(WORKSPACE_ROOT / 'verifiers' / 'audit.mjs').as_uri()!r}; "
        "console.log(domainDigest('vl.unicode-sort.v1', {'\\u{10000}': 1, '\\uff00': 2}));"
    )
    r_supp = subprocess.run(["node", "--input-type=module", "-e", node_js], check=True, capture_output=True, text=True)
    assert r_supp.stdout.strip() == py_supp_dg


def test_wasm_zero_imports_and_1000_random_parity() -> None:
    """Phase 0 WASM Gate: `WebAssembly.Module.imports(mod).length === 0` + 1,000-input bit-exact parity."""
    wasm_path = WORKSPACE_ROOT / "target" / "wasm32-unknown-unknown" / "release" / "vl_wasm.wasm"
    if not wasm_path.is_file():
        pytest.skip("vl_wasm.wasm not built in current environment")
    res = subprocess.run(
        ["node", str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--verify-wasm", str(wasm_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(res.stdout)
    assert report["status"] == "PASS"
    assert report["imports"] == 0
    assert report["random_cases_verified"] == 1000
    assert report["rule90_cases_verified"] == 1001
