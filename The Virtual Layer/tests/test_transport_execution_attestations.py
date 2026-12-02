"""Stage 10.2 — signed, replay-resistant transport/execution attestations."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from vl.attestation import (
    AttestationReplayStore,
    TransportAttestationError,
    build_signed_hop_execution_claim,
    build_signed_transport_execution_attestation,
    transport_observation_from_response,
    verify_transport_execution_attestation,
)
from vl.canonical import Ed25519Keypair

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
NOW_MS = int(time.time() * 1000)
NONCE = "a" * 64
REQUEST_ID = "req-stage10-2-0001"
CERT_PIN = "b" * 64
INPUT_DG = "1" * 64
OUTPUT_DG = "2" * 64
PARENT_CAPSULE_DG = "3" * 64
RESULT_CAPSULE_DG = "4" * 64
PATH_DG = "5" * 64


def _fixture(sequence: int = 1):
    reporter = Ed25519Keypair.from_seed(bytes.fromhex("11" * 32))
    peer = Ed25519Keypair.from_seed(bytes.fromhex("22" * 32))
    response = SimpleNamespace(
        status=200,
        pinned_ip="203.0.113.17",
        host="worker.example.test",
        scheme="https",
        port=443,
        tls_peer_cert_sha256=CERT_PIN,
        tls_version="TLSv1.3",
        tls_cipher="TLS_AES_256_GCM_SHA384",
        alpn_protocol="http/1.1",
        tls_hostname_verified=True,
    )
    transport = transport_observation_from_response(
        response,
        authorization_header_sent=True,
        client_certificate_configured=False,
    )
    claim = build_signed_hop_execution_claim(
        peer_id="worker-east",
        keypair=peer,
        request_id=REQUEST_ID,
        nonce=NONCE,
        hop_index=0,
        stage_id="capsule-step",
        input_digest=INPUT_DG,
        output_digest=OUTPUT_DG,
        parent_capsule_digest=PARENT_CAPSULE_DG,
        result_capsule_digest=RESULT_CAPSULE_DG,
        path_receipt_digest=PATH_DG,
        tls_server_cert_sha256=CERT_PIN,
        sequence=sequence,
        issued_at_epoch_ms=NOW_MS,
    )
    attestation = build_signed_transport_execution_attestation(
        issuer_id="client-node",
        keypair=reporter,
        request_id=REQUEST_ID,
        nonce=NONCE,
        sequence=sequence,
        transport=transport,
        peer_claim=claim,
        observed_at_epoch_ms=NOW_MS,
    )
    policy = {
        "schema": "vl.transport-trust-policy.v1",
        "trusted_reporters": {"client-node": reporter.public_key_hex},
        "trusted_peers": {
            "worker-east": {
                "public_key_hex": peer.public_key_hex,
                "tls_cert_sha256": CERT_PIN,
                "allowed_hosts": ["worker.example.test"],
            }
        },
    }
    return attestation, policy


def test_signed_transport_execution_attestation_and_external_trust_policy():
    attestation, policy = _fixture()
    verified = verify_transport_execution_attestation(
        attestation,
        trusted_reporters=policy["trusted_reporters"],
        trusted_peers=policy["trusted_peers"],
        expected_nonce=NONCE,
        expected_request_id=REQUEST_ID,
        expected_path_receipt_digest=PATH_DG,
        now_epoch_ms=NOW_MS,
    )
    assert verified["status"] == "PASS"
    assert verified["hop_index"] == 0
    assert verified["path_receipt_digest"] == PATH_DG


def test_both_standalone_auditors_agree(tmp_path: Path):
    attestation, policy = _fixture()
    bundle_path = tmp_path / "attestation.json"
    policy_path = tmp_path / "trust-policy.json"
    bundle_path.write_text(json.dumps(attestation, sort_keys=True), encoding="utf-8")
    policy_path.write_text(json.dumps(policy, sort_keys=True), encoding="utf-8")
    py_result = subprocess.run(
        [
            sys.executable,
            str(WORKSPACE_ROOT / "verifiers" / "audit_transport.py"),
            "--bundle", str(bundle_path),
            "--trust-policy", str(policy_path),
            "--nonce", NONCE,
            "--request-id", REQUEST_ID,
            "--path-receipt", PATH_DG,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    node_bin = shutil.which("node")
    assert node_bin is not None
    js_result = subprocess.run(
        [
            node_bin,
            str(WORKSPACE_ROOT / "verifiers" / "audit_transport.mjs"),
            "--bundle", str(bundle_path),
            "--trust-policy", str(policy_path),
            "--nonce", NONCE,
            "--request-id", REQUEST_ID,
            "--path-receipt", PATH_DG,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    py_doc = json.loads(py_result.stdout)
    js_doc = json.loads(js_result.stdout)
    assert py_doc == js_doc
    assert py_doc["status"] == "PASS"


def test_tamper_wrong_trust_nonce_tls_or_path_refuses():
    attestation, policy = _fixture()
    bad = dict(attestation)
    bad["transport"] = {**attestation["transport"], "pinned_ip": "203.0.113.18"}
    with pytest.raises(TransportAttestationError, match="digest mismatch|signature"):
        verify_transport_execution_attestation(
            bad,
            trusted_reporters=policy["trusted_reporters"],
            trusted_peers=policy["trusted_peers"],
            now_epoch_ms=NOW_MS,
        )
    wrong_policy = {
        **policy,
        "trusted_peers": {
            "worker-east": {
                **policy["trusted_peers"]["worker-east"],
                "public_key_hex": "9" * 64,
            }
        },
    }
    with pytest.raises(TransportAttestationError, match="trust anchor"):
        verify_transport_execution_attestation(
            attestation,
            trusted_reporters=policy["trusted_reporters"],
            trusted_peers=wrong_policy["trusted_peers"],
            now_epoch_ms=NOW_MS,
        )
    with pytest.raises(TransportAttestationError, match="nonce"):
        verify_transport_execution_attestation(
            attestation,
            trusted_reporters=policy["trusted_reporters"],
            trusted_peers=policy["trusted_peers"],
            expected_nonce="c" * 64,
            now_epoch_ms=NOW_MS,
        )
    with pytest.raises(TransportAttestationError, match="path receipt"):
        verify_transport_execution_attestation(
            attestation,
            trusted_reporters=policy["trusted_reporters"],
            trusted_peers=policy["trusted_peers"],
            expected_path_receipt_digest="6" * 64,
            now_epoch_ms=NOW_MS,
        )


def test_non_https_or_unverified_tls_or_non_2xx_never_attests_success():
    attestation, policy = _fixture()
    for field, value in (
        ("scheme", "http"),
        ("tls_hostname_verified", False),
        ("http_status", 403),
    ):
        bad = dict(attestation)
        bad["transport"] = {**attestation["transport"], field: value}
        # Rebuild the local signed envelope so this specifically tests semantic refusal.
        reporter = Ed25519Keypair.from_seed(bytes.fromhex("11" * 32))
        bad = build_signed_transport_execution_attestation(
            issuer_id="client-node",
            keypair=reporter,
            request_id=REQUEST_ID,
            nonce=NONCE,
            sequence=1,
            transport=bad["transport"],
            peer_claim=attestation["peer_claim"],
            observed_at_epoch_ms=NOW_MS,
        )
        with pytest.raises(TransportAttestationError):
            verify_transport_execution_attestation(
                bad,
                trusted_reporters=policy["trusted_reporters"],
                trusted_peers=policy["trusted_peers"],
                now_epoch_ms=NOW_MS,
            )


def test_replay_ledger_survives_restart_and_advances_both_sequences(tmp_path: Path):
    attestation, policy = _fixture(sequence=1)
    store = AttestationReplayStore(tmp_path / "attestation-replay.sqlite3")
    result = store.accept(
        attestation,
        trusted_reporters=policy["trusted_reporters"],
        trusted_peers=policy["trusted_peers"],
        expected_nonce=NONCE,
        expected_request_id=REQUEST_ID,
        expected_path_receipt_digest=PATH_DG,
    )
    assert result["replay_protected"] is True

    reopened = AttestationReplayStore(tmp_path / "attestation-replay.sqlite3")
    with pytest.raises(TransportAttestationError, match="replay|UNIQUE"):
        reopened.accept(
            attestation,
            trusted_reporters=policy["trusted_reporters"],
            trusted_peers=policy["trusted_peers"],
            expected_nonce=NONCE,
            expected_request_id=REQUEST_ID,
            expected_path_receipt_digest=PATH_DG,
        )

    next_attestation, next_policy = _fixture(sequence=2)
    next_attestation["nonce"] = "d" * 64
    next_body = {k: v for k, v in next_attestation.items() if k not in ("attestation_digest", "signature_hex", "signature_scheme")}
    from vl.canonical import canonical_bytes, domain_digest
    next_digest = domain_digest("vl.transport-execution-attestation.v1", next_body)
    next_attestation["attestation_digest"] = next_digest
    next_attestation["signature_hex"] = Ed25519Keypair.from_seed(bytes.fromhex("11" * 32)).sign(
        canonical_bytes({
            "attestation_digest": next_digest,
            "domain": "vl.transport-execution-attestation.sig.v1",
        })
    )
    next_attestation["peer_claim"]["nonce"] = "d" * 64
    claim_body = {
        k: v for k, v in next_attestation["peer_claim"].items()
        if k not in ("claim_digest", "signature_hex", "signature_scheme")
    }
    claim_digest = domain_digest("vl.transport-execution-claim.v1", claim_body)
    next_attestation["peer_claim"]["claim_digest"] = claim_digest
    next_attestation["peer_claim"]["signature_hex"] = Ed25519Keypair.from_seed(bytes.fromhex("22" * 32)).sign(
        canonical_bytes({"claim_digest": claim_digest, "domain": "vl.transport-execution-claim.sig.v1"})
    )
    result2 = reopened.accept(
        next_attestation,
        trusted_reporters=next_policy["trusted_reporters"],
        trusted_peers=next_policy["trusted_peers"],
        expected_nonce="d" * 64,
        expected_request_id=REQUEST_ID,
        expected_path_receipt_digest=PATH_DG,
    )
    assert result2["sequence"] == 2
    assert result2["peer_sequence"] == 2


def _make_test_pki(cert_dir: Path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    import datetime

    now = datetime.datetime.now(datetime.UTC)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "VL Attestation Test CA")])
    ca_cert = (
        x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
        .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=2))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    server_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    server_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    server_cert = (
        x509.CertificateBuilder().subject_name(server_name).issuer_name(ca_name)
        .public_key(server_key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=2))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost")]),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    ca_path, cert_path, key_path = cert_dir / "ca.pem", cert_dir / "server.pem", cert_dir / "server.key"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    cert_path.write_bytes(server_cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(server_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ))
    return ca_path, cert_path, key_path


def test_pinned_http_response_captures_actual_tls_peer_facts(tmp_path: Path):
    from vl.net_guard import pinned_http_request

    ca_path, cert_path, key_path = _make_test_pki(tmp_path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = b"tls-evidence"
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(str(cert_path), str(key_path))
    server.socket = server_ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        client_ctx = ssl.create_default_context(cafile=str(ca_path))
        response = pinned_http_request(
            f"https://localhost:{port}/attest",
            allowed_hosts=("localhost",),
            resolver=lambda host, p, family=0, socktype=0: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p))
            ],
            ssl_context=client_ctx,
            timeout_seconds=5,
        )
        assert response.status == 200
        assert response.port == port
        assert len(response.tls_peer_cert_sha256 or "") == 64
        assert response.tls_version in ("TLSv1.2", "TLSv1.3")
        assert response.tls_cipher
        assert response.tls_hostname_verified is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
