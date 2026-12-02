"""Stage 10.3 — live daemon path execution with peer-signed, TLS-bound hop attestations."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import time
from urllib.parse import urlparse

import pytest

from vl.attestation import AttestationReplayStore, TransportAttestationError
from vl.attestation_identity import PersistentTransportIdentity
from vl.authority import AuthorityRefusedError
from vl.daemon import VLDaemonHTTPServer, VLDaemonRuntime
from vl.external_bus import (
    ATTESTED_PATH_RECEIPT_SCHEMA,
    ProceduralExternalSpaceMount,
    verify_attested_path_compute_receipt,
)
from vl.canonical import domain_digest, ed25519_verify

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _make_pki(cert_dir: Path) -> tuple[Path, Path, Path]:
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("Stage 10.3 end-to-end TLS test requires openssl")
    ca_path = cert_dir / "ca.pem"
    ca_key = cert_dir / "ca.key"
    ca_conf = cert_dir / "ca.cnf"
    ca_conf.write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=v3_ca\nprompt=no\n"
        "[dn]\nCN=VL Stage 10.3 CA\n"
        "[v3_ca]\nbasicConstraints=critical,CA:TRUE\n"
        "keyUsage=critical,digitalSignature,keyCertSign,cRLSign\n",
        encoding="utf-8",
    )
    subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(ca_key),
         "-out", str(ca_path), "-days", "2", "-config", str(ca_conf)],
        check=True, capture_output=True, text=True, timeout=20,
    )

    cert_path, key_path = cert_dir / "server.pem", cert_dir / "server.key"
    csr, ext = cert_dir / "server.csr", cert_dir / "server.ext"
    ext.write_text(
        "subjectAltName=IP:127.0.0.1,DNS:localhost\nextendedKeyUsage=serverAuth\n"
        "basicConstraints=critical,CA:FALSE\n"
        "keyUsage=critical,digitalSignature,keyEncipherment\n",
        encoding="utf-8",
    )
    subprocess.run(
        [openssl, "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key_path),
         "-out", str(csr), "-subj", "/CN=localhost"],
        check=True, capture_output=True, text=True, timeout=20,
    )
    subprocess.run(
        [openssl, "x509", "-req", "-in", str(csr), "-CA", str(ca_path), "-CAkey", str(ca_key),
         "-CAcreateserial", "-out", str(cert_path), "-days", "2", "-extfile", str(ext)],
        check=True, capture_output=True, text=True, timeout=20,
    )
    return ca_path, cert_path, key_path


def test_persistent_transport_identity_restart_sequence_and_rotation(tmp_path: Path):
    root = tmp_path / "identity"
    first = PersistentTransportIdentity(root)
    peer_id = first.peer_id
    public_a = first.public_key_hex
    assert first.next_sequence() == 1
    assert first.next_sequence() == 2

    reopened = PersistentTransportIdentity(root)
    assert reopened.peer_id == peer_id
    assert reopened.public_key_hex == public_a
    assert reopened.next_sequence() == 3

    rotated = reopened.rotate_key()
    assert rotated["peer_id"] == peer_id
    assert rotated["generation"] == 2
    assert rotated["old_public_key_hex"] == public_a
    assert rotated["public_key_hex"] != public_a
    assert reopened.next_sequence() == 4

    reopened_again = PersistentTransportIdentity(root)
    assert reopened_again.peer_id == peer_id
    assert reopened_again.public_key_hex == rotated["public_key_hex"]
    assert reopened_again.generation == 2
    rotation_message = b"vl-stage10-3-key-rotation"
    rotation_signature = reopened_again.keypair.sign(rotation_message)
    assert ed25519_verify(rotated["public_key_hex"], rotation_message, rotation_signature)
    assert not ed25519_verify(public_a, rotation_message, rotation_signature)
    assert reopened_again.next_sequence() == 5


def test_peer_challenge_is_consumed_once_and_survives_restart(tmp_path: Path):
    path = tmp_path / "peer-challenge.sqlite3"
    store = AttestationReplayStore(path)
    kwargs = {"nonce": "a" * 64, "request_id": "request-one", "peer_id": "node-peer"}
    store.consume_peer_challenge(**kwargs)
    reopened = AttestationReplayStore(path)
    with pytest.raises(TransportAttestationError, match="replay"):
        reopened.consume_peer_challenge(**kwargs)


def test_live_daemon_path_hop_requires_and_verifies_peer_execution_attestation(tmp_path: Path):
    ca_path, cert_path, key_path = _make_pki(tmp_path)
    peer_runtime = VLDaemonRuntime(tmp_path / "peer-runtime")
    peer_runtime.external_bus.mount(
        ProceduralExternalSpaceMount("remote-shard", total_bytes=8192, stride_header=True)
    )
    peer_server = VLDaemonHTTPServer(
        peer_runtime,
        host="127.0.0.1",
        port=0,
        auth_token="stage10-3-peer-token",
        ssl_certfile=cert_path,
        ssl_keyfile=key_path,
    )

    peer_url = peer_server.start_background()
    peer_pin = peer_runtime.transport_tls_cert_sha256
    parsed = urlparse(peer_url)
    assert peer_pin is not None
    assert parsed.port is not None

    trust_entry = {
        "public_key_hex": peer_runtime.transport_identity.public_key_hex,
        "tls_cert_sha256": peer_pin,
        "allowed_hosts": ["127.0.0.1"],
        "allowed_ports": [parsed.port],
    }
    client_runtime = VLDaemonRuntime(
        tmp_path / "client-runtime",
        tls_ca_file=ca_path,
        trusted_execution_peers={peer_runtime.transport_identity.peer_id: trust_entry},
        require_remote_attestations=True,
    )

    try:
        result = client_runtime.execute_path_compute(
            {
                "pipeline_id": "stage10-3-live-peer-hop",
                "hops": [
                    {
                        "peer_url": peer_url,
                        "peer_id": peer_runtime.transport_identity.peer_id,
                        "auth_token": "stage10-3-peer-token",
                        "require_attestation": True,
                        "hop_id": "remote-xor",
                        "stage": {
                            "op": "word_xor_checksum",
                            "space_id": "remote-shard",
                            "chunk_bytes": 512,
                        },
                    },
                    {
                        "peer_url": peer_url,
                        "peer_id": peer_runtime.transport_identity.peer_id,
                        "auth_token": "stage10-3-peer-token",
                        "require_attestation": True,
                        "hop_id": "remote-xor-2",
                        "stage": {
                            "op": "word_xor_checksum",
                            "space_id": "remote-shard",
                            "chunk_bytes": 512,
                        },
                    },
                ],
            }
        )
        assert result["output"]["kind"] == "word_xor_checksum"
        assert result["receipt"]["schema"] == "vl.path-compute-receipt.v1"
        assert result["attested_receipt"]["schema"] == ATTESTED_PATH_RECEIPT_SCHEMA
        assert result["attested_verification"]["status"] == "PASS"
        assert result["attested_verification"]["attestations_verified"] == 2
        assert result["attested_verification"]["remote_hop_indices"] == [0, 1]
        assert result["output"]["bytes_folded"] == 2 * 8192

        attestation = result["attested_receipt"]["attestations"][0]["attestation"]
        claim = attestation["peer_claim"]
        assert claim["schema"] == "vl.transport-execution-claim.v2"
        assert claim["peer_id"] == peer_runtime.transport_identity.peer_id
        assert claim["hop_receipt"]["stage_digest"] == domain_digest(
            "vl.path-stage.v1",
            {"op": "word_xor_checksum", "space_id": "remote-shard", "chunk_bytes": 512},
        )
        assert claim["parent_capsule_digest"] is None
        assert claim["result_capsule_digest"] is None
        second_claim = result["attested_receipt"]["attestations"][1]["attestation"]["peer_claim"]
        assert second_claim["sequence"] == claim["sequence"] + 1
        assert second_claim["hop_index"] == 1

        verified_again = verify_attested_path_compute_receipt(
            result["attested_receipt"],
            trusted_reporters=client_runtime.path_fabric.trusted_reporters,
            trusted_peers=client_runtime.path_fabric.trusted_peers,
            expected_remote_hop_indices=[0, 1],
        )
        assert verified_again["status"] == "PASS"

        # Independent offline Python and Node auditors must agree on the composed path artifact.
        trust_policy = {
            "schema": "vl.transport-trust-policy.v1",
            "trusted_reporters": client_runtime.path_fabric.trusted_reporters,
            "trusted_peers": client_runtime.path_fabric.trusted_peers,
        }
        bundle_path = tmp_path / "attested-path.json"
        trust_path = tmp_path / "transport-trust.json"
        bundle_path.write_text(json.dumps(result["attested_receipt"], sort_keys=True), encoding="utf-8")
        trust_path.write_text(json.dumps(trust_policy, sort_keys=True), encoding="utf-8")
        py_audit = subprocess.run(
            [
                sys.executable,
                str(WORKSPACE_ROOT / "verifiers" / "audit_attested_path.py"),
                "--bundle", str(bundle_path),
                "--trust-policy", str(trust_path),
                "--expected-remote-hop-indices", "0,1",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=25,
        )
        node_bin = shutil.which("node")
        assert node_bin is not None
        js_audit = subprocess.run(
            [
                node_bin,
                str(WORKSPACE_ROOT / "verifiers" / "audit_attested_path.mjs"),
                "--bundle", str(bundle_path),
                "--trust-policy", str(trust_path),
                "--expected-remote-hop-indices", "0,1",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=25,
        )
        assert json.loads(py_audit.stdout) == json.loads(js_audit.stdout)
        assert json.loads(py_audit.stdout)["status"] == "PASS"

        # Recomputing the outer bundle digest cannot make a modified peer signature valid.
        tampered = json.loads(json.dumps(result["attested_receipt"]))
        tampered["attestations"][0]["attestation"]["peer_claim"]["output_digest"] = "f" * 64
        tampered_body = {k: v for k, v in tampered.items() if k != "receipt_digest"}
        tampered["receipt_digest"] = domain_digest(ATTESTED_PATH_RECEIPT_SCHEMA, tampered_body)
        with pytest.raises(AuthorityRefusedError):
            verify_attested_path_compute_receipt(
                tampered,
                trusted_reporters=client_runtime.path_fabric.trusted_reporters,
                trusted_peers=client_runtime.path_fabric.trusted_peers,
                expected_remote_hop_indices=[0, 1],
            )

        # A changed trust anchor refuses the same otherwise valid receipt.
        wrong_trust = {
            peer_runtime.transport_identity.peer_id: {
                **trust_entry,
                "public_key_hex": "f" * 64,
            }
        }
        with pytest.raises(AuthorityRefusedError):
            verify_attested_path_compute_receipt(
                result["attested_receipt"],
                trusted_reporters=client_runtime.path_fabric.trusted_reporters,
                trusted_peers=wrong_trust,
                expected_remote_hop_indices=[0, 1],
            )

        # The same nonce cannot be replayed at the receiving daemon after restart.
        server_store = AttestationReplayStore(peer_runtime.data_dir / "transport_attestations.sqlite3")
        with pytest.raises(TransportAttestationError, match="replay"):
            server_store.consume_peer_challenge(
                nonce=attestation["nonce"],
                request_id=attestation["request_id"],
                peer_id=peer_runtime.transport_identity.peer_id,
            )
    finally:
        peer_server.stop()


def test_strict_remote_hops_refuse_http_and_untrusted_peer(tmp_path: Path):
    runtime = VLDaemonRuntime(tmp_path / "strict-client", require_remote_attestations=True)
    with pytest.raises(AuthorityRefusedError, match="HTTPS"):
        runtime.path_fabric._call_remote_hop(
            "http://127.0.0.1:9",
            {"op": "word_xor_checksum", "space_id": "x"},
            None,
            "strict-hop",
            hop_index=0,
            require_attestation=True,
            peer_id="not-trusted",
        )

