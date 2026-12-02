r"""Phase 13 — Stage 10 Remaining Frontiers Verification Suite (`tests/test_phase13_stage10_frontiers.py`).

Covers:
- M10.1: Zero-TOCTOU post-DNS IP-pinning SSRF / DNS-rebinding defense, authenticated TLS & mTLS
         federation (`VLDaemonHTTPServer`/`VLDaemonClient`/`PeerDaemonSpaceMount`/`ActivePathComputeFabric`),
         and real 3-namespace routed WAN-like Linux TLS federation (`ns_edge -> ns_transit -> ns_core`).
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from typing import Any

import pytest

from adapters.intelligence.lifting_and_distill import _raw_http_fetch_no_redirect
from vl.authority import AuthorityRefusedError
from vl.daemon import VLDaemonClient, VLDaemonHTTPServer, VLDaemonRuntime
from vl.external_bus import (
    HttpRangeSpaceMount,
    PeerDaemonSpaceMount,
    ProceduralExternalSpaceMount,
)
from vl.net_guard import pinned_http_request, resolve_and_pin_url

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _audit_both(bundle: dict[str, Any], tmp_path: Path, stem: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p = tmp_path / f"{stem}.json"
    p.write_text(json.dumps(bundle, sort_keys=True, allow_nan=False), encoding="utf-8")
    r_py = subprocess.run(
        [sys.executable, str(WORKSPACE_ROOT / "verifiers" / "audit.py"), "--bundle", str(p)],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    )
    node_bin = shutil.which("node")
    assert node_bin is not None, "node must be installed for cross-language verification"
    r_js = subprocess.run(
        [node_bin, str(WORKSPACE_ROOT / "verifiers" / "audit.mjs"), "--bundle", str(p)],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    )
    return json.loads(r_py.stdout), json.loads(r_js.stdout)


def _generate_test_tls_pki(cert_dir: Path) -> dict[str, Path]:
    """Generate an ephemeral RFC-5280-strict CA + server cert (SAN=127.0.0.1,localhost) + client cert (mTLS)."""
    paths = {
        "ca_crt": cert_dir / "ca.crt",
        "srv_crt": cert_dir / "srv.crt",
        "srv_key": cert_dir / "srv.key",
        "cli_crt": cert_dir / "cli.crt",
        "cli_key": cert_dir / "cli.key",
    }
    try:
        import ipaddress

        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    except ImportError:
        openssl_bin = shutil.which("openssl")
        assert openssl_bin is not None, "Need either cryptography or openssl CLI to generate test PKI"
        ca_key = cert_dir / "ca.key"
        ca_cnf = cert_dir / "ca.cnf"
        ca_cnf.write_text(
            "[req]\ndistinguished_name=dn\nx509_extensions=v3_ca\nprompt=no\n"
            "[dn]\nCN=VL-Stage10-Test-CA\n"
            "[v3_ca]\nbasicConstraints=critical,CA:TRUE\n"
            "keyUsage=critical,digitalSignature,keyCertSign,cRLSign\n"
            "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid:always,issuer\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                openssl_bin, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", str(ca_key), "-out", str(paths["ca_crt"]), "-days", "2", "-config", str(ca_cnf),
            ],
            check=True, capture_output=True, text=True, timeout=15,
        )
        for prefix, subj, ext_txt in (
            (
                "srv",
                "/CN=127.0.0.1",
                "subjectAltName=IP:127.0.0.1,DNS:localhost\nextendedKeyUsage=serverAuth\n"
                "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n"
                "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n",
            ),
            (
                "cli",
                "/CN=vl-federation-client",
                "extendedKeyUsage=clientAuth\nbasicConstraints=critical,CA:FALSE\n"
                "keyUsage=critical,digitalSignature\nsubjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n",
            ),
        ):
            csr_p = cert_dir / f"{prefix}.csr"
            ext_p = cert_dir / f"{prefix}.ext"
            ext_p.write_text(ext_txt, encoding="utf-8")
            subprocess.run(
                [
                    openssl_bin, "req", "-newkey", "rsa:2048", "-nodes",
                    "-keyout", str(paths[f"{prefix}_key"]), "-out", str(csr_p), "-subj", subj,
                ],
                check=True, capture_output=True, text=True, timeout=15,
            )
            subprocess.run(
                [
                    openssl_bin, "x509", "-req", "-in", str(csr_p),
                    "-CA", str(paths["ca_crt"]), "-CAkey", str(ca_key), "-CAcreateserial",
                    "-out", str(paths[f"{prefix}_crt"]), "-days", "2", "-extfile", str(ext_p),
                ],
                check=True, capture_output=True, text=True, timeout=15,
            )
        return paths

    now = datetime.datetime.now(datetime.UTC)

    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "VL-Stage10-Test-CA")])
    ca_ski = x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key())
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(ca_ski, critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    srv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    srv_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(srv_name)
        .issuer_name(ca_name)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(srv_key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                    x509.DNSName("localhost"),
                ]
            ),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    cli_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    cli_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "vl-federation-client")])
    cli_cert = (
        x509.CertificateBuilder()
        .subject_name(cli_name)
        .issuer_name(ca_name)
        .public_key(cli_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(cli_key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    paths = {
        "ca_crt": cert_dir / "ca.crt",
        "srv_crt": cert_dir / "srv.crt",
        "srv_key": cert_dir / "srv.key",
        "cli_crt": cert_dir / "cli.crt",
        "cli_key": cert_dir / "cli.key",
    }
    paths["ca_crt"].write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    paths["srv_crt"].write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))
    paths["srv_key"].write_bytes(
        srv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    paths["cli_crt"].write_bytes(cli_cert.public_bytes(serialization.Encoding.PEM))
    paths["cli_key"].write_bytes(
        cli_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return paths


def test_m101_post_dns_ip_pinning_and_dns_rebinding_ssrf_defense() -> None:
    """Verify post-DNS IP-pinning closes DNS rebinding, dual-record smuggling, IPv4-mapped IPv6, and metadata IPs."""

    def _mk_resolver(ips: list[str]) -> tuple[Any, list[int]]:
        calls = [0]

        def _res(host: str, port: int, family: int = 0, socktype: int = 0) -> list[Any]:
            calls[0] += 1
            out = []
            for ip in ips:
                fam = socket.AF_INET6 if ":" in ip else socket.AF_INET
                sa = (ip, port, 0, 0) if fam == socket.AF_INET6 else (ip, port)
                out.append((fam, socket.SOCK_STREAM, 6, "", sa))
            return out

        return _res, calls

    # 1. Every DNS-rebinding attack vector on an allowlisted hostname MUST fail closed!
    rebinding_vectors = [
        ["127.0.0.1"],
        ["::1"],
        ["169.254.169.254"],
        ["10.0.0.5"],
        ["192.168.1.1"],
        ["172.16.0.1"],
        ["0.0.0.0"],
        ["::ffff:127.0.0.1"],
        ["::ffff:169.254.169.254"],
        ["93.184.216.34", "127.0.0.1"],  # Dual-record split-horizon smuggling!
        ["93.184.216.34", "169.254.169.254"],
    ]
    for bad_ips in rebinding_vectors:
        res_fn, _ = _mk_resolver(bad_ips)
        with pytest.raises(AuthorityRefusedError):
            resolve_and_pin_url(
                "https://rebind.example.test/data.bin",
                allowed_hosts=("rebind.example.test", "127.0.0.1"),
                resolver=res_fn,
            )
        with pytest.raises(AuthorityRefusedError):
            HttpRangeSpaceMount(
                "rebind-http",
                "https://rebind.example.test/data.bin",
                allowed_hosts=("rebind.example.test",),
                total_bytes=1024,
                resolver=res_fn,
            )
        with pytest.raises(AuthorityRefusedError):
            _raw_http_fetch_no_redirect(
                "https://rebind.example.test/page",
                approved_hosts=frozenset({"rebind.example.test"}),
                resolver=res_fn,
            )

    # 2. Even if an attacker tries to allowlist metadata/unspecified/multicast literals directly -> REFUSED!
    for forbidden_lit in ("169.254.169.254", "0.0.0.0", "::", "224.0.0.1", "fe80::1"):
        host_fmt = f"[{forbidden_lit}]" if ":" in forbidden_lit else forbidden_lit
        with pytest.raises(AuthorityRefusedError):
            resolve_and_pin_url(f"http://{host_fmt}/latest", allowed_hosts=(forbidden_lit,))

    # 3. `localhost` resolving to a non-loopback address -> REFUSED!
    bad_lo, _ = _mk_resolver(["169.254.169.254"])
    with pytest.raises(AuthorityRefusedError):
        resolve_and_pin_url("http://localhost:8080/x", allowed_hosts=("localhost",), resolver=bad_lo)

    # 4. Valid public IP pins cleanly on ONE resolver call; flipping DNS on call 2 is never consulted during pin!
    flip_calls = [0]

    def _flip_resolver(host: str, port: int, family: int = 0, socktype: int = 0) -> list[Any]:
        flip_calls[0] += 1
        ip = "93.184.216.34" if flip_calls[0] == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]

    pin = resolve_and_pin_url(
        "https://api.example.test:8443/v1/x?a=1",
        allowed_hosts=("api.example.test",),
        resolver=_flip_resolver,
    )
    assert pin.pinned_ip == "93.184.216.34"
    assert pin.host_header == "api.example.test:8443"
    assert flip_calls[0] == 1

    # 5. CRLF header injection & unsupported methods refused
    with pytest.raises(AuthorityRefusedError):
        pinned_http_request(
            "http://127.0.0.1:9/x",
            headers={"X-Evil": "ok\r\nX-Injected: yes"},
            allowed_hosts=("127.0.0.1",),
        )
    with pytest.raises(AuthorityRefusedError):
        pinned_http_request("http://127.0.0.1:9/x", method="DELETE", allowed_hosts=("127.0.0.1",))


def test_m101_authenticated_tls_and_mtls_federation(tmp_path: Path) -> None:
    """Verify real HTTPS/TLS + mTLS + Bearer-token federated VLDaemon hops & cross-language path receipt audit."""
    pki = _generate_test_tls_pki(tmp_path)
    tok_a = "vl-m101-tok-alpha"
    tok_b = "vl-m101-tok-beta"
    shard = 1024 * 1024

    rt_a = VLDaemonRuntime(tmp_path / "tls_peer_a", max_external_local_bytes=32_768)
    rt_b = VLDaemonRuntime(tmp_path / "tls_peer_b", max_external_local_bytes=32_768)
    rt_rx = VLDaemonRuntime(
        tmp_path / "tls_rx",
        max_external_local_bytes=32_768,
        tls_ca_file=pki["ca_crt"],
        tls_client_certfile=pki["cli_crt"],
        tls_client_keyfile=pki["cli_key"],
    )
    rt_a.external_bus.mount(ProceduralExternalSpaceMount("tls-shard-a", total_bytes=shard, stride_header=True))
    rt_b.external_bus.mount(ProceduralExternalSpaceMount("tls-shard-b", total_bytes=shard, stride_header=True))

    # Peer A: HTTPS TLS + Bearer token; Peer B: mutual TLS (require_client_cert=True) + Bearer token!
    srv_a = VLDaemonHTTPServer(
        rt_a,
        host="127.0.0.1",
        port=0,
        auth_token=tok_a,
        ssl_certfile=pki["srv_crt"],
        ssl_keyfile=pki["srv_key"],
    )
    srv_b = VLDaemonHTTPServer(
        rt_b,
        host="127.0.0.1",
        port=0,
        auth_token=tok_b,
        ssl_certfile=pki["srv_crt"],
        ssl_keyfile=pki["srv_key"],
        ssl_cafile=pki["ca_crt"],
        require_client_cert=True,
    )
    url_a = srv_a.start_background()
    url_b = srv_b.start_background()
    assert url_a.startswith("https://127.0.0.1:")
    assert url_b.startswith("https://127.0.0.1:")

    try:
        # 1. Fail-closed: untrusted cert (default system CA does NOT trust ephemeral CA) -> refused!
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url_a, auth_token=tok_a).status()

        # 2. Fail-closed: missing or wrong Bearer token over verified TLS -> refused (HTTP 401)!
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url_a, ca_file=pki["ca_crt"]).status()
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url_a, auth_token="wrong-secret", ca_file=pki["ca_crt"]).status()

        # 3. Fail-closed: mTLS peer B rejects client without client certificate!
        with pytest.raises(AuthorityRefusedError):
            VLDaemonClient(url_b, auth_token=tok_b, ca_file=pki["ca_crt"]).status()

        # 4. Authenticated TLS & mTLS status succeeds
        st_a = VLDaemonClient(url_a, auth_token=tok_a, ca_file=pki["ca_crt"]).status()
        assert st_a["status"] == "OK"
        st_b = VLDaemonClient(
            url_b,
            auth_token=tok_b,
            ca_file=pki["ca_crt"],
            client_certfile=pki["cli_crt"],
            client_keyfile=pki["cli_key"],
        ).status()
        assert st_b["status"] == "OK"

        # 5. PeerDaemonSpaceMount over mTLS reads exact bounded window
        rt_rx.external_bus.mount(
            PeerDaemonSpaceMount(
                "mtls-peer-b",
                url_b,
                "tls-shard-b",
                auth_token=tok_b,
                ca_file=pki["ca_crt"],
                client_certfile=pki["cli_crt"],
                client_keyfile=pki["cli_key"],
            )
        )
        raw_win, _ = rt_rx.external_bus.read_window("mtls-peer-b", 512, 1024)
        assert raw_win == ProceduralExternalSpaceMount("ref", total_bytes=shard, stride_header=True).read_raw_window(512, 1024)

        # 6. Caller-supplied `ca_file` over HTTP `/v1/path/execute` is strictly refused!
        with pytest.raises(AuthorityRefusedError):
            rt_rx.execute_path_compute(
                {
                    "hops": [
                        {
                            "ca_file": str(pki["ca_crt"]),
                            "hop_id": "smuggle",
                            "peer_url": url_a,
                            "stage": {"op": "word_xor_checksum", "space_id": "tls-shard-a"},
                        }
                    ]
                }
            )

        # 7. Authenticated 2-hop TLS + mTLS ActivePathComputeFabric reduction across 2 MiB external space!
        pipe_res = rt_rx.execute_path_compute(
            {
                "hops": [
                    {
                        "auth_token": tok_a,
                        "hop_id": "tls-a-xor",
                        "peer_url": url_a,
                        "stage": {"chunk_bytes": 16384, "op": "word_xor_checksum", "space_id": "tls-shard-a"},
                    },
                    {
                        "auth_token": tok_b,
                        "hop_id": "mtls-b-xor",
                        "peer_url": url_b,
                        "stage": {"chunk_bytes": 16384, "op": "word_xor_checksum", "space_id": "tls-shard-b"},
                    },
                ],
                "pipeline_id": "m101-tls-mtls-2hop-xor",
            }
        )
        assert pipe_res["output"]["xor_u64"] == 0
        assert pipe_res["output"]["bytes_folded"] == 2 * shard
        assert pipe_res["verification"]["local_byte_ratio"] < 0.001
        assert rt_a.external_bus.peak_resident_bytes <= 32_768
        assert rt_b.external_bus.peak_resident_bytes <= 32_768
        a_py, a_js = _audit_both(pipe_res["receipt"], tmp_path, "m101_tls_2hop")
        assert a_py["receipt_digest"] == a_js["receipt_digest"]
    finally:
        srv_a.stop()
        srv_b.stop()


@pytest.mark.skipif(sys.platform != "linux", reason="3-namespace routed WAN-like TLS federation requires Linux netns")
def test_m101_linux_federated_3netns_routed_tls_path_compute(tmp_path: Path) -> None:
    """Verify real 3-namespace routed subnets (`ns_edge -> ns_transit -> ns_core`) with authenticated HTTPS/TLS daemons."""
    from adapters.linux_net import probe_linux_net_capabilities, run_federated_netns_tls_path_compute

    caps = probe_linux_net_capabilities()
    if not caps["unprivileged_netns"]:
        pytest.skip("unprivileged Linux network namespaces unavailable")

    res = run_federated_netns_tls_path_compute(shard_bytes=2 * 1024 * 1024, max_local_bytes=32_768, wan_delay_ms=2)
    assert res["untrusted_tls_refused"] is True
    assert res["unauth_refused"] is True
    assert res["wrong_tok_refused"] is True
    assert res["window_exact"] is True
    assert res["xor_oracle_exact"] is True
    assert res["local_peak_resident_bytes"] <= 32_768
    assert res["xor_local_byte_ratio"] < 0.001
    assert res["vision_local_byte_ratio"] < 0.001

    a_py_x, a_js_x = _audit_both(res["xor_receipt"], tmp_path, "m101_netns_xor")
    a_py_v, a_js_v = _audit_both(res["vision_receipt"], tmp_path, "m101_netns_vis")
    assert a_py_x["receipt_digest"] == a_js_x["receipt_digest"]
    assert a_py_v["receipt_digest"] == a_js_v["receipt_digest"]
