r"""Zero-TOCTOU Post-DNS IP-Pinning SSRF Defense & Authenticated TLS Transport (`vl.net_guard`).

Eliminates DNS-rebinding SSRF by unifying DNS resolution, IP admissibility verification, and TCP/TLS
socket connection into one atomic pinned tuple:

$$\mathcal{A}(h, p) = \operatorname{getaddrinfo}(h, p), \qquad
  \bigl(\forall a \in \mathcal{A}(h, p):\, a \notin \mathcal{A}_{\text{forbidden}}(h)\bigr)
  \;\implies\; \operatorname{connect}\bigl(\text{sock},\, (a^*, p)\bigr)$$

with exact `Host: h` framing, TLS SNI `server_hostname = h` X.509 verification, zero proxy leakage,
CRLF header-injection defense, bounded response reads, and fail-closed 3xx redirect refusal.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import http.client
import hashlib
import ipaddress
from pathlib import Path
import socket
import ssl
from typing import Any
import urllib.parse

from vl.authority import AuthorityRefusedError

_IPAddr = ipaddress.IPv4Address | ipaddress.IPv6Address
_ResolverFn = Callable[..., list[Any]]


@dataclass(frozen=True)
class ResolvedPin:
    """Validated URL target pinned to exact resolved IP address(es) from one atomic lookup (zero secondary DNS)."""

    scheme: str
    hostname: str
    port: int
    pinned_ip: str
    target: str
    host_header: str
    is_ip_literal: bool
    pinned_ips: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.pinned_ips:
            object.__setattr__(self, "pinned_ips", (self.pinned_ip,))


@dataclass(frozen=True)
class PinnedHttpResponse:
    """Raw HTTP/HTTPS response returned from a single IP-pinned connection."""

    status: int
    headers: dict[str, str]
    header_items: tuple[tuple[str, str], ...]
    body: bytes
    pinned_ip: str
    host: str
    scheme: str
    port: int = 443
    tls_peer_cert_sha256: str | None = None
    tls_version: str | None = None
    tls_cipher: str | None = None
    alpn_protocol: str | None = None
    tls_hostname_verified: bool = False
    authorization_header_sent: bool = False
    client_certificate_configured: bool | None = None

    def get_all_headers(self, name: str) -> list[str]:
        low = name.lower()
        return [v for k, v in self.header_items if k.lower() == low]


def _unwrap_ip(raw_ip: str) -> _IPAddr:
    addr = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _check_ip_admissible(
    ip_obj: _IPAddr,
    *,
    hostname: str,
    is_ip_literal: bool,
    allow_private_dns_ips: bool,
) -> None:
    """Enforce strict IP admissibility closing cloud-metadata, loopback, and private-LAN rebinding."""
    if ip_obj.is_unspecified:
        raise AuthorityRefusedError(f"Refused unspecified IP address {ip_obj} for host {hostname!r}.")
    if ip_obj.is_multicast:
        raise AuthorityRefusedError(f"Refused multicast IP address {ip_obj} for host {hostname!r}.")
    if ip_obj.is_link_local:
        raise AuthorityRefusedError(f"Refused link-local/metadata IP address {ip_obj} for host {hostname!r}.")

    # Check loopback BEFORE `is_reserved` because Python marks IPv6 `::1` as both loopback and reserved (`0000::/8`).
    if ip_obj.is_loopback:
        if is_ip_literal or hostname.rstrip(".") == "localhost":
            return
        raise AuthorityRefusedError(
            f"DNS-rebinding SSRF refusal: hostname {hostname!r} resolved to loopback IP {ip_obj}."
        )

    if ip_obj.is_reserved:
        raise AuthorityRefusedError(f"Refused reserved IP address {ip_obj} for host {hostname!r}.")

    if is_ip_literal:
        # An IP literal was explicitly allowlisted by the caller (e.g. routed netns 10.74.2.2).
        return

    if hostname.rstrip(".") == "localhost":
        raise AuthorityRefusedError(
            f"DNS integrity refusal: 'localhost' resolved to non-loopback address {ip_obj}."
        )

    # Non-localhost DNS name: NEVER allow rebinding to private/internal/non-global networks!
    if ip_obj.is_private and not allow_private_dns_ips:
        raise AuthorityRefusedError(
            f"DNS-rebinding SSRF refusal: hostname {hostname!r} resolved to private/internal IP {ip_obj}."
        )
    if not ip_obj.is_global and not allow_private_dns_ips:
        raise AuthorityRefusedError(
            f"DNS-rebinding SSRF refusal: hostname {hostname!r} resolved to non-global IP {ip_obj}."
        )


def resolve_and_pin_url(
    url: str,
    *,
    allowed_hosts: Sequence[str] | frozenset[str] | set[str],
    resolver: _ResolverFn | None = None,
    allow_private_dns_ips: bool = False,
) -> ResolvedPin:
    """Validate URL + host allowlist and atomically resolve & pin ONE safe target IP address."""
    if not isinstance(url, str) or not url.strip():
        raise AuthorityRefusedError("Empty or non-string URL refused.")
    if any(ch in url for ch in ("\r", "\n", "\x00", "\\")):
        raise AuthorityRefusedError("Control characters or backslashes in URL are forbidden.")

    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise AuthorityRefusedError(f"Unsupported external space URL scheme {parsed.scheme!r}.")
    if parsed.username is not None or parsed.password is not None:
        raise AuthorityRefusedError("URL userinfo is forbidden on external space mounts.")
    host_raw = (parsed.hostname or "").strip().lower().strip("[]")
    if not host_raw:
        raise AuthorityRefusedError("Missing hostname on external space URL.")

    allow_set = {h.strip().lower().strip("[]") for h in allowed_hosts if isinstance(h, str) and h.strip()}
    if host_raw not in allow_set:
        raise AuthorityRefusedError(f"Host {host_raw!r} is not in allowed_hosts {sorted(allow_set)}.")

    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise AuthorityRefusedError(f"Malformed URL port: {exc}") from exc
    default_port = 443 if scheme == "https" else 80
    port = explicit_port if explicit_port is not None else default_port
    if not (1 <= port <= 65535):
        raise AuthorityRefusedError(f"Invalid TCP port {port}.")

    target = parsed.path or "/"
    if not target.startswith("/"):
        target = "/" + target
    if parsed.query:
        target = f"{target}?{parsed.query}"

    host_fmt = f"[{host_raw}]" if ":" in host_raw else host_raw
    host_header = f"{host_fmt}:{port}" if port != default_port else host_fmt

    # Case 1: Host is already an IP literal -> ZERO DNS lookup required!
    try:
        lit_ip = _unwrap_ip(host_raw)
        is_lit = True
    except ValueError:
        lit_ip = None
        is_lit = False

    if is_lit and lit_ip is not None:
        _check_ip_admissible(
            lit_ip,
            hostname=host_raw,
            is_ip_literal=True,
            allow_private_dns_ips=allow_private_dns_ips,
        )
        return ResolvedPin(
            scheme=scheme,
            hostname=host_raw,
            port=port,
            pinned_ip=str(lit_ip),
            target=target,
            host_header=host_header,
            is_ip_literal=True,
        )

    # Case 2: DNS hostname -> single-shot resolution + validate EVERY returned IP record!
    res_fn = socket.getaddrinfo if resolver is None else resolver
    try:
        infos = res_fn(host_raw, port, 0, socket.SOCK_STREAM)
    except OSError as exc:
        raise AuthorityRefusedError(f"DNS resolution failed for {host_raw!r}: {exc}") from exc
    if not infos:
        raise AuthorityRefusedError(f"DNS resolution returned no addresses for {host_raw!r}.")

    validated_ips: list[str] = []
    seen_ips: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        raw_addr = str(sockaddr[0])
        try:
            ip_obj = _unwrap_ip(raw_addr)
        except ValueError as exc:
            raise AuthorityRefusedError(f"Unparseable resolved IP {raw_addr!r} for {host_raw!r}.") from exc
        _check_ip_admissible(
            ip_obj,
            hostname=host_raw,
            is_ip_literal=False,
            allow_private_dns_ips=allow_private_dns_ips,
        )
        ip_s = str(ip_obj)
        if ip_s not in seen_ips:
            seen_ips.add(ip_s)
            validated_ips.append(ip_s)

    return ResolvedPin(
        scheme=scheme,
        hostname=host_raw,
        port=port,
        pinned_ip=validated_ips[0],
        target=target,
        host_header=host_header,
        is_ip_literal=False,
        pinned_ips=tuple(validated_ips),
    )


def _connect_pinned_ips(pin: ResolvedPin, timeout: float | None) -> tuple[socket.socket, str]:
    last_exc: OSError | None = None
    for ip_s in pin.pinned_ips:
        try:
            return socket.create_connection((ip_s, pin.port), timeout), ip_s
        except OSError as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection connecting strictly to pre-validated IP literal(s) without secondary DNS."""

    def __init__(self, pin: ResolvedPin, *, timeout: float) -> None:
        super().__init__(pin.hostname, pin.port, timeout=timeout)
        self._pin = pin
        self.connected_ip: str = pin.pinned_ip

    def connect(self) -> None:
        self.sock, self.connected_ip = _connect_pinned_ips(self._pin, self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection connecting strictly to pre-validated IP literal(s) while preserving TLS SNI/X.509 check."""

    def __init__(self, pin: ResolvedPin, *, timeout: float, context: ssl.SSLContext) -> None:
        super().__init__(pin.hostname, pin.port, timeout=timeout, context=context)
        self._pin = pin
        self.connected_ip: str = pin.pinned_ip
        self.tls_peer_cert_sha256: str | None = None
        self.tls_version: str | None = None
        self.tls_cipher: str | None = None
        self.alpn_protocol: str | None = None

    def connect(self) -> None:
        raw_sock, self.connected_ip = _connect_pinned_ips(self._pin, self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self._pin.hostname)
            cert_der = self.sock.getpeercert(binary_form=True)
            if not cert_der:
                raise AuthorityRefusedError("HTTPS peer did not provide a certificate.")
            self.tls_peer_cert_sha256 = hashlib.sha256(cert_der).hexdigest()
            self.tls_version = self.sock.version()
            cipher_info = self.sock.cipher()
            self.tls_cipher = cipher_info[0] if cipher_info else None
            self.alpn_protocol = self.sock.selected_alpn_protocol()
        except BaseException:
            if self.sock is not None:
                self.sock.close()
            else:
                raw_sock.close()
            raise


def build_client_ssl_context(
    *,
    ca_file: str | Path | None = None,
    ssl_context: ssl.SSLContext | None = None,
    client_certfile: str | Path | None = None,
    client_keyfile: str | Path | None = None,
) -> ssl.SSLContext:
    """Build a strict TLS >= 1.2 client context with mandatory hostname & certificate verification."""
    if ssl_context is not None:
        return ssl_context
    ctx = ssl.create_default_context(cafile=(str(ca_file) if ca_file is not None else None))
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    if client_certfile is not None:
        ctx.load_cert_chain(
            certfile=str(client_certfile),
            keyfile=(str(client_keyfile) if client_keyfile is not None else None),
        )
    return ctx


def build_server_ssl_context(
    certfile: str | Path,
    keyfile: str | Path | None = None,
    *,
    cafile: str | Path | None = None,
    require_client_cert: bool = False,
) -> ssl.SSLContext:
    """Build a strict TLS >= 1.2 server SSLContext (optionally enforcing mutual TLS client certs)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(
        certfile=str(certfile),
        keyfile=(str(keyfile) if keyfile is not None else None),
    )
    if cafile is not None:
        ctx.load_verify_locations(cafile=str(cafile))
    if require_client_cert:
        if cafile is None:
            raise ValueError("require_client_cert=True requires cafile.")
        ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def pinned_http_request(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: bytes | None = None,
    allowed_hosts: Sequence[str] | frozenset[str] | set[str],
    timeout_seconds: float = 15.0,
    max_response_bytes: int | None = None,
    refuse_redirects: bool = True,
    ca_file: str | Path | None = None,
    ssl_context: ssl.SSLContext | None = None,
    client_certfile: str | Path | None = None,
    client_keyfile: str | Path | None = None,
    resolver: _ResolverFn | None = None,
    allow_private_dns_ips: bool = False,
) -> PinnedHttpResponse:
    """Execute ONE HTTP/HTTPS request strictly over a post-DNS IP-pinned socket with zero auto-redirects."""
    method_up = str(method).strip().upper()
    if method_up not in ("GET", "POST", "HEAD"):
        raise AuthorityRefusedError(f"Unsupported HTTP method {method!r}; allowed: GET, POST, HEAD.")
    pin = resolve_and_pin_url(
        url,
        allowed_hosts=allowed_hosts,
        resolver=resolver,
        allow_private_dns_ips=allow_private_dns_ips,
    )

    req_hdrs: dict[str, str] = {"Connection": "close"}
    has_host = False
    if headers:
        for hk, hv in headers.items():
            sk, sv = str(hk), str(hv)
            if any(ch in sk or ch in sv for ch in ("\r", "\n", "\x00")):
                raise AuthorityRefusedError("CRLF/NUL header injection refused.")
            if sk.lower() == "host":
                has_host = True
            req_hdrs[sk] = sv
    if not has_host:
        req_hdrs["Host"] = pin.host_header
    if body is not None and not any(k.lower() == "content-length" for k in req_hdrs):
        req_hdrs["Content-Length"] = str(len(body))

    conn: http.client.HTTPConnection
    ctx: ssl.SSLContext | None = None
    if pin.scheme == "https":
        ctx = build_client_ssl_context(
            ca_file=ca_file,
            ssl_context=ssl_context,
            client_certfile=client_certfile,
            client_keyfile=client_keyfile,
        )
        conn = _PinnedHTTPSConnection(pin, timeout=float(timeout_seconds), context=ctx)
    else:
        conn = _PinnedHTTPConnection(pin, timeout=float(timeout_seconds))

    try:
        conn.request(method_up, pin.target, body=body, headers=req_hdrs)
        resp = conn.getresponse()
        status = int(resp.status)
        tls_peer_cert_sha256: str | None = None
        tls_version: str | None = None
        tls_cipher: str | None = None
        alpn_protocol: str | None = None
        tls_hostname_verified = False
        if pin.scheme == "https":
            tls_peer_cert_sha256 = getattr(conn, "tls_peer_cert_sha256", None)
            tls_version = getattr(conn, "tls_version", None)
            tls_cipher = getattr(conn, "tls_cipher", None)
            alpn_protocol = getattr(conn, "alpn_protocol", None)
            tls_hostname_verified = bool(
                ctx is not None
                and ctx.check_hostname
                and ctx.verify_mode == ssl.CERT_REQUIRED
            )
            if not tls_peer_cert_sha256 or not tls_version or not tls_cipher:
                raise AuthorityRefusedError("HTTPS handshake completed without complete TLS peer evidence.")
        raw_items = tuple((str(k), str(v)) for k, v in resp.getheaders())
        hdr_map = {k.lower(): v for k, v in raw_items}
        if refuse_redirects and 300 <= status < 400:
            loc = hdr_map.get("location", "")
            raise AuthorityRefusedError(
                f"Refused HTTP {status} redirect on pinned request to {url!r} (Location: {loc!r})."
            )
        if method_up == "HEAD":
            data = b""
        elif max_response_bytes is not None:
            data = resp.read(int(max_response_bytes) + 1)
            if len(data) > int(max_response_bytes):
                raise AuthorityRefusedError(
                    f"Response from {url!r} exceeded max_response_bytes={max_response_bytes}."
                )
        else:
            data = resp.read()
        return PinnedHttpResponse(
            status=status,
            headers=hdr_map,
            header_items=raw_items,
            body=data,
            pinned_ip=getattr(conn, "connected_ip", pin.pinned_ip),
            host=pin.hostname,
            scheme=pin.scheme,
            port=pin.port,
            tls_peer_cert_sha256=tls_peer_cert_sha256,
            tls_version=tls_version,
            tls_cipher=tls_cipher,
            alpn_protocol=alpn_protocol,
            tls_hostname_verified=tls_hostname_verified,
            authorization_header_sent=any(k.lower() == "authorization" for k in req_hdrs),
            client_certificate_configured=(
                None if ssl_context is not None
                else client_certfile is not None
            ),
        )
    finally:
        conn.close()
