# Stage 10.1 — Network Trust Boundary

Stage 10.1 hardens the Virtual Layer's external-memory and path-compute boundary.
The control plane now treats name resolution, the address actually dialed, TLS
identity, peer authentication, and the resulting path receipt as separate
claims that must all hold.

## DNS resolution and connection pinning

\`vl.net_guard.resolve_and_pin_url\` validates the requested URL and host allowlist,
resolves a DNS hostname once, and checks **every** returned address before any
connection is attempted. Unspecified, multicast, link-local/metadata, reserved,
loopback-for-DNS, private, and non-global DNS answers are refused by default.
Private networks can be used when an operator explicitly allowlists an IP literal
(for example, a routed network-namespace peer); opting into private DNS answers
is an explicit configuration, not an ambient default.

The returned \`ResolvedPin\` binds the host, port, request target, Host header,
and validated IP address set. The HTTP transport connects directly to those
validated IP literals, so a second DNS lookup cannot silently redirect the
socket to another address. HTTPS retains the original hostname for TLS SNI and
X.509 hostname verification. Proxy environment variables are not used as an
alternate transport path.

Requests are limited to GET, POST, and HEAD, reject CR/LF/NUL header injection,
bound response reads where a limit is provided, and refuse 3xx redirects by
default. Redirects must be handled as a new, independently validated request.

## Peer identity and federation

\`VLDaemonHTTPServer\` can expose TLS and can require mutual TLS client
certificates. Non-loopback binds require an authentication token. The
\`VLDaemonClient\`, \`PeerDaemonSpaceMount\`, and \`ActivePathComputeFabric\`
can use an explicit CA, client certificate/key, bearer token, host allowlist,
resolver, and local-memory ceiling.

The trust layers are intentionally distinct:

1. IP pinning proves which address was connected to for that request.
2. TLS server verification proves the peer certificate is valid for the requested
   hostname under the configured CA set.
3. Mutual TLS proves the client presented a certificate accepted by the server.
4. Bearer-token authentication authorizes the daemon API operation.
5. The path-compute receipt proves the sequence of declared hop inputs, outputs,
   and digest links.

A valid path receipt does not by itself prove that a remote peer was authenticated.
The transport and peer-authentication configuration must be enforced at the
connection boundary, separately from receipt verification.

## Structural Execution composition

The \`vl.execution_contract\` remains an additive envelope over the observation,
observer, refinement, capsule, and path-compute artifacts. Stage 10.1 changes
how peer hops are reached; it does not replace the path receipt schema or
capsule-step semantics. Local and remote path execution must still bind the
exact input payload and produce a child capsule linked to the consumed capsule.

## Verification

\`tests/test_phase13_stage10_frontiers.py\` covers DNS-rebinding and split-answer
refusals, metadata/private IP handling, header injection, authenticated TLS,
mTLS, peer-window reads, and authenticated multi-hop path computation. The
three-network-namespace WAN-like test runs only when the Linux environment
reports unprivileged network namespaces as available; otherwise it is an
explicit skip, not a claimed pass.

The Stage 10 workflow also reruns Stage 9 perception/state checks, finite
observer/action refinement, and the Structural Execution composition suite
against the hardened transport stack.
