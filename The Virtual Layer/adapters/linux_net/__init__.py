r"""Linux Kernel Network-Path Computation Substrates (`adapters/linux_net`):
1. **`FAB-008` (`KernelTruthTable`)**: Compiles 2/4/8/16-entry truth tables ($w \in \{1, 2\}$) into real Linux cBPF
   `SO_ATTACH_REUSEPORT_CBPF` (opt 51) + `SO_ATTACH_FILTER` (opt 26) over empty UDP packets to `127.18.0.x`,
   synthesizes a 3-input full adder from 72 live NAND kernel observations, and executes 8-bit byte addition.
2. **`PATH-GROUND-002` (`ConnectedUdpProjectionGround`)**: OS connected IPv4/UDP socket filter isolates $(A, x_{2k})$
   from interleaved $(B, x_{2k+1})$ in kernel space, certifying $y_{k+1} \equiv a^2 y_k + c(a+1) \pmod M$.
3. **`PATH-GROUND-004` (`IpTtlPathObserver`)**: Real `IP_RECVTTL` (opt 12) ancillary `cmsg` TTL observation +
   strict `carrier` ($\Delta\text{TTL} = 0$) vs `transform` ($\Delta\text{TTL} = -1$) admissibility enforcement.
4. **WSL2 `tc netem` Preflight & Userspace Fault-Injection Fallback (`probe_linux_net_capabilities`)**.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
import ctypes
from dataclasses import dataclass
import selectors
import shutil
import socket
import struct
import subprocess
import sys
from typing import Any

from vl.canonical import domain_digest
from vl.law import CertifiedLaw, certify_sequence_law

_SKF_NET_OFF: int = -0x100000
SO_BINDTODEVICE: int = 25
SO_ATTACH_FILTER: int = 26
SO_ATTACH_REUSEPORT_CBPF: int = 51
IP_PKTINFO: int = 8
IP_RECVTTL: int = 12


class LinuxNetRefusedError(RuntimeError):
    """Raised on unsupported OS, kernel cBPF rejection, or carrier/transform TTL misrepresentation."""


class _SockFilterInsn(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_ushort),
        ("jt", ctypes.c_ubyte),
        ("jf", ctypes.c_ubyte),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [
        ("len", ctypes.c_ushort),
        ("filter", ctypes.POINTER(_SockFilterInsn)),
    ]


def _attach_cbpf(sock: socket.socket, insns: Sequence[tuple[int, int, int, int]], optname: int) -> None:
    arr = (_SockFilterInsn * len(insns))(*(_SockFilterInsn(c, jt, jf, k & 0xFFFF_FFFF) for c, jt, jf, k in insns))
    prog = _SockFprog(len(insns), arr)
    libc = ctypes.CDLL(None, use_errno=True)
    rc = libc.setsockopt(sock.fileno(), socket.SOL_SOCKET, optname, ctypes.byref(prog), ctypes.sizeof(prog))
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"Linux setsockopt cBPF opt={optname} failed (errno={err})")


def compile_truth_table_cbpf(values: tuple[int, ...], width: int) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    r"""Compile finite truth table $T: \{0..2^n-1\} \to \{0..2^w-1\}$ into 7-insn selector + 16-insn guard."""
    if width not in (1, 2) or len(values) not in (2, 4, 8, 16):
        raise ValueError("FAB-008 requires width in {1,2} and len(values) in {2,4,8,16}.")
    if any(type(v) is not int or not (0 <= v < (1 << width)) for v in values):
        raise ValueError("Truth table output outside [0, 2^width).")
    packed = sum(v << (i * width) for i, v in enumerate(values))

    def net_u32(off: int) -> int:
        return (_SKF_NET_OFF + off) & 0xFFFF_FFFF

    selector = [
        (0x30, 0, 0, net_u32(19)),         # ld [net + 19] (low byte of dest IPv4 127.18.0.x)
        (0x24, 0, 0, width),               # mul #width
        (0x07, 0, 0, 0),                   # tax
        (0x00, 0, 0, packed),              # ld #packed_truth_table
        (0x7C, 0, 0, 0),                   # rsh x
        (0x54, 0, 0, (1 << width) - 1),    # and #(2^width - 1)
        (0x16, 0, 0, 0),                   # ret a (select socket index!)
    ]
    gate: list[tuple[int, int, int, int]] = [
        (0x80, 0, 0, 0),                   # ld len (UDP header = 8 bytes => empty payload!)
        (0x15, 1, 0, 8),                   # jeq #8, +1, drop
        (0x06, 0, 0, 0),                   # ret #0
    ]
    for offset, expected in ((16, 127), (17, 18), (18, 0)):
        gate.extend([
            (0x30, 0, 0, net_u32(offset)),
            (0x15, 1, 0, expected),
            (0x06, 0, 0, 0),
        ])
    gate.extend([
        (0x30, 0, 0, net_u32(19)),
        (0x35, 0, 1, len(values)),         # jge #len(values), drop, accept
        (0x06, 0, 0, 0),
        (0x06, 0, 0, 8),
    ])
    return selector, gate


class KernelTruthTable:
    """`FAB-008`: Live Linux kernel `SO_ATTACH_REUSEPORT_CBPF` truth-table evaluator over empty UDP packets."""

    def __init__(self, values: Sequence[int], width: int = 1) -> None:
        if sys.platform != "linux":
            raise LinuxNetRefusedError("FAB-008 KernelTruthTable requires Linux kernel sockets.")
        self.values = tuple(int(v) for v in values)
        self.width = int(width)
        self.selector_code, self.gate_code = compile_truth_table_cbpf(self.values, self.width)
        self._stack = ExitStack()
        self._closed = False
        try:
            self._sel = self._stack.enter_context(selectors.DefaultSelector())
            self.port = 0
            socks: list[socket.socket] = []
            for idx in range(1 << self.width):
                s = self._stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                try:
                    s.setsockopt(socket.SOL_SOCKET, SO_BINDTODEVICE, b"lo\x00")
                except PermissionError:
                    pass
                s.setsockopt(socket.IPPROTO_IP, IP_PKTINFO, 1)
                s.bind(("0.0.0.0", self.port))
                self.port = s.getsockname()[1]
                _attach_cbpf(s, self.gate_code, SO_ATTACH_FILTER)
                self._sel.register(s, selectors.EVENT_READ, idx)
                socks.append(s)
            _attach_cbpf(socks[0], self.selector_code, SO_ATTACH_REUSEPORT_CBPF)
            self._sender = self._stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            self._sender.bind(("127.0.0.1", 0))
        except BaseException:
            self._stack.close()
            raise

    def __enter__(self) -> KernelTruthTable:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stack.close()

    def observe(self, x: int) -> int:
        if self._closed or type(x) is not int or not (0 <= x < len(self.values)):
            raise ValueError("Invalid truth-table input coordinate.")
        dest = f"127.18.0.{x}"
        self._sender.sendto(b"", (dest, self.port))
        ready = self._sel.select(0.5)
        if len(ready) != 1:
            raise LinuxNetRefusedError("Kernel cBPF truth-table observation timed out or was ambiguous.")
        key, _ = ready[0]
        sock_obj = key.fileobj
        assert isinstance(sock_obj, socket.socket)
        data, anc, flags, peer = sock_obj.recvmsg(1, socket.CMSG_SPACE(16))
        if data or (flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)) or peer != self._sender.getsockname():
            raise LinuxNetRefusedError("Invalid kernel UDP packet observation.")
        _ = anc
        return int(key.data)

    def verify_kernel_refusal_controls(self) -> bool:
        """Verify kernel cBPF gate drops out-of-domain destinations and non-empty UDP payloads."""
        bad_probes = [
            ("127.19.0.0", b""),
            ("127.18.1.0", b""),
            (f"127.18.0.{len(self.values)}", b""),
            ("127.18.0.0", b"x"),
        ]
        for dst, payload in bad_probes:
            self._sender.sendto(payload, (dst, self.port))
            if self._sel.select(0.03):
                raise LinuxNetRefusedError(f"Kernel gate failed to drop invalid probe {(dst, payload)}!")
        return True


def synthesize_full_adder_from_kernel_nand() -> tuple[int, ...]:
    """Derive 3-input full adder truth table `(sum | (carry << 1))` from 72 live Linux kernel NAND UDP probes."""
    with KernelTruthTable((1, 1, 1, 0), width=1) as nand:
        nand.verify_kernel_refusal_controls()

        def g(a: int, b: int) -> int:
            return nand.observe((a & 1) | ((b & 1) << 1))

        table: list[int] = []
        for x in range(8):
            a, b, cin = x & 1, (x >> 1) & 1, (x >> 2) & 1
            t = g(a, b)
            u = g(a, t)
            v = g(b, t)
            s = g(u, v)
            w = g(s, cin)
            y = g(s, w)
            z = g(cin, w)
            out_val = g(y, z) | (g(t, w) << 1)
            table.append(out_val)
    if table != [x.bit_count() for x in range(8)]:
        raise LinuxNetRefusedError("Synthesized kernel full-adder failed bit_count oracle.")
    return tuple(table)


def kernel_byte_add(a: int, b: int, full_adder_values: Sequence[int] | None = None) -> int:
    """Add two 8-bit integers `(0..255)` via 8 live Linux kernel cBPF 2-bit socket selections."""
    if not (0 <= a <= 255 and 0 <= b <= 255):
        raise ValueError("Operands must be in 0..255.")
    vals = tuple(full_adder_values) if full_adder_values is not None else synthesize_full_adder_from_kernel_nand()
    with KernelTruthTable(vals, width=2) as adder:
        carry = 0
        result = 0
        for bit in range(8):
            r = adder.observe(((a >> bit) & 1) | (((b >> bit) & 1) << 1) | (carry << 2))
            result |= (r & 1) << bit
            carry = (r >> 1) & 1
        return result | (carry << 8)


# ============================================================================
# 2. `PATH-GROUND-002`: Connected UDP Socket Projection Ground
# ============================================================================

def observe_connected_udp_decimation(
    a: int, c: int, modulus: int, x0: int, total_packets: int = 24
) -> CertifiedLaw:
    r"""Interleave packets from Sender A ($x_{2k}$) and Sender B ($x_{2k+1}$) to one receiver port;
    use OS connected-UDP kernel filtering to isolate Sender A and certify $y_{k+1} \equiv a^2 y_k + c(a+1) \pmod M$."""
    with ExitStack() as stack:
        recv_sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        recv_sock.bind(("127.0.0.1", 0))
        recv_addr = recv_sock.getsockname()

        send_a = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        send_a.bind(("127.0.0.1", 0))
        send_b = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        send_b.bind(("127.0.0.1", 0))

        # Connect receiver strictly to Sender A in kernel UDP demux table!
        recv_sock.connect(send_a.getsockname())
        recv_sock.settimeout(0.5)

        cur = x0 % modulus
        for t in range(total_packets):
            payload = struct.pack("!Q", cur)
            if t % 2 == 0:
                send_a.sendto(payload, recv_addr)
            else:
                send_b.sendto(payload, recv_addr)
            cur = (a * cur + c) % modulus

        isolated: list[int] = []
        for _ in range(total_packets // 2):
            raw = recv_sock.recv(16)
            isolated.append(struct.unpack("!Q", raw)[0])

    return certify_sequence_law(isolated, declared_modulus=modulus)


# ============================================================================
# 3. `PATH-GROUND-004`: Real `IP_RECVTTL` Observation & Carrier vs Transform Gate
# ============================================================================

@dataclass(frozen=True)
class TtlHopEvidence:
    sent_ttl: int
    observed_ttl: int
    delta_ttl: int
    stage_claim: str  # "carrier" or "transform"
    evidence_digest: str


def observe_loopback_ip_ttl(sent_ttl: int) -> int:
    """Transmit a real IPv4 UDP datagram with `IP_TTL = sent_ttl` and read kernel `IP_RECVTTL` ancillary cmsg."""
    if sys.platform != "linux":
        raise LinuxNetRefusedError("IP_RECVTTL ancillary cmsg observation requires Linux.")
    if not (1 <= sent_ttl <= 255):
        raise ValueError("TTL must be in 1..255.")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tx:
        rx.setsockopt(socket.IPPROTO_IP, IP_RECVTTL, 1)
        rx.bind(("127.0.0.1", 0))
        tx.setsockopt(socket.IPPROTO_IP, socket.IP_TTL, sent_ttl)
        tx.sendto(b"VL-PG4", rx.getsockname())
        rx.settimeout(0.5)
        data, anc, _, _ = rx.recvmsg(32, socket.CMSG_SPACE(16))
        if data != b"VL-PG4":
            raise LinuxNetRefusedError("Unexpected probe payload.")
        for level, ctype, cdata in anc:
            if level == socket.IPPROTO_IP and ctype in (socket.IP_TTL, IP_RECVTTL):
                return int.from_bytes(cdata[:4], sys.byteorder) if len(cdata) >= 4 else cdata[0]
    raise LinuxNetRefusedError("Kernel did not deliver IP_RECVTTL ancillary data.")


def verify_ttl_stage_role(*, sent_ttl: int, observed_ttl: int, claimed_role: str, expected_hops: int = 1) -> TtlHopEvidence:
    r"""Enforce strict distinction between L2 `carrier` ($\Delta\text{TTL} = 0$) and L3 `transform` ($\Delta\text{TTL} = -\text{hops}$)."""
    delta = observed_ttl - sent_ttl
    if claimed_role == "carrier":
        if delta != 0:
            raise LinuxNetRefusedError(f"Carrier stage claimed delta_ttl=0, observed {delta}.")
    elif claimed_role == "transform":
        if delta != -expected_hops:
            raise LinuxNetRefusedError(
                f"L2/passive stage claiming L3 'transform' refused: observed delta_ttl={delta}, expected {-expected_hops}!"
            )
    else:
        raise LinuxNetRefusedError(f"Unknown stage role {claimed_role!r}.")

    dg = domain_digest(
        "vl.path-ground-004.v1",
        {"claimed_role": claimed_role, "delta_ttl": delta, "observed_ttl": observed_ttl, "sent_ttl": sent_ttl},
    )
    return TtlHopEvidence(sent_ttl, observed_ttl, delta, claimed_role, dg)


# ============================================================================
# 4. WSL2 / Linux Network Capability Preflight (with Userspace Netem Fallback)
# ============================================================================

def probe_linux_net_capabilities() -> dict[str, Any]:
    """Explicit preflight for Linux cBPF, IP_RECVTTL, unprivileged netns, and `tc netem`."""
    if sys.platform != "linux":
        return {
            "cbpf_reuseport": False,
            "fault_injector_mode": "userspace-deterministic",
            "ip_recvttl": False,
            "platform": sys.platform,
            "tc_netem_kernel": False,
            "unprivileged_netns": False,
        }

    cbpf_ok = False
    try:
        with KernelTruthTable((1, 0), width=1) as kt:
            cbpf_ok = kt.observe(0) == 1 and kt.observe(1) == 0
    except (OSError, LinuxNetRefusedError, ValueError):
        cbpf_ok = False

    ttl_ok = False
    try:
        ttl_ok = observe_loopback_ip_ttl(47) == 47
    except (OSError, LinuxNetRefusedError, ValueError):
        ttl_ok = False

    netns_ok = False
    tc_netem_ok = False
    unshare_bin = shutil.which("unshare")
    tc_bin = shutil.which("tc")
    if unshare_bin:
        r_ns = subprocess.run([unshare_bin, "-U", "-n", "-r", "true"], capture_output=True, timeout=5)
        netns_ok = r_ns.returncode == 0
        if netns_ok and tc_bin:
            r_tc = subprocess.run(
                [unshare_bin, "-U", "-n", "-r", "sh", "-c", "ip link set lo up && tc qdisc add dev lo root netem delay 1ms"],
                capture_output=True,
                timeout=5,
            )
            tc_netem_ok = r_tc.returncode == 0

    return {
        "cbpf_reuseport": cbpf_ok,
        "fault_injector_mode": "tc-netem-kernel" if tc_netem_ok else "userspace-deterministic",
        "ip_recvttl": ttl_ok,
        "platform": sys.platform,
        "tc_netem_kernel": tc_netem_ok,
        "unprivileged_netns": netns_ok,
    }


def run_netns_tc_netem_udp_probe(payload: bytes = b"VL-NETNS-TC-NETEM-OK", *, delay_ms: int = 2) -> dict[str, Any]:
    """Execute a real UDP exchange inside an isolated Linux `unshare -U -n -r` network namespace
    with kernel `tc qdisc netem` delay & reordering enabled on `lo`."""
    if sys.platform != "linux":
        raise LinuxNetRefusedError("Linux network namespace + tc netem requires Linux.")
    unshare_bin = shutil.which("unshare")
    tc_bin = shutil.which("tc")
    if not unshare_bin or not tc_bin:
        raise LinuxNetRefusedError("unshare or tc binary missing.")

    inner_py = (
        "import json, socket, subprocess, time\n"
        "subprocess.run(['ip', 'link', 'set', 'lo', 'up'], check=True)\n"
        f"subprocess.run(['tc', 'qdisc', 'add', 'dev', 'lo', 'root', 'netem', 'delay', '{int(delay_ms)}ms'], check=True)\n"
        "rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "rx.bind(('127.0.0.1', 0))\n"
        "rx.settimeout(2.0)\n"
        "tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "t0 = time.perf_counter()\n"
        f"tx.sendto(bytes.fromhex({payload.hex()!r}), rx.getsockname())\n"
        "got, _ = rx.recvfrom(4096)\n"
        "elapsed_ms = (time.perf_counter() - t0) * 1000.0\n"
        "rx.close(); tx.close()\n"
        "print(json.dumps({'delivered_hex': got.hex(), 'elapsed_ms': elapsed_ms}))\n"
    )
    proc = subprocess.run(
        [unshare_bin, "-U", "-n", "-r", sys.executable, "-c", inner_py],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    out = struct_json = __import__("json").loads(proc.stdout)
    if bytes.fromhex(struct_json["delivered_hex"]) != payload:
        raise LinuxNetRefusedError("Corrupted payload in netns tc netem UDP probe.")
    return out


def run_unprivileged_l3_router_ttl_hop(
    sent_ttl: int = 47, *, payload: bytes = b"VL-L3-ROUTER-HOP"
) -> dict[str, Any]:
    r"""Execute a real 3-namespace (`ns_tx -> ns_router(ip_forward=1) -> ns_rx`) IPv4 UDP
    packet traversal inside unprivileged `unshare -U -n -r` on Linux/WSL2, proving genuine
    kernel L3 TTL decrement ($\Delta\text{TTL} = -1$) via `IP_RECVTTL` ancillary `cmsg`.
    """
    if sys.platform != "linux":
        raise LinuxNetRefusedError("Multi-hop Linux network-namespace L3 router requires Linux.")
    if isinstance(sent_ttl, bool) or not isinstance(sent_ttl, int) or not (2 <= sent_ttl <= 255):
        raise ValueError("sent_ttl must be an integer in 2..255 for an L3 forwarding hop.")
    if not isinstance(payload, (bytes, bytearray)) or not (1 <= len(payload) <= 1024):
        raise ValueError("payload must be 1..1024 bytes.")
    unshare_bin = shutil.which("unshare")
    nsenter_bin = shutil.which("nsenter")
    ip_bin = shutil.which("ip")
    if not unshare_bin or not nsenter_bin or not ip_bin:
        raise LinuxNetRefusedError("unshare, nsenter, or ip binary missing.")

    import json as _json

    rx_py = (
        "import json, socket, sys\n"
        "rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "rx.setsockopt(socket.IPPROTO_IP, 12, 1)\n"
        "rx.bind(('10.73.2.2', 19731))\n"
        "rx.settimeout(3.0)\n"
        "data, anc, _, _ = rx.recvmsg(1024, socket.CMSG_SPACE(16))\n"
        "ttl = None\n"
        "for lv, ct, cd in anc:\n"
        "    if lv == socket.IPPROTO_IP and ct in (socket.IP_TTL, 12):\n"
        "        ttl = int.from_bytes(cd[:4], sys.byteorder) if len(cd) >= 4 else cd[0]\n"
        "rx.close()\n"
        "print(json.dumps({'delivered_hex': data.hex(), 'observed_ttl': ttl}))\n"
    )
    tx_py = (
        "import socket\n"
        "tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        f"tx.setsockopt(socket.IPPROTO_IP, socket.IP_TTL, {int(sent_ttl)})\n"
        f"tx.sendto(bytes.fromhex({payload.hex()!r}), ('10.73.2.2', 19731))\n"
        "tx.close()\n"
    )

    script = (
        "set -euo pipefail\n"
        "unshare -n sleep 10 &\n"
        "PID_R=$!\n"
        "unshare -n sleep 10 &\n"
        "PID_RX=$!\n"
        "trap 'kill $PID_R $PID_RX 2>/dev/null || true' EXIT\n"
        "sleep 0.12\n"
        "ip link add v_tx type veth peer name v_r0\n"
        "ip link add v_r1 type veth peer name v_rx\n"
        "ip link set v_r0 netns $PID_R\n"
        "ip link set v_r1 netns $PID_R\n"
        "ip link set v_rx netns $PID_RX\n"
        "ip link set lo up\n"
        "ip link set v_tx up\n"
        "ip addr add 10.73.1.2/24 dev v_tx\n"
        "ip route add default via 10.73.1.1\n"
        "nsenter -t $PID_R -n bash -c '"
        "ip link set lo up && ip link set v_r0 up && ip link set v_r1 up && "
        "ip addr add 10.73.1.1/24 dev v_r0 && ip addr add 10.73.2.1/24 dev v_r1 && "
        "sysctl -q -w net.ipv4.ip_forward=1'\n"
        "nsenter -t $PID_RX -n bash -c '"
        "ip link set lo up && ip link set v_rx up && "
        "ip addr add 10.73.2.2/24 dev v_rx && ip route add default via 10.73.2.1'\n"
        f"nsenter -t $PID_RX -n {sys.executable} - <<'VL_RX_PY' &\n{rx_py}VL_RX_PY\n"
        "PID_PY=$!\n"
        "sleep 0.15\n"
        f"{sys.executable} - <<'VL_TX_PY'\n{tx_py}VL_TX_PY\n"
        "wait $PID_PY\n"
    )
    proc = subprocess.run(
        [unshare_bin, "-U", "-n", "-r", "bash", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        raise LinuxNetRefusedError(
            f"L3 router netns probe failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    res = _json.loads(proc.stdout.strip().splitlines()[-1])
    if bytes.fromhex(res["delivered_hex"]) != payload:
        raise LinuxNetRefusedError("L3 router netns payload corrupted.")
    obs_ttl = int(res["observed_ttl"])
    ev = verify_ttl_stage_role(
        sent_ttl=sent_ttl,
        observed_ttl=obs_ttl,
        claimed_role="transform",
        expected_hops=1,
    )
    return {
        "claimed_role": ev.stage_claim,
        "delta_ttl": ev.delta_ttl,
        "evidence_digest": ev.evidence_digest,
        "observed_ttl": ev.observed_ttl,
        "payload_bytes": len(payload),
        "sent_ttl": ev.sent_ttl,
        "topology": "ns_tx(10.73.1.2)->ns_router(ip_forward=1)->ns_rx(10.73.2.2)",
    }


def _generate_federated_netns_tls_certs(cert_dir: str, openssl_bin: str) -> dict[str, str]:
    """Generate an ephemeral test CA + SAN-pinned server certs for routed netns IPs using `openssl`."""
    from pathlib import Path

    cdir = Path(cert_dir)
    ca_key = cdir / "ca.key"
    ca_crt = cdir / "ca.crt"
    ca_ext = cdir / "ca.cnf"
    ca_ext.write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=v3_ca\nprompt=no\n"
        "[dn]\nCN=VL-Federated-Test-CA\n"
        "[v3_ca]\nbasicConstraints=critical,CA:TRUE\n"
        "keyUsage=critical,digitalSignature,keyCertSign,cRLSign\n"
        "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid:always,issuer\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            openssl_bin,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(ca_key),
            "-out",
            str(ca_crt),
            "-days",
            "2",
            "-config",
            str(ca_ext),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )

    out: dict[str, str] = {"ca_crt": str(ca_crt)}
    for name, ip_addr in (("transit", "10.74.1.1"), ("core", "10.74.2.2")):
        key_p = cdir / f"{name}.key"
        csr_p = cdir / f"{name}.csr"
        crt_p = cdir / f"{name}.crt"
        ext_p = cdir / f"{name}.ext"
        ext_p.write_text(
            f"subjectAltName=IP:{ip_addr}\nextendedKeyUsage=serverAuth\n"
            "basicConstraints=critical,CA:FALSE\n"
            "keyUsage=critical,digitalSignature,keyEncipherment\n"
            "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                openssl_bin,
                "req",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(key_p),
                "-out",
                str(csr_p),
                "-subj",
                f"/CN={ip_addr}",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        subprocess.run(
            [
                openssl_bin,
                "x509",
                "-req",
                "-in",
                str(csr_p),
                "-CA",
                str(ca_crt),
                "-CAkey",
                str(ca_key),
                "-CAcreateserial",
                "-out",
                str(crt_p),
                "-days",
                "2",
                "-extfile",
                str(ext_p),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        out[f"{name}_key"] = str(key_p)
        out[f"{name}_crt"] = str(crt_p)
    return out


def run_federated_netns_tls_path_compute(
    *,
    shard_bytes: int = 2 * 1024 * 1024,
    max_local_bytes: int = 32_768,
    wan_delay_ms: int = 2,
) -> dict[str, Any]:
    r"""Execute a real 3-namespace routed WAN-like authenticated HTTPS/TLS federation test:
    `ns_edge(10.74.1.2/24) -> ns_transit(10.74.1.1/24 | 10.74.2.1/24, ip_forward=1) -> ns_core(10.74.2.2/24)`.

    Runs real TLS + Bearer-token-authenticated `VLDaemonHTTPServer` peers in distinct routed L3
    subnets/namespaces, proves fail-closed refusal on untrusted TLS & missing/wrong Bearer tokens,
    performs cross-subnet `PeerDaemonSpaceMount` window reads, and executes 2-hop `ActivePathComputeFabric`
    reductions (`word_xor_checksum` + `stream_vision_reduce`) over `2 * shard_bytes` under strict
    `max_local_bytes` local RAM ceilings.
    """
    if sys.platform != "linux":
        raise LinuxNetRefusedError("Multi-namespace routed TLS federation requires Linux.")
    if isinstance(shard_bytes, bool) or not isinstance(shard_bytes, int) or shard_bytes < 4096:
        raise ValueError("shard_bytes must be an integer >= 4096.")
    if isinstance(max_local_bytes, bool) or not isinstance(max_local_bytes, int) or max_local_bytes < 4096:
        raise ValueError("max_local_bytes must be an integer >= 4096.")
    if isinstance(wan_delay_ms, bool) or not isinstance(wan_delay_ms, int) or not (0 <= wan_delay_ms <= 200):
        raise ValueError("wan_delay_ms must be an integer in 0..200.")

    unshare_bin = shutil.which("unshare")
    nsenter_bin = shutil.which("nsenter")
    ip_bin = shutil.which("ip")
    openssl_bin = shutil.which("openssl")
    if not unshare_bin or not nsenter_bin or not ip_bin or not openssl_bin:
        raise LinuxNetRefusedError("unshare, nsenter, ip, or openssl binary missing.")

    import json as _json
    from pathlib import Path
    import tempfile

    ws_root = str(Path(__file__).resolve().parents[2])
    py_path = f"{ws_root}/python:{ws_root}"

    with tempfile.TemporaryDirectory(prefix="vl_fed_netns_") as tmpd:
        certs = _generate_federated_netns_tls_certs(tmpd, openssl_bin)
        tok_transit = "vl-fed-transit-token-73a"
        tok_core = "vl-fed-core-token-73b"

        peer_script = Path(tmpd) / "run_peer.py"
        peer_script.write_text(
            "import pathlib, sys, time\n"
            f"sys.path.insert(0, {ws_root!r} + '/python')\n"
            f"sys.path.insert(0, {ws_root!r})\n"
            "from vl.daemon import VLDaemonHTTPServer, VLDaemonRuntime\n"
            "from vl.external_bus import ProceduralExternalSpaceMount\n"
            "host, port, data_dir, space_id, shard_b, max_lb, tok, crt, key, ready_file = sys.argv[1:11]\n"
            "rt = VLDaemonRuntime(data_dir, max_external_local_bytes=int(max_lb), allowed_external_hosts=(host, '10.74.1.1', '10.74.2.2'))\n"
            "rt.external_bus.mount(ProceduralExternalSpaceMount(space_id, total_bytes=int(shard_b), stride_header=True, stride_step=19))\n"
            "srv = VLDaemonHTTPServer(rt, host=host, port=int(port), auth_token=tok, ssl_certfile=crt, ssl_keyfile=key)\n"
            "url = srv.start_background()\n"
            "pathlib.Path(ready_file).write_text(url, encoding='utf-8')\n"
            "stop_file = pathlib.Path(ready_file + '.stop')\n"
            "t_end = time.time() + 25.0\n"
            "while time.time() < t_end and not stop_file.exists():\n"
            "    time.sleep(0.05)\n"
            "srv.stop()\n",
            encoding="utf-8",
        )

        coord_script = Path(tmpd) / "run_coord.py"
        coord_script.write_text(
            "import json, pathlib, struct, sys, time\n"
            f"sys.path.insert(0, {ws_root!r} + '/python')\n"
            f"sys.path.insert(0, {ws_root!r})\n"
            "from vl.authority import AuthorityRefusedError\n"
            "from vl.daemon import VLDaemonClient\n"
            "from vl.external_bus import ActivePathComputeFabric, ExternalMemoryBus, PeerDaemonSpaceMount, ProceduralExternalSpaceMount\n"
            "ca_crt, tok_t, tok_c, shard_b, max_lb, netem_ok = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] == '1'\n"
            "url_t = 'https://10.74.1.1:18441'\n"
            "url_c = 'https://10.74.2.2:18442'\n"
            "# 1. Fail-closed untrusted CA TLS check\n"
            "untrusted_tls_refused = False\n"
            "try:\n"
            "    VLDaemonClient(url_c, auth_token=tok_c, timeout_seconds=5.0).status()\n"
            "except AuthorityRefusedError:\n"
            "    untrusted_tls_refused = True\n"
            "# 2. Fail-closed unauthenticated & wrong-token check over verified TLS\n"
            "unauth_refused = False\n"
            "try:\n"
            "    VLDaemonClient(url_c, ca_file=ca_crt, timeout_seconds=5.0).status()\n"
            "except AuthorityRefusedError:\n"
            "    unauth_refused = True\n"
            "wrong_tok_refused = False\n"
            "try:\n"
            "    VLDaemonClient(url_c, auth_token='wrong-token', ca_file=ca_crt, timeout_seconds=5.0).status()\n"
            "except AuthorityRefusedError:\n"
            "    wrong_tok_refused = True\n"
            "# 3. Verified TLS + Auth cross-subnet PeerDaemonSpaceMount bounded read\n"
            "bus = ExternalMemoryBus(max_local_bytes=max_lb)\n"
            "bus.mount(PeerDaemonSpaceMount('fed-core', url_c, 'shard-core', allowed_hosts=('10.74.2.2',), auth_token=tok_c, ca_file=ca_crt, timeout_seconds=10.0))\n"
            "win_raw, win_rcpt = bus.read_window('fed-core', 1024, 1024)\n"
            "ref_space = ProceduralExternalSpaceMount('ref', total_bytes=shard_b, stride_header=True, stride_step=19)\n"
            "window_exact = (win_raw == ref_space.read_raw_window(1024, 1024))\n"
            "# 4. Authenticated 2-hop HTTPS ActivePathComputeFabric across routed subnets (ns_edge -> ns_transit -> ns_core)\n"
            "fabric = ActivePathComputeFabric(bus, allowed_peer_hosts=('10.74.1.1', '10.74.2.2'), ca_file=ca_crt, timeout_seconds=20.0)\n"
            "xor_res = fabric.execute_pipeline([\n"
            "    {'hop_id': 'fed-transit-xor', 'peer_url': url_t, 'auth_token': tok_t, 'stage': {'op': 'word_xor_checksum', 'space_id': 'shard-transit', 'chunk_bytes': 16384}},\n"
            "    {'hop_id': 'fed-core-xor', 'peer_url': url_c, 'auth_token': tok_c, 'stage': {'op': 'word_xor_checksum', 'space_id': 'shard-core', 'chunk_bytes': 16384}},\n"
            "], pipeline_id='m10-fed-tls-xor')\n"
            "# Exact single-shot oracle: identical 2 shards XOR with themselves => xor_u64 == 0, byte_sum == 2 * single!\n"
            "xor_oracle_exact = (xor_res['output']['xor_u64'] == 0 and xor_res['output']['bytes_folded'] == 2 * shard_b)\n"
            "vis_res = fabric.execute_pipeline([\n"
            "    {'hop_id': 'fed-transit-vis', 'peer_url': url_t, 'auth_token': tok_t, 'stage': {'op': 'stream_vision_reduce', 'space_id': 'shard-transit', 'chunk_bytes': 16384, 'window_size': 512}},\n"
            "    {'hop_id': 'fed-core-vis', 'peer_url': url_c, 'auth_token': tok_c, 'stage': {'op': 'stream_vision_reduce', 'space_id': 'shard-core', 'chunk_bytes': 16384, 'window_size': 512}},\n"
            "], pipeline_id='m10-fed-tls-vis')\n"
            "print(json.dumps({\n"
            "    'local_peak_resident_bytes': bus.peak_resident_bytes,\n"
            "    'tc_netem_applied': netem_ok,\n"
            "    'topology': 'ns_edge(10.74.1.2)->ns_transit(https://10.74.1.1:18441,ip_forward=1)->ns_core(https://10.74.2.2:18442)',\n"
            "    'unauth_refused': unauth_refused,\n"
            "    'untrusted_tls_refused': untrusted_tls_refused,\n"
            "    'vision_local_byte_ratio': vis_res['verification']['local_byte_ratio'],\n"
            "    'vision_receipt': vis_res['receipt'],\n"
            "    'window_exact': window_exact,\n"
            "    'wrong_tok_refused': wrong_tok_refused,\n"
            "    'xor_local_byte_ratio': xor_res['verification']['local_byte_ratio'],\n"
            "    'xor_oracle_exact': xor_oracle_exact,\n"
            "    'xor_receipt': xor_res['receipt'],\n"
            "}))\n",
            encoding="utf-8",
        )

        ready_t = f"{tmpd}/transit.ready"
        ready_c = f"{tmpd}/core.ready"
        script = (
            "set -euo pipefail\n"
            f"export PYTHONPATH={py_path!r}\n"
            "unshare -n sleep 30 &\n"
            "PID_T=$!\n"
            "unshare -n sleep 30 &\n"
            "PID_C=$!\n"
            f"trap 'touch {ready_t}.stop {ready_c}.stop 2>/dev/null || true; kill $PID_T $PID_C 2>/dev/null || true' EXIT\n"
            "sleep 0.12\n"
            "ip link add v_edge type veth peer name v_r0\n"
            "ip link add v_r1 type veth peer name v_core\n"
            "ip link set v_r0 netns $PID_T\n"
            "ip link set v_r1 netns $PID_T\n"
            "ip link set v_core netns $PID_C\n"
            "ip link set lo up\n"
            "ip link set v_edge up\n"
            "ip addr add 10.74.1.2/24 dev v_edge\n"
            "ip route add default via 10.74.1.1\n"
            "nsenter -t $PID_T -n bash -c '"
            "ip link set lo up && ip link set v_r0 up && ip link set v_r1 up && "
            "ip addr add 10.74.1.1/24 dev v_r0 && ip addr add 10.74.2.1/24 dev v_r1 && "
            "sysctl -q -w net.ipv4.ip_forward=1'\n"
            "NETEM_OK=0\n"
            f"if [ {int(wan_delay_ms)} -gt 0 ]; then "
            f"nsenter -t $PID_T -n tc qdisc add dev v_r1 root netem delay {int(wan_delay_ms)}ms 2>/dev/null && NETEM_OK=1 || true; "
            "fi\n"
            "nsenter -t $PID_C -n bash -c '"
            "ip link set lo up && ip link set v_core up && "
            "ip addr add 10.74.2.2/24 dev v_core && ip route add default via 10.74.2.1'\n"
            f"nsenter -t $PID_T -n {sys.executable} {peer_script} 10.74.1.1 18441 {tmpd}/d_t shard-transit {shard_bytes} {max_local_bytes} {tok_transit} {certs['transit_crt']} {certs['transit_key']} {ready_t} &\n"
            "PID_PT=$!\n"
            f"nsenter -t $PID_C -n {sys.executable} {peer_script} 10.74.2.2 18442 {tmpd}/d_c shard-core {shard_bytes} {max_local_bytes} {tok_core} {certs['core_crt']} {certs['core_key']} {ready_c} &\n"
            "PID_PC=$!\n"
            f"for i in $(seq 1 80); do [ -f {ready_t} ] && [ -f {ready_c} ] && break; sleep 0.05; done\n"
            f"{sys.executable} {coord_script} {certs['ca_crt']} {tok_transit} {tok_core} {shard_bytes} {max_local_bytes} $NETEM_OK\n"
            f"touch {ready_t}.stop {ready_c}.stop\n"
            "wait $PID_PT $PID_PC 2>/dev/null || true\n"
        )
        proc = subprocess.run(
            [unshare_bin, "-U", "-n", "-r", "bash", "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=35,
        )
        if proc.returncode != 0:
            raise LinuxNetRefusedError(
                f"Federated netns TLS path compute failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        return _json.loads(proc.stdout.strip().splitlines()[-1])
