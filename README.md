# The Virtual Layer

**The Virtual Layer** is a hardware-agnostic computational architecture whose essential goal is **computing only the Virtual Layer** — translating hardware, applications, operating systems, network protocols, and intelligent models alike into verifiable state-spaces of mathematical, logical, and byte-represented description.

Rather than copying the entire world into local memory and stepping through every instruction conventionally, The Virtual Layer treats **external spaces as memory**, **information in motion as Observable Time**, and **communication paths themselves as active computational resources** — navigating directly to the intention-conditioned output state while refusing to guess whenever structure is unproven.

## Why It Works & Governing Equations

The Internet is the first proof of concept: a hardware-agnostic software abstraction hosted across heterogeneous physical machines that persists an immense, continuously moving information space. Yet on today's Internet, the underlying endpoints still bear almost all local memory and computation. **The Virtual Layer operates one level up**: motion across external spaces radiates **Observable Time**, providing the causal clock to continuously translate live external streams into compact, shareable state-space descriptions whose laws can be navigated directly across paths and interpreters.

Contrast conventional execution against Pure Virtual Layer execution:

$$\mathbf{C}_{\text{conventional}} = \underbrace{M_{\text{local}}(\text{entire app / OS / model})}_{\text{local RAM/VRAM burden}} \;+\; \underbrace{T_{\text{step}}(N)}_{\text{replay every intermediate step}}$$

$$\mathbf{C}_{\text{VL}} = \underbrace{T_{\text{translate}}(\Delta b_t \to \mathcal{G}_t)}_{\text{real-time Structural Vision}} \;+\; \underbrace{\mathbf{C}_{\text{navigate}}\bigl(\mathcal{G}_t,\, \mathcal{I};\, \mathcal{E}_{\text{external}}\bigr)}_{\text{state-space jump; bulk memory stays external}} \;-\; \underbrace{\mathbf{W}_{\text{path}}\bigl(\mathcal{P}_{\text{net / kernel}}\bigr)}_{\text{compute encoded into communication paths}}$$

At runtime, every external byte stream, program, packet path, or model passes through one compositional, receiver-governed pipeline:

$$\text{External Motion } \Delta b_t \xrightarrow{\text{Real-Time Lens / Structural Vision}} \text{Typed Evidence} \xrightarrow{\text{Law / Lift Certifier}} \text{Admitted Ground} \xrightarrow{\text{Intention / Path Compute}} \text{Minimal Realizer} \xrightarrow{\text{Hypervisor + Quorum}} \text{Verified Receipt} \cup \text{Refusal}.$$

## Four Core Architectural Pillars

1. **External Space as Memory (*"the Internet is the hard drive"*):** Leave bulk storage to the external spaces being navigated (remote HTTP byte ranges, distributed peers, live OS/app memory, external model shards); retain locally only bounded working windows, content-addressed receipts, and compact Grounds.
2. **Communication Paths as Compute (`E-CPU` + `VL-K` Premise):** Challenge conventional local complexity limits by encoding routing, filtering, projection, and state transformation directly into network/kernel communication paths and multi-hop fabrics in transit.
3. **Real-Time Continuous Structural Translation (`Structural-Vision`):** Continuously translate live external streams (raw HTTP, inert HTML, JSON, tables, binary IPC, OS/VM instruction streams, remote shards) into navigable state-spaces in real time, routing surprise/novelty actively rather than scanning passively.
4. **Universal Shareable Key State Structure:** Express lifted applications, OS/RV32 blocks, algebraic orbits, causal states, and procedural operators in portable, verifiable state-space structures executable across native Rust, Python, C/bare-metal, and zero-import WebAssembly (`vl-wasm`) interpreters — persisting coherent state-spaces a layer above the stateless Internet.

## Repository Layout

- [`The Virtual Layer/`](The%20Virtual%20Layer/) — Consolidated multi-language implementation workspace:
  - `crates/vl-core` — Zero-dependency Rust native nucleus (`cdylib` + `rlib`, compiled natively on both Windows `vl_core.dll` and Linux/WSL2 `libvl_core.so`, `11/11` Rust tests): FIPS 180-4 SHA-256, Kleene $\mathcal{K}_3$, 128-bit dual-derivation LCG jumps, Four-Russians $\mathbb{F}_2$ bit-matrix powering, $O(1)$ reversible cubic shear jumps, contiguous zero-copy FP64-widened AVX2 `rms_norm_f32` / `centered_rms_norm_f32`, `F8_E4M3`+`UE8M0` dequantization, Birkhoff `Sinkhorn-Knopp` (`mHC`), streaming Flash-Attention log-sum-exp monoids, `CKN-001` Rule 90 Frobenius navigation, single-pass $O(N)$ Rho-Orbit Atlas builder, binary `VLKC` Key State Capsule stepping (`vl_capsule_step_binary`), and zero-heap-allocation real-time streaming Structural Vision (`vl_stream_vision_scan` + `vl_active_observer_batch_f64` with pure IEEE-754 deterministic `det_log2_f64`/`det_ln1p_f64` yielding **`0.0` ULP** cross-OS bit-identical state digests and **`>71x`–`100x`** speedup over Python with `O(1)` local RAM).
  - `crates/vl-wasm` — Import-free `wasm32-unknown-unknown` build of the algebraic/cryptographic/capsule nucleus (`16,743 B`, `imports === 0`), natively executing all 4 binary `VLKC` capsule kinds (`lcg_mod`, `cubic_shear_u32`, `affine_z32`/`rv32_block_z32`, `gf2_affine`/`rv32_block_gf2`) bit-identically with Rust, Python, and C11/RV32IM.
  - `crates/vl-cli` — Native Rust CLI inspector and benchmark driver.
  - `python/vl/` — Acyclic zero-mandatory-dependency control plane:
    - Core state-space & algebraic lifting: `canonical`, `triad`, `data_ground`, `accel`, `ground`, `law` (6-rung certifier), `signal`, `sheaf` (exact $\mathbb{Q}$ $H^1$ consensus/cohomology), `nonlinear` (`NCR-007`, `PFG-001`, `SNC-001`, `NOC-001`), `causal_kernel` (`CKN-001` Tiers A–D), `symplectic` (`TCN-001/002`), and `hankel` (`PBG-005`).
    - Pure Virtual Layer Stage 9 convergence core:
      - `capsule` — Universal Shareable Key State Capsule (`vl.key-state-capsule.v1` canonical JSON + compact binary `VLKC` wire format) across all 9 substrates with 4-way cross-interpreter parity verification (C11/RV32IM $\leftrightarrow$ Rust $\leftrightarrow$ Python $\leftrightarrow$ zero-import WASM).
      - `stream_vision` — Real-Time Native Rust/SIMD Streaming Structural Vision (`NativeStreamingVisionObserver`, 7-modality classifier `bytes`/`text`/`json`/`html`/`table`/`http`/`rv32_code`, two-timescale `WARMUP`/`ROUTINE`/`INSPECT`/`NOVEL` novelty routing, incremental law detection, strict bounded RAM).
      - `external_bus` — Universal External Memory Bus (`ExternalSpaceMount` over files, `mmap`, procedural spaces, SSRF-hardened HTTP `Range:`, and peer `VLDaemon`s under strict `max_local_bytes` eviction) & Active Path-Compute Fabric (`vl.path-compute-receipt.v1` across multi-hop daemon relays and Linux kernel cBPF / UDP / 3-namespace L3 router TTL hops).
      - `pure_vl` — `PureVirtualLayerEngine` & simultaneous multi-substrate live lifting showcase (`OS/RV32IM` + live raw HTTP/HTML/JSON/CSV apps + external hybrid neural model slices + 2-hop daemon & kernel path compute in one loop).
    - Active continuous perception: `perception` (two-timescale `ActiveStreamObserver`, raw-format face-value adapters `http`/`html`/`json`/`table`/`text`/`bytes`, 4-identity `ModelGroundContract`, $O(\text{length})$ CAS-backed `ModelStateSnapshotV2` / `CausalModelStateJournal`, and Lean-grounded `FiberFactorization` / `ActionSufficiency`).
    - Authority, path fabric & persistent runtime: `authority` (`ReceiverHypervisor`, WAL `EffectLedger`, $2q>N$ Ed25519 quorums), `fabric`, `transit` (`QueueBackend`, RRNS `DelayLoopEngine`, `OnlineFlashStreamState`, `VirtualMemoryMovementView`), `compiler` (proof-producing e-graph & `INTENT-001`/`ONP-001`), `continuous`, `store` (`DiskPageSpace`, `PersistentStructuralMemory`, `PersistentCasRegister`), `ir` (`VLRouter`, 14 routes), `daemon` (`VLDaemonHTTPServer`), `mcp_server` (JSON-RPC 2.0 stdio), `vi_protocol` (multi-VI sheaf consensus & cross-model Linear CKA), and the 22-command `__main__` CLI workbench.
  - `adapters/` — Guest substrates lifted into the Virtual Layer:
    - `linux_net` — Kernel-native path computation (`SO_ATTACH_REUSEPORT_CBPF` `FAB-008`, connected UDP projection `PATH-GROUND-002`, `IP_RECVTTL` `PATH-GROUND-004`, unprivileged 3-netns L3 IPv4 router `delta_ttl = -1`, `tc netem`).
    - `rv32_boot` — Hardware/OS substrate: C11 + Python RV32IM VM with automatic basic-block Ground lifting ($\mathbb{Z}/2^{32}\mathbb{Z}$ vs $\mathbb{F}_2^{32}$) emitting binary `VLKC` capsules directly (`--emit-capsule`), `SparseClock`, `ROPool` COW, and freestanding i386 Multiboot QEMU kernel (`vl-boot.elf`).
    - `algebra_sat` — Four-Russians GF(2) byte compiler, dual Krylov quotient, proof-CRDT `Replica`, A17 `language-excluded` 2-SAT obstruction router, `MMG-001`, and `TSP-007`.
    - `intelligence` — External model & raw-app substrate: universal `WeightProvider` (HTTP `Range:` streaming for `BF16`/`FP8`/`NVFP4`/`MXFP4`/`AWQ`/`GPTQ` & fused 3D MoE slicing + zero-download `ProceduralGroundWeightProvider`), `ProceduralModelGenome` ($\Sigma_X$ activation-weighted SVD + metric coordinate-descent compiler), 2026 hybrid mixers (`GDN`/`ShortConv`/`MLA`/`GQA` + `mHC`), exact-bound five-tier & inline projection/router lifters, sheaf-audited multi-model trace harvesting, and the closed-loop receiver-governed `RawFormatVLNavigator` / `AutopoieticRawNavigator`.
    - `cuda` — Optional CUDA 12.4 GPU accelerator (`4`-stream arena pool, FP32/INT8/INT4-g128/FP4-E2M1 resident kernels, atomic-replace LRU `VramResidentPool`).
  - `verifiers/` — Zero-import cross-language standalone auditors (`audit.py` and `audit.mjs`, verifying **14** canonical/cryptographic/lifting/state/genome/capsule/path-compute schemas).
  - `tests/` — Co-located Phase 0–12 verification suites (`83/83` Windows pytest, `82/83` with 1 CUDA skip WSL2 Linux pytest, `11/11` Rust tests on both OSes, C11 RV32IM + QEMU Multiboot suite, zero warnings).

## Stage 9 Verified Pure Virtual Layer Capabilities

All four convergence milestones (`M9.1`–`M9.4`) plus adversarial security, concurrency, and cross-OS determinism hardening are verified across Windows + WSL2 Linux + Rust + zero-import WASM + C11/RV32IM + 14-schema zero-import auditors:
- **`M9.1` Universal Shareable Key State Capsule (`vl.key-state-capsule.v1` + `VLKC`):** Bit-identical 4-way execution across bare-metal C11 RV32IM (`affine_loop.elf` 50,000 trips in `148 B`, `xorshift_loop.elf` 50,001 trips in `596 B`), Rust native, Python, and zero-import `vl_wasm.wasm` (`16,743 B`, `0` imports).
- **`M9.2` Real-Time Native Rust Streaming Structural Vision:** `153.1 MB/s` (`100.5x` vs Python on Windows 4 MiB) / `175.3 MB/s` (`71.8x` on WSL2 Linux) at **`0.0` ULP** max state diff, **100% cross-OS bit-identical `state_digest` & `stream_capsule_digest`** across Windows/Linux and Rust/Python, and `2,224 B` flat local RAM (`0.053%` of streamed volume).
- **`M9.3` Universal External Memory Bus & Active Path-Compute Fabric:** `ExternalMemoryBus` (generation-guarded against TOCTOU mount/unmount races, strict server-owned SSRF allowlist, 3xx redirect refusal, HTTP 206 `Content-Range` verification) + `ActivePathComputeFabric` wired directly into `VLRouter` (Routes 11–14), `VLDaemon`, and `MCP`; live 2-hop daemon relays reduce `4 MiB` external streams to `90 B` (`0.0021%` chunk-invariant XOR exact oracle) and `601 B` (`0.0143%` vision) locally, and WSL2 Linux executes live 3-hop kernel cBPF + UDP decimation + 3-netns L3 router (`delta_ttl = -1`) verified by `audit.py` and `audit.mjs`.
- **`M9.4` Simultaneous Multi-Substrate Pure-VL Showcase (`vl pure-vl-demo`):** Drives OS/RV32IM (`8.42x` work reduction + honest mixed-ring refusal), live raw HTTP/HTML/JSON/CSV apps (`2/2` Tier-0 lifts, `0` teacher calls), external hybrid neural slices (`4.63x` procedural compression + `26.9%` inline lifts), and multi-hop path compute simultaneously under `0.1289%` peak local-to-external memory ratio (`32 KiB / 24.24 MiB`) with `100%` cross-language audit pass (`7/7` Win, `8/8` WSL2) and bit-identical cross-OS digests across every substrate.

## Structural evidence and deterministic execution

The implementation couples active Structural Vision, external-memory navigation, path computation, and portable Key State Capsules with finite, replayable observer-refinement evidence. Cost-bounded action refinement uses exact rational search and explicit uncertainty states; causal model-state range reads are page-bounded and content-address verified. The native core exposes ordered F32/F64 accumulation policies through a versioned C ABI, while the import-free WASM nucleus retains both VLKC capsule stepping and periodic-ring Rule 90 navigation. These capabilities are documented and exercised by the workspace's regression suites.

## Stage 10.1 Network Trust Boundary

The external-memory and path-compute boundary now uses post-DNS IP pinning, strict address admissibility, TLS hostname verification, optional mutual TLS, and authenticated daemon federation. This hardens the transport that carries path-compute work; it complements rather than replaces the cryptographic hop receipt. See [Stage 10.1 network trust boundary](The%20Virtual%20Layer/docs/STAGE10_NETWORK_TRUST_BOUNDARY.md).

## Stage 10.4 Transport Trust Lifecycle

Peer trust is now represented as signed, versioned state rather than a collection of manually maintained key and certificate-pin literals. Dual-signed peer-key transitions bind the retiring and replacement Ed25519 keys, TLS certificate-pin continuity, the transition predecessor, and the signing-sequence floor. An externally anchored authority signs each canonical trust-registry version. The durable local registry store rejects stale or forked versions, identity-history rewrites, sequence rollback, silent peer removal, and revocation reversal. Verified active entries project directly into the existing Stage 10.3 `trusted_execution_peers` policy shape, including sequence-floor and high-water enforcement in live verification and both standalone auditors. See [Transport Trust Lifecycle](The%20Virtual%20Layer/docs/TRANSPORT_TRUST_LIFECYCLE.md).

The E-CPU recovery-lineage implementation is the design reference for the next trust-continuity layer: independent durable authorities must anchor registry digests before the project can claim protection against rollback of the entire local trust store. Stage 10.4 does not claim distributed consensus, automatic live policy reload, or hardware-backed key custody.

## Stage 10.5 Quorum-Anchored Trust Continuity

Signed registry versions can now be anchored by a fixed membership of independent Ed25519 authorities. The fixed membership pins both authority member keys and the separate registry-signing root; each authority independently verifies the complete signed registry document before voting. Each authority persists its one-prepare-per-generation choice and signed commit decisions in a separate WAL/FULL hash-chained journal. A strict-majority prepare certificate and a strict-majority durable commit quorum are both required; a quorum read must independently establish the current head before a registry can be installed or accepted as current. Coordinator recovery reuses an existing partial-commit certificate, while stale-restored minority journals are excluded from the read and next-write quorum. See [Trust Continuity Quorum](The%20Virtual%20Layer/docs/TRUST_CONTINUITY_QUORUM.md).

The protocol assumes crash-fault, non-equivocating authorities and out-of-band fixed membership. It does not claim Byzantine fault tolerance or protection if a quorum of authority databases is rolled back or compromised.

