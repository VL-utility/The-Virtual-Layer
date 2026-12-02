# The Virtual Layer

**The Virtual Layer** (`v0.1.0`) is a unified, hardware-agnostic computational substrate built around one essential goal: **computing only the Virtual Layer** — lifting applications, operating systems, network protocols, raw byte streams, algebraic systems, and hosted neural models alike into verifiable, receiver-governed state-space navigation.

## Core Thesis & Governing Equations

The Internet already proved that a hardware-agnostic software layer can persist across heterogeneous physical machines, yet underlying endpoints still carry almost all memory and computation. **The Virtual Layer operates one level up**: external information in motion radiates **Observable Time**, providing the causal clock to continuously translate live external spaces into compact, shareable state-space descriptions — letting **external spaces carry the burden of memory** and turning **communication paths themselves into active computational resources**.

$$\mathbf{C}_{\text{conventional}} = \underbrace{M_{\text{local}}(\text{entire app / OS / model})}_{\text{local memory burden}} \;+\; \underbrace{T_{\text{step}}(N)}_{\text{replay every intermediate step}}$$

$$\mathbf{C}_{\text{VL}} = \underbrace{T_{\text{translate}}(\Delta b_t \to \mathcal{G}_t)}_{\text{real-time Structural Vision}} \;+\; \underbrace{\mathbf{C}_{\text{navigate}}\bigl(\mathcal{G}_t,\, \mathcal{I};\, \mathcal{E}_{\text{external}}\bigr)}_{\text{state-space jump; bulk memory stays external}} \;-\; \underbrace{\mathbf{W}_{\text{path}}\bigl(\mathcal{P}_{\text{net / kernel}}\bigr)}_{\text{compute encoded into communication paths}}$$

Every external byte stream, program, packet path, or model passes through one compositional, receiver-governed pipeline:

$$\text{External Motion } \Delta b_t \xrightarrow{\text{Real-Time Lens / Structural Vision}} \text{Typed Evidence} \xrightarrow{\text{Law / Non-Linear Certifier}} \text{Admitted Ground} \xrightarrow{\text{Intention / Path Compute}} \text{Minimal Realizer} \xrightarrow{\text{Hypervisor + } 2q>N \text{ Quorum}} \text{Verified Receipt} \cup \text{Refusal}.$$

### Core Architectural Pillars & Verified Stage 9 Status

| Pillar | Built & Verified in This Workspace (Stages 1–9) | Verified Measurements |
|---|---|---|
| **1. External Space as Memory** | `ExternalMemoryBus` (`vl.external_bus`) with 5 `ExternalSpaceMount` backends (file ranges, `mmap`, procedural spaces, SSRF-hardened HTTP `Range:`, peer `VLDaemon`s) under strict `max_local_bytes` eviction, plus Safetensors `Range:` paging & $O(\text{length})$ CAS reads. | `32 KiB` peak local RAM over `24.24 MiB` total external space (**`0.1289%`** ratio; bus `4.1 KiB / 20.24 MiB = 0.0195%`); `0` evictions on hot window. |
| **2. Paths as Compute (`E-CPU` + `VL-K`)** | `ActivePathComputeFabric` wired directly into `VLRouter` (Routes 11–14), `VLDaemon` (`/v1/ext/*`, `/v1/path/execute`), and `MCP` (`vl_path_compute`): multi-hop daemon relays + Linux `SO_ATTACH_REUSEPORT_CBPF` (`FAB-008`), connected UDP projection (`PATH-GROUND-002`), and unprivileged 3-netns L3 IPv4 router (`IP_RECVTTL` `delta_ttl = -1`). | 2-hop daemon relays reduce `4 MiB` external stream to **`90 B`** (`0.0021%`, XOR exact oracle) and **`601 B`** (`0.0143%`, vision); live 3-hop WSL2 Linux kernel path audited by both `audit.py` & `audit.mjs`. |
| **3. Real-Time Continuous Translation (`Structural-Vision`)** | Zero-heap-allocation native Rust `vl_stream_vision_scan` + `vl_active_observer_batch_f64` (`crates/vl-core`) + `NativeStreamingVisionObserver` (`vl.stream_vision`) classifying 7 modalities (`bytes`/`text`/`json`/`html`/`table`/`http`/`rv32_code`) with two-timescale `WARMUP`/`ROUTINE`/`INSPECT`/`NOVEL` routing and online law detection, paired with `vl.perception` adapters. | **`153.1 MB/s`** (`100.5x` vs Python, Win 4 MiB) / **`175.3 MB/s`** (`71.8x`, WSL2) / **`247.2 MB/s`** (128 MiB cap); **`0.0` ULP** cross-OS bit-identical `state_digest`; flat **`1,200`–`2,224 B`** local RAM (`0.0009%`–`0.053%`). |
| **4. Shareable Key State Across All Substrates** | `vl.key-state-capsule.v1` canonical JSON + compact binary `VLKC` (`vl.capsule`, `vl-core`, `vl-wasm`, C11 `rv32_vm.c --emit-capsule`) unifying algebraic laws, RV32IM blocks ($\mathbb{Z}/2^{32}\mathbb{Z}$ / $\mathbb{F}_2^{32}$), stream observations, external anchors, and procedural model operators across Rust, Python, C11, and zero-import `vl_wasm.wasm` (`16,743 B`, `0` imports). | **4-way bit-identical** handoff from bare-metal C11 RV32IM (`affine_loop.elf` 50,000 trips in `148 B`, `xorshift_loop.elf` 50,001 trips in `596 B`) to Linux Rust, Python, and zero-import Node/WASM; `100%` 14-schema cross-language audit pass. |

### Non-Negotiable Invariants

- **Fitted $\neq$ Certified**: Unwrapped prefixes (`FITTED`/`HYPOTHESIS`) are refused by `StructuralMemory` and `ReceiverHypervisor`.
- **Explicit Coordinate Frames**: Every `SemanticAddress` carries `(origin, stride, domain_id)` enforcing $k = (\tau - \tau_0)/s$ (`(tau - origin) % stride == 0`).
- **Zero-Copy Contiguous Native ABI**: `vl-core` accepts contiguous buffer pointers (`ndarray.ctypes.data` / `memoryview`), eliminating `ctypes` list-marshalling overhead.
- **Zero-Import Cross-Language Audit**: `verifiers/audit.py` (Python stdlib) and `verifiers/audit.mjs` (Node built-ins) verify **14 schemas** — canonical metadata, Ed25519 quorums, continuity chains, e-graph rewrite proofs, sheaf cocycles, `SNC-001` rational ReLU capsules, `NCR-007` Koopman bundles, `PFG-001` observable polynomial flows, `TCN-002` `vl.symplectic-ray.v1` receipts, `vl.precision-enclosure.v1` certificates, `vl.vi-consensus.v1` multi-VI sheaf consensus bundles, `vl.lift-receipt.v1` lifting receipts, `vl.model-state-snapshot.v2` CAS causal state snapshots, `vl.procedural-model-genome.v1` procedural model genomes, `vl.key-state-capsule.v1` universal key state capsules, and `vl.path-compute-receipt.v1` active path-compute receipts — with **zero imports** from `vl`.

## Workspace Architecture

- `crates/vl-core/` — Zero-dependency Rust native nucleus (`cdylib` + `rlib`, native on both Windows `vl_core.dll` and Linux/WSL2 `libvl_core.so`, `11/11` Rust tests): FIPS 180-4 SHA-256, Kleene $\mathcal{K}_3$, 128-bit dual-derivation LCG jumps, $O(1)$ reversible cubic shear jumps, AVX2 Four-Russians $\mathbb{F}_2$ bit-matrix powering + symmetric native byte-program executor, FP64-widened AVX2 `vl_rms_norm_f32` & `vl_centered_rms_norm_f32`, OCP `F8_E4M3`+`UE8M0` dequantization, Birkhoff `Sinkhorn-Knopp` (`mHC`), atomic online Flash-Stream merges, `CKN-001` Rule 90 Frobenius navigation, single-pass $O(N)$ Rho-Orbit Atlas construction, Section 11 binary `VLKC` Key State Capsule stepping (`vl_capsule_step_binary`), and Section 12 zero-heap-allocation streaming Structural Vision (`vl_stream_vision_scan` + `vl_active_observer_batch_f64` with pure IEEE-754 deterministic `det_log2_f64`/`det_ln1p_f64`).
- `crates/vl-wasm/` — Import-free `wasm32-unknown-unknown` build (`16,743 B`, `WebAssembly.Module.imports(mod).length === 0`), supporting all 4 binary `VLKC` capsule kinds (`lcg_mod`, `cubic_shear_u32`, `affine_z32`/`rv32_block_z32`, `gf2_affine`/`rv32_block_gf2`) with strict Observable Time stride enforcement.
- `crates/vl-cli/` — Native Rust selftest and symmetric GF(2) crossover benchmark CLI.
- `python/vl/` — Acyclic zero-mandatory-dependency control plane:
  - `canonical.py`, `triad.py`, `data_ground.py`, `accel.py`
  - `ground.py`, `law.py` (6-rung certifier including Rung-5 `kreg` + `find_coordinate_gf2`), `signal.py`, `sheaf.py`
  - `nonlinear.py` (`NCR-007`, `PFG-001`, `GEOMETRY-FIRST-002`, Word32 cubic shear & Toffoli/Fredkin, `NOC-001`, `SNC-001`)
  - `causal_kernel.py` (`CKN-001` Tiers A–D: sparse Frobenius Rule 90 $10^{18}$-step jumps, zero-algebra $O(N)$ Rho-Orbit Atlas with inverse & `"never"` proofs, Tier C Putnam Guard ANF growth, Tier D Late-Binding Causal Stream Monoid)
  - `symplectic.py` (`TCN-002` exact $\mathrm{SL}(2,\mathbb{F}_p)$ Weil/metaplectic quadratic Fourier transfer + BSGS inverse + `TCN-001` Theta-Cayley partial-observation discovery with permutation-null refusal)
  - `hankel.py` (`PBG-005` exact-rational Hankel predictive law from black-box trace probes + infinite-horizon commutation audit)
  - `perception.py` — Active Structural-Vision perception core: zero-dependency raw-format face-value adapters (`http`, `html` inert DOM, strict `json`, `table`, `text`, `bytes`, `auto`), deterministic `FeatureHasher` / `LatentField` / `AttentionPolicy`, two-timescale `ActiveStreamObserver` (`WARMUP`/`ROUTINE`/`INSPECT`/`NOVEL`), 4-identity `ModelGroundContract`, $O(\text{length})$ CAS-backed `ModelStateSnapshotV2` & durable LF-framed `CausalModelStateJournal`, and Lean-grounded `check_fiber_factorization` / `check_action_sufficiency`.
  - **Stage 9 Pure Virtual Layer Core**:
    - `capsule.py` — Universal Shareable Key State Capsule (`vl.key-state-capsule.v1` JSON + compact binary `VLKC` v1) spanning all 9 substrates with `verify_cross_interpreter_parity` across Python, Rust native, and zero-import Node/WASM.
    - `stream_vision.py` — `NativeStreamingVisionObserver` & `benchmark_streaming_vision` driving native Rust `vl_stream_vision_scan` / `vl_active_observer_batch_f64` with bit-exact Python fallbacks under strict `max_local_bytes` budgets.
    - `external_bus.py` — `ExternalSpaceMount` protocol (`FileRangeSpaceMount`, `MemoryMapSpaceMount`, `ProceduralExternalSpaceMount`, SSRF-guarded `HttpRangeSpaceMount`, `PeerDaemonSpaceMount`), strict byte-budgeted `ExternalMemoryBus`, and `ActivePathComputeFabric` (`stream_vision_reduce`, `word_xor_checksum`, `flash_stream_reduce`, `vmm_pullback`, `sheaf_vote_aggregate`, `capsule_step`, plus Linux kernel `kernel_cbpf_byte_add` / `kernel_udp_decimation` / `kernel_l3_ttl_hop`) emitting `vl.path-compute-receipt.v1`.
    - `pure_vl.py` — `PureVirtualLayerEngine` & `run_pure_vl_multi_substrate_showcase` executing OS/RV32IM lifting, raw HTTP/HTML/JSON/CSV apps, external hybrid neural slices, and multi-hop daemon + kernel path compute simultaneously.
  - `authority.py`, `fabric.py`, `transit.py`, `compiler.py`, `continuous.py`
  - **Persistent Self-Routing Runtime**: `store.py` (crash-safe on-disk `DiskPageSpace` 4 KiB M1 pages + atomic `.vlpack` bulk segments + persistent range index, `PersistentStructuralMemory` compounding certified Grounds across sessions, `PersistentCasRegister`), `ir.py` (unified `VL-IR` `VLRouter` with 14 routes including `capsule_navigate`, `stream_vision`, `external_window`, `path_compute`), `daemon.py` (`VLDaemonRuntime`, local `VLDaemonHTTPServer`, `VLDaemonClient` including `/v1/ext/spaces`, `/v1/ext/window`, `/v1/ext/mount`, `/v1/path/execute`, `/v1/capsule/navigate`, `/v1/stream/scan`), and `mcp_server.py` (live MCP JSON-RPC 2.0 stdio server `protocolVersion: "2024-11-05"` including `vl_capsule_navigate`, `vl_stream_vision`, `vl_path_compute`).
  - **Live VI Operating Layer (`VL-VI`)**: `vi_protocol.py` (Ed25519-signed `vl.vi-claim.v1` Ground DAG, strict certified-vs-hypothesis lane separation, exact $\mathbb{Q}$ `CellularSheaf` $H^1$ consensus + persistent Byzantine quarantine + $2q>N$ Ed25519 quorum `vl.vi-consensus.v1`, and cross-model double-centered Linear CKA `CenteredGramRelationalSketch` with permutation-null control).
  - `__main__.py` — Live **22-command** CLI workbench (`status`, `verify`, `dogfood`, `navigate-ca`, `rho-atlas`, `symplectic`, `discover`, `compile-fsm`, `inspect-hf`, `daemon`, `mcp`, `route`, `infer`, `infer-moe`, `observe`, `inspect-model`, `synthesize-model`, `navigate-raw`, `capsule`, `stream-bench`, `path-compute`, `pure-vl-demo`).
- `adapters/` — Domain, OS, network, and external-model substrates lifted into the Virtual Layer:
  - `linux_net/` — Linux kernel `SO_ATTACH_REUSEPORT_CBPF` (`FAB-008`), connected UDP projection (`PATH-GROUND-002`), `IP_RECVTTL` (`PATH-GROUND-004`), unprivileged 3-namespace L3 IPv4 router hop (`run_unprivileged_l3_router_ttl_hop`, `delta_ttl = -1`), and `tc netem` preflight.
  - `rv32_boot/` — C11 + Python RV32IM VM with automatic basic-block Ground lifting (strictly separating pure $\mathbb{Z}/2^{32}\mathbb{Z}$ from pure $\mathbb{F}_2^{32}$) emitting portable binary `VLKC` capsules directly (`--emit-capsule`), `SparseClock`, `ROPool` COW, and freestanding i386 Multiboot QEMU kernel (`vl-boot.elf`).
  - `algebra_sat/` — Four-Russians GF(2) byte compiler, dual Krylov quotient, proof-CRDT `Replica`, A17 `language-excluded` 2-SAT obstruction router, `MMG-001`, and `TSP-007`.
  - `intelligence/` — External model & raw-app substrate:
    - `weight_store.py` — Unified `WeightProvider` protocol (`UniversalHttpWeightProvider` supporting `BF16`/`F16`/`F32`/`FP8`+`_scale_inv`/`UE8M0` raw byte prefetch, `NVFP4`/`MXFP4`, `AWQ`/`GPTQ`, fused 3D MoE expert slicing; `ProceduralGroundWeightProvider` with zero-materialization `StructuralLinearOperator`), `ProceduralModelGenome` (`vl.procedural-model-genome.v1` $\Sigma_X$ activation-weighted SVD + metric coordinate-descent teacher-to-procedural compiler & zero-download seed hybrid synthesizer), 5-axis 2026 frontier architecture registry (`inspect_model_architecture` + 8 GB VRAM feasibility budgeter), and composable `GDN`, `ShortConv`, causal `conv1d`, and `mHC` Birkhoff primitives.
    - `inference.py` — `ShardedSafetensorsRangeMemory` (keep-alive HTTPS pool + `DiskPageSpace` CAS + row-sliced embeddings + raw byte-span prefetch) and `StreamingTransformerEngine` supporting `UniversalHttpWeightProvider` & `ProceduralGroundWeightProvider`, per-layer 2026 hybrid `GQA`/`GDN` (unfused & 2026 Qwen3.5/3.8 fused `in_proj_qkv`+`A_log`/`dt_bias`+`in_proj_z`+`norm`+shared expert)/`ShortConv`/`MLA` + full 24-layer LFM3 partial RoPE/sliding window/per-head sigmoid gating/sandwich norm + `mHC` dispatch, exact-bound inline certified `InlineProjectionLifter` & `InlineMoERouterLifter`, `CausalModelStateJournal` `checkpoint_causal_state`/`restore_causal_state` bit-identical resume, sparse Top-$k$ MoE streaming, rational `vl.precision-enclosure.v1` adaptive escalation & deferred-KV early exit, and `LocalModelVIAgent`.
    - `lifting_and_distill.py` — Five-Tier `VirtualLayerModelLifter` (Tier 0 CAS pin $\to$ Tier 1 Fiber Quotient $\to$ Tier 2 Exact Rational Hankel $\to$ Tier 3 Cross-Axis Certified Subspace $\to$ Tier 4 Certified Teacher Fallback emitting `vl.lift-receipt.v1`), sheaf-audited `MultiModelTraceHarvester`, `RawFormatVLStudent`, dual-head Relational Graph-Attention `RawFormatVLNavigator` (scale-invariant lexical unit-intention alignment features + exact analytical backprop across Action CE + Supervised Bilinear Unit-Pointer CE + Batch Linear CKA + Predictive Latent MSE, atomic-replace RTX CUDA pool mount, CAS-verified `DiskPageSpace` persistence, `ProceduralModelGenome` export), and closed-loop receiver-governed `AutopoieticRawNavigator` over live raw HTTP/HTML/Form-URL-encoded/JSON/CSV/binary workflows with CAS-backed `EffectLedger` POST idempotency.
    - `__init__.py` — `Qwen3`/`Qwen3-MoE`/`Llama`/`Qwen2`/`GLM4`/`DeepSeek-V4.1`/`GLM-5.3` realizers, partial-rotation `apply_rotary_emb`, `SHAPE-007/009/010`, zero-training `compile_fsm_to_neural` + bit-exact `widen_block_dyadic` / `insert_identity_depth`, M1 `LoRAMorphism`, and `HostedModelSubagent`.
  - `cuda/` — Optional `nvcc` CUDA 12.4 GPU kernels (`vl_cuda_kernels.cu`: 4-stream concurrent arena pool, 2D/1D grid-stride tiled SGEMM, FP64-accumulated parallel RMSNorm, arbitrary-$D$ causal Online Flash-Stream Monoid, VRAM-resident FP32, per-row INT8, vectorized group-128 INT4, and native FP4 `E2M1` (`NVFP4`/`MXFP4`) warp-reduced GEMV + tiled GEMM kernels, and thread-safe atomic-replace byte-budgeted LRU `VramResidentPool`).
- `verifiers/` — Standalone zero-import cross-language verifiers (`audit.py` and `audit.mjs`, **14** bundle schemas).
- `tests/` — Phase 0–12 verification suites (`83` Windows / `82` WSL2 Linux passed, `11` Rust tests on both OSes, C11 RV32IM + QEMU Multiboot suite).

## Build, CLI Workbench & Verification Commands

```bash
# 1. Build & test Rust native nucleus and import-free WASM module
cargo test --release --workspace
cargo build --release -p vl-core -p vl-cli
cargo build --release --target wasm32-unknown-unknown -p vl-wasm
# (Linux / WSL2 native shared library, collision-free with Windows target/):
cargo build --release --target-dir target/linux -p vl-core -p vl-cli

# 2. Run standalone zero-import cross-language verifiers
python verifiers/audit.py --selftest
node verifiers/audit.mjs --selftest
node verifiers/audit.mjs --verify-wasm target/wasm32-unknown-unknown/release/vl_wasm.wasm

# 3. Live Virtual Layer CLI Workbench
PYTHONPATH="python:." python -m vl status
PYTHONPATH="python:." python -m vl verify
PYTHONPATH="python:." python -m vl dogfood
PYTHONPATH="python:." python -m vl navigate-ca --cells 1000003 --steps 1000000000000000000
PYTHONPATH="python:." python -m vl rho-atlas --bits 9
PYTHONPATH="python:." python -m vl symplectic --p 257 --pattern 3,7,11 --steps 1000000000000000007
PYTHONPATH="python:." python -m vl discover --seq 1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5 --jump 1000000000000000007
PYTHONPATH="python:." python -m vl compile-fsm
PYTHONPATH="python:." python -m vl inspect-hf --repo HuggingFaceTB/SmolLM2-135M
PYTHONPATH="python:." python -m vl daemon --host 127.0.0.1 --port 7331
PYTHONPATH="python:." python -m vl mcp --daemon-url http://127.0.0.1:7331
PYTHONPATH="python:." python -m vl route --json '{"kind":"auto","payload":{"cells":1009,"rule":90,"steps":1000000000000000000}}'
PYTHONPATH="python:." python -m vl infer --repo HuggingFaceTB/SmolLM2-135M-Instruct --prompt "The capital of France is" --max-new-tokens 10
PYTHONPATH="python:." python -m vl infer-moe --repo Qwen/Qwen3-30B-A3B --prompt "The Virtual Layer" --layers 2
PYTHONPATH="python:." python -m vl observe --text "<html><body><a href='https://example.com'>Docs</a></body></html>"
PYTHONPATH="python:." python -m vl inspect-model --repo Qwen/Qwen3.8-Flash-Next-FP8 --fast
PYTHONPATH="python:." python -m vl synthesize-model --layers 3 --hidden-size 32 --rank 4 --mhc
PYTHONPATH="python:." python -m vl navigate-raw --intent "extract pricing" --text '{"pricing":{"pro_tier":49}}'
PYTHONPATH="python:." python -m vl capsule --substrate lcg_mod --steps 1000000
PYTHONPATH="python:." python -m vl stream-bench --mb 16.0 --window 512 --max-local-bytes 65536
PYTHONPATH="python:." python -m vl path-compute
PYTHONPATH="python:." python -m vl pure-vl-demo --bench-mb 4.0

# 4. Run complete Phases 0-12 verification suite (zero warnings)
python -W error::RuntimeWarning -W error::SyntaxWarning -m pytest -v

# 5. (Linux / WSL2) Run C11 RV32IM lifter & QEMU i386 Multiboot bare-metal tests
make -C adapters/rv32_boot clean test boot-test
```

## Finite observer-refinement evidence

The `vl.observer_refinement` module records finite, replayable evidence that a refined sensor signature factors through an existing observer signature. A certificate binds the captured state identifiers, sensor names, coarse and refined readings, observed factor map, and canonical digest. It can be persisted by content address in `DiskPageSpace` and restored after process restart. Its claim is deliberately finite: it establishes the factorization on the recorded state set, not on unseen states or an unrestricted state space. See [FINITE_OBSERVER_REFINEMENT.md](docs/FINITE_OBSERVER_REFINEMENT.md).

## Cost-bounded action-observer refinement

The `vl.action_refinement` module finds a minimum-cost subset of candidate sensors that makes each observed information fiber admit a common safe action. Search branches over inclusion-minimal action-conflict cores and uses exact rational costs. Sensor readings are cached during search and reused to construct the accompanying observer-refinement certificate. `OPTIMAL` and `INFEASIBLE` are returned only after complete search within the supplied catalogue and budget; a node limit yields `UNKNOWN` or `FEASIBLE_UNPROVEN`, never an unsupported optimality claim. See [EXACT_ACTION_REFINEMENT.md](docs/EXACT_ACTION_REFINEMENT.md).

## Bounded causal model-state access

Restored causal tensors are stored as immutable 4 KiB content-addressed pages. A bounded range read fetches only pages intersecting the requested interval and verifies those pages; chunk iteration streams through bounded working memory, while full-tensor SHA-256 verification is a separate incremental operation. This keeps large model state external to local working memory without weakening integrity checks on pages actually read. See [BOUNDED_CAUSAL_STATE_ACCESS.md](docs/BOUNDED_CAUSAL_STATE_ACCESS.md).

## Import-free WebAssembly Rule 90 navigation

`vl_wasm_rule90_navigate_u8` advances a periodic binary ring in place using the characteristic-two Frobenius identity. Its work is proportional to `popcount(steps) * n_cells`, with a maximum ring size of 65,536 cells. It validates the complete input before mutation and uses a separate fixed work buffer, preserving the existing SHA-256 output and VLKC capsule scratch regions. The module remains import-free; Rust tests and the deterministic Node audit compare it against a stepwise reference. See [WASM_RULE90.md](docs/WASM_RULE90.md).

## Ordered floating-point accumulation policy

The native `vl_policy_linear_f32` C ABI is versioned by `vl_policy_linear_f32_abi_version` and exposes four explicit accumulation policies: F32 fused multiply-add, F32 separately rounded multiply/add, F64 fused multiply-add, and F64 separately rounded multiply/add. Every policy processes features in increasing index order and rounds the final result to F32. The kernel refuses unsupported modes, invalid dimensions or pointer spans, output/input aliasing, and non-finite operands or intermediates. These are distinct floating-point execution policies, not claims of exact-rational accumulation.

## Compositional Structural Execution Contract

The `vl.execution_contract` module binds source-linked Structural Observations,
native streaming-observer state, finite refinement certificates, Key State Capsules,
and cryptographically chained path computation into a single
`vl.structural-execution-receipt.v1`. The receiver checks that the first path hop
consumes the committed evidence and capsule, and that the returned capsule is a
verified child of the input capsule. Refused and unresolved execution are explicit
terminal receipts with no fabricated output. The observation graph and finite
refinement certificate remain content-addressed evidence and can be replayed by
supplying those artifacts to the verifier. See
[STRUCTURAL_EXECUTION_CONTRACT.md](docs/STRUCTURAL_EXECUTION_CONTRACT.md).

## Stage 10.1 — Pinned Network Trust Boundary

The external-memory and daemon path is hardened by `vl.net_guard`: a single DNS resolution validates every returned IP, and HTTP/TLS sockets connect directly to the validated address set without a second DNS lookup. HTTPS retains hostname SNI and X.509 verification. Redirects, unsupported methods, response-limit violations, and header injection fail closed. `VLDaemonHTTPServer` supports authenticated TLS and optional mTLS; peer mounts and `ActivePathComputeFabric` can carry explicit CA/client-certificate/token configuration. The network trust model and its distinction from path-receipt integrity are documented in [STAGE10_NETWORK_TRUST_BOUNDARY.md](docs/STAGE10_NETWORK_TRUST_BOUNDARY.md).

The Stage 10.1 conformance suite covers DNS rebinding, mixed public/private DNS answers, metadata IPs, TLS trust, bearer-token refusal, mutual TLS, bounded peer reads, and authenticated multi-hop compute. A real three-network-namespace routed test is capability-gated and is reported as skipped when unprivileged namespaces are unavailable. The Stage 10 workflow reruns the observer/refinement and Structural Execution regression suites over the hardened transport stack.


## Stage 10.2 — Verifiable Transport and Execution Attestations

Stage 10.2 adds two independent Ed25519 assertions per remote hop: the peer signs its execution claim, and the local transport observer signs the pinned TLS facts that it observed. The verifier binds both identities, the TLS certificate fingerprint, request nonce, input/output digests, capsule lineage, and path receipt digest under an external trust policy. A durable SQLite replay ledger advances both signer sequences atomically. The trust boundary, refusal semantics, replay limits, and standalone Python/Node auditors are documented in [TRANSPORT_EXECUTION_ATTESTATIONS.md](docs/TRANSPORT_EXECUTION_ATTESTATIONS.md).


## Stage 10.3 — Live Attested Daemon Path Execution

Remote path stages can now use a challenge-response protocol: callers issue one-time nonces; daemons consume them before execution and sign stage receipts with persistent Ed25519 identities; callers bind those claims to the actual pinned TLS connection and compose one attestation for every remote hop. Strict mode is runtime-enforceable and refuses missing or unverifiable claims. Identity persistence, rotation, trust-policy configuration, refusal semantics, and independent full-path Python/Node auditors are documented in [TRANSPORT_EXECUTION_PROTOCOL.md](docs/TRANSPORT_EXECUTION_PROTOCOL.md).
