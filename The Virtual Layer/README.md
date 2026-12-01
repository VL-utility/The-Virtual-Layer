# The Virtual Layer

**The Virtual Layer** (`v0.1.0`) is a unified, multi-language computational substrate that lifts raw byte windows, modular recurrences, non-linear Boolean/polynomial/ReLU operators, network packet paths, RV32IM machine code, and hosted neural blocks into verifiable, receiver-governed state-space navigation.

## Governing System Equation

$$\text{Raw Bytes / Signals} \xrightarrow{\text{DataGround / Lens}} \text{Typed Evidence} \xrightarrow{\text{Law / Non-Linear Certifier}} \text{Admitted Ground} \xrightarrow{\text{Intention / E-Graph}} \text{Minimal Realizer} \xrightarrow{\text{Hypervisor + } 2q>N \text{ Quorum}} \text{Verified Receipt} \cup \text{Refusal}.$$

Invariants enforced across all rings:
- **Fitted $\neq$ Certified**: Unwrapped prefixes (`FITTED`/`HYPOTHESIS`) are refused by `StructuralMemory` and `ReceiverHypervisor`.
- **Explicit Coordinate Frames**: Every `SemanticAddress` carries `(origin, stride, domain_id)` enforcing $k = (\tau - \tau_0)/s$ (`(tau - origin) % stride == 0`).
- **Zero-Copy Contiguous Native ABI**: `vl-core` accepts contiguous buffer pointers (`ndarray.ctypes.data` / `memoryview`), eliminating `ctypes` list-marshalling overhead.
- **Zero-Import Cross-Language Audit**: `verifiers/audit.py` (Python stdlib) and `verifiers/audit.mjs` (Node built-ins) verify canonical metadata, Ed25519 quorums, continuity chains, e-graph rewrite proofs, sheaf cocycles, `SNC-001` rational ReLU capsules, `NCR-007` Koopman bundles, `PFG-001` observable polynomial flows, `TCN-002` `vl.symplectic-ray.v1` receipts, `vl.precision-enclosure.v1` certificates, and `vl.vi-consensus.v1` multi-VI sheaf consensus bundles with **zero imports** from `vl`.

## Workspace Architecture

- `crates/vl-core/` — Zero-dependency Rust native nucleus (`cdylib` + `rlib`, native on both Windows `vl_core.dll` and Linux/WSL2 `libvl_core.so`): FIPS 180-4 SHA-256, Kleene $\mathcal{K}_3$, 128-bit dual-derivation LCG jumps, $O(1)$ reversible cubic shear jumps, AVX2 Four-Russians $\mathbb{F}_2$ bit-matrix powering + symmetric native byte-program executor, FP64-widened AVX2 `vl_rms_norm_f32` & `vl_centered_rms_norm_f32`, OCP `F8_E4M3`+`UE8M0` dequantization, Birkhoff `Sinkhorn-Knopp` (`mHC`), atomic online Flash-Stream merges, `CKN-001` Rule 90 Frobenius navigation, and single-pass $O(N)$ Rho-Orbit Atlas construction.
- `crates/vl-wasm/` — Import-free `wasm32-unknown-unknown` build (`WebAssembly.Module.imports(mod).length === 0`), with 64 KiB in-place periodic-ring Rule 90 Frobenius navigation through `vl_wasm_rule90_navigate_u8`; the original 64-byte SHA-256 output scratch region remains unchanged.
- `crates/vl-cli/` — Native Rust selftest and symmetric GF(2) crossover benchmark CLI.
- `python/vl/` — Acyclic zero-mandatory-dependency control plane:
  - `canonical.py`, `triad.py`, `data_ground.py`, `accel.py`
  - `ground.py`, `law.py` (6-rung certifier including Rung-5 `kreg` + `find_coordinate_gf2`), `signal.py`, `sheaf.py`
  - `nonlinear.py` (`NCR-007`, `PFG-001`, `GEOMETRY-FIRST-002`, Word32 cubic shear & Toffoli/Fredkin, `NOC-001`, `SNC-001`)
  - `causal_kernel.py` (`CKN-001` Tiers A–D: sparse Frobenius Rule 90 $10^{18}$-step jumps, zero-algebra $O(N)$ Rho-Orbit Atlas with inverse & `"never"` proofs, Tier C Putnam Guard ANF growth, Tier D Late-Binding Causal Stream Monoid)
  - `symplectic.py` (`TCN-002` exact $\mathrm{SL}(2,\mathbb{F}_p)$ Weil/metaplectic quadratic Fourier transfer + BSGS inverse + `TCN-001` Theta-Cayley partial-observation discovery with permutation-null refusal)
  - `hankel.py` (`PBG-005` exact-rational Hankel predictive law from black-box trace probes + infinite-horizon commutation audit)
  - `authority.py`, `fabric.py`, `transit.py`, `compiler.py`, `continuous.py`
  - **Wedge A — Persistent Self-Routing Runtime**: `store.py` (crash-safe on-disk `DiskPageSpace` 4 KiB M1 pages + atomic `.vlpack` bulk segments + persistent range index, `PersistentStructuralMemory` compounding certified Grounds across sessions, `PersistentCasRegister`), `ir.py` (unified `VL-IR` `VLRouter` automatically probing, lifting, and routing across Rust/CUDA/WASM/CPU), `daemon.py` (`VLDaemonRuntime`, local `VLDaemonHTTPServer`, `VLDaemonClient`), and `mcp_server.py` (live MCP JSON-RPC 2.0 stdio server `protocolVersion: "2024-11-05"`).
  - **Wedge B — Live VI Operating Layer (`VL-VI`)**: `vi_protocol.py` (Ed25519-signed `vl.vi-claim.v1` Ground DAG, strict certified-vs-hypothesis lane separation, exact $\mathbb{Q}$ `CellularSheaf` $H^1$ consensus + persistent Byzantine quarantine + $2q>N$ Ed25519 quorum `vl.vi-consensus.v1`, and cross-model double-centered Linear CKA `CenteredGramRelationalSketch` with permutation-null control).
  - `__main__.py` — Live CLI workbench (`status`, `verify`, `dogfood`, `navigate-ca`, `rho-atlas`, `symplectic`, `discover`, `compile-fsm`, `inspect-hf`, `daemon`, `mcp`, `route`, `infer`, `infer-moe`).
- `adapters/` — Domain & kernel substrates:
  - `linux_net/` — Linux kernel `SO_ATTACH_REUSEPORT_CBPF` (`FAB-008`), connected UDP projection (`PATH-GROUND-002`), `IP_RECVTTL` (`PATH-GROUND-004`), and `tc netem` preflight.
  - `rv32_boot/` — C11 + Python RV32IM VM with automatic basic-block Ground lifting (strictly separating pure $\mathbb{Z}/2^{32}\mathbb{Z}$ from pure $\mathbb{F}_2^{32}$), `SparseClock`, `ROPool` COW, and freestanding i386 Multiboot QEMU kernel (`vl-boot.elf`).
  - `algebra_sat/` — Four-Russians GF(2) byte compiler, dual Krylov quotient, proof-CRDT `Replica`, A17 `language-excluded` 2-SAT obstruction router, `MMG-001`, and `TSP-007`.
  - `intelligence/` — Local & live single-file/multi-shard HTTP `Range:` `BF16`/`F16`/`F32` Safetensors readers (`HttpSafetensorsRangeMemory`, `ShardedSafetensorsRangeMemory` backed by on-disk `DiskPageSpace` with row-sliced embeddings and 0-byte cross-restart replay), `StreamingTransformerEngine` (real multi-layer KV-cached dense generation + sparse Top-$k$ MoE active-expert streaming + rational `vl.precision-enclosure.v1` INT8-fast $\to$ FP32 escalation + deferred-KV certified early exit), `LocalModelVIAgent`, `Qwen3`/`Qwen3-MoE`/`Llama`/`Qwen2`/`GLM4`/`DeepSeek-V4.1`/`GLM-5.3` realizers, `SHAPE-007/009/010` hybrid & adaptive 3D simplex laws, zero-training `compile_fsm_to_neural` + bit-exact `widen_block_dyadic` / `insert_identity_depth`, M1 `LoRAMorphism`, and `HostedModelSubagent`.
  - `cuda/` — Optional `nvcc` CUDA 12.4 GPU kernels (`vl_cuda_kernels.cu`: 4-stream concurrent arena pool, 2D/1D grid-stride tiled SGEMM, FP64-accumulated parallel RMSNorm, arbitrary-$D$ causal Online Flash-Stream Monoid, AND VRAM-resident FP32 & per-row symmetric INT8 weight handles with SM 8.9 warp-reduced GEMV + FP32 FMA tiled linear kernels).
- `verifiers/` — Standalone zero-import verifiers (`audit.py` and `audit.mjs`).
- `tests/` — Phase 0–9 verification suites, including exact action-observer refinement.

## Finite observer-refinement certificates

Finite observer-refinement certificates also have a canonical digest and can
be persisted and restored through the existing content-addressed `DiskPageSpace`
pack store after process restart.

The `vl.observer_refinement` module records and replays finite evidence that
a refined sensor signature factors through the prior observer signature.
It requires the existing coarse sensor instances to remain unchanged, records
both signatures over the same identified state set, and exposes the observed
fine-to-coarse factor map. Verification is scoped to those captured states;
it does not claim unseen-state or global equivalence. See
[finite observer-refinement certificates](docs/FINITE_OBSERVER_REFINEMENT.md).

## Cost-optimal finite action-observer refinement

Each `ActionRefinementResult` also carries a finite factorization
certificate linking its initial and selected sensor signatures. The witness
is assembled from the readings cached during search, without invoking sensor
functions a second time.

The `vl.action_refinement` module provides an exact, bounded search for a
minimum-cost subset of candidate sensors that makes every observed state fiber
admit a common safe action. It branches on inclusion-minimal action-conflict
cores instead of enumerating every sensor subset blindly. Costs use exact
rational arithmetic. If the node budget is exhausted, the result is
`UNKNOWN` or `FEASIBLE_UNPROVEN`; optimality and infeasibility are claimed
only after complete search. See
[exact action-observer refinement](docs/EXACT_ACTION_REFINEMENT.md).

## Bounded causal model-state access

Restored causal tensors are backed by immutable 4 KiB pages. Range reads fetch
only the pages intersecting the requested range; chunk iteration streams
bounded buffers; full-tensor SHA-256 verification runs incrementally. A range
read verifies the content-addressed pages it touches, while full-tensor digest
verification remains an explicit operation. See
[bounded causal model-state access](docs/BOUNDED_CAUSAL_STATE_ACCESS.md).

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

# 4. Run complete Phases 0-9 verification suite (zero warnings)
python -W error::RuntimeWarning -W error::SyntaxWarning -m pytest -v

# 5. (Linux / WSL2) Run C11 RV32IM lifter & QEMU i386 Multiboot bare-metal tests
make -C adapters/rv32_boot clean test boot-test
```
