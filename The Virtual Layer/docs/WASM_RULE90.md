# Import-free WASM Rule 90 kernel

## ABI

The \`vl-wasm\` crate exports:

\`\`\`c
uint8_t *vl_wasm_scratch_in_ptr(void);
int32_t vl_wasm_rule90_navigate_u8(uint32_t n_cells, uint64_t steps);
\`\`\`

The caller writes the initial binary ring into the first \`n_cells\` bytes
returned by \`vl_wasm_scratch_in_ptr\`, calls the navigator, then reads the
result from that same region. The operation is intentionally **in place**.
The host must not read or write either scratch region concurrently with the
call.

The ring length must be between 1 and 65,536 inclusive. Each input byte must
be exactly zero or one. Return codes are:

| Code | Meaning |
|---:|---|
| \`0\` | Success; scratch-in contains the future ring |
| \`-1\` | Empty or oversized ring |
| \`-2\` | Input contains a non-binary byte; input remains unchanged |

## Algorithm

For the cyclic shift operator \(S\), Rule 90 is \(T=S+S^{-1}\) over
\(GF(2)\). Characteristic two gives

\[
T^{2^k} = S^{2^k} + S^{-2^k}.
\]

The implementation scans the set bits of the unsigned 64-bit step count.
For each set bit it performs one periodic-neighbor XOR pass at the
corresponding Frobenius shift. Complexity is
\(O(\operatorname{popcount}(steps)\cdot n)\), with two fixed 65,536-byte
scratch regions and no allocator or host imports.

## Compatibility

The existing 65,536-byte input scratch pointer and 64-byte SHA-256 output
scratch region keep their semantics. Rule 90 adds one 65,536-byte private
work region. The WASM module remains \`wasm32-unknown-unknown\` and
\`WebAssembly.Module.imports(module).length === 0\`.

The Node audit runs 1,000 deterministic randomized, small-step comparisons
against a separate step-by-step JavaScript recurrence, rejects invalid sizes
and bytes, and exercises the maximum ring length. Rust unit tests also compare
edge cases against a stepwise reference. These are conformance checks for the
published ABI and algorithm, not a claim of full Structural Vision finite-
observer support inside the WASM module.
