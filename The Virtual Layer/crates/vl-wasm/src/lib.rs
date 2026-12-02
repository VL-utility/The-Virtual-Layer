//! Import-free `wasm32-unknown-unknown` nucleus (`WebAssembly.Module.imports(mod).length === 0`).
//! Contains zero host syscalls, zero WASI imports, and deterministic linear-memory scratch exports.

#![cfg_attr(target_arch = "wasm32", no_std)]

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

static mut SCRATCH_IN: [u8; 65536] = [0u8; 65536];
static mut SCRATCH_OUT: [u8; 64] = [0u8; 64];
// Separate work memory preserves the existing SHA-256 and VLKC scratch contracts.
static mut SCRATCH_RULE90_TMP: [u8; 65536] = [0u8; 65536];
static mut SCRATCH_CAPSULE_OUT: [u8; 65536] = [0u8; 65536];
static mut GF2_CUR_A: [u64; 4096] = [0u64; 4096];
static mut GF2_NXT_A: [u64; 4096] = [0u64; 4096];

#[no_mangle]
pub extern "C" fn vl_wasm_scratch_in_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(SCRATCH_IN) as *mut u8
}

#[no_mangle]
pub extern "C" fn vl_wasm_scratch_out_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(SCRATCH_OUT) as *mut u8
}

/// Navigate periodic-ring Rule 90 in place over the first `n_cells` bytes
/// of `SCRATCH_IN`, using a separate fixed work vector.
///
/// In characteristic two, `(S + S^-1)^(2^k) = S^(2^k) + S^(-2^k)`,
/// so this performs one neighbor-XOR pass per set bit of `steps`.
///
/// Return codes: 0 success, -1 invalid ring length, -2 non-binary input.
/// The full input is validated before any mutation.
///
/// # Safety
///
/// The host must not access scratch memory concurrently with this call.
#[no_mangle]
pub extern "C" fn vl_wasm_rule90_navigate_u8(n_cells: u32, steps: u64) -> i32 {
    let n = n_cells as usize;
    if n == 0 || n > 65536 {
        return -1;
    }

    unsafe {
        let input = core::ptr::addr_of_mut!(SCRATCH_IN).cast::<u8>();
        let temporary = core::ptr::addr_of_mut!(SCRATCH_RULE90_TMP).cast::<u8>();

        let mut index = 0usize;
        while index < n {
            if *input.add(index) > 1 {
                return -2;
            }
            index += 1;
        }

        let mut current_is_input = true;
        let mut remaining = steps;
        let mut shift = 1usize % n;
        while remaining != 0 {
            if (remaining & 1) != 0 {
                let (source, destination) = if current_is_input {
                    (input as *const u8, temporary)
                } else {
                    (temporary as *const u8, input)
                };
                let mut cell = 0usize;
                while cell < n {
                    let left = if cell >= shift {
                        cell - shift
                    } else {
                        cell + n - shift
                    };
                    let right = if cell + shift < n {
                        cell + shift
                    } else {
                        cell + shift - n
                    };
                    *destination.add(cell) = *source.add(left) ^ *source.add(right);
                    cell += 1;
                }
                current_is_input = !current_is_input;
            }
            remaining >>= 1;
            if remaining != 0 {
                shift = (shift * 2) % n;
            }
        }

        if !current_is_input {
            core::ptr::copy_nonoverlapping(temporary, input, n);
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn vl_wasm_capsule_out_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(SCRATCH_CAPSULE_OUT) as *mut u8
}

#[no_mangle]
pub extern "C" fn vl_wasm_k3_eval(op: u32, a: u32, b: u32) -> u32 {
    if a > 2 || (op != 0 && b > 2) {
        return 255;
    }
    match op {
        0 => 2 - a,
        1 => {
            if a < b {
                a
            } else {
                b
            }
        }
        2 => {
            if a > b {
                a
            } else {
                b
            }
        }
        _ => 255,
    }
}

#[no_mangle]
pub extern "C" fn vl_wasm_lcg_jump_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
    if modulus < 2 {
        return 0;
    }
    let m = modulus as u128;
    let mut acc_a: u128 = 1;
    let mut acc_b: u128 = 0;
    let mut cur_a: u128 = (a as u128) % m;
    let mut cur_b: u128 = (c as u128) % m;
    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            acc_a = (cur_a * acc_a) % m;
            acc_b = (cur_a * acc_b + cur_b) % m;
        }
        cur_b = (cur_a * cur_b + cur_b) % m;
        cur_a = (cur_a * cur_a) % m;
        n >>= 1;
    }
    ((acc_a * ((x0 as u128) % m) + acc_b) % m) as u64
}

#[no_mangle]
pub extern "C" fn vl_wasm_reversible_shear_u32(x: u32, k: u32, steps: i64) -> i64 {
    if (k & 0xFFFF) != 0 {
        return -2;
    }
    let low = (x & 0xFFFF) as u64;
    let cube = low.wrapping_mul(low).wrapping_mul(low) & 0xFFFF_FFFF;
    let steps_mod = (steps as i128).rem_euclid(1i128 << 32) as u64;
    let total_k = (k as u64).wrapping_mul(steps_mod) & 0xFFFF_FFFF;
    let delta = total_k.wrapping_mul(cube) & 0xFFFF_FFFF;
    ((x as u64).wrapping_add(delta) as u32) as i64
}

/// Compute the FIPS 180-4 SHA-256 digest of the first `len` bytes (`len <= 65536`)
/// in `SCRATCH_IN` and write the 32-byte big-endian digest into `SCRATCH_OUT`.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution while no
/// concurrent mutable references to `SCRATCH_IN` or `SCRATCH_OUT` exist.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_sha256(len: usize) -> i32 {
    if len > 65536 {
        return -1;
    }
    let data = core::slice::from_raw_parts(core::ptr::addr_of!(SCRATCH_IN) as *const u8, len);
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut blk = [0u8; 64];
    let mut pos = 0usize;
    while pos + 64 <= len {
        blk.copy_from_slice(&data[pos..pos + 64]);
        compress(&mut h, &blk);
        pos += 64;
    }
    let rem = len - pos;
    blk.fill(0);
    blk[..rem].copy_from_slice(&data[pos..len]);
    blk[rem] = 0x80;
    if rem + 1 > 56 {
        compress(&mut h, &blk);
        blk.fill(0);
    }
    let bit_len = (len as u64).wrapping_mul(8);
    blk[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &blk);

    let out = core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(SCRATCH_OUT) as *mut u8, 32);
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    0
}

#[inline]
fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    let mut i = 0usize;
    while i < 16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
        i += 1;
    }
    while i < 64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
        i += 1;
    }
    let mut a = h[0];
    let mut b = h[1];
    let mut c = h[2];
    let mut d = h[3];
    let mut e = h[4];
    let mut f = h[5];
    let mut g = h[6];
    let mut hh = h[7];
    let mut j = 0usize;
    while j < 64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[j])
            .wrapping_add(w[j]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
        j += 1;
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

#[inline]
fn sha256_slice(data: &[u8]) -> [u8; 32] {
    let len = data.len();
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut blk = [0u8; 64];
    let mut pos = 0usize;
    while pos + 64 <= len {
        blk.copy_from_slice(&data[pos..pos + 64]);
        compress(&mut h, &blk);
        pos += 64;
    }
    let rem = len - pos;
    blk.fill(0);
    blk[..rem].copy_from_slice(&data[pos..len]);
    blk[rem] = 0x80;
    if rem + 1 > 56 {
        compress(&mut h, &blk);
        blk.fill(0);
    }
    let bit_len = (len as u64).wrapping_mul(8);
    blk[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &blk);
    let mut out = [0u8; 32];
    let mut i = 0usize;
    while i < 8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
        i += 1;
    }
    out
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_i64_le(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn mat_mul_z32(dim: usize, a: &[u32; 25], b: &[u32; 25]) -> [u32; 25] {
    let mut out = [0u32; 25];
    let mut i = 0usize;
    while i < dim {
        let mut k = 0usize;
        while k < dim {
            let aik = a[i * dim + k];
            if aik != 0 {
                let mut j = 0usize;
                while j < dim {
                    out[i * dim + j] =
                        out[i * dim + j].wrapping_add(aik.wrapping_mul(b[k * dim + j]));
                    j += 1;
                }
            }
            k += 1;
        }
        i += 1;
    }
    out
}

fn mat_pow_vec_z32(dim: usize, mat: &[u32; 25], state: &[u32; 5], steps: u64) -> [u32; 5] {
    let mut acc = [0u32; 25];
    let mut i = 0usize;
    while i < dim {
        acc[i * dim + i] = 1;
        i += 1;
    }
    let mut cur = *mat;
    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            acc = mat_mul_z32(dim, &cur, &acc);
        }
        n >>= 1;
        if n > 0 {
            cur = mat_mul_z32(dim, &cur, &cur);
        }
    }
    let mut out = [0u32; 5];
    i = 0;
    while i < dim {
        let mut s = 0u32;
        let mut j = 0usize;
        while j < dim {
            s = s.wrapping_add(acc[i * dim + j].wrapping_mul(state[j]));
            j += 1;
        }
        out[i] = s;
        i += 1;
    }
    out
}

#[inline]
fn gf2_apply_col_major(a_cols: &[u64], b: &[u64; 8], x: &[u64; 8], n_words: usize) -> [u64; 8] {
    let mut out = [0u64; 8];
    let mut k = 0usize;
    while k < n_words {
        out[k] = b[k];
        k += 1;
    }
    let mut u = 0usize;
    while u < n_words {
        let mut bits = x[u];
        let base_j = u << 6;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let col_off = (base_j + tz) * n_words;
            let mut m = 0usize;
            while m < n_words {
                out[m] ^= a_cols[col_off + m];
                m += 1;
            }
            bits &= bits - 1;
        }
        u += 1;
    }
    out
}

fn gf2_square_col_major(
    src_a: &[u64],
    src_b: &[u64; 8],
    n_words: usize,
    dst_a: &mut [u64],
    dst_b: &mut [u64; 8],
) {
    let w = 64 * n_words;
    let mat_len = w * n_words;
    let mut idx = 0usize;
    while idx < mat_len {
        dst_a[idx] = 0;
        idx += 1;
    }
    let mut j = 0usize;
    while j < w {
        let col_off = j * n_words;
        let mut u = 0usize;
        while u < n_words {
            let mut bits = src_a[col_off + u];
            let base_i = u << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let src_off = (base_i + tz) * n_words;
                let mut m = 0usize;
                while m < n_words {
                    dst_a[col_off + m] ^= src_a[src_off + m];
                    m += 1;
                }
                bits &= bits - 1;
            }
            u += 1;
        }
        j += 1;
    }
    let zero_b = [0u64; 8];
    let ab = gf2_apply_col_major(src_a, &zero_b, src_b, n_words);
    let mut m = 0usize;
    while m < n_words {
        dst_b[m] = ab[m] ^ src_b[m];
        m += 1;
    }
}

/// Step a binary `VLKC` v1 key-state capsule stored in `SCRATCH_IN[..in_len]` by `delta_steps`.
/// Writes the updated `VLKC` bytes to `SCRATCH_CAPSULE_OUT[..out_len]` and its 32-byte
/// FIPS 180-4 SHA-256 wire digest to `SCRATCH_OUT[..32]`.
/// Returns `out_len` (`> 0`) on success, or a negative error code on refusal.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution with no concurrent
/// mutable references to static scratch buffers.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_capsule_step(in_len: usize, delta_steps: i64) -> i32 {
    if !(64..=65536).contains(&in_len) {
        return -1;
    }
    let input = core::slice::from_raw_parts(core::ptr::addr_of!(SCRATCH_IN) as *const u8, in_len);
    let out = core::slice::from_raw_parts_mut(
        core::ptr::addr_of_mut!(SCRATCH_CAPSULE_OUT) as *mut u8,
        in_len,
    );
    let dg_out =
        core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(SCRATCH_OUT) as *mut u8, 32);

    if input[0] != b'V' || input[1] != b'L' || input[2] != b'K' || input[3] != b'C' || input[4] != 1
    {
        return -2;
    }
    let kind = input[5];
    let flags = read_u16_le(input, 6);
    if (flags & !1u16) != 0 {
        return -2;
    }
    if (flags & 1u16) != 0 && kind != 3 && kind != 4 {
        return -2;
    }
    let origin = read_i64_le(input, 8);
    let stride = read_u64_le(input, 16);
    let tick = read_i64_le(input, 24);
    if stride == 0 {
        return -2;
    }
    let diff = (tick as i128) - (origin as i128);
    if diff.rem_euclid(stride as i128) != 0 {
        return -2;
    }
    let Some(step_delta) = (delta_steps as i128).checked_mul(stride as i128) else {
        return -4;
    };
    let Some(new_tick_i128) = (tick as i128).checked_add(step_delta) else {
        return -4;
    };
    if new_tick_i128 < (i64::MIN as i128) || new_tick_i128 > (i64::MAX as i128) {
        return -4;
    }
    let new_tick = new_tick_i128 as i64;

    match kind {
        1 => {
            if in_len != 96 || delta_steps < 0 {
                return -3;
            }
            let a = read_u64_le(input, 64);
            let c = read_u64_le(input, 72);
            let modulus = read_u64_le(input, 80);
            let x0 = read_u64_le(input, 88);
            if modulus < 2 || x0 >= modulus {
                return -2;
            }
            let y = vl_wasm_lcg_jump_u64(a, c, modulus, x0, delta_steps as u64);
            out.copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            out[88..96].copy_from_slice(&y.to_le_bytes());
            dg_out.copy_from_slice(&sha256_slice(out));
            96
        }
        2 => {
            if in_len != 72 {
                return -3;
            }
            let x0 = read_u32_le(input, 64);
            let k = read_u32_le(input, 68);
            let y = vl_wasm_reversible_shear_u32(x0, k, delta_steps);
            if y < 0 {
                return -2;
            }
            out.copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            out[64..68].copy_from_slice(&(y as u32).to_le_bytes());
            dg_out.copy_from_slice(&sha256_slice(out));
            72
        }
        3 => {
            if in_len < 68 || delta_steps < 0 {
                return -3;
            }
            let dim = input[64] as usize;
            if dim == 0 || dim > 5 || input[65] != 0 || input[66] != 0 || input[67] != 0 {
                return -2;
            }
            let expected_len = 68 + 4 * dim + 4 * dim * dim;
            if in_len != expected_len {
                return -3;
            }
            let mut state = [0u32; 5];
            let mut mat = [0u32; 25];
            let mut i = 0usize;
            while i < dim {
                state[i] = read_u32_le(input, 68 + 4 * i);
                i += 1;
            }
            let mat_off = 68 + 4 * dim;
            i = 0;
            while i < dim * dim {
                mat[i] = read_u32_le(input, mat_off + 4 * i);
                i += 1;
            }
            let next_state = mat_pow_vec_z32(dim, &mat, &state, delta_steps as u64);
            out.copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            i = 0;
            while i < dim {
                out[68 + 4 * i..68 + 4 * i + 4].copy_from_slice(&next_state[i].to_le_bytes());
                i += 1;
            }
            dg_out.copy_from_slice(&sha256_slice(out));
            expected_len as i32
        }
        4 => {
            if in_len < 68 || delta_steps < 0 {
                return -3;
            }
            let n_words = input[64] as usize;
            if n_words == 0 || n_words > 8 || input[65] != 0 || input[66] != 0 || input[67] != 0 {
                return -2;
            }
            let mat_u64s = 64 * n_words * n_words;
            let expected_len = 68 + 16 * n_words + 8 * mat_u64s;
            if in_len != expected_len {
                return -3;
            }
            let mut state = [0u64; 8];
            let mut cur_b = [0u64; 8];
            let mut nxt_b = [0u64; 8];
            let mut i = 0usize;
            while i < n_words {
                state[i] = read_u64_le(input, 68 + 8 * i);
                cur_b[i] = read_u64_le(input, 68 + 8 * n_words + 8 * i);
                i += 1;
            }
            let a_off = 68 + 16 * n_words;
            let cur_a_buf = core::slice::from_raw_parts_mut(
                core::ptr::addr_of_mut!(GF2_CUR_A) as *mut u64,
                mat_u64s,
            );
            let nxt_a_buf = core::slice::from_raw_parts_mut(
                core::ptr::addr_of_mut!(GF2_NXT_A) as *mut u64,
                mat_u64s,
            );
            i = 0;
            while i < mat_u64s {
                cur_a_buf[i] = read_u64_le(input, a_off + 8 * i);
                i += 1;
            }
            let mut use_cur = true;
            let mut n = delta_steps as u64;
            while n > 0 {
                if (n & 1) == 1 {
                    state = if use_cur {
                        gf2_apply_col_major(cur_a_buf, &cur_b, &state, n_words)
                    } else {
                        gf2_apply_col_major(nxt_a_buf, &cur_b, &state, n_words)
                    };
                }
                n >>= 1;
                if n > 0 {
                    if use_cur {
                        gf2_square_col_major(cur_a_buf, &cur_b, n_words, nxt_a_buf, &mut nxt_b);
                    } else {
                        gf2_square_col_major(nxt_a_buf, &cur_b, n_words, cur_a_buf, &mut nxt_b);
                    }
                    cur_b = nxt_b;
                    use_cur = !use_cur;
                }
            }
            out.copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            i = 0;
            while i < n_words {
                out[68 + 8 * i..68 + 8 * i + 8].copy_from_slice(&state[i].to_le_bytes());
                i += 1;
            }
            dg_out.copy_from_slice(&sha256_slice(out));
            expected_len as i32
        }
        _ => -2,
    }
}

#[cfg(test)]
mod rule90_wasm_tests {
    use super::*;
    use std::sync::Mutex;
    use std::vec::Vec;

    static SCRATCH_LOCK: Mutex<()> = Mutex::new(());

    fn stepwise(cells: &[u8], steps: usize) -> Vec<u8> {
        let mut current = cells.to_vec();
        for _ in 0..steps {
            let n = current.len();
            let mut next = vec![0u8; n];
            for index in 0..n {
                next[index] = current[(index + n - 1) % n]
                    ^ current[(index + 1) % n];
            }
            current = next;
        }
        current
    }

    #[test]
    fn periodic_rule90_matches_stepwise_reference_and_preserves_sha_vlkc_buffers() {
        let _guard = SCRATCH_LOCK.lock().unwrap();
        let cases: &[(&[u8], usize)] = &[
            (&[1], 0),
            (&[1], 1),
            (&[1, 0], 1),
            (&[1, 0, 0, 0, 0], 1),
            (&[0, 0, 1, 0, 0], 7),
            (&[1, 0, 1, 1, 0, 0, 1, 0], 31),
            (&[1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0], 127),
        ];
        unsafe {
            let output = core::ptr::addr_of_mut!(SCRATCH_OUT).cast::<u8>();
            let capsule = core::ptr::addr_of_mut!(SCRATCH_CAPSULE_OUT).cast::<u8>();
            *output = 0x5a;
            *capsule = 0xa5;
        }
        for &(initial, steps) in cases {
            unsafe {
                let input = core::ptr::addr_of_mut!(SCRATCH_IN).cast::<u8>();
                core::ptr::copy_nonoverlapping(initial.as_ptr(), input, initial.len());
            }
            assert_eq!(
                vl_wasm_rule90_navigate_u8(initial.len() as u32, steps as u64),
                0
            );
            let actual = unsafe {
                let input = core::ptr::addr_of!(SCRATCH_IN).cast::<u8>();
                core::slice::from_raw_parts(input, initial.len()).to_vec()
            };
            assert_eq!(actual, stepwise(initial, steps));
        }
        unsafe {
            assert_eq!(*core::ptr::addr_of!(SCRATCH_OUT).cast::<u8>(), 0x5a);
            assert_eq!(*core::ptr::addr_of!(SCRATCH_CAPSULE_OUT).cast::<u8>(), 0xa5);
        }
    }

    #[test]
    fn periodic_rule90_rejects_invalid_inputs_without_mutation() {
        let _guard = SCRATCH_LOCK.lock().unwrap();
        assert_eq!(vl_wasm_rule90_navigate_u8(0, 1), -1);
        assert_eq!(vl_wasm_rule90_navigate_u8(65537, 1), -1);
        unsafe {
            let input = core::ptr::addr_of_mut!(SCRATCH_IN).cast::<u8>();
            *input.add(0) = 1;
            *input.add(1) = 2;
        }
        assert_eq!(vl_wasm_rule90_navigate_u8(2, 1), -2);
        let actual = unsafe {
            let input = core::ptr::addr_of!(SCRATCH_IN).cast::<u8>();
            core::slice::from_raw_parts(input, 2).to_vec()
        };
        assert_eq!(actual, [1, 2]);
    }
}
