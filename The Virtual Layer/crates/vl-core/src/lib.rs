//! `vl-core` — Zero-dependency native Rust nucleus for **The Virtual Layer**.
//!
//! Governing invariants:
//! 1. Zero external crates: deterministic compilation across Windows, Linux, and WASM substrates.
//! 2. Contiguous raw-pointer C-ABI: eliminates Python list-marshalling overhead (`O(1)` zero-copy handoff).
//! 3. Dual-derivation verification: affine and non-linear jumps cross-check independent algebraic paths
//!    or return explicit negative error codes on invalid parameters / non-finite IEEE-754 inputs.

use std::slice;

#[inline]
fn ranges_overlap(a_addr: usize, a_bytes: usize, b_addr: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return false;
    }
    a_addr < b_addr.saturating_add(b_bytes) && b_addr < a_addr.saturating_add(a_bytes)
}

#[inline]
fn valid_slice_span<T>(ptr: *const T, len: usize) -> Option<(usize, usize)> {
    if len == 0 {
        return Some((0, 0));
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    let bytes = len.checked_mul(core::mem::size_of::<T>())?;
    if bytes > (isize::MAX as usize) {
        return None;
    }
    let addr = ptr as usize;
    addr.checked_add(bytes)?;
    Some((addr, bytes))
}

// ============================================================================
// 1. FIPS 180-4 SHA-256 & Domain-Separated Canonical Digests
// ============================================================================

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

#[derive(Clone, Copy)]
pub struct Sha256State {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256State {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256State {
    pub const fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    fn compress_block(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = self.h[0];
        let mut b = self.h[1];
        let mut c = self.h[2];
        let mut d = self.h[3];
        let mut e = self.h[4];
        let mut f = self.h[5];
        let mut g = self.h[6];
        let mut h = self.h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = core::cmp::min(64 - self.buf_len, data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress_block(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress_block(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for slot in &mut self.buf[self.buf_len..64] {
                *slot = 0;
            }
            let blk = self.buf;
            self.compress_block(&blk);
            self.buf_len = 0;
        }
        for slot in &mut self.buf[self.buf_len..56] {
            *slot = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        self.compress_block(&blk);

        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut st = Sha256State::new();
    st.update(data);
    st.finalize()
}

pub fn domain_sha256_bytes(domain: &[u8], payload: &[u8]) -> Result<[u8; 32], i32> {
    if domain.is_empty() || domain.contains(&0u8) {
        return Err(-2);
    }
    let mut st = Sha256State::new();
    st.update(domain);
    st.update(&[0u8]);
    st.update(payload);
    Ok(st.finalize())
}

/// Compute the 32-byte FIPS 180-4 SHA-256 digest over `len` bytes at `data_ptr`.
///
/// # Safety
///
/// `out32_ptr` must be non-null and valid for 32 writable bytes. When `len > 0`, `data_ptr`
/// must be non-null, valid for `len` readable bytes, and disjoint from `out32_ptr..out32_ptr+32`.
#[no_mangle]
pub unsafe extern "C" fn vl_sha256(data_ptr: *const u8, len: usize, out32_ptr: *mut u8) -> i32 {
    let (Some((d_addr, d_bytes)), Some((o_addr, o_bytes))) = (
        valid_slice_span(data_ptr, len),
        valid_slice_span(out32_ptr as *const u8, 32),
    ) else {
        return -1;
    };
    if ranges_overlap(d_addr, d_bytes, o_addr, o_bytes) {
        return -1;
    }
    let data = if len > 0 {
        slice::from_raw_parts(data_ptr, len)
    } else {
        &[]
    };
    let digest = sha256_bytes(data);
    slice::from_raw_parts_mut(out32_ptr, 32).copy_from_slice(&digest);
    0
}

/// Compute the domain-separated SHA-256 digest `SHA256(domain || 0x00 || payload)`.
///
/// # Safety
///
/// `out32_ptr` must be valid for 32 writable bytes, `domain_ptr` must be valid for `domain_len`
/// readable bytes, and when `payload_len > 0`, `payload_ptr` must be valid for `payload_len`
/// readable bytes. `out32_ptr` must not alias input slices.
#[no_mangle]
pub unsafe extern "C" fn vl_domain_sha256(
    domain_ptr: *const u8,
    domain_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    out32_ptr: *mut u8,
) -> i32 {
    if domain_ptr.is_null() {
        return -1;
    }
    let (Some((dom_addr, dom_bytes)), Some((pay_addr, pay_bytes)), Some((o_addr, o_bytes))) = (
        valid_slice_span(domain_ptr, domain_len),
        valid_slice_span(payload_ptr, payload_len),
        valid_slice_span(out32_ptr as *const u8, 32),
    ) else {
        return -1;
    };
    if ranges_overlap(dom_addr, dom_bytes, o_addr, o_bytes)
        || ranges_overlap(pay_addr, pay_bytes, o_addr, o_bytes)
    {
        return -1;
    }
    let domain = if domain_len > 0 {
        slice::from_raw_parts(domain_ptr, domain_len)
    } else {
        &[]
    };
    let payload = if payload_len > 0 {
        slice::from_raw_parts(payload_ptr, payload_len)
    } else {
        &[]
    };
    match domain_sha256_bytes(domain, payload) {
        Ok(dg) => {
            slice::from_raw_parts_mut(out32_ptr, 32).copy_from_slice(&dg);
            0
        }
        Err(code) => code,
    }
}

// ============================================================================
// 2. Kleene K3 Guard Logic (0 = FALSE, 1 = UNKNOWN, 2 = TRUE)
// ============================================================================

#[inline]
pub const fn k3_not(a: u8) -> u8 {
    match a {
        0 => 2,
        1 => 1,
        2 => 0,
        _ => 255,
    }
}

#[inline]
pub const fn k3_and(a: u8, b: u8) -> u8 {
    if a > 2 || b > 2 {
        return 255;
    }
    if a < b {
        a
    } else {
        b
    }
}

#[inline]
pub const fn k3_or(a: u8, b: u8) -> u8 {
    if a > 2 || b > 2 {
        return 255;
    }
    if a > b {
        a
    } else {
        b
    }
}

#[no_mangle]
pub extern "C" fn vl_k3_eval(op: u8, a: u8, b: u8) -> u8 {
    match op {
        0 => k3_not(a),
        1 => k3_and(a, b),
        2 => k3_or(a, b),
        _ => 255,
    }
}

/// Three-valued interval threshold guard `[lo, hi] <= tau`:
/// - `2` (`TRUE`) if `hi <= tau`
/// - `0` (`FALSE`) if `lo > tau`
/// - `1` (`UNKNOWN`) if `lo <= tau < hi` (uncertainty never guesses!)
/// - `255` on invalid/NaN bounds or `lo > hi`.
#[no_mangle]
pub extern "C" fn vl_k3_guard_interval_f64(lo: f64, hi: f64, tau: f64) -> u8 {
    if !lo.is_finite() || !hi.is_finite() || !tau.is_finite() || lo > hi {
        return 255;
    }
    if hi <= tau {
        2
    } else if lo > tau {
        0
    } else {
        1
    }
}

// ============================================================================
// 3. Dual-Derivation Affine Orbit Jump (`O(log n)` over Z/mZ)
// ============================================================================

#[inline]
pub fn lcg_jump_monoid_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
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

#[inline]
pub fn lcg_jump_matrix_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
    if modulus < 2 {
        return 0;
    }
    let m = modulus as u128;
    // Homogeneous 2x2 upper-triangular matrix [[m00, m01], [0, 1]]
    let mut r00: u128 = 1;
    let mut r01: u128 = 0;
    let mut p00: u128 = (a as u128) % m;
    let mut p01: u128 = (c as u128) % m;
    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            // R = R * P: [[r00*p00, r00*p01 + r01], [0, 1]]
            let nr00 = (r00 * p00) % m;
            let nr01 = (r00 * p01 + r01) % m;
            r00 = nr00;
            r01 = nr01;
        }
        let np00 = (p00 * p00) % m;
        let np01 = (p00 * p01 + p01) % m;
        p00 = np00;
        p01 = np01;
        n >>= 1;
    }
    ((r00 * ((x0 as u128) % m) + r01) % m) as u64
}

#[no_mangle]
pub extern "C" fn vl_lcg_jump_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
    lcg_jump_monoid_u64(a, c, modulus, x0, steps)
}

/// Dual-derivation LCG jump cross-checking affine monoid squaring against homogeneous 2x2 matrix squaring.
///
/// # Safety
///
/// When non-null, `out_ptr` must be properly aligned and valid for writing one `u64`.
#[no_mangle]
pub unsafe extern "C" fn vl_lcg_jump_dual_u64(
    a: u64,
    c: u64,
    modulus: u64,
    x0: u64,
    steps: u64,
    out_ptr: *mut u64,
) -> i32 {
    if out_ptr.is_null() || !out_ptr.is_aligned() {
        return -1;
    }
    if modulus < 2 {
        return -2;
    }
    let y_monoid = lcg_jump_monoid_u64(a, c, modulus, x0, steps);
    let y_matrix = lcg_jump_matrix_u64(a, c, modulus, x0, steps);
    if y_monoid != y_matrix {
        return -3;
    }
    *out_ptr = y_monoid;
    0
}

// ============================================================================
// 4. Non-Linear Word32 Reversible Cubic Shear (`O(1)` Closed-Form & Inverse)
//    E_k(x) = (x + k * (x & 0xFFFF)^3) mod 2^32, valid iff 2^16 | k
// ============================================================================

#[inline]
pub const fn reversible_shear_jump_u32(x: u32, k: u32, steps: i64) -> Result<u32, i32> {
    if (k & 0xFFFF) != 0 {
        return Err(-2); // Non-bijective shear refused!
    }
    let low = (x & 0xFFFF) as u64;
    let cube = low.wrapping_mul(low).wrapping_mul(low) & 0xFFFF_FFFF;
    let steps_mod = (steps as i128).rem_euclid(1i128 << 32) as u64;
    let total_k = (k as u64).wrapping_mul(steps_mod) & 0xFFFF_FFFF;
    let delta = total_k.wrapping_mul(cube) & 0xFFFF_FFFF;
    Ok((x as u64).wrapping_add(delta) as u32)
}

/// Evaluate `steps` iterations (forward or inverse) of the bijective Word32 cubic shear `E_k`.
///
/// # Safety
///
/// When non-null, `out_ptr` must be properly aligned and valid for writing one `u32`.
#[no_mangle]
pub unsafe extern "C" fn vl_reversible_shear_jump_u32(
    x: u32,
    k: u32,
    steps: i64,
    out_ptr: *mut u32,
) -> i32 {
    if out_ptr.is_null() || !out_ptr.is_aligned() {
        return -1;
    }
    match reversible_shear_jump_u32(x, k, steps) {
        Ok(y) => {
            *out_ptr = y;
            0
        }
        Err(code) => code,
    }
}

// ============================================================================
// 5. Four-Russians SIMD-Friendly GF(2) Bit-Matrix Affine Engine (`w <= 1024`)
//    State `x` has `w = 64 * n_words` bits (`1 <= n_words <= 16`).
//    Column-major `a_cols` has `w * n_words` u64s: column `j` is `a_cols[j*W..(j+1)*W]`.
// ============================================================================

const MAX_GF2_WORDS: usize = 16;

/// Transpose a `w x w` (`w = 64 * n_words`) GF(2) bit-matrix between row-major and column-major.
pub fn gf2_transpose_u64(src: &[u64], n_words: usize, dst: &mut [u64]) -> i32 {
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let w = 64 * n_words;
    if src.len() < w * n_words || dst.len() < w * n_words {
        return -1;
    }
    for slot in &mut dst[..w * n_words] {
        *slot = 0;
    }
    for i in 0..w {
        let row = &src[i * n_words..(i + 1) * n_words];
        let i_word = i >> 6;
        let i_mask = 1u64 << (i & 63);
        for (u, &row_word) in row.iter().enumerate().take(n_words) {
            let mut bits = row_word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                let j = (u << 6) + b;
                dst[j * n_words + i_word] |= i_mask;
                bits &= bits - 1;
            }
        }
    }
    0
}

#[inline]
fn gf2_apply_col_major(a_cols: &[u64], b: &[u64], x: &[u64], n_words: usize, out: &mut [u64]) {
    out[..n_words].copy_from_slice(&b[..n_words]);
    for (u, &x_word) in x.iter().enumerate().take(n_words) {
        let mut bits = x_word;
        let base_j = u << 6;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let col = &a_cols[(base_j + tz) * n_words..(base_j + tz + 1) * n_words];
            for k in 0..n_words {
                out[k] ^= col[k];
            }
            bits &= bits - 1;
        }
    }
}

/// Const-generic SIMD-autovectorizable 8-bit Four-Russians composition for common widths (`W in {1,2,4,8}`).
#[inline]
fn gf2_compose_const<const W: usize>(
    a2_cols: &[[u64; W]],
    b2: &[u64; W],
    a1_cols: &[[u64; W]],
    b1: &[u64; W],
    out_cols: &mut [[u64; W]],
    out_b: &mut [u64; W],
) {
    let w = 64 * W;
    for slot in &mut out_cols[..w] {
        *slot = [0u64; W];
    }
    *out_b = *b2;

    let mut lut = [[0u64; W]; 256];

    for word_idx in 0..W {
        let b1_word = b1[word_idx];
        for byte_idx in 0..8usize {
            let byte_shift = byte_idx << 3;
            let base_bit = (word_idx << 6) + (byte_idx << 3);

            lut[0] = [0u64; W];
            for bit in 0..8usize {
                let step = 1usize << bit;
                let col = a2_cols[base_bit + bit];
                let (lo, hi) = lut.split_at_mut(step);
                for prev in 0..step {
                    let mut acc = lo[prev];
                    for u in 0..W {
                        acc[u] ^= col[u];
                    }
                    hi[prev] = acc;
                }
            }

            for k in 0..w {
                let byte_val = ((a1_cols[k][word_idx] >> byte_shift) & 0xFF) as usize;
                let src = lut[byte_val];
                let dst = &mut out_cols[k];
                for u in 0..W {
                    dst[u] ^= src[u];
                }
            }

            let b_byte = ((b1_word >> byte_shift) & 0xFF) as usize;
            let src_b = lut[b_byte];
            for u in 0..W {
                out_b[u] ^= src_b[u];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gf2_compose_w8_avx2(
    a2_cols: &[[u64; 8]],
    b2: &[u64; 8],
    a1_cols: &[[u64; 8]],
    b1: &[u64; 8],
    out_cols: &mut [[u64; 8]],
    out_b: &mut [u64; 8],
) {
    use core::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    for k in 0..512usize {
        let p = out_cols.as_mut_ptr().add(k) as *mut __m256i;
        _mm256_storeu_si256(p, zero);
        _mm256_storeu_si256(p.add(1), zero);
    }
    *out_b = *b2;

    // 16 nibble tables per 64-bit word: 16 * 16 * 64B = 16 KiB total -> 100% resident in L1D cache!
    let mut lut_lo = [[zero; 16]; 16];
    let mut lut_hi = [[zero; 16]; 16];

    for (word_idx, &bw) in b1.iter().enumerate() {
        for nib in 0..16usize {
            let base_col = (word_idx << 6) + (nib << 2);
            let tbl_lo = lut_lo.get_unchecked_mut(nib);
            let tbl_hi = lut_hi.get_unchecked_mut(nib);
            *tbl_lo.get_unchecked_mut(0) = zero;
            *tbl_hi.get_unchecked_mut(0) = zero;
            for bit in 0..4usize {
                let step = 1usize << bit;
                let c_ptr = a2_cols.as_ptr().add(base_col + bit) as *const __m256i;
                let c_lo = _mm256_loadu_si256(c_ptr);
                let c_hi = _mm256_loadu_si256(c_ptr.add(1));
                for prev in 0..step {
                    let prev_lo = *tbl_lo.get_unchecked(prev);
                    let prev_hi = *tbl_hi.get_unchecked(prev);
                    *tbl_lo.get_unchecked_mut(step + prev) = _mm256_xor_si256(prev_lo, c_lo);
                    *tbl_hi.get_unchecked_mut(step + prev) = _mm256_xor_si256(prev_hi, c_hi);
                }
            }
        }

        for k in 0..512usize {
            let w = (*a1_cols.get_unchecked(k))[word_idx];
            if w == 0 {
                continue;
            }
            let p = out_cols.as_mut_ptr().add(k) as *mut __m256i;
            let mut acc_lo = _mm256_loadu_si256(p);
            let mut acc_hi = _mm256_loadu_si256(p.add(1));
            for nib in 0..16usize {
                let idx = ((w >> (nib << 2)) & 0xF) as usize;
                acc_lo = _mm256_xor_si256(acc_lo, *lut_lo.get_unchecked(nib).get_unchecked(idx));
                acc_hi = _mm256_xor_si256(acc_hi, *lut_hi.get_unchecked(nib).get_unchecked(idx));
            }
            _mm256_storeu_si256(p, acc_lo);
            _mm256_storeu_si256(p.add(1), acc_hi);
        }

        if bw != 0 {
            let ob_ptr = out_b.as_mut_ptr() as *mut __m256i;
            let mut acc_lo = _mm256_loadu_si256(ob_ptr);
            let mut acc_hi = _mm256_loadu_si256(ob_ptr.add(1));
            for nib in 0..16usize {
                let idx = ((bw >> (nib << 2)) & 0xF) as usize;
                acc_lo = _mm256_xor_si256(acc_lo, *lut_lo.get_unchecked(nib).get_unchecked(idx));
                acc_hi = _mm256_xor_si256(acc_hi, *lut_hi.get_unchecked(nib).get_unchecked(idx));
            }
            _mm256_storeu_si256(ob_ptr, acc_lo);
            _mm256_storeu_si256(ob_ptr.add(1), acc_hi);
        }
    }
}

/// Compose `(A2, b2) o (A1, b1) = (A2 * A1, A2 * b1 ^ b2)` using 8-bit Four-Russians lookup tables.
pub fn gf2_compose_four_russians(
    a2_cols: &[u64],
    b2: &[u64],
    a1_cols: &[u64],
    b1: &[u64],
    n_words: usize,
    out_cols: &mut [u64],
    out_b: &mut [u64],
) {
    match n_words {
        1 => unsafe {
            gf2_compose_const::<1>(
                slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 1], 64),
                &*(b2.as_ptr() as *const [u64; 1]),
                slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 1], 64),
                &*(b1.as_ptr() as *const [u64; 1]),
                slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 1], 64),
                &mut *(out_b.as_mut_ptr() as *mut [u64; 1]),
            );
            return;
        },
        2 => unsafe {
            gf2_compose_const::<2>(
                slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 2], 128),
                &*(b2.as_ptr() as *const [u64; 2]),
                slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 2], 128),
                &*(b1.as_ptr() as *const [u64; 2]),
                slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 2], 128),
                &mut *(out_b.as_mut_ptr() as *mut [u64; 2]),
            );
            return;
        },
        4 => unsafe {
            gf2_compose_const::<4>(
                slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 4], 256),
                &*(b2.as_ptr() as *const [u64; 4]),
                slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 4], 256),
                &*(b1.as_ptr() as *const [u64; 4]),
                slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 4], 256),
                &mut *(out_b.as_mut_ptr() as *mut [u64; 4]),
            );
            return;
        },
        8 => unsafe {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    gf2_compose_w8_avx2(
                        slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 8], 512),
                        &*(b2.as_ptr() as *const [u64; 8]),
                        slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 8], 512),
                        &*(b1.as_ptr() as *const [u64; 8]),
                        slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 8], 512),
                        &mut *(out_b.as_mut_ptr() as *mut [u64; 8]),
                    );
                    return;
                }
            }
            gf2_compose_const::<8>(
                slice::from_raw_parts(a2_cols.as_ptr() as *const [u64; 8], 512),
                &*(b2.as_ptr() as *const [u64; 8]),
                slice::from_raw_parts(a1_cols.as_ptr() as *const [u64; 8], 512),
                &*(b1.as_ptr() as *const [u64; 8]),
                slice::from_raw_parts_mut(out_cols.as_mut_ptr() as *mut [u64; 8], 512),
                &mut *(out_b.as_mut_ptr() as *mut [u64; 8]),
            );
            return;
        },
        _ => {}
    }

    let w = 64 * n_words;
    for slot in &mut out_cols[..w * n_words] {
        *slot = 0;
    }
    out_b[..n_words].copy_from_slice(&b2[..n_words]);

    let mut lut = [[0u64; MAX_GF2_WORDS]; 256];
    let n_bytes = 8 * n_words;

    for g in 0..n_bytes {
        let word_idx = g >> 3;
        let byte_shift = (g & 7) << 3;
        let base_bit = g << 3;

        for bit in 0..8usize {
            let step = 1usize << bit;
            let col = &a2_cols[(base_bit + bit) * n_words..(base_bit + bit + 1) * n_words];
            let (lo, hi) = lut.split_at_mut(step);
            for prev in 0..step {
                for u in 0..n_words {
                    hi[prev][u] = lo[prev][u] ^ col[u];
                }
            }
        }

        for k in 0..w {
            let byte_val = ((a1_cols[k * n_words + word_idx] >> byte_shift) & 0xFF) as usize;
            if byte_val != 0 {
                let src_row = &lut[byte_val];
                let dst_col = &mut out_cols[k * n_words..(k + 1) * n_words];
                for u in 0..n_words {
                    dst_col[u] ^= src_row[u];
                }
            }
        }

        let b_byte = ((b1[word_idx] >> byte_shift) & 0xFF) as usize;
        if b_byte != 0 {
            let src_row = &lut[b_byte];
            for u in 0..n_words {
                out_b[u] ^= src_row[u];
            }
        }
    }
}

/// Compute the full operator power `(A^{(steps)}, b^{(steps)})` over `F_2^w` via MSB-to-LSB Four-Russians binary squaring.
pub fn gf2_operator_pow_col_major(
    a_cols: &[u64],
    b: &[u64],
    n_words: usize,
    steps: u64,
    out_cols: &mut [u64],
    out_b: &mut [u64],
) -> i32 {
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let w = 64 * n_words;
    let mat_len = w * n_words;
    if a_cols.len() < mat_len
        || out_cols.len() < mat_len
        || b.len() < n_words
        || out_b.len() < n_words
    {
        return -1;
    }
    if steps == 0 {
        for slot in &mut out_cols[..mat_len] {
            *slot = 0;
        }
        for j in 0..w {
            out_cols[j * n_words + (j >> 6)] = 1u64 << (j & 63);
        }
        for slot in &mut out_b[..n_words] {
            *slot = 0;
        }
        return 0;
    }
    out_cols[..mat_len].copy_from_slice(&a_cols[..mat_len]);
    out_b[..n_words].copy_from_slice(&b[..n_words]);
    if steps == 1 {
        return 0;
    }

    let mut stack_tmp = [0u64; 512 * 8];
    let mut heap_tmp = if mat_len > 512 * 8 {
        vec![0u64; mat_len]
    } else {
        Vec::new()
    };
    let tmp_a: &mut [u64] = if mat_len <= 512 * 8 {
        &mut stack_tmp[..mat_len]
    } else {
        &mut heap_tmp[..mat_len]
    };
    let mut tmp_b = [0u64; MAX_GF2_WORDS];

    let top_bit = 63 - steps.leading_zeros();
    for bit in (0..top_bit).rev() {
        gf2_compose_four_russians(
            &out_cols[..mat_len],
            &out_b[..n_words],
            &out_cols[..mat_len],
            &out_b[..n_words],
            n_words,
            tmp_a,
            &mut tmp_b[..n_words],
        );
        if ((steps >> bit) & 1) == 1 {
            gf2_compose_four_russians(
                &a_cols[..mat_len],
                &b[..n_words],
                tmp_a,
                &tmp_b[..n_words],
                n_words,
                &mut out_cols[..mat_len],
                &mut out_b[..n_words],
            );
        } else {
            out_cols[..mat_len].copy_from_slice(tmp_a);
            out_b[..n_words].copy_from_slice(&tmp_b[..n_words]);
        }
    }
    0
}

/// Compute `(A^{(steps)}, b^{(steps)})` over `F_2^(64 * n_words)` in column-major layout.
///
/// # Safety
///
/// For `1 <= n_words <= 16`, `a_cols_ptr` and `out_cols_ptr` must be valid for
/// `64 * n_words * n_words` aligned `u64` elements, `b_ptr` and `out_b_ptr` must be valid for
/// `n_words` aligned `u64` elements, and output pointers must not alias input slices or each other.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_operator_pow_u64(
    a_cols_ptr: *const u64,
    b_ptr: *const u64,
    n_words: usize,
    steps: u64,
    out_cols_ptr: *mut u64,
    out_b_ptr: *mut u64,
) -> i32 {
    if a_cols_ptr.is_null() || b_ptr.is_null() || out_cols_ptr.is_null() || out_b_ptr.is_null() {
        return -1;
    }
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let mat_len = 64 * n_words * n_words;
    let (
        Some((a_addr, a_bytes)),
        Some((b_addr, b_bytes)),
        Some((oc_addr, oc_bytes)),
        Some((ob_addr, ob_bytes)),
    ) = (
        valid_slice_span(a_cols_ptr, mat_len),
        valid_slice_span(b_ptr, n_words),
        valid_slice_span(out_cols_ptr as *const u64, mat_len),
        valid_slice_span(out_b_ptr as *const u64, n_words),
    )
    else {
        return -1;
    };
    if ranges_overlap(oc_addr, oc_bytes, a_addr, a_bytes)
        || ranges_overlap(oc_addr, oc_bytes, b_addr, b_bytes)
        || ranges_overlap(ob_addr, ob_bytes, a_addr, a_bytes)
        || ranges_overlap(ob_addr, ob_bytes, b_addr, b_bytes)
        || ranges_overlap(oc_addr, oc_bytes, ob_addr, ob_bytes)
    {
        return -1;
    }
    gf2_operator_pow_col_major(
        slice::from_raw_parts(a_cols_ptr, mat_len),
        slice::from_raw_parts(b_ptr, n_words),
        n_words,
        steps,
        slice::from_raw_parts_mut(out_cols_ptr, mat_len),
        slice::from_raw_parts_mut(out_b_ptr, n_words),
    )
}

/// Symmetric Rust iterative baseline: execute `x <- A*x ^ b` step-by-step `steps` times.
pub fn gf2_affine_steps_col_major(
    a_cols: &[u64],
    b: &[u64],
    x0: &[u64],
    n_words: usize,
    steps: u64,
    out: &mut [u64],
) -> i32 {
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let w = 64 * n_words;
    if a_cols.len() < w * n_words || b.len() < n_words || x0.len() < n_words || out.len() < n_words
    {
        return -1;
    }
    let mut cur = [0u64; MAX_GF2_WORDS];
    let mut nxt = [0u64; MAX_GF2_WORDS];
    cur[..n_words].copy_from_slice(&x0[..n_words]);
    for _ in 0..steps {
        gf2_apply_col_major(a_cols, b, &cur[..n_words], n_words, &mut nxt[..n_words]);
        cur[..n_words].copy_from_slice(&nxt[..n_words]);
    }
    out[..n_words].copy_from_slice(&cur[..n_words]);
    0
}

/// Logarithmic Four-Russians GF(2) affine jump: evaluate `(A, b)^steps (x0)` in `O(w^2 / 8 * log2(steps))`.
pub fn gf2_affine_pow_col_major(
    a_cols: &[u64],
    b: &[u64],
    x0: &[u64],
    n_words: usize,
    steps: u64,
    out: &mut [u64],
) -> i32 {
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let w = 64 * n_words;
    if a_cols.len() < w * n_words || b.len() < n_words || x0.len() < n_words || out.len() < n_words
    {
        return -1;
    }
    if steps == 0 {
        out[..n_words].copy_from_slice(&x0[..n_words]);
        return 0;
    }
    if steps == 1 {
        gf2_apply_col_major(a_cols, b, x0, n_words, out);
        return 0;
    }

    let mat_len = w * n_words;
    let mut stack_cur = [0u64; 512 * 8];
    let mut stack_nxt = [0u64; 512 * 8];
    let mut heap_cur = if mat_len > 512 * 8 {
        vec![0u64; mat_len]
    } else {
        Vec::new()
    };
    let mut heap_nxt = if mat_len > 512 * 8 {
        vec![0u64; mat_len]
    } else {
        Vec::new()
    };
    let mut cur_a: &mut [u64] = if mat_len <= 512 * 8 {
        &mut stack_cur[..mat_len]
    } else {
        &mut heap_cur[..mat_len]
    };
    let mut nxt_a: &mut [u64] = if mat_len <= 512 * 8 {
        &mut stack_nxt[..mat_len]
    } else {
        &mut heap_nxt[..mat_len]
    };
    cur_a.copy_from_slice(&a_cols[..mat_len]);
    let mut cur_b = [0u64; MAX_GF2_WORDS];
    cur_b[..n_words].copy_from_slice(&b[..n_words]);
    let mut nxt_b = [0u64; MAX_GF2_WORDS];

    let mut state = [0u64; MAX_GF2_WORDS];
    state[..n_words].copy_from_slice(&x0[..n_words]);
    let mut next_state = [0u64; MAX_GF2_WORDS];

    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            gf2_apply_col_major(
                cur_a,
                &cur_b[..n_words],
                &state[..n_words],
                n_words,
                &mut next_state[..n_words],
            );
            state[..n_words].copy_from_slice(&next_state[..n_words]);
        }
        n >>= 1;
        if n > 0 {
            gf2_compose_four_russians(
                cur_a,
                &cur_b[..n_words],
                cur_a,
                &cur_b[..n_words],
                n_words,
                nxt_a,
                &mut nxt_b[..n_words],
            );
            core::mem::swap(&mut cur_a, &mut nxt_a);
            cur_b[..n_words].copy_from_slice(&nxt_b[..n_words]);
        }
    }
    out[..n_words].copy_from_slice(&state[..n_words]);
    0
}

/// Symmetric native Rust byte-program executor (`O(cycles * ops.len())`).
/// Each `u32` op encodes `opcode | (dst << 8) | (arg << 16)`:
/// `0=xor, 1=xor_const, 2=rotl, 3=rotr, 4=swap, 5=copy, 6=and_const, 7=or_const, 8=set`.
pub fn gf2_byte_program_exec(ops: &[u32], initial: &[u8], cycles: u64, out: &mut [u8]) -> i32 {
    let size = initial.len();
    if size == 0 || size > 128 || out.len() < size {
        return -1;
    }
    let mut buf = [0u8; 128];
    buf[..size].copy_from_slice(initial);
    for &ins in ops {
        let op = ins & 0xFF;
        let d = ((ins >> 8) & 0xFF) as usize;
        let a = ((ins >> 16) & 0xFF) as usize;
        if d >= size || ((op == 0 || op == 4 || op == 5) && a >= size) || op > 8 {
            return -2;
        }
    }
    for _ in 0..cycles {
        for &ins in ops {
            let op = ins & 0xFF;
            let d = ((ins >> 8) & 0xFF) as usize;
            let a = ((ins >> 16) & 0xFF) as usize;
            match op {
                0 => buf[d] ^= buf[a],
                1 => buf[d] ^= a as u8,
                2 => buf[d] = buf[d].rotate_left((a & 7) as u32),
                3 => buf[d] = buf[d].rotate_right((a & 7) as u32),
                4 => buf.swap(d, a),
                5 => buf[d] = buf[a],
                6 => buf[d] &= a as u8,
                7 => buf[d] |= a as u8,
                8 => buf[d] = a as u8,
                _ => return -2,
            }
        }
    }
    out[..size].copy_from_slice(&buf[..size]);
    0
}

/// Execute `cycles` iterations of a packed byte-program over `size_bytes` (`1..=128`) bytes.
///
/// # Safety
///
/// When `n_ops > 0`, `ops_ptr` must be valid for `n_ops` aligned `u32` instructions.
/// `initial_ptr` and `out_ptr` must be valid for `size_bytes` readable/writable bytes and must not alias.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_byte_program_exec(
    ops_ptr: *const u32,
    n_ops: usize,
    initial_ptr: *const u8,
    size_bytes: usize,
    cycles: u64,
    out_ptr: *mut u8,
) -> i32 {
    if (n_ops > 0 && ops_ptr.is_null()) || initial_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    if size_bytes == 0 || size_bytes > 128 {
        return -2;
    }
    let (Some((op_addr, op_bytes)), Some((in_addr, in_bytes)), Some((o_addr, o_bytes))) = (
        valid_slice_span(ops_ptr, n_ops),
        valid_slice_span(initial_ptr, size_bytes),
        valid_slice_span(out_ptr as *const u8, size_bytes),
    ) else {
        return -1;
    };
    if ranges_overlap(o_addr, o_bytes, op_addr, op_bytes)
        || ranges_overlap(o_addr, o_bytes, in_addr, in_bytes)
    {
        return -1;
    }
    let ops = if n_ops > 0 {
        slice::from_raw_parts(ops_ptr, n_ops)
    } else {
        &[]
    };
    let initial = slice::from_raw_parts(initial_ptr, size_bytes);
    let out = slice::from_raw_parts_mut(out_ptr, size_bytes);
    gf2_byte_program_exec(ops, initial, cycles, out)
}

/// Transpose a `(64 * n_words) x (64 * n_words)` GF(2) bit-matrix between row-major and column-major.
///
/// # Safety
///
/// For `1 <= n_words <= 16`, `src_ptr` and `dst_ptr` must be valid for `64 * n_words * n_words`
/// aligned `u64` elements and must not overlap.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_transpose_u64(
    src_ptr: *const u64,
    n_words: usize,
    dst_ptr: *mut u64,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() {
        return -1;
    }
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let len = 64 * n_words * n_words;
    let (Some((s_addr, s_bytes)), Some((d_addr, d_bytes))) = (
        valid_slice_span(src_ptr, len),
        valid_slice_span(dst_ptr as *const u64, len),
    ) else {
        return -1;
    };
    if ranges_overlap(s_addr, s_bytes, d_addr, d_bytes) {
        return -1;
    }
    gf2_transpose_u64(
        slice::from_raw_parts(src_ptr, len),
        n_words,
        slice::from_raw_parts_mut(dst_ptr, len),
    )
}

/// Execute `steps` iterative applications of `x <- A*x ^ b` over `F_2^(64 * n_words)`.
///
/// # Safety
///
/// For `1 <= n_words <= 16`, `a_cols_ptr` must be valid for `64 * n_words * n_words` aligned `u64`s,
/// `b_ptr`, `x0_ptr`, and `out_ptr` must be valid for `n_words` aligned `u64`s, and `out_ptr`
/// must not alias input slices.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_affine_steps_u64(
    a_cols_ptr: *const u64,
    b_ptr: *const u64,
    x0_ptr: *const u64,
    n_words: usize,
    steps: u64,
    out_ptr: *mut u64,
) -> i32 {
    if a_cols_ptr.is_null() || b_ptr.is_null() || x0_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let mat_len = 64 * n_words * n_words;
    let (
        Some((a_addr, a_bytes)),
        Some((b_addr, b_bytes)),
        Some((x_addr, x_bytes)),
        Some((o_addr, o_bytes)),
    ) = (
        valid_slice_span(a_cols_ptr, mat_len),
        valid_slice_span(b_ptr, n_words),
        valid_slice_span(x0_ptr, n_words),
        valid_slice_span(out_ptr as *const u64, n_words),
    )
    else {
        return -1;
    };
    if ranges_overlap(o_addr, o_bytes, a_addr, a_bytes)
        || ranges_overlap(o_addr, o_bytes, b_addr, b_bytes)
        || ranges_overlap(o_addr, o_bytes, x_addr, x_bytes)
    {
        return -1;
    }
    gf2_affine_steps_col_major(
        slice::from_raw_parts(a_cols_ptr, mat_len),
        slice::from_raw_parts(b_ptr, n_words),
        slice::from_raw_parts(x0_ptr, n_words),
        n_words,
        steps,
        slice::from_raw_parts_mut(out_ptr, n_words),
    )
}

/// Evaluate `(A, b)^steps (x0)` over `F_2^(64 * n_words)` via Four-Russians binary squaring.
///
/// # Safety
///
/// For `1 <= n_words <= 16`, `a_cols_ptr` must be valid for `64 * n_words * n_words` aligned `u64`s,
/// `b_ptr`, `x0_ptr`, and `out_ptr` must be valid for `n_words` aligned `u64`s, and `out_ptr`
/// must not alias input slices.
#[no_mangle]
pub unsafe extern "C" fn vl_gf2_affine_pow_u64(
    a_cols_ptr: *const u64,
    b_ptr: *const u64,
    x0_ptr: *const u64,
    n_words: usize,
    steps: u64,
    out_ptr: *mut u64,
) -> i32 {
    if a_cols_ptr.is_null() || b_ptr.is_null() || x0_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    if n_words == 0 || n_words > MAX_GF2_WORDS {
        return -2;
    }
    let mat_len = 64 * n_words * n_words;
    let (
        Some((a_addr, a_bytes)),
        Some((b_addr, b_bytes)),
        Some((x_addr, x_bytes)),
        Some((o_addr, o_bytes)),
    ) = (
        valid_slice_span(a_cols_ptr, mat_len),
        valid_slice_span(b_ptr, n_words),
        valid_slice_span(x0_ptr, n_words),
        valid_slice_span(out_ptr as *const u64, n_words),
    )
    else {
        return -1;
    };
    if ranges_overlap(o_addr, o_bytes, a_addr, a_bytes)
        || ranges_overlap(o_addr, o_bytes, b_addr, b_bytes)
        || ranges_overlap(o_addr, o_bytes, x_addr, x_bytes)
    {
        return -1;
    }
    gf2_affine_pow_col_major(
        slice::from_raw_parts(a_cols_ptr, mat_len),
        slice::from_raw_parts(b_ptr, n_words),
        slice::from_raw_parts(x0_ptr, n_words),
        n_words,
        steps,
        slice::from_raw_parts_mut(out_ptr, n_words),
    )
}

// ============================================================================
// 6. Contiguous Zero-Copy Numerical, Dequantization, Manifold & Stream Kernels
// ============================================================================

#[inline]
fn rms_norm_f32_scalar(
    rows: usize,
    cols: usize,
    x: &[f32],
    w: &[f32],
    eps: f32,
    out: &mut [f32],
) -> i32 {
    let mut w_check = 0.0_f32;
    for &wv in w {
        w_check += wv * 0.0_f32;
    }
    if !w_check.is_finite() {
        return -2;
    }
    let inv_cols = 1.0_f64 / (cols as f64);
    let eps64 = eps as f64;
    for r in 0..rows {
        let row_in = &x[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let mut sum_sq = 0.0_f64;
        for &v in row_in {
            let vd = v as f64;
            sum_sq += vd * vd;
        }
        if !sum_sq.is_finite() {
            return -2;
        }
        let denom = (sum_sq * inv_cols + eps64).sqrt();
        let inv_denom = if denom > 0.0 {
            1.0_f64 / denom
        } else {
            0.0_f64
        };
        let mut out_check = 0.0_f32;
        if (1e-30_f64..=1e30_f64).contains(&denom) {
            let scale = inv_denom as f32;
            for ((&xi, &wi), dst) in row_in.iter().zip(w.iter()).zip(row_out.iter_mut()) {
                let y = (xi * scale) * wi;
                *dst = y;
                out_check += y * 0.0_f32;
            }
        } else {
            for ((&xi, &wi), dst) in row_in.iter().zip(w.iter()).zip(row_out.iter_mut()) {
                let y = (((xi as f64) * inv_denom) * (wi as f64)) as f32;
                *dst = y;
                out_check += y * 0.0_f32;
            }
        }
        if !out_check.is_finite() {
            return -2;
        }
    }
    0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_f32_avx2(
    rows: usize,
    cols: usize,
    x: &[f32],
    w: &[f32],
    eps: f32,
    out: &mut [f32],
) -> i32 {
    use core::arch::x86_64::*;

    let mut w_nan_acc = _mm256_setzero_ps();
    let mut cw = 0usize;
    while cw + 8 <= cols {
        let vw = _mm256_loadu_ps(w.as_ptr().add(cw));
        w_nan_acc = _mm256_fmadd_ps(vw, _mm256_setzero_ps(), w_nan_acc);
        cw += 8;
    }
    let mut w_lane = [0.0f32; 8];
    _mm256_storeu_ps(w_lane.as_mut_ptr(), w_nan_acc);
    let mut w_chk = w_lane.iter().sum::<f32>();
    for &wv in &w[cw..] {
        w_chk += wv * 0.0_f32;
    }
    if !w_chk.is_finite() {
        return -2;
    }

    let inv_cols = 1.0_f64 / (cols as f64);
    let eps64 = eps as f64;
    let zero_v = _mm256_setzero_ps();

    for r in 0..rows {
        let row_ptr = x.as_ptr().add(r * cols);
        let out_ptr = out.as_mut_ptr().add(r * cols);

        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();
        let mut c = 0usize;
        while c + 16 <= cols {
            let v0 = _mm256_loadu_ps(row_ptr.add(c));
            let v1 = _mm256_loadu_ps(row_ptr.add(c + 8));
            let v0_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v0));
            let v0_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v0, 1));
            let v1_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v1));
            let v1_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v1, 1));
            acc0 = _mm256_fmadd_pd(v0_lo, v0_lo, acc0);
            acc1 = _mm256_fmadd_pd(v0_hi, v0_hi, acc1);
            acc2 = _mm256_fmadd_pd(v1_lo, v1_lo, acc2);
            acc3 = _mm256_fmadd_pd(v1_hi, v1_hi, acc3);
            c += 16;
        }
        let sum01 = _mm256_add_pd(acc0, acc1);
        let sum23 = _mm256_add_pd(acc2, acc3);
        let mut sum_vec = _mm256_add_pd(sum01, sum23);
        while c + 4 <= cols {
            let v = _mm_loadu_ps(row_ptr.add(c));
            let vd = _mm256_cvtps_pd(v);
            sum_vec = _mm256_fmadd_pd(vd, vd, sum_vec);
            c += 4;
        }
        let mut lanes = [0.0f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), sum_vec);
        let mut sum_sq = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        while c < cols {
            let v = *row_ptr.add(c) as f64;
            sum_sq += v * v;
            c += 1;
        }
        if !sum_sq.is_finite() {
            return -2;
        }

        let denom = (sum_sq * inv_cols + eps64).sqrt();
        let inv_denom = if denom > 0.0 {
            1.0_f64 / denom
        } else {
            0.0_f64
        };
        let w_ptr = w.as_ptr();

        if !(1e-30_f64..=1e30_f64).contains(&denom) {
            let mut out_chk = 0.0_f32;
            for k in 0..cols {
                let y = (((*row_ptr.add(k) as f64) * inv_denom) * (*w_ptr.add(k) as f64)) as f32;
                *out_ptr.add(k) = y;
                out_chk += y * 0.0_f32;
            }
            if !out_chk.is_finite() {
                return -2;
            }
            continue;
        }

        let scale = inv_denom as f32;
        let vscale = _mm256_set1_ps(scale);
        let mut out_nan_acc = _mm256_setzero_ps();

        let mut k = 0usize;
        while k + 16 <= cols {
            let x0 = _mm256_loadu_ps(row_ptr.add(k));
            let x1 = _mm256_loadu_ps(row_ptr.add(k + 8));
            let w0 = _mm256_loadu_ps(w_ptr.add(k));
            let w1 = _mm256_loadu_ps(w_ptr.add(k + 8));
            let y0 = _mm256_mul_ps(_mm256_mul_ps(x0, vscale), w0);
            let y1 = _mm256_mul_ps(_mm256_mul_ps(x1, vscale), w1);
            _mm256_storeu_ps(out_ptr.add(k), y0);
            _mm256_storeu_ps(out_ptr.add(k + 8), y1);
            out_nan_acc = _mm256_fmadd_ps(y0, zero_v, out_nan_acc);
            out_nan_acc = _mm256_fmadd_ps(y1, zero_v, out_nan_acc);
            k += 16;
        }
        let mut out_lanes = [0.0f32; 8];
        _mm256_storeu_ps(out_lanes.as_mut_ptr(), out_nan_acc);
        let mut out_chk = out_lanes.iter().sum::<f32>();
        while k < cols {
            let y = (*row_ptr.add(k) * scale) * (*w_ptr.add(k));
            *out_ptr.add(k) = y;
            out_chk += y * 0.0_f32;
            k += 1;
        }
        if !out_chk.is_finite() {
            return -2;
        }
    }
    0
}

/// Contiguous row-wise FP32 RMSNorm with FP64-widened AVX2+FMA dispatch and zero-branch inner loops.
///
/// # Safety
///
/// `w_ptr` must be valid for `cols` aligned `f32` elements. When `rows > 0`, `x_ptr` and `out_ptr`
/// must be valid for `rows * cols` aligned `f32` elements and `out_ptr` must not alias `x_ptr` or `w_ptr`.
#[no_mangle]
pub unsafe extern "C" fn vl_rms_norm_f32(
    rows: usize,
    cols: usize,
    x_ptr: *const f32,
    w_ptr: *const f32,
    eps: f32,
    out_ptr: *mut f32,
) -> i32 {
    if cols == 0 || (rows > 0 && (x_ptr.is_null() || out_ptr.is_null())) || w_ptr.is_null() {
        return -1;
    }
    let Some(elems) = rows.checked_mul(cols) else {
        return -1;
    };
    let (Some((x_addr, x_bytes)), Some((w_addr, w_bytes)), Some((o_addr, o_bytes))) = (
        valid_slice_span(x_ptr, elems),
        valid_slice_span(w_ptr, cols),
        valid_slice_span(out_ptr as *const f32, elems),
    ) else {
        return -1;
    };
    if ranges_overlap(o_addr, o_bytes, x_addr, x_bytes)
        || ranges_overlap(o_addr, o_bytes, w_addr, w_bytes)
    {
        return -1;
    }
    if !eps.is_finite() || eps < 0.0 {
        return -2;
    }
    let x = if elems > 0 {
        slice::from_raw_parts(x_ptr, elems)
    } else {
        &[]
    };
    let w = slice::from_raw_parts(w_ptr, cols);
    let out = if elems > 0 {
        slice::from_raw_parts_mut(out_ptr, elems)
    } else {
        &mut []
    };

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return rms_norm_f32_avx2(rows, cols, x, w, eps, out);
        }
    }
    rms_norm_f32_scalar(rows, cols, x, w, eps, out)
}

/// Contiguous centered RMSNorm (`(x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps) * (1 + w)`).
///
/// # Safety
///
/// `w_ptr` must be valid for `cols` aligned `f32` elements. When `rows > 0`, `x_ptr` and `out_ptr`
/// must be valid for `rows * cols` aligned `f32` elements and `out_ptr` must not alias `x_ptr` or `w_ptr`.
#[no_mangle]
pub unsafe extern "C" fn vl_centered_rms_norm_f32(
    rows: usize,
    cols: usize,
    x_ptr: *const f32,
    w_ptr: *const f32,
    eps: f32,
    unit_offset: i32,
    out_ptr: *mut f32,
) -> i32 {
    if cols == 0 || (rows > 0 && (x_ptr.is_null() || out_ptr.is_null())) || w_ptr.is_null() {
        return -1;
    }
    let Some(elems) = rows.checked_mul(cols) else {
        return -1;
    };
    let (Some((x_addr, x_bytes)), Some((w_addr, w_bytes)), Some((o_addr, o_bytes))) = (
        valid_slice_span(x_ptr, elems),
        valid_slice_span(w_ptr, cols),
        valid_slice_span(out_ptr as *const f32, elems),
    ) else {
        return -1;
    };
    if ranges_overlap(o_addr, o_bytes, x_addr, x_bytes)
        || ranges_overlap(o_addr, o_bytes, w_addr, w_bytes)
    {
        return -1;
    }
    if !eps.is_finite() || eps < 0.0 {
        return -2;
    }
    let x = if elems > 0 {
        slice::from_raw_parts(x_ptr, elems)
    } else {
        &[]
    };
    let w = slice::from_raw_parts(w_ptr, cols);
    if w.iter().any(|v| !v.is_finite()) {
        return -2;
    }
    let out = if elems > 0 {
        slice::from_raw_parts_mut(out_ptr, elems)
    } else {
        &mut []
    };
    let inv_cols = 1.0_f64 / (cols as f64);
    let eps64 = eps as f64;
    let offset = if unit_offset != 0 { 1.0_f64 } else { 0.0_f64 };

    for r in 0..rows {
        let row_in = &x[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let mut sum = 0.0_f64;
        for &v in row_in {
            sum += v as f64;
        }
        if !sum.is_finite() {
            return -2;
        }
        let mean = sum * inv_cols;
        let mut sum_sq = 0.0_f64;
        for &v in row_in {
            let d = (v as f64) - mean;
            sum_sq += d * d;
        }
        let denom = (sum_sq * inv_cols + eps64).sqrt();
        let scale = if denom > 0.0 {
            1.0_f64 / denom
        } else {
            0.0_f64
        };
        for ((&xi, &wi), dst) in row_in.iter().zip(w.iter()).zip(row_out.iter_mut()) {
            let y = (((xi as f64) - mean) * scale * (offset + (wi as f64))) as f32;
            if !y.is_finite() {
                return -2;
            }
            *dst = y;
        }
    }
    0
}

/// StructuralLinearOperator sufficient-statistic contraction in `O(rows + cols + rows * period)`.
///
/// # Safety
///
/// When `period > 0`, `orbit_ptr` must be valid for `period` aligned `f64`s; when `cols > 0`,
/// `x_ptr` must be valid for `cols` aligned `f64`s; when `rows > 0`, `out_ptr` must be valid for
/// `rows` aligned `f64`s and must not alias `orbit_ptr` or `x_ptr`.
#[no_mangle]
pub unsafe extern "C" fn vl_bilinear_periodic_matvec_f64(
    rows: usize,
    cols: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
    orbit_ptr: *const f64,
    period: usize,
    stride: usize,
    x_ptr: *const f64,
    out_ptr: *mut f64,
) -> i32 {
    if (cols > 0 && x_ptr.is_null()) || (rows > 0 && out_ptr.is_null()) {
        return -1;
    }
    if period > 0 && orbit_ptr.is_null() {
        return -2;
    }
    let (Some((orb_addr, orb_bytes)), Some((x_addr, x_bytes)), Some((o_addr, o_bytes))) = (
        valid_slice_span(orbit_ptr, period),
        valid_slice_span(x_ptr, cols),
        valid_slice_span(out_ptr as *const f64, rows),
    ) else {
        return -1;
    };
    if ranges_overlap(o_addr, o_bytes, orb_addr, orb_bytes)
        || ranges_overlap(o_addr, o_bytes, x_addr, x_bytes)
    {
        return -1;
    }
    if !alpha.is_finite() || !beta.is_finite() || !gamma.is_finite() || !delta.is_finite() {
        return -2;
    }
    let x = if cols > 0 {
        slice::from_raw_parts(x_ptr, cols)
    } else {
        &[]
    };
    let out = if rows > 0 {
        slice::from_raw_parts_mut(out_ptr, rows)
    } else {
        &mut []
    };
    let orbit = if period > 0 {
        slice::from_raw_parts(orbit_ptr, period)
    } else {
        &[]
    };
    if orbit.iter().any(|v| !v.is_finite()) {
        return -2;
    }

    let mut s0: f64 = 0.0;
    let mut s1: f64 = 0.0;
    let mut folded = vec![0.0_f64; period];

    for (j, &xj) in x.iter().enumerate() {
        if !xj.is_finite() {
            return -2;
        }
        s0 += xj;
        s1 += (j as f64) * xj;
        if period > 0 {
            folded[j % period] += xj;
        }
    }

    for (i, slot) in out.iter_mut().enumerate() {
        let fi = i as f64;
        let mut acc = (alpha + beta * fi) * s0 + (gamma + delta * fi) * s1;
        if period > 0 {
            let p128 = period as u128;
            let shift = (((stride % period) as u128 * (i as u128)) % p128) as usize;
            for (q, &fq) in folded.iter().enumerate() {
                let idx = (q + period - shift) % period;
                acc += orbit[idx] * fq;
            }
        }
        if !acc.is_finite() {
            return -2;
        }
        *slot = acc;
    }
    0
}

#[inline]
fn decode_f8_e4m3_byte(b: u8) -> Option<f64> {
    let sign = if (b & 0x80) != 0 { -1.0_f64 } else { 1.0_f64 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as f64;
    if exp == 15 && (b & 0x07) == 7 {
        return None;
    }
    if exp == 0 {
        Some(sign * man * (2.0_f64).powi(-9))
    } else {
        Some(sign * (1.0_f64 + man * 0.125_f64) * (2.0_f64).powi(exp - 7))
    }
}

#[inline]
fn decode_ue8m0_byte(u: u8) -> Option<f64> {
    if u == 255 {
        return None;
    }
    Some(f64::from_bits(((u as u64) + 896) << 52))
}

/// Block-scaled OCP FP8 E4M3 + UE8M0 dequantization into contiguous FP32 weights.
///
/// # Safety
///
/// `w_ptr` must be valid for `rows * cols` readable `u8`s, `s_ptr` must be valid for
/// `rows.div_ceil(block_r) * scale_cols` readable `u8`s, and `out_ptr` must be valid for
/// `rows * cols` aligned writable `f32`s disjoint from `w_ptr` and `s_ptr`.
#[no_mangle]
pub unsafe extern "C" fn vl_dequant_f8_e4m3_ue8m0_block_f32(
    rows: usize,
    cols: usize,
    block_r: usize,
    block_c: usize,
    w_ptr: *const u8,
    s_ptr: *const u8,
    scale_cols: usize,
    out_ptr: *mut f32,
) -> i32 {
    if rows == 0 || cols == 0 || block_r == 0 || block_c == 0 || scale_cols == 0 {
        return -1;
    }
    if w_ptr.is_null() || s_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    let scale_rows = rows.div_ceil(block_r);
    let req_scale_cols = cols.div_ceil(block_c);
    if scale_cols != req_scale_cols {
        return -1;
    }
    let (Some(elems), Some(scale_elems)) =
        (rows.checked_mul(cols), scale_rows.checked_mul(scale_cols))
    else {
        return -1;
    };
    if scale_elems
        .checked_mul(core::mem::size_of::<f64>())
        .is_none_or(|b| b > isize::MAX as usize)
    {
        return -1;
    }
    let (Some((w_addr, w_bytes)), Some((s_addr, s_bytes)), Some((o_addr, o_bytes))) = (
        valid_slice_span(w_ptr, elems),
        valid_slice_span(s_ptr, scale_elems),
        valid_slice_span(out_ptr as *const f32, elems),
    ) else {
        return -1;
    };
    if ranges_overlap(o_addr, o_bytes, w_addr, w_bytes)
        || ranges_overlap(o_addr, o_bytes, s_addr, s_bytes)
    {
        return -1;
    }
    let w = slice::from_raw_parts(w_ptr, elems);
    let s = slice::from_raw_parts(s_ptr, scale_elems);
    let out = slice::from_raw_parts_mut(out_ptr, elems);

    let mut lut_e4m3 = [0.0_f64; 256];
    for (idx, slot) in lut_e4m3.iter_mut().enumerate() {
        if let Some(v) = decode_f8_e4m3_byte(idx as u8) {
            *slot = v;
        }
    }

    let mut scales_f64 = vec![0.0_f64; scale_elems];
    for (idx, &sb) in s.iter().enumerate() {
        match decode_ue8m0_byte(sb) {
            Some(sv) => scales_f64[idx] = sv,
            None => return -2,
        }
    }

    for r in 0..rows {
        let br = r / block_r;
        let row_w = &w[r * cols..(r + 1) * cols];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        let row_s = &scales_f64[br * scale_cols..(br + 1) * scale_cols];
        for c in 0..cols {
            let wb = row_w[c];
            if (wb & 0x7F) == 0x7F {
                return -2;
            }
            let val = (lut_e4m3[wb as usize] * row_s[c / block_c]) as f32;
            if !val.is_finite() {
                return -2;
            }
            row_out[c] = val;
        }
    }
    0
}

/// Non-linear Manifold-Constrained Hyper-Connections (`mHC`) Birkhoff Sinkhorn-Knopp projection.
///
/// # Safety
///
/// `scale_ptr` must be valid for 3 aligned `f32`s and `base_ptr` for `(2 + hc) * hc` aligned `f32`s.
/// When `n_tokens > 0`, `mixes_ptr` must be valid for `n_tokens * (2 + hc) * hc` aligned `f32`s,
/// `pre_out_ptr` and `post_out_ptr` for `n_tokens * hc` aligned `f32`s, and `comb_out_ptr` for
/// `n_tokens * hc * hc` aligned `f32`s, with all mutable output regions disjoint from inputs and one another.
#[no_mangle]
pub unsafe extern "C" fn vl_sinkhorn_birkhoff_f32(
    n_tokens: usize,
    hc: usize,
    sinkhorn_iters: usize,
    eps: f32,
    mixes_ptr: *const f32,
    scale_ptr: *const f32,
    base_ptr: *const f32,
    pre_out_ptr: *mut f32,
    post_out_ptr: *mut f32,
    comb_out_ptr: *mut f32,
) -> i32 {
    if hc == 0 || sinkhorn_iters == 0 || scale_ptr.is_null() || base_ptr.is_null() {
        return -1;
    }
    if n_tokens > 0
        && (mixes_ptr.is_null()
            || pre_out_ptr.is_null()
            || post_out_ptr.is_null()
            || comb_out_ptr.is_null())
    {
        return -1;
    }
    let Some(hc_sq) = hc.checked_mul(hc) else {
        return -1;
    };
    let Some(mix_hc) = hc.checked_add(2).and_then(|v| v.checked_mul(hc)) else {
        return -1;
    };
    if hc_sq
        .checked_mul(core::mem::size_of::<f64>())
        .is_none_or(|b| b > isize::MAX as usize)
    {
        return -1;
    }
    let (Some(mix_elems), Some(vec_elems), Some(comb_elems)) = (
        n_tokens.checked_mul(mix_hc),
        n_tokens.checked_mul(hc),
        n_tokens.checked_mul(hc_sq),
    ) else {
        return -1;
    };
    let (
        Some((m_addr, m_bytes)),
        Some((s_addr, s_bytes)),
        Some((b_addr, b_bytes)),
        Some((pre_addr, pre_bytes)),
        Some((post_addr, post_bytes)),
        Some((cb_addr, cb_bytes)),
    ) = (
        valid_slice_span(mixes_ptr, mix_elems),
        valid_slice_span(scale_ptr, 3),
        valid_slice_span(base_ptr, mix_hc),
        valid_slice_span(pre_out_ptr as *const f32, vec_elems),
        valid_slice_span(post_out_ptr as *const f32, vec_elems),
        valid_slice_span(comb_out_ptr as *const f32, comb_elems),
    )
    else {
        return -1;
    };
    let inputs = [(m_addr, m_bytes), (s_addr, s_bytes), (b_addr, b_bytes)];
    let outputs = [
        (pre_addr, pre_bytes),
        (post_addr, post_bytes),
        (cb_addr, cb_bytes),
    ];
    for &(oa, ob) in &outputs {
        for &(ia, ib) in &inputs {
            if ranges_overlap(oa, ob, ia, ib) {
                return -1;
            }
        }
    }
    if ranges_overlap(pre_addr, pre_bytes, post_addr, post_bytes)
        || ranges_overlap(pre_addr, pre_bytes, cb_addr, cb_bytes)
        || ranges_overlap(post_addr, post_bytes, cb_addr, cb_bytes)
    {
        return -1;
    }
    if !eps.is_finite() || eps < 0.0 {
        return -2;
    }
    let mixes = if mix_elems > 0 {
        slice::from_raw_parts(mixes_ptr, mix_elems)
    } else {
        &[]
    };
    let scale = slice::from_raw_parts(scale_ptr, 3);
    let base = slice::from_raw_parts(base_ptr, mix_hc);
    if scale.iter().any(|v| !v.is_finite()) || base.iter().any(|v| !v.is_finite()) {
        return -2;
    }
    let pre_out = if vec_elems > 0 {
        slice::from_raw_parts_mut(pre_out_ptr, vec_elems)
    } else {
        &mut []
    };
    let post_out = if vec_elems > 0 {
        slice::from_raw_parts_mut(post_out_ptr, vec_elems)
    } else {
        &mut []
    };
    let comb_out = if comb_elems > 0 {
        slice::from_raw_parts_mut(comb_out_ptr, comb_elems)
    } else {
        &mut []
    };

    let s0 = scale[0] as f64;
    let s1 = scale[1] as f64;
    let s2 = scale[2] as f64;
    let eps64 = eps as f64;
    let mut comb = vec![0.0_f64; hc_sq];
    let mut col_sum = vec![0.0_f64; hc];

    for i in 0..n_tokens {
        let m_row = &mixes[i * mix_hc..(i + 1) * mix_hc];
        if m_row.iter().any(|v| !v.is_finite()) {
            return -2;
        }
        for j in 0..hc {
            let z0 = (m_row[j] as f64) * s0 + (base[j] as f64);
            let ez0 = (-z0.abs()).exp();
            let sig0 = if z0 >= 0.0 {
                1.0_f64 / (1.0_f64 + ez0)
            } else {
                ez0 / (1.0_f64 + ez0)
            };
            let pre_v = (sig0 + eps64) as f32;
            if !pre_v.is_finite() {
                return -2;
            }
            pre_out[i * hc + j] = pre_v;

            let z1 = (m_row[hc + j] as f64) * s1 + (base[hc + j] as f64);
            let ez1 = (-z1.abs()).exp();
            let sig1 = if z1 >= 0.0 {
                1.0_f64 / (1.0_f64 + ez1)
            } else {
                ez1 / (1.0_f64 + ez1)
            };
            let post_v = (2.0_f64 * sig1) as f32;
            if !post_v.is_finite() {
                return -2;
            }
            post_out[i * hc + j] = post_v;
        }

        for j in 0..hc {
            let mut rmax = f64::NEG_INFINITY;
            for k in 0..hc {
                let idx = 2 * hc + j * hc + k;
                let z = (m_row[idx] as f64) * s2 + (base[idx] as f64);
                comb[j * hc + k] = z;
                if z > rmax {
                    rmax = z;
                }
            }
            let mut rsum = 0.0_f64;
            for k in 0..hc {
                let e = (comb[j * hc + k] - rmax).exp();
                comb[j * hc + k] = e;
                rsum += e;
            }
            let denom = rsum + eps64;
            for k in 0..hc {
                comb[j * hc + k] /= denom;
            }
        }

        for _ in 0..sinkhorn_iters {
            for j in 0..hc {
                let mut rsum = 0.0_f64;
                for k in 0..hc {
                    rsum += comb[j * hc + k];
                }
                let denom = rsum + eps64;
                for k in 0..hc {
                    comb[j * hc + k] /= denom;
                }
            }
            col_sum[..hc].fill(0.0_f64);
            for j in 0..hc {
                for k in 0..hc {
                    col_sum[k] += comb[j * hc + k];
                }
            }
            for j in 0..hc {
                for k in 0..hc {
                    comb[j * hc + k] /= col_sum[k] + eps64;
                }
            }
        }

        for (idx, &cv) in comb.iter().enumerate() {
            let val = cv as f32;
            if !val.is_finite() {
                return -2;
            }
            comb_out[i * hc_sq + idx] = val;
        }
    }
    0
}

/// Associative Online Flash-Stream Monoid merge:
/// `(m_A, l_A, O_A) (x) (m_B, l_B, O_B) = (m_AB, e^{m_A-m_AB}*l_A + e^{m_B-m_AB}*l_B, e^{m_A-m_AB}*O_A + e^{m_B-m_AB}*O_B)`.
///
/// # Safety
///
/// When `n_queries > 0`, `m_a_ptr`, `l_a_ptr`, `m_b_ptr`, and `l_b_ptr` must be valid for
/// `n_queries` aligned `f64`s, `o_a_ptr` and `o_b_ptr` must be valid for `n_queries * d_val`
/// aligned `f64`s, and mutable `_a` slices must be disjoint from one another and from `_b` slices.
#[no_mangle]
pub unsafe extern "C" fn vl_online_flash_merge_f64(
    n_queries: usize,
    d_val: usize,
    m_a_ptr: *mut f64,
    l_a_ptr: *mut f64,
    o_a_ptr: *mut f64,
    m_b_ptr: *const f64,
    l_b_ptr: *const f64,
    o_b_ptr: *const f64,
) -> i32 {
    if d_val == 0 {
        return -1;
    }
    if n_queries > 0
        && (m_a_ptr.is_null()
            || l_a_ptr.is_null()
            || o_a_ptr.is_null()
            || m_b_ptr.is_null()
            || l_b_ptr.is_null()
            || o_b_ptr.is_null())
    {
        return -1;
    }
    if n_queries == 0 {
        return 0;
    }
    let Some(o_elems) = n_queries.checked_mul(d_val) else {
        return -1;
    };
    let (
        Some((ma_addr, ma_bytes)),
        Some((la_addr, la_bytes)),
        Some((oa_addr, oa_bytes)),
        Some((mb_addr, mb_bytes)),
        Some((lb_addr, lb_bytes)),
        Some((ob_addr, ob_bytes)),
    ) = (
        valid_slice_span(m_a_ptr as *const f64, n_queries),
        valid_slice_span(l_a_ptr as *const f64, n_queries),
        valid_slice_span(o_a_ptr as *const f64, o_elems),
        valid_slice_span(m_b_ptr, n_queries),
        valid_slice_span(l_b_ptr, n_queries),
        valid_slice_span(o_b_ptr, o_elems),
    )
    else {
        return -1;
    };
    let mut_spans = [
        (ma_addr, ma_bytes),
        (la_addr, la_bytes),
        (oa_addr, oa_bytes),
    ];
    let const_spans = [
        (mb_addr, mb_bytes),
        (lb_addr, lb_bytes),
        (ob_addr, ob_bytes),
    ];
    for &(xa, xb) in &mut_spans {
        for &(ya, yb) in &const_spans {
            if ranges_overlap(xa, xb, ya, yb) {
                return -1;
            }
        }
    }
    if ranges_overlap(ma_addr, ma_bytes, la_addr, la_bytes)
        || ranges_overlap(ma_addr, ma_bytes, oa_addr, oa_bytes)
        || ranges_overlap(la_addr, la_bytes, oa_addr, oa_bytes)
    {
        return -1;
    }

    let m_a = slice::from_raw_parts_mut(m_a_ptr, n_queries);
    let l_a = slice::from_raw_parts_mut(l_a_ptr, n_queries);
    let o_a = slice::from_raw_parts_mut(o_a_ptr, o_elems);
    let m_b = slice::from_raw_parts(m_b_ptr, n_queries);
    let l_b = slice::from_raw_parts(l_b_ptr, n_queries);
    let o_b = slice::from_raw_parts(o_b_ptr, o_elems);

    // Pre-validate all inputs before mutating state so error returns are atomic.
    if o_a.iter().any(|v| !v.is_finite()) || o_b.iter().any(|v| !v.is_finite()) {
        return -2;
    }
    for q in 0..n_queries {
        let ma = m_a[q];
        let mb = m_b[q];
        let la = l_a[q];
        let lb = l_b[q];
        if ma.is_nan()
            || mb.is_nan()
            || ma == f64::INFINITY
            || mb == f64::INFINITY
            || la < 0.0
            || lb < 0.0
            || !la.is_finite()
            || !lb.is_finite()
        {
            return -2;
        }
        if (ma == f64::NEG_INFINITY) != (la == 0.0) || (mb == f64::NEG_INFINITY) != (lb == 0.0) {
            return -2;
        }
        if la > 0.0 && lb > 0.0 {
            let m_new = if ma >= mb { ma } else { mb };
            let wa = (ma - m_new).exp();
            let wb = (mb - m_new).exp();
            if !(wa * la + wb * lb).is_finite() {
                return -2;
            }
            let row_oa = &o_a[q * d_val..(q + 1) * d_val];
            let row_ob = &o_b[q * d_val..(q + 1) * d_val];
            for (&va, &vb) in row_oa.iter().zip(row_ob.iter()) {
                if !(wa * va + wb * vb).is_finite() {
                    return -2;
                }
            }
        }
    }

    for q in 0..n_queries {
        let ma = m_a[q];
        let mb = m_b[q];
        let la = l_a[q];
        let lb = l_b[q];
        if lb == 0.0 && mb == f64::NEG_INFINITY {
            continue;
        }
        if la == 0.0 && ma == f64::NEG_INFINITY {
            m_a[q] = mb;
            l_a[q] = lb;
            o_a[q * d_val..(q + 1) * d_val].copy_from_slice(&o_b[q * d_val..(q + 1) * d_val]);
            continue;
        }
        let m_new = if ma >= mb { ma } else { mb };
        let wa = (ma - m_new).exp();
        let wb = (mb - m_new).exp();
        m_a[q] = m_new;
        l_a[q] = wa * la + wb * lb;
        let row_oa = &mut o_a[q * d_val..(q + 1) * d_val];
        let row_ob = &o_b[q * d_val..(q + 1) * d_val];
        for (oa_slot, &ob_val) in row_oa.iter_mut().zip(row_ob.iter()) {
            *oa_slot = wa * (*oa_slot) + wb * ob_val;
        }
    }
    0
}

// ============================================================================
// 8. CKN-001 Causal Kernel Navigation: Rule 90 Frobenius & O(N) Rho-Orbit Atlas
// ============================================================================

/// Navigate 1D ring Rule 90 over `n_cells` binary cells by `steps` ticks in
/// `O(popcount(steps) * n_cells)` XOR operations via Frobenius expansion
/// `(S + S^{-1})^{2^k} = S^{2^k} + S^{-2^k}` in `GF(2)[S]`.
///
/// # Safety
///
/// `x0_ptr` and `out_ptr` must be non-null, valid for `n_cells` bytes, and
/// non-overlapping. Every byte in `x0_ptr[..n_cells]` must be `0` or `1`.
#[no_mangle]
pub unsafe extern "C" fn vl_rule90_navigate_u8(
    x0_ptr: *const u8,
    n_cells: usize,
    steps: u64,
    out_ptr: *mut u8,
) -> i32 {
    if n_cells == 0 || x0_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    let (Some((x_addr, x_bytes)), Some((o_addr, o_bytes))) = (
        valid_slice_span(x0_ptr, n_cells),
        valid_slice_span(out_ptr as *const u8, n_cells),
    ) else {
        return -1;
    };
    if ranges_overlap(o_addr, o_bytes, x_addr, x_bytes) {
        return -1;
    }
    let x0 = slice::from_raw_parts(x0_ptr, n_cells);
    if x0.iter().any(|&v| v > 1) {
        return -2;
    }
    let out = slice::from_raw_parts_mut(out_ptr, n_cells);
    if steps == 0 {
        out.copy_from_slice(x0);
        return 0;
    }
    let mut cur = x0.to_vec();
    let mut nxt = vec![0u8; n_cells];
    let mut rem = steps;
    let mut shift = 1usize % n_cells;
    while rem != 0 {
        if (rem & 1) != 0 {
            if shift == 0 {
                // S^0 + S^0 = 0 mod 2
                nxt.fill(0);
            } else {
                let comp = n_cells - shift;
                // Left edge: i in 0..shift => i - shift wraps to i + comp
                for i in 0..shift {
                    let r_idx = if i + shift < n_cells {
                        i + shift
                    } else {
                        i + shift - n_cells
                    };
                    nxt[i] = cur[i + comp] ^ cur[r_idx];
                }
                // Interior (branch-free, auto-vectorized): i in shift..comp
                if shift < comp {
                    let left_s = &cur[..comp - shift];
                    let right_s = &cur[2 * shift..n_cells];
                    let dst = &mut nxt[shift..comp];
                    for ((d, &l), &r) in dst.iter_mut().zip(left_s.iter()).zip(right_s.iter()) {
                        *d = l ^ r;
                    }
                }
                // Right edge: i in max(shift, comp)..n_cells => i + shift wraps to i - comp
                let r_start = if shift > comp { shift } else { comp };
                for i in r_start..n_cells {
                    nxt[i] = cur[i - shift] ^ cur[i - comp];
                }
            }
            core::mem::swap(&mut cur, &mut nxt);
        }
        rem >>= 1;
        if rem != 0 {
            shift = (((shift as u128) * 2u128) % (n_cells as u128)) as usize;
        }
    }
    out.copy_from_slice(&cur);
    0
}

/// Build the exact functional-graph Rho-Orbit Atlas `(height, entry, cyc_id, pos)`
/// for ANY deterministic finite map `f: [0, n_states) -> [0, n_states)` in a single
/// non-recursive `O(n_states)` 3-color path pass.
///
/// # Safety
///
/// `f_ptr`, `height_out`, `entry_out`, `cyc_id_out`, `pos_out` must be valid,
/// properly aligned for `n_states` `i32`s, with all output buffers mutually
/// disjoint and disjoint from `f_ptr`. `n_cycles_out` must be a valid aligned
/// `*mut i32` disjoint from all arrays.
#[no_mangle]
pub unsafe extern "C" fn vl_rho_atlas_build_i32(
    f_ptr: *const i32,
    n_states: usize,
    height_out: *mut i32,
    entry_out: *mut i32,
    cyc_id_out: *mut i32,
    pos_out: *mut i32,
    n_cycles_out: *mut i32,
) -> i32 {
    if n_states == 0
        || n_states > i32::MAX as usize
        || f_ptr.is_null()
        || height_out.is_null()
        || entry_out.is_null()
        || cyc_id_out.is_null()
        || pos_out.is_null()
        || n_cycles_out.is_null()
    {
        return -1;
    }
    let (
        Some((fa, fb)),
        Some((ha, hb)),
        Some((ea, eb)),
        Some((ca, cb)),
        Some((pa, pb)),
        Some((na, nb)),
    ) = (
        valid_slice_span(f_ptr, n_states),
        valid_slice_span(height_out as *const i32, n_states),
        valid_slice_span(entry_out as *const i32, n_states),
        valid_slice_span(cyc_id_out as *const i32, n_states),
        valid_slice_span(pos_out as *const i32, n_states),
        valid_slice_span(n_cycles_out as *const i32, 1),
    )
    else {
        return -1;
    };
    let outs = [(ha, hb), (ea, eb), (ca, cb), (pa, pb), (na, nb)];
    for (i, &(oa, ob)) in outs.iter().enumerate() {
        if ranges_overlap(oa, ob, fa, fb) {
            return -1;
        }
        for &(pa2, pb2) in &outs[i + 1..] {
            if ranges_overlap(oa, ob, pa2, pb2) {
                return -1;
            }
        }
    }

    let f = slice::from_raw_parts(f_ptr, n_states);
    let n_i32 = n_states as i32;
    if f.iter().any(|&v| v < 0 || v >= n_i32) {
        return -2;
    }

    let height = slice::from_raw_parts_mut(height_out, n_states);
    let entry = slice::from_raw_parts_mut(entry_out, n_states);
    let cyc_id = slice::from_raw_parts_mut(cyc_id_out, n_states);
    let pos = slice::from_raw_parts_mut(pos_out, n_states);

    let mut mark = vec![0u8; n_states];
    let mut path: Vec<usize> = Vec::with_capacity(256);
    let mut next_cid: i32 = 0;

    for start in 0..n_states {
        if mark[start] == 2 {
            continue;
        }
        path.clear();
        let mut u = start;
        while mark[u] == 0 {
            mark[u] = 1;
            pos[u] = path.len() as i32;
            path.push(u);
            u = f[u] as usize;
        }
        if mark[u] == 1 {
            // New cycle discovered starting at `cyc_start` inside `path`.
            let cyc_start = pos[u] as usize;
            let cid = next_cid;
            next_cid += 1;
            for (offset, &v) in path[cyc_start..].iter().enumerate() {
                height[v] = 0;
                entry[v] = v as i32;
                cyc_id[v] = cid;
                pos[v] = offset as i32;
                mark[v] = 2;
            }
            let ent = path[cyc_start] as i32;
            for (dist_minus_1, &v) in path[..cyc_start].iter().rev().enumerate() {
                height[v] = (dist_minus_1 + 1) as i32;
                entry[v] = ent;
                cyc_id[v] = cid;
                pos[v] = -1;
                mark[v] = 2;
            }
        } else {
            // Merged into an already-classified tail or cycle.
            let cid = cyc_id[u];
            let ent = entry[u];
            let base_h = height[u];
            for (dist_minus_1, &v) in path.iter().rev().enumerate() {
                height[v] = base_h + (dist_minus_1 + 1) as i32;
                entry[v] = ent;
                cyc_id[v] = cid;
                pos[v] = -1;
                mark[v] = 2;
            }
        }
    }

    *n_cycles_out = next_cid;
    0
}

// ============================================================================
// 11. Universal Shareable Key State Capsule (`VLKC` v1 Binary Stepper)
//     Supports:
//       Kind 1: `lcg_mod` (u64 dual-derivation modular affine jump)
//       Kind 2: `cubic_shear_u32` (bijective Word32 cubic shear, signed steps)
//       Kind 3: `affine_z32` / `rv32_block_z32` (1..=5D matrix power mod 2^32)
//       Kind 4: `gf2_affine` / `rv32_block_gf2` (1..=8 u64-word Four-Russians GF(2))
// ============================================================================

pub const VLKC_MAGIC: [u8; 4] = *b"VLKC";
pub const VLKC_VERSION: u8 = 1;
pub const VLKC_HEADER_LEN: usize = 64;
pub const VLKC_KIND_LCG_MOD: u8 = 1;
pub const VLKC_KIND_CUBIC_SHEAR_U32: u8 = 2;
pub const VLKC_KIND_AFFINE_Z32: u8 = 3;
pub const VLKC_KIND_GF2_AFFINE: u8 = 4;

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
    for i in 0..dim {
        for k in 0..dim {
            let aik = a[i * dim + k];
            if aik != 0 {
                for j in 0..dim {
                    out[i * dim + j] =
                        out[i * dim + j].wrapping_add(aik.wrapping_mul(b[k * dim + j]));
                }
            }
        }
    }
    out
}

fn mat_pow_vec_z32(dim: usize, mat: &[u32; 25], state: &[u32; 5], steps: u64) -> [u32; 5] {
    let mut acc = [0u32; 25];
    for i in 0..dim {
        acc[i * dim + i] = 1;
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
    for i in 0..dim {
        let mut s = 0u32;
        for j in 0..dim {
            s = s.wrapping_add(acc[i * dim + j].wrapping_mul(state[j]));
        }
        out[i] = s;
    }
    out
}

/// Step a binary `VLKC` v1 capsule by `delta_steps`, writing the updated `VLKC` bytes to `out`
/// and its 32-byte FIPS 180-4 SHA-256 wire digest to `digest_out`.
/// Returns the output byte length (`> 0`) on success, or a negative error code on refusal.
pub fn capsule_step_binary(
    input: &[u8],
    delta_steps: i64,
    out: &mut [u8],
    digest_out: &mut [u8; 32],
) -> i32 {
    if input.len() < VLKC_HEADER_LEN || out.len() < input.len() {
        return -1;
    }
    if input[0..4] != VLKC_MAGIC || input[4] != VLKC_VERSION {
        return -2;
    }
    let kind = input[5];
    let flags = read_u16_le(input, 6);
    if (flags & !1u16) != 0 {
        return -2;
    }
    if (flags & 1u16) != 0 && kind != VLKC_KIND_AFFINE_Z32 && kind != VLKC_KIND_GF2_AFFINE {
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
        VLKC_KIND_LCG_MOD => {
            if input.len() != 96 || delta_steps < 0 {
                return -3;
            }
            let a = read_u64_le(input, 64);
            let c = read_u64_le(input, 72);
            let modulus = read_u64_le(input, 80);
            let x0 = read_u64_le(input, 88);
            if modulus < 2 || x0 >= modulus {
                return -2;
            }
            let y_monoid = lcg_jump_monoid_u64(a, c, modulus, x0, delta_steps as u64);
            let y_matrix = lcg_jump_matrix_u64(a, c, modulus, x0, delta_steps as u64);
            if y_monoid != y_matrix {
                return -5;
            }
            out[..96].copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            out[88..96].copy_from_slice(&y_monoid.to_le_bytes());
            *digest_out = sha256_bytes(&out[..96]);
            96
        }
        VLKC_KIND_CUBIC_SHEAR_U32 => {
            if input.len() != 72 {
                return -3;
            }
            let x0 = read_u32_le(input, 64);
            let k = read_u32_le(input, 68);
            let Ok(y) = reversible_shear_jump_u32(x0, k, delta_steps) else {
                return -2;
            };
            out[..72].copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            out[64..68].copy_from_slice(&y.to_le_bytes());
            *digest_out = sha256_bytes(&out[..72]);
            72
        }
        VLKC_KIND_AFFINE_Z32 => {
            if input.len() < 68 || delta_steps < 0 {
                return -3;
            }
            let dim = input[64] as usize;
            if dim == 0 || dim > 5 || input[65] != 0 || input[66] != 0 || input[67] != 0 {
                return -2;
            }
            let expected_len = 68 + 4 * dim + 4 * dim * dim;
            if input.len() != expected_len {
                return -3;
            }
            let mut state = [0u32; 5];
            let mut mat = [0u32; 25];
            for (i, slot) in state.iter_mut().enumerate().take(dim) {
                *slot = read_u32_le(input, 68 + 4 * i);
            }
            let mat_off = 68 + 4 * dim;
            for (i, slot) in mat.iter_mut().enumerate().take(dim * dim) {
                *slot = read_u32_le(input, mat_off + 4 * i);
            }
            let next_state = mat_pow_vec_z32(dim, &mat, &state, delta_steps as u64);
            out[..expected_len].copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            for (i, &val) in next_state.iter().enumerate().take(dim) {
                out[68 + 4 * i..68 + 4 * i + 4].copy_from_slice(&val.to_le_bytes());
            }
            *digest_out = sha256_bytes(&out[..expected_len]);
            expected_len as i32
        }
        VLKC_KIND_GF2_AFFINE => {
            if input.len() < 68 || delta_steps < 0 {
                return -3;
            }
            let n_words = input[64] as usize;
            if n_words == 0 || n_words > 8 || input[65] != 0 || input[66] != 0 || input[67] != 0 {
                return -2;
            }
            let mat_u64s = 64 * n_words * n_words;
            let expected_len = 68 + 8 * n_words + 8 * n_words + 8 * mat_u64s;
            if input.len() != expected_len {
                return -3;
            }
            let mut x0 = [0u64; 8];
            let mut b = [0u64; 8];
            let mut x_out = [0u64; 8];
            for (i, slot) in x0.iter_mut().enumerate().take(n_words) {
                *slot = read_u64_le(input, 68 + 8 * i);
            }
            let b_off = 68 + 8 * n_words;
            for (i, slot) in b.iter_mut().enumerate().take(n_words) {
                *slot = read_u64_le(input, b_off + 8 * i);
            }
            let a_off = b_off + 8 * n_words;
            let mut a_cols = vec![0u64; mat_u64s];
            for (i, slot) in a_cols.iter_mut().enumerate() {
                *slot = read_u64_le(input, a_off + 8 * i);
            }
            let rc = gf2_affine_pow_col_major(
                &a_cols,
                &b[..n_words],
                &x0[..n_words],
                n_words,
                delta_steps as u64,
                &mut x_out[..n_words],
            );
            if rc != 0 {
                return rc;
            }
            out[..expected_len].copy_from_slice(input);
            out[24..32].copy_from_slice(&new_tick.to_le_bytes());
            for (i, &word) in x_out.iter().enumerate().take(n_words) {
                out[68 + 8 * i..68 + 8 * i + 8].copy_from_slice(&word.to_le_bytes());
            }
            *digest_out = sha256_bytes(&out[..expected_len]);
            expected_len as i32
        }
        _ => -2,
    }
}

/// C-ABI entry point: step a binary `VLKC` v1 key-state capsule by `delta_steps`.
///
/// # Safety
///
/// `in_ptr` must be valid for `in_len` readable bytes, `out_ptr` must be valid for `out_cap`
/// writable bytes (`out_cap >= in_len`), `digest_out32` must be valid for 32 writable bytes,
/// and output buffers must not alias each other or `in_ptr`.
#[no_mangle]
pub unsafe extern "C" fn vl_capsule_step_binary(
    in_ptr: *const u8,
    in_len: usize,
    delta_steps: i64,
    out_ptr: *mut u8,
    out_cap: usize,
    digest_out32: *mut u8,
) -> i32 {
    let (Some((ia, ib)), Some((oa, ob)), Some((da, db))) = (
        valid_slice_span(in_ptr, in_len),
        valid_slice_span(out_ptr as *const u8, out_cap),
        valid_slice_span(digest_out32 as *const u8, 32),
    ) else {
        return -1;
    };
    if in_len < VLKC_HEADER_LEN || out_cap < in_len {
        return -1;
    }
    if ranges_overlap(oa, ob, ia, ib)
        || ranges_overlap(da, db, ia, ib)
        || ranges_overlap(da, db, oa, ob)
    {
        return -1;
    }
    let input = slice::from_raw_parts(in_ptr, in_len);
    let out = slice::from_raw_parts_mut(out_ptr, out_cap);
    let mut dg = [0u8; 32];
    let rc = capsule_step_binary(input, delta_steps, out, &mut dg);
    if rc > 0 {
        slice::from_raw_parts_mut(digest_out32, 32).copy_from_slice(&dg);
    }
    rc
}

// ============================================================================
// 12. Real-Time Native Streaming Structural Vision (`M9.2`)
//     Zero per-window heap allocation, deterministic modality classification,
//     signed feature projection, exact two-timescale ActiveStreamObserver,
//     and incremental online repeat/stride law detection.
// ============================================================================

const STREAM_MAX_DIM: usize = 1024;
const STREAM_FEATURE_COUNT: usize = 48;

pub const MODALITY_BYTES: u8 = 0;
pub const MODALITY_TEXT: u8 = 1;
pub const MODALITY_JSON: u8 = 2;
pub const MODALITY_HTML: u8 = 3;
pub const MODALITY_TABLE: u8 = 4;
pub const MODALITY_HTTP: u8 = 5;
pub const MODALITY_RV32: u8 = 6;

pub const ROUTE_WARMUP: u8 = 0;
pub const ROUTE_ROUTINE: u8 = 1;
pub const ROUTE_INSPECT: u8 = 2;
pub const ROUTE_NOVEL: u8 = 3;

pub const LAW_NONE: u8 = 0;
pub const LAW_REPEAT: u8 = 1;
pub const LAW_STRIDE: u8 = 2;
pub const LAW_STATIONARY: u8 = 3;

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn starts_with_ascii_ci(hay: &[u8], needle: &[u8]) -> bool {
    if hay.len() < needle.len() {
        return false;
    }
    for (&a, &b) in hay.iter().zip(needle.iter()) {
        if a.to_ascii_lowercase() != b {
            return false;
        }
    }
    true
}

#[inline]
fn is_valid_rv32_opcode(op: u8) -> bool {
    matches!(
        op,
        0x03 | 0x13 | 0x17 | 0x23 | 0x33 | 0x37 | 0x63 | 0x67 | 0x6F | 0x73
    )
}

#[inline]
fn validate_stream_cfg(cfg: &[f64; 12]) -> bool {
    for &v in cfg {
        if !v.is_finite() {
            return false;
        }
    }
    let (fw, fa, sa, gain, max_fa, max_sa, err_a, min_s, ins_r, nov_r, set_r, cur_s) = (
        cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], cfg[7], cfg[8], cfg[9], cfg[10],
        cfg[11],
    );
    (0.0..=1.0).contains(&fw)
        && (0.0..=1.0).contains(&fa)
        && (0.0..=1.0).contains(&sa)
        && (0.0..=1.0).contains(&gain)
        && (0.0..=1.0).contains(&max_fa)
        && (0.0..=1.0).contains(&max_sa)
        && (0.0..=1.0).contains(&err_a)
        && fa <= max_fa
        && sa <= max_sa
        && min_s > 0.0
        && cur_s >= 0.0
        && set_r > 0.0
        && set_r < ins_r
        && ins_r < nov_r
        && nov_r > 1.0
}

#[inline]
fn det_ln_poly(s: f64) -> f64 {
    // Pure IEEE-754 binary64 arithmetic Horner evaluation of 2*s*sum_{k=0}^9 s^{2k}/(2k+1).
    // Bit-identical across Windows MSVC, Linux glibc, and Python (zero OS libm calls).
    let z = s * s;
    let mut p = f64::from_bits(0x3faa_f286_bca1_af28); // 1/19
    p = p * z + f64::from_bits(0x3fae_1e1e_1e1e_1e1e); // 1/17
    p = p * z + f64::from_bits(0x3fb1_1111_1111_1111); // 1/15
    p = p * z + f64::from_bits(0x3fb3_b13b_13b1_3b14); // 1/13
    p = p * z + f64::from_bits(0x3fb7_45d1_745d_1746); // 1/11
    p = p * z + f64::from_bits(0x3fbc_71c7_1c71_c71c); // 1/9
    p = p * z + f64::from_bits(0x3fc2_4924_9249_2492); // 1/7
    p = p * z + f64::from_bits(0x3fc9_9999_9999_999a); // 1/5
    p = p * z + f64::from_bits(0x3fd5_5555_5555_5555); // 1/3
    (2.0 * s) * (p * z + 1.0)
}

#[inline]
fn det_split_f64(mut x: f64) -> (i32, f64) {
    let mut bits = x.to_bits();
    let mut exp_bits = ((bits >> 52) & 0x7FF) as i32;
    let mut e_adj = 0i32;
    if exp_bits == 0 {
        x *= 18_014_398_509_481_984.0; // 2^54
        bits = x.to_bits();
        exp_bits = ((bits >> 52) & 0x7FF) as i32;
        e_adj = -54;
    }
    let mut e = (exp_bits - 1023) + e_adj;
    let mut m = f64::from_bits(0x3FF0_0000_0000_0000u64 | (bits & 0x000F_FFFF_FFFF_FFFFu64));
    if m >= f64::from_bits(0x3FF6_A09E_667F_3BCDu64) {
        m *= 0.5;
        e += 1;
    }
    (e, m)
}

#[inline]
fn det_ln_f64(x: f64) -> f64 {
    let (e, m) = det_split_f64(x);
    let s = (m - 1.0) / (m + 1.0);
    let ln_m = det_ln_poly(s);
    let ef = e as f64;
    ef * f64::from_bits(0x3FE6_2E42_FEE0_0000u64)
        + (ef * f64::from_bits(0x3DEA_39EF_3579_3C76u64) + ln_m)
}

#[inline]
fn det_log2_f64(x: f64) -> f64 {
    let (e, m) = det_split_f64(x);
    let s = (m - 1.0) / (m + 1.0);
    let ln_m = det_ln_poly(s);
    (e as f64) + ln_m * f64::from_bits(0x3FF7_1547_652B_82FEu64)
}

#[inline]
fn det_ln1p_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if x < 0.4 {
        let u = x / (2.0 + x);
        return det_ln_poly(u);
    }
    det_ln_f64(1.0 + x)
}

fn classify_and_extract_window(
    window: &[u8],
    feats_out: &mut [f64; STREAM_FEATURE_COUNT],
) -> (u8, u64) {
    let n = window.len();
    for slot in feats_out.iter_mut() {
        *slot = 0.0;
    }
    if n == 0 {
        return (MODALITY_BYTES, 0);
    }

    let mut hist = [0u32; 256];
    let mut sum_bytes: u64 = 0;
    let mut sum_sq: u64 = 0;
    let mut transitions: u32 = 0;
    let mut prev_b = window[0];
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;

    for &b in window {
        hist[b as usize] += 1;
        let bu = b as u64;
        sum_bytes += bu;
        sum_sq += bu * bu;
        if b != prev_b {
            transitions += 1;
            prev_b = b;
        }
        fnv ^= bu;
        fnv = fnv.wrapping_mul(0x0000_0100_0000_01b3);
    }

    let inv_n = 1.0 / (n as f64);
    let mut printable: u32 = 0;
    let mut whitespace: u32 = 0;
    let mut digits: u32 = 0;
    let mut alpha_upper: u32 = 0;
    let mut alpha_lower: u32 = 0;
    let mut ctrl_bad: u32 = 0;
    let mut high_bit: u32 = 0;
    let mut entropy: f64 = 0.0;
    let mut unique_bytes: u32 = 0;

    for (byte_val, &cnt) in hist.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        unique_bytes += 1;
        let p = (cnt as f64) * inv_n;
        entropy -= p * det_log2_f64(p);
        match byte_val {
            0..=8 | 14..=31 | 127 => ctrl_bad += cnt,
            9 | 10 | 11 | 12 | 13 | 32 => {
                whitespace += cnt;
                printable += cnt;
            }
            48..=57 => {
                digits += cnt;
                printable += cnt;
            }
            65..=90 => {
                alpha_upper += cnt;
                printable += cnt;
            }
            97..=122 => {
                alpha_lower += cnt;
                printable += cnt;
            }
            33..=126 => printable += cnt,
            _ => high_bit += cnt,
        }
    }

    let c_lbrace = hist[b'{' as usize];
    let c_rbrace = hist[b'}' as usize];
    let c_lbrack = hist[b'[' as usize];
    let c_rbrack = hist[b']' as usize];
    let c_colon = hist[b':' as usize];
    let c_comma = hist[b',' as usize];
    let c_quote = hist[b'"' as usize];
    let c_lt = hist[b'<' as usize];
    let c_gt = hist[b'>' as usize];
    let c_slash = hist[b'/' as usize];
    let c_eq = hist[b'=' as usize];
    let c_tab = hist[b'\t' as usize];
    let c_nl = hist[b'\n' as usize];
    let c_cr = hist[b'\r' as usize];
    let c_nul = hist[0];

    // Check RV32 opcode density on 4-byte aligned binary windows
    let mut rv32_hits: u32 = 0;
    let n_words32 = n / 4;
    if n >= 16 && (n & 3) == 0 && (ctrl_bad > 0 || high_bit > 0) {
        for idx in 0..n_words32 {
            let op = window[4 * idx] & 0x7F;
            if is_valid_rv32_opcode(op) {
                rv32_hits += 1;
            }
        }
    }

    // Leading non-whitespace slice for fast prefix classification
    let mut lead = 0usize;
    while lead < n && matches!(window[lead], b' ' | b'\t' | b'\r' | b'\n') {
        lead += 1;
    }
    let trimmed = &window[lead..];
    let head = &window[..core::cmp::min(n, 256)];
    let has_nl = c_nl > 0 || c_cr > 0;
    let is_http = has_nl
        && (head.starts_with(b"HTTP/1.")
            || head.starts_with(b"HTTP/2 ")
            || head.starts_with(b"GET ")
            || head.starts_with(b"POST ")
            || head.starts_with(b"PUT ")
            || head.starts_with(b"DELETE ")
            || head.starts_with(b"HEAD ")
            || head.starts_with(b"PATCH "));

    let printable_ratio = (printable as f64) * inv_n;
    let modality = if is_http {
        MODALITY_HTTP
    } else if ctrl_bad == 0
        && printable_ratio >= 0.90
        && !trimmed.is_empty()
        && (trimmed[0] == b'{' || trimmed[0] == b'[')
        && (c_colon > 0 || c_comma > 0 || c_rbrace > 0 || c_rbrack > 0)
    {
        MODALITY_JSON
    } else if ctrl_bad == 0
        && printable_ratio >= 0.90
        && (starts_with_ascii_ci(trimmed, b"<!doctype html")
            || starts_with_ascii_ci(trimmed, b"<html")
            || starts_with_ascii_ci(trimmed, b"<body")
            || starts_with_ascii_ci(trimmed, b"<div")
            || starts_with_ascii_ci(trimmed, b"<a ")
            || (c_lt >= 2 && c_gt >= 2 && c_slash >= 1))
    {
        MODALITY_HTML
    } else if ctrl_bad == 0 && high_bit == 0 && printable_ratio >= 0.95 {
        // Quick delimited table check (comma or tab across first >=2 non-empty lines)
        let mut is_table = false;
        if c_nl >= 1 && (c_comma >= 2 || c_tab >= 2) {
            for &delim in b",\t" {
                let mut line_counts = [0u32; 4];
                let mut n_lines = 0usize;
                let mut cur_cnt = 0u32;
                let mut has_non_ws = false;
                for &b in window {
                    if b == b'\n' {
                        if has_non_ws {
                            line_counts[n_lines] = cur_cnt;
                            n_lines += 1;
                            if n_lines == 4 {
                                break;
                            }
                        }
                        cur_cnt = 0;
                        has_non_ws = false;
                    } else {
                        if b == delim {
                            cur_cnt += 1;
                        }
                        if !matches!(b, b' ' | b'\t' | b'\r') {
                            has_non_ws = true;
                        }
                    }
                }
                if n_lines < 4 && has_non_ws {
                    line_counts[n_lines] = cur_cnt;
                    n_lines += 1;
                }
                if n_lines >= 2 && line_counts[0] >= 1 {
                    let c0 = line_counts[0];
                    let mut all_eq = true;
                    for &lc in &line_counts[1..n_lines] {
                        if lc != c0 {
                            all_eq = false;
                            break;
                        }
                    }
                    if all_eq {
                        is_table = true;
                        break;
                    }
                }
            }
        }
        if is_table {
            MODALITY_TABLE
        } else {
            MODALITY_TEXT
        }
    } else if n_words32 >= 4 && (rv32_hits as usize) * 5 >= n_words32 * 3 {
        MODALITY_RV32
    } else {
        MODALITY_BYTES
    };

    let mean = (sum_bytes as f64) * inv_n;
    let var = ((sum_sq as f64) * inv_n - mean * mean).max(0.0);
    let std = var.sqrt();

    // Features 0..24: rich structural statistics
    feats_out[0] = det_ln1p_f64(n as f64);
    feats_out[1] = entropy / 8.0;
    feats_out[2] = (unique_bytes as f64) / 256.0;
    feats_out[3] = mean / 255.0;
    feats_out[4] = std / 128.0;
    feats_out[5] = (transitions as f64) * inv_n;
    feats_out[6] = printable_ratio;
    feats_out[7] = (whitespace as f64) * inv_n;
    feats_out[8] = (digits as f64) * inv_n;
    feats_out[9] = (alpha_upper as f64) * inv_n;
    feats_out[10] = (alpha_lower as f64) * inv_n;
    feats_out[11] = (ctrl_bad as f64) * inv_n;
    feats_out[12] = (high_bit as f64) * inv_n;
    feats_out[13] = (c_nul as f64) * inv_n;
    feats_out[14] = ((c_lbrace + c_rbrace + c_lbrack + c_rbrack) as f64) * inv_n;
    feats_out[15] = ((c_colon + c_quote) as f64) * inv_n;
    feats_out[16] = ((c_lt + c_gt + c_slash + c_eq) as f64) * inv_n;
    feats_out[17] = ((c_comma + c_tab) as f64) * inv_n;
    feats_out[18] = ((c_nl + c_cr) as f64) * inv_n;
    feats_out[19] = if n_words32 > 0 {
        (rv32_hits as f64) / (n_words32 as f64)
    } else {
        0.0
    };
    feats_out[20] = (window[0] as f64) / 255.0;
    feats_out[21] = (window[n - 1] as f64) / 255.0;
    feats_out[22] = (window[n / 2] as f64) / 255.0;
    feats_out[23] = if is_http { 1.0 } else { 0.0 };

    // Features 24..31: modality one-hot (7 modalities) + bias
    feats_out[24 + (modality as usize)] = 1.0;
    feats_out[31] = 1.0;

    // Features 32..48: 16 coarse byte-histogram buckets (16 byte values per bucket)
    for bucket in 0..16usize {
        let mut s = 0u32;
        let base = bucket * 16;
        for b in 0..16usize {
            s += hist[base + b];
        }
        feats_out[32 + bucket] = (s as f64) * inv_n;
    }

    // Numeric / structural key for incremental repeat/stride law detection:
    // Use first little-endian u64 for pure binary/RV32 streams (detects affine/counter streams!),
    // or full-window FNV-1a signature for structured text/HTTP/JSON/HTML/CSV streams.
    let window_key = if (modality == MODALITY_BYTES || modality == MODALITY_RV32) && n >= 8 {
        read_u64_le(window, 0)
    } else {
        fnv
    };

    (modality, window_key)
}

#[inline]
fn project_features_to_latent(
    feats: &[f64; STREAM_FEATURE_COUNT],
    dim: usize,
    latent_out: &mut [f64],
) {
    for slot in &mut latent_out[..dim] {
        *slot = 0.0;
    }
    for (idx, &raw) in feats.iter().enumerate() {
        if raw == 0.0 {
            continue;
        }
        let scaled = det_ln1p_f64(raw.abs()).copysign(raw);
        let h = splitmix64((idx as u64).wrapping_add(0x564C_5356_0001));
        let slot = (h as usize) % dim;
        let sign = if ((h >> 32) & 1) == 0 { 1.0 } else { -1.0 };
        latent_out[slot] += sign * scaled;
    }
    let mut norm_sq = 0.0f64;
    for &v in &latent_out[..dim] {
        norm_sq += v * v;
    }
    let norm = norm_sq.sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for v in &mut latent_out[..dim] {
            *v *= inv;
        }
    }
}

#[inline]
fn step_active_observer_inplace(
    latent: &[f64],
    dim: usize,
    fast: &mut [f64],
    slow: &mut [f64],
    cfg: &mut [f64; 12],
    seq: &mut u64,
    stable_steps: &mut u64,
) -> (u8, f64, f64) {
    let fw = cfg[0];
    let fa = cfg[1];
    let sa = cfg[2];
    let gain = cfg[3];
    let max_fa = cfg[4];
    let max_sa = cfg[5];
    let err_a = cfg[6];
    let min_scale = cfg[7];
    let inspect_r = cfg[8];
    let novel_r = cfg[9];
    let settle_r = cfg[10];

    if *seq == 0 {
        fast[..dim].copy_from_slice(&latent[..dim]);
        slow[..dim].copy_from_slice(&latent[..dim]);
        if cfg[11] < min_scale {
            cfg[11] = min_scale;
        }
        *seq = 1;
        *stable_steps = 0;
        return (ROUTE_WARMUP, -1.0, -1.0);
    }

    let one_m_fw = 1.0 - fw;
    let mut sq_err = 0.0f64;
    for j in 0..dim {
        let pred = fw * fast[j] + one_m_fw * slow[j];
        let d = latent[j] - pred;
        sq_err += d * d;
    }
    let residual = (sq_err / (dim as f64)).sqrt();
    let scale_before = cfg[11].max(min_scale);
    let ratio = residual / scale_before;
    let route = if ratio >= novel_r {
        ROUTE_NOVEL
    } else if ratio >= inspect_r {
        ROUTE_INSPECT
    } else {
        ROUTE_ROUTINE
    };
    let novelty = ((ratio - 1.0) / (novel_r - 1.0)).clamp(0.0, 1.0);
    let fa_used = (fa + gain * novelty).min(max_fa);
    let sa_used = (sa * (1.0 + 4.0 * novelty)).min(max_sa);
    for j in 0..dim {
        fast[j] += fa_used * (latent[j] - fast[j]);
        slow[j] += sa_used * (latent[j] - slow[j]);
    }
    let var = (1.0 - err_a) * (cfg[11] * cfg[11]) + err_a * (residual * residual);
    cfg[11] = var.sqrt().max(min_scale);
    if ratio <= settle_r {
        *stable_steps = stable_steps.saturating_add(1);
    } else {
        *stable_steps = 0;
    }
    *seq = seq.saturating_add(1);
    (route, residual, ratio)
}

/// Real-time zero-allocation native Rust streaming Structural Vision scanner (`M9.2`).
///
/// # Safety
///
/// All pointer arguments must satisfy valid alignment, bounds, and non-overlapping ownership rules:
/// `fast_ptr` and `slow_ptr` have `dim` writable `f64`s (`1 <= dim <= 1024`), `cfg_state_ptr` has
/// 12 `f64`s, `meta_ptr` has 10 `u64`s, per-window output arrays have `max_windows` elements,
/// `out_last_digest32` has 32 writable bytes, and `out_windows_written` points to one `usize`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vl_stream_vision_scan(
    data_ptr: *const u8,
    data_len: usize,
    window_size: usize,
    dim: usize,
    fast_ptr: *mut f64,
    slow_ptr: *mut f64,
    cfg_state_ptr: *mut f64,
    meta_ptr: *mut u64,
    out_routes_ptr: *mut u8,
    out_modalities_ptr: *mut u8,
    out_law_flags_ptr: *mut u8,
    out_residuals_ptr: *mut f64,
    out_surprises_ptr: *mut f64,
    out_last_digest32: *mut u8,
    max_windows: usize,
    out_windows_written: *mut usize,
) -> i32 {
    if window_size == 0 || dim == 0 || dim > STREAM_MAX_DIM {
        return -2;
    }
    let (
        Some((da, db)),
        Some((fa, fb)),
        Some((sa, sb)),
        Some((ca, cb)),
        Some((ma, mb)),
        Some((ra, rb)),
        Some((moa, mob)),
        Some((la, lb)),
        Some((rea, reb)),
        Some((sua, sub)),
        Some((dga, dgb)),
        Some((wa, wb)),
    ) = (
        valid_slice_span(data_ptr, data_len),
        valid_slice_span(fast_ptr as *const f64, dim),
        valid_slice_span(slow_ptr as *const f64, dim),
        valid_slice_span(cfg_state_ptr as *const f64, 12),
        valid_slice_span(meta_ptr as *const u64, 10),
        valid_slice_span(out_routes_ptr as *const u8, max_windows),
        valid_slice_span(out_modalities_ptr as *const u8, max_windows),
        valid_slice_span(out_law_flags_ptr as *const u8, max_windows),
        valid_slice_span(out_residuals_ptr as *const f64, max_windows),
        valid_slice_span(out_surprises_ptr as *const f64, max_windows),
        valid_slice_span(out_last_digest32 as *const u8, 32),
        valid_slice_span(out_windows_written as *const usize, 1),
    )
    else {
        return -1;
    };

    let mut_spans = [
        (fa, fb),
        (sa, sb),
        (ca, cb),
        (ma, mb),
        (ra, rb),
        (moa, mob),
        (la, lb),
        (rea, reb),
        (sua, sub),
        (dga, dgb),
        (wa, wb),
    ];
    for (i, &(x0, x1)) in mut_spans.iter().enumerate() {
        if ranges_overlap(x0, x1, da, db) {
            return -1;
        }
        for &(y0, y1) in &mut_spans[i + 1..] {
            if ranges_overlap(x0, x1, y0, y1) {
                return -1;
            }
        }
    }

    let cfg_slice = slice::from_raw_parts_mut(cfg_state_ptr, 12);
    let mut cfg = [0.0f64; 12];
    cfg.copy_from_slice(cfg_slice);
    if !validate_stream_cfg(&cfg) {
        return -2;
    }

    let fast = slice::from_raw_parts_mut(fast_ptr, dim);
    let slow = slice::from_raw_parts_mut(slow_ptr, dim);
    let meta = slice::from_raw_parts_mut(meta_ptr, 10);
    if meta[0] > 0 && (fast.iter().any(|v| !v.is_finite()) || slow.iter().any(|v| !v.is_finite())) {
        return -2;
    }

    if data_len == 0 {
        *out_windows_written = 0;
        return 0;
    }

    let n_windows = data_len.div_ceil(window_size);
    if n_windows > max_windows {
        return -3;
    }

    let data = slice::from_raw_parts(data_ptr, data_len);
    let out_routes = slice::from_raw_parts_mut(out_routes_ptr, max_windows);
    let out_mods = slice::from_raw_parts_mut(out_modalities_ptr, max_windows);
    let out_laws = slice::from_raw_parts_mut(out_law_flags_ptr, max_windows);
    let out_res = slice::from_raw_parts_mut(out_residuals_ptr, max_windows);
    let out_surp = slice::from_raw_parts_mut(out_surprises_ptr, max_windows);

    let mut feats = [0.0f64; STREAM_FEATURE_COUNT];
    let mut latent = [0.0f64; STREAM_MAX_DIM];
    let mut seq = meta[0];
    let mut stable_steps = meta[1];
    let mut total_bytes = meta[2];
    let mut routine_cnt = meta[3];
    let mut inspect_cnt = meta[4];
    let mut novel_cnt = meta[5];
    let mut warmup_cnt = meta[6];
    let mut law_hits = meta[7];
    let mut prev_key = meta[8];
    let mut prev_delta = meta[9];

    let mut last_slice: &[u8] = &[];
    for w_idx in 0..n_windows {
        let start = w_idx * window_size;
        let end = core::cmp::min(start + window_size, data_len);
        let win = &data[start..end];
        last_slice = win;

        let (modality, w_key) = classify_and_extract_window(win, &mut feats);
        project_features_to_latent(&feats, dim, &mut latent[..dim]);
        let (route, residual, ratio) = step_active_observer_inplace(
            &latent[..dim],
            dim,
            fast,
            slow,
            &mut cfg,
            &mut seq,
            &mut stable_steps,
        );

        let law_flag = if seq <= 1 {
            LAW_NONE
        } else if w_key == prev_key {
            LAW_REPEAT
        } else {
            let d = w_key.wrapping_sub(prev_key);
            if seq >= 3 && d == prev_delta && d != 0 {
                LAW_STRIDE
            } else if route == ROUTE_ROUTINE && (0.0..0.05).contains(&residual) {
                LAW_STATIONARY
            } else {
                LAW_NONE
            }
        };
        if seq >= 2 {
            prev_delta = w_key.wrapping_sub(prev_key);
        }
        prev_key = w_key;
        if law_flag != LAW_NONE {
            law_hits = law_hits.saturating_add(1);
        }

        total_bytes = total_bytes.saturating_add(win.len() as u64);
        match route {
            ROUTE_WARMUP => warmup_cnt = warmup_cnt.saturating_add(1),
            ROUTE_ROUTINE => routine_cnt = routine_cnt.saturating_add(1),
            ROUTE_INSPECT => inspect_cnt = inspect_cnt.saturating_add(1),
            _ => novel_cnt = novel_cnt.saturating_add(1),
        }

        out_routes[w_idx] = route;
        out_mods[w_idx] = modality;
        out_laws[w_idx] = law_flag;
        out_res[w_idx] = residual;
        out_surp[w_idx] = ratio;
    }

    cfg_slice.copy_from_slice(&cfg);
    meta[0] = seq;
    meta[1] = stable_steps;
    meta[2] = total_bytes;
    meta[3] = routine_cnt;
    meta[4] = inspect_cnt;
    meta[5] = novel_cnt;
    meta[6] = warmup_cnt;
    meta[7] = law_hits;
    meta[8] = prev_key;
    meta[9] = prev_delta;

    let last_dg = sha256_bytes(last_slice);
    slice::from_raw_parts_mut(out_last_digest32, 32).copy_from_slice(&last_dg);
    *out_windows_written = n_windows;
    0
}

/// Native Rust batch execution of two-timescale `ActiveStreamObserver` over `[n_steps, dim]` f64 vectors.
///
/// # Safety
///
/// `vectors_ptr` must be valid for `n_steps * dim` readable `f64`s, `fast_ptr` and `slow_ptr` for
/// `dim` writable `f64`s, `cfg_state_ptr` for 12 `f64`s, `meta_ptr` for 2 `u64`s, and per-step
/// output arrays for `n_steps` writable elements without aliasing.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vl_active_observer_batch_f64(
    vectors_ptr: *const f64,
    n_steps: usize,
    dim: usize,
    fast_ptr: *mut f64,
    slow_ptr: *mut f64,
    cfg_state_ptr: *mut f64,
    meta_ptr: *mut u64,
    out_routes_ptr: *mut u8,
    out_residuals_ptr: *mut f64,
    out_surprises_ptr: *mut f64,
) -> i32 {
    if dim == 0 || dim > 4096 {
        return -2;
    }
    let Some(total_elems) = n_steps.checked_mul(dim) else {
        return -1;
    };
    let (
        Some((va, vb)),
        Some((fa, fb)),
        Some((sa, sb)),
        Some((ca, cb)),
        Some((ma, mb)),
        Some((ra, rb)),
        Some((rea, reb)),
        Some((sua, sub)),
    ) = (
        valid_slice_span(vectors_ptr, total_elems),
        valid_slice_span(fast_ptr as *const f64, dim),
        valid_slice_span(slow_ptr as *const f64, dim),
        valid_slice_span(cfg_state_ptr as *const f64, 12),
        valid_slice_span(meta_ptr as *const u64, 2),
        valid_slice_span(out_routes_ptr as *const u8, n_steps),
        valid_slice_span(out_residuals_ptr as *const f64, n_steps),
        valid_slice_span(out_surprises_ptr as *const f64, n_steps),
    )
    else {
        return -1;
    };
    let mut_spans = [
        (fa, fb),
        (sa, sb),
        (ca, cb),
        (ma, mb),
        (ra, rb),
        (rea, reb),
        (sua, sub),
    ];
    for (i, &(x0, x1)) in mut_spans.iter().enumerate() {
        if ranges_overlap(x0, x1, va, vb) {
            return -1;
        }
        for &(y0, y1) in &mut_spans[i + 1..] {
            if ranges_overlap(x0, x1, y0, y1) {
                return -1;
            }
        }
    }

    let cfg_slice = slice::from_raw_parts_mut(cfg_state_ptr, 12);
    let mut cfg = [0.0f64; 12];
    cfg.copy_from_slice(cfg_slice);
    if !validate_stream_cfg(&cfg) {
        return -2;
    }
    let fast = slice::from_raw_parts_mut(fast_ptr, dim);
    let slow = slice::from_raw_parts_mut(slow_ptr, dim);
    let meta = slice::from_raw_parts_mut(meta_ptr, 2);
    if meta[0] > 0 && (fast.iter().any(|v| !v.is_finite()) || slow.iter().any(|v| !v.is_finite())) {
        return -2;
    }
    if n_steps == 0 {
        return 0;
    }
    let vecs = slice::from_raw_parts(vectors_ptr, total_elems);
    if vecs.iter().any(|v| !v.is_finite()) {
        return -2;
    }
    let out_routes = slice::from_raw_parts_mut(out_routes_ptr, n_steps);
    let out_res = slice::from_raw_parts_mut(out_residuals_ptr, n_steps);
    let out_surp = slice::from_raw_parts_mut(out_surprises_ptr, n_steps);

    let mut seq = meta[0];
    let mut stable = meta[1];
    for i in 0..n_steps {
        let row = &vecs[i * dim..(i + 1) * dim];
        let (rt, res, ratio) =
            step_active_observer_inplace(row, dim, fast, slow, &mut cfg, &mut seq, &mut stable);
        out_routes[i] = rt;
        out_res[i] = res;
        out_surp[i] = ratio;
    }
    cfg_slice.copy_from_slice(&cfg);
    meta[0] = seq;
    meta[1] = stable;
    0
}

// ============================================================================
// ============================================================================
// 9. Ordered F32 Linear Accumulation Policy Kernel
// ============================================================================

/// Scalar ordered accumulation modes accepted by `vl_policy_linear_f32`.
///
/// - 0: binary32 fused multiply-add, rounded once per feature.
/// - 1: binary32 separately rounded multiply then add.
/// - 2: binary64 fused multiply-add, rounded once per feature.
/// - 3: binary64 separately rounded multiply then add.
/// Exact-rational accumulation is intentionally not offered by this native kernel.
pub const POLICY_LINEAR_F32_FMA: u32 = 0;
pub const POLICY_LINEAR_F32_SEPARATE: u32 = 1;
pub const POLICY_LINEAR_F64_FMA: u32 = 2;
pub const POLICY_LINEAR_F64_SEPARATE: u32 = 3;

/// Return the C-ABI revision for the ordered policy-linear kernel.
#[no_mangle]
pub extern "C" fn vl_policy_linear_f32_abi_version() -> u32 {
    1
}

#[inline(never)]
fn policy_linear_mul_f32_separate(left: f32, right: f32) -> f32 {
    left * right
}

#[inline(never)]
fn policy_linear_add_f32_separate(left: f32, right: f32) -> f32 {
    left + right
}

#[inline(never)]
fn policy_linear_mul_f64_separate(left: f64, right: f64) -> f64 {
    left * right
}

#[inline(never)]
fn policy_linear_add_f64_separate(left: f64, right: f64) -> f64 {
    left + right
}

/// Ordered row-major F32 linear reference kernel over already decoded slices.
///
/// Returns:
/// - 0 on success;
/// - -1 for unsupported dimensions or slice lengths;
/// - -2 for non-finite operands, intermediate values, or outputs;
/// - -3 for an unsupported accumulation mode.
///
/// `bias=None` initializes each row accumulator to positive zero. Products
/// are traversed in increasing feature index; no reduction tree or reassociation
/// is performed. The result is always rounded to F32 when written to `out`.
fn policy_linear_f32_scalar(
    mode: u32,
    rows: usize,
    cols: usize,
    input: &[f32],
    weights: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> i32 {
    if mode > POLICY_LINEAR_F64_SEPARATE {
        return -3;
    }
    if rows == 0 || cols == 0 {
        return -1;
    }
    let Some(weight_len) = rows.checked_mul(cols) else {
        return -1;
    };
    if input.len() != cols || weights.len() != weight_len || out.len() != rows {
        return -1;
    }
    if let Some(values) = bias {
        if values.len() != rows {
            return -1;
        }
        if values.iter().any(|value| !value.is_finite()) {
            return -2;
        }
    }
    if input.iter().any(|value| !value.is_finite())
        || weights.iter().any(|value| !value.is_finite())
    {
        return -2;
    }

    for row in 0..rows {
        let row_weights = &weights[row * cols..(row + 1) * cols];
        let initial = bias.map_or(0.0_f32, |values| values[row]);
        let result = match mode {
            POLICY_LINEAR_F32_FMA => {
                let mut accumulator = initial;
                for col in 0..cols {
                    accumulator = input[col].mul_add(row_weights[col], accumulator);
                    if !accumulator.is_finite() {
                        return -2;
                    }
                }
                accumulator
            }
            POLICY_LINEAR_F32_SEPARATE => {
                let mut accumulator = initial;
                for col in 0..cols {
                    let product =
                        policy_linear_mul_f32_separate(input[col], row_weights[col]);
                    if !product.is_finite() {
                        return -2;
                    }
                    accumulator = policy_linear_add_f32_separate(accumulator, product);
                    if !accumulator.is_finite() {
                        return -2;
                    }
                }
                accumulator
            }
            POLICY_LINEAR_F64_FMA => {
                let mut accumulator = initial as f64;
                for col in 0..cols {
                    accumulator = (input[col] as f64).mul_add(
                        row_weights[col] as f64,
                        accumulator,
                    );
                    if !accumulator.is_finite() {
                        return -2;
                    }
                }
                let output = accumulator as f32;
                if !output.is_finite() {
                    return -2;
                }
                output
            }
            POLICY_LINEAR_F64_SEPARATE => {
                let mut accumulator = initial as f64;
                for col in 0..cols {
                    let product = policy_linear_mul_f64_separate(
                        input[col] as f64,
                        row_weights[col] as f64,
                    );
                    if !product.is_finite() {
                        return -2;
                    }
                    accumulator = policy_linear_add_f64_separate(accumulator, product);
                    if !accumulator.is_finite() {
                        return -2;
                    }
                }
                let output = accumulator as f32;
                if !output.is_finite() {
                    return -2;
                }
                output
            }
            _ => return -3,
        };
        if !result.is_finite() {
            return -2;
        }
        out[row] = if result == 0.0 { 0.0 } else { result };
    }
    0
}

/// Execute a scalar, row-major F32 linear operation under a declared accumulation mode.
///
/// `input_ptr` must reference `cols` aligned finite F32 values, `weights_ptr`
/// must reference `rows * cols` aligned finite row-major F32 values, and
/// `out_ptr` must reference `rows` writable aligned F32 values. `bias_ptr`
/// may be null; otherwise it must reference `rows` aligned finite F32 values.
/// The output must not overlap any input. Read-only input ranges may overlap.
///
/// # Safety
///
/// Every non-null pointer must remain valid for its documented length for the
/// duration of the call. All pointer spans must be correctly aligned and must
/// not wrap the address space.
#[no_mangle]
pub unsafe extern "C" fn vl_policy_linear_f32(
    mode: u32,
    rows: usize,
    cols: usize,
    input_ptr: *const f32,
    weights_ptr: *const f32,
    bias_ptr: *const f32,
    out_ptr: *mut f32,
) -> i32 {
    if mode > POLICY_LINEAR_F64_SEPARATE || rows == 0 || cols == 0 {
        return if mode > POLICY_LINEAR_F64_SEPARATE { -3 } else { -1 };
    }
    let Some(weight_len) = rows.checked_mul(cols) else {
        return -1;
    };
    let (
        Some((input_addr, input_bytes)),
        Some((weights_addr, weights_bytes)),
        Some((out_addr, out_bytes)),
    ) = (
        valid_slice_span(input_ptr, cols),
        valid_slice_span(weights_ptr, weight_len),
        valid_slice_span(out_ptr as *const f32, rows),
    )
    else {
        return -1;
    };
    let bias_span = if bias_ptr.is_null() {
        None
    } else {
        let Some(span) = valid_slice_span(bias_ptr, rows) else {
            return -1;
        };
        Some(span)
    };
    if ranges_overlap(out_addr, out_bytes, input_addr, input_bytes)
        || ranges_overlap(out_addr, out_bytes, weights_addr, weights_bytes)
        || bias_span.map_or(false, |(bias_addr, bias_bytes)| {
            ranges_overlap(out_addr, out_bytes, bias_addr, bias_bytes)
        })
    {
        return -1;
    }

    let input = slice::from_raw_parts(input_ptr, cols);
    let weights = slice::from_raw_parts(weights_ptr, weight_len);
    let bias = if bias_ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(bias_ptr, rows))
    };
    let out = slice::from_raw_parts_mut(out_ptr, rows);
    policy_linear_f32_scalar(mode, rows, cols, input, weights, bias, out)
}

// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{:02x}", b)).collect()
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            to_hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let long = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(
            to_hex(&sha256_bytes(long)),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_k3_and_interval_guards() {
        assert_eq!(vl_k3_eval(0, 0, 0), 2);
        assert_eq!(vl_k3_eval(0, 1, 0), 1);
        assert_eq!(vl_k3_eval(1, 2, 1), 1);
        assert_eq!(vl_k3_eval(2, 0, 1), 1);
        assert_eq!(vl_k3_guard_interval_f64(0.1, 0.4, 0.5), 2);
        assert_eq!(vl_k3_guard_interval_f64(0.6, 0.8, 0.5), 0);
        assert_eq!(vl_k3_guard_interval_f64(0.4, 0.6, 0.5), 1);
        assert_eq!(vl_k3_guard_interval_f64(0.8, 0.2, 0.5), 255);
    }

    #[test]
    fn test_lcg_dual_derivation_and_large_jump() {
        let a = 6364136223846793005u64;
        let c = 1442695040888963407u64;
        let m = (1u64 << 61) - 1;
        let x0 = 42u64;
        let mut iter_x = x0;
        for _ in 0..500 {
            iter_x = (((a as u128) * (iter_x as u128) + (c as u128)) % (m as u128)) as u64;
        }
        let mut out = 0u64;
        let rc = unsafe { vl_lcg_jump_dual_u64(a, c, m, x0, 500, &mut out) };
        assert_eq!(rc, 0);
        assert_eq!(out, iter_x);
    }

    #[test]
    fn test_reversible_shear_bijection_and_jump() {
        let k = 0x0003_0000u32;
        let x0 = 0x1234_5678u32;
        let mut cur = x0;
        for _ in 0..37 {
            cur = reversible_shear_jump_u32(cur, k, 1).unwrap();
        }
        let jumped = reversible_shear_jump_u32(x0, k, 37).unwrap();
        assert_eq!(jumped, cur);
        let inverted = reversible_shear_jump_u32(jumped, k, -37).unwrap();
        assert_eq!(inverted, x0);
        // Non-multiple of 65536 must be refused!
        assert_eq!(reversible_shear_jump_u32(x0, 0x0003_0001, 1), Err(-2));
    }

    #[test]
    fn test_gf2_four_russians_512bit_equivalence() {
        let n_words = 8usize; // 512 bits
        let w = 64 * n_words;
        let mut a_cols = vec![0u64; w * n_words];
        let mut state_rng = 0x9E37_79B9_7F4A_7C15u64;
        for slot in &mut a_cols {
            state_rng ^= state_rng << 13;
            state_rng ^= state_rng >> 7;
            state_rng ^= state_rng << 17;
            *slot = state_rng;
        }
        let mut b = [0u64; 8];
        let mut x0 = [0u64; 8];
        for i in 0..8 {
            b[i] = 0xA5A5_5A5A_0123_4567u64.wrapping_mul((i as u64) + 3);
            x0[i] = 0xDEAD_BEEF_CAFE_BABEu64.wrapping_add((i as u64) * 17);
        }
        let mut out_iter = [0u64; 8];
        let mut out_pow = [0u64; 8];
        assert_eq!(
            gf2_affine_steps_col_major(&a_cols, &b, &x0, n_words, 317, &mut out_iter),
            0
        );
        assert_eq!(
            gf2_affine_pow_col_major(&a_cols, &b, &x0, n_words, 317, &mut out_pow),
            0
        );
        assert_eq!(out_iter, out_pow);
    }

    #[test]
    fn test_rms_norm_and_flash_merge() {
        let x = [1.0f32, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
        let w = [1.0f32; 8];
        let mut out = [0.0f32; 8];
        let rc = unsafe { vl_rms_norm_f32(1, 8, x.as_ptr(), w.as_ptr(), 1e-6, out.as_mut_ptr()) };
        assert_eq!(rc, 0);
        let mean_sq = (1.0 + 4.0 + 9.0 + 16.0) * 2.0 / 8.0;
        let expected0 = (1.0 / (mean_sq + 1e-6_f64).sqrt()) as f32;
        assert!((out[0] - expected0).abs() < 1e-7);

        // Extreme finite f32 magnitudes (1e20 overflow & 1e-23 underflow in naive f32 squaring, plus subnormals)
        let x_big = [1e20_f32; 16];
        let w16 = [1.0_f32; 16];
        let mut out16 = [0.0_f32; 16];
        assert_eq!(
            unsafe {
                vl_rms_norm_f32(
                    1,
                    16,
                    x_big.as_ptr(),
                    w16.as_ptr(),
                    1e-6,
                    out16.as_mut_ptr(),
                )
            },
            0
        );
        assert!((out16[0] - 1.0_f32).abs() <= 1e-6);

        let x_tiny = [1e-23_f32; 16];
        assert_eq!(
            unsafe {
                vl_rms_norm_f32(
                    1,
                    16,
                    x_tiny.as_ptr(),
                    w16.as_ptr(),
                    0.0,
                    out16.as_mut_ptr(),
                )
            },
            0
        );
        assert!((out16[0] - 1.0_f32).abs() <= 1e-6);

        let x_sub = [1e-40_f32; 16];
        assert_eq!(
            unsafe {
                vl_rms_norm_f32(1, 16, x_sub.as_ptr(), w16.as_ptr(), 0.0, out16.as_mut_ptr())
            },
            0
        );
        assert!((out16[0] - 1.0_f32).abs() <= 1e-5);

        let x_zero = [0.0_f32; 16];
        assert_eq!(
            unsafe {
                vl_rms_norm_f32(
                    1,
                    16,
                    x_zero.as_ptr(),
                    w16.as_ptr(),
                    0.0,
                    out16.as_mut_ptr(),
                )
            },
            0
        );
        assert_eq!(out16[0], 0.0_f32);

        // NaN input rejected
        let bad_x = [f32::NAN; 8];
        let rc_bad =
            unsafe { vl_rms_norm_f32(1, 8, bad_x.as_ptr(), w.as_ptr(), 1e-6, out.as_mut_ptr()) };
        assert_eq!(rc_bad, -2);
    }

    #[test]
    fn test_ffi_overflow_aliasing_and_flash_nan_rejection() {
        let mut buf = [1.0_f32; 8];
        let w = [1.0_f32; 8];
        let mut out = [0.0_f32; 8];

        // Overflowing rows * cols (2^32 * 2^32 == 0 mod 2^64 on 64-bit) rejected cleanly with -1
        let big = (1usize << 31).saturating_mul(2);
        if big > 0 {
            let rc_ov = unsafe {
                vl_rms_norm_f32(big, big, buf.as_ptr(), w.as_ptr(), 1e-6, out.as_mut_ptr())
            };
            assert_eq!(rc_ov, -1);
        }

        // Aliasing out_ptr == x_ptr rejected with -1
        let rc_alias =
            unsafe { vl_rms_norm_f32(1, 8, buf.as_ptr(), w.as_ptr(), 1e-6, buf.as_mut_ptr()) };
        assert_eq!(rc_alias, -1);

        // Flash merge rejects NaN in o_b and malformed (m != -inf, l == 0) atomically without mutating o_a
        let mut ma = [0.0_f64];
        let mut la = [1.0_f64];
        let mut oa = [3.0_f64, 4.0_f64];
        let mb = [0.0_f64];
        let lb = [1.0_f64];
        let ob_nan = [f64::NAN, 2.0_f64];
        let rc_nan = unsafe {
            vl_online_flash_merge_f64(
                1,
                2,
                ma.as_mut_ptr(),
                la.as_mut_ptr(),
                oa.as_mut_ptr(),
                mb.as_ptr(),
                lb.as_ptr(),
                ob_nan.as_ptr(),
            )
        };
        assert_eq!(rc_nan, -2);
        assert_eq!(oa, [3.0_f64, 4.0_f64]);

        let mb_bad_id = [5.0_f64];
        let lb_zero = [0.0_f64];
        let ob_ok = [0.0_f64, 0.0_f64];
        let rc_bad_id = unsafe {
            vl_online_flash_merge_f64(
                1,
                2,
                ma.as_mut_ptr(),
                la.as_mut_ptr(),
                oa.as_mut_ptr(),
                mb_bad_id.as_ptr(),
                lb_zero.as_ptr(),
                ob_ok.as_ptr(),
            )
        };
        assert_eq!(rc_bad_id, -2);
    }

    #[test]
    fn test_policy_linear_f32_fma_and_separate_midpoint_divergence() {
        let input = [1.0_f32 + f32::EPSILON];
        let weights = [1.0_f32 - (f32::EPSILON * 0.5)];
        let bias = [-1.0_f32];
        let mut fused = [0.0_f32];
        let mut separate = [0.0_f32];
        assert_eq!(
            policy_linear_f32_scalar(
                POLICY_LINEAR_F32_FMA, 1, 1, &input, &weights, Some(&bias), &mut fused
            ),
            0
        );
        assert_eq!(
            policy_linear_f32_scalar(
                POLICY_LINEAR_F32_SEPARATE, 1, 1, &input, &weights, Some(&bias), &mut separate
            ),
            0
        );
        let exact_f64 = (input[0] as f64) * (weights[0] as f64) - 1.0_f64;
        assert_eq!(fused[0].to_bits(), (exact_f64 as f32).to_bits());
        assert_eq!(separate[0].to_bits(), 0.0_f32.to_bits());
        assert_ne!(fused[0].to_bits(), separate[0].to_bits());
    }

    #[test]
    fn test_policy_linear_f32_preserves_provided_feature_order() {
        let input = [1.0_f32, 1.0_f32, 1.0_f32];
        let weights = [1.0_f32, -1.0_f32, 2.0_f32.powi(-24)];
        let mut first_order = [0.0_f32];
        let mut second_order = [0.0_f32];
        assert_eq!(
            policy_linear_f32_scalar(
                POLICY_LINEAR_F32_FMA, 1, 3, &input, &weights, None, &mut first_order
            ),
            0
        );
        let permuted = [1.0_f32, 2.0_f32.powi(-24), -1.0_f32];
        assert_eq!(
            policy_linear_f32_scalar(
                POLICY_LINEAR_F32_FMA, 1, 3, &input, &permuted, None, &mut second_order
            ),
            0
        );
        assert_eq!(first_order[0], 2.0_f32.powi(-24));
        assert_eq!(second_order[0], 0.0_f32);
    }

    #[test]
    fn test_policy_linear_f64_accumulator_and_no_bias() {
        let input = [1.0_f32, 2.0_f32];
        let weights = [1.0_f32, -1.0_f32];
        let mut fused = [0.0_f32];
        let mut separate = [0.0_f32];
        assert_eq!(
            policy_linear_f32_scalar(
                POLICY_LINEAR_F64_FMA, 1, 2, &input, &weights, None, &mut fused
            ),
            0
        );
        assert_eq!(
            policy_linear_f32_scalar(
                POLICY_LINEAR_F64_SEPARATE, 1, 2, &input, &weights, None, &mut separate
            ),
            0
        );
        assert_eq!(fused[0], -1.0);
        assert_eq!(separate[0], -1.0);
    }

    #[test]
    fn test_policy_linear_f32_refuses_non_finite_and_unsupported_policy() {
        let input = [f32::NAN];
        let weights = [1.0_f32];
        let mut out = [0.0_f32];
        assert_eq!(
            policy_linear_f32_scalar(
                POLICY_LINEAR_F32_FMA, 1, 1, &input, &weights, None, &mut out
            ),
            -2
        );
        let input_ok = [1.0_f32];
        assert_eq!(
            policy_linear_f32_scalar(99, 1, 1, &input_ok, &weights, None, &mut out),
            -3
        );
        assert_eq!(
            policy_linear_f32_scalar(
                POLICY_LINEAR_F32_FMA, 1, 1, &input_ok, &weights, Some(&[]), &mut out
            ),
            -1
        );
    }

    #[test]
    fn test_policy_linear_f32_abi_version_is_stable() {
        assert_eq!(vl_policy_linear_f32_abi_version(), 1);
    }

    #[test]
    fn test_policy_linear_f32_c_abi_validates_pointers_and_aliasing() {
        let input = [1.0_f32];
        let weights = [2.0_f32];
        let mut out = [0.0_f32];
        let rc = unsafe {
            vl_policy_linear_f32(
                POLICY_LINEAR_F32_FMA,
                1,
                1,
                input.as_ptr(),
                weights.as_ptr(),
                core::ptr::null(),
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(out, [2.0_f32]);

        let rc_null = unsafe {
            vl_policy_linear_f32(
                POLICY_LINEAR_F32_FMA,
                1,
                1,
                core::ptr::null(),
                weights.as_ptr(),
                core::ptr::null(),
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc_null, -1);

        let rc_alias = unsafe {
            vl_policy_linear_f32(
                POLICY_LINEAR_F32_FMA,
                1,
                1,
                input.as_ptr(),
                weights.as_ptr(),
                core::ptr::null(),
                input.as_ptr() as *mut f32,
            )
        };
        assert_eq!(rc_alias, -1);

        let rc_bad_mode = unsafe {
            vl_policy_linear_f32(
                99,
                1,
                1,
                input.as_ptr(),
                weights.as_ptr(),
                core::ptr::null(),
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc_bad_mode, -3);
    }

    #[test]
    fn test_ckn001_rule90_and_rho_atlas_kernels() {
        // Rule 90 Frobenius kernel parity against 137 direct steps on an odd ring (n = 97)
        let n = 97usize;
        let mut x0 = vec![0u8; n];
        for (i, slot) in x0.iter_mut().enumerate() {
            *slot = ((i * 37 + 11) % 3 == 0) as u8;
        }
        let mut ref_s = x0.clone();
        for _ in 0..137 {
            let mut nxt = vec![0u8; n];
            for i in 0..n {
                nxt[i] = ref_s[(i + n - 1) % n] ^ ref_s[(i + 1) % n];
            }
            ref_s = nxt;
        }
        let mut out = vec![0u8; n];
        let rc = unsafe { vl_rule90_navigate_u8(x0.as_ptr(), n, 137, out.as_mut_ptr()) };
        assert_eq!(rc, 0);
        assert_eq!(out, ref_s);

        // Rho-Orbit Atlas on 6-state graph: 0->1->2->3->1 (cycle 1,2,3; tail 0), 4->5->5 (fixed point 5; tail 4)
        let f = [1i32, 2, 3, 1, 5, 5];
        let mut h = [0i32; 6];
        let mut e = [0i32; 6];
        let mut c = [0i32; 6];
        let mut p = [0i32; 6];
        let mut n_cyc = 0i32;
        let rc_rho = unsafe {
            vl_rho_atlas_build_i32(
                f.as_ptr(),
                6,
                h.as_mut_ptr(),
                e.as_mut_ptr(),
                c.as_mut_ptr(),
                p.as_mut_ptr(),
                &mut n_cyc as *mut i32,
            )
        };
        assert_eq!(rc_rho, 0);
        assert_eq!(n_cyc, 2);
        assert_eq!(h, [1, 0, 0, 0, 1, 0]);
        assert_eq!(e, [1, 1, 2, 3, 5, 5]);
        assert_eq!(c[0], c[1]);
        assert_eq!(c[1], c[2]);
        assert_eq!(c[2], c[3]);
        assert_eq!(c[4], c[5]);
        assert_ne!(c[0], c[4]);
        assert_eq!(p[0], -1);
        assert_eq!(p[4], -1);
        assert_eq!(p[5], 0);
    }

    #[test]
    fn test_vlkc_binary_capsule_all_four_substrates() {
        // 1. Kind 1: lcg_mod (stride=2, origin=100, tick=140)
        let mut cap_lcg = [0u8; 96];
        cap_lcg[0..4].copy_from_slice(&VLKC_MAGIC);
        cap_lcg[4] = VLKC_VERSION;
        cap_lcg[5] = VLKC_KIND_LCG_MOD;
        cap_lcg[8..16].copy_from_slice(&100i64.to_le_bytes());
        cap_lcg[16..24].copy_from_slice(&2u64.to_le_bytes());
        cap_lcg[24..32].copy_from_slice(&140i64.to_le_bytes());
        cap_lcg[64..72].copy_from_slice(&1103515245u64.to_le_bytes());
        cap_lcg[72..80].copy_from_slice(&12345u64.to_le_bytes());
        cap_lcg[80..88].copy_from_slice(&(1u64 << 31).to_le_bytes());
        cap_lcg[88..96].copy_from_slice(&42u64.to_le_bytes());
        let mut out_lcg = [0u8; 96];
        let mut dg = [0u8; 32];
        assert_eq!(
            capsule_step_binary(&cap_lcg, 1000, &mut out_lcg, &mut dg),
            96
        );
        assert_eq!(read_i64_le(&out_lcg, 24), 2140);
        assert_eq!(
            read_u64_le(&out_lcg, 88),
            lcg_jump_monoid_u64(1103515245, 12345, 1u64 << 31, 42, 1000)
        );
        assert_eq!(dg, sha256_bytes(&out_lcg));
        // Negative delta_steps refused for LCG
        assert_eq!(capsule_step_binary(&cap_lcg, -1, &mut out_lcg, &mut dg), -3);
        // Off-stride tick refused
        cap_lcg[24..32].copy_from_slice(&141i64.to_le_bytes());
        assert_eq!(capsule_step_binary(&cap_lcg, 1, &mut out_lcg, &mut dg), -2);

        // 2. Kind 2: cubic_shear_u32 (forward + exact inverse)
        let mut cap_sh = [0u8; 72];
        cap_sh[0..4].copy_from_slice(&VLKC_MAGIC);
        cap_sh[4] = VLKC_VERSION;
        cap_sh[5] = VLKC_KIND_CUBIC_SHEAR_U32;
        cap_sh[16..24].copy_from_slice(&1u64.to_le_bytes());
        cap_sh[64..68].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        cap_sh[68..72].copy_from_slice(&0x0007_0000u32.to_le_bytes());
        let mut out_sh = [0u8; 72];
        let mut back_sh = [0u8; 72];
        assert_eq!(
            capsule_step_binary(&cap_sh, 999_999, &mut out_sh, &mut dg),
            72
        );
        assert_eq!(
            capsule_step_binary(&out_sh, -999_999, &mut back_sh, &mut dg),
            72
        );
        assert_eq!(back_sh, cap_sh);

        // 3. Kind 3: affine_z32 (3x3 homogeneous: x' = x + y + 1, y' = y + 3, 1' = 1)
        let dim = 3usize;
        let len_z32 = 68 + 4 * dim + 4 * dim * dim;
        let mut cap_z32 = vec![0u8; len_z32];
        cap_z32[0..4].copy_from_slice(&VLKC_MAGIC);
        cap_z32[4] = VLKC_VERSION;
        cap_z32[5] = VLKC_KIND_AFFINE_Z32;
        cap_z32[16..24].copy_from_slice(&1u64.to_le_bytes());
        cap_z32[64] = dim as u8;
        let st = [5u32, 7u32, 1u32];
        for (i, &v) in st.iter().enumerate() {
            cap_z32[68 + 4 * i..68 + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mat = [1u32, 1, 1, 0, 1, 3, 0, 0, 1];
        for (i, &v) in mat.iter().enumerate() {
            cap_z32[68 + 12 + 4 * i..68 + 12 + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut out_z32 = vec![0u8; len_z32];
        assert_eq!(
            capsule_step_binary(&cap_z32, 100, &mut out_z32, &mut dg),
            len_z32 as i32
        );
        let mut rx = 5u32;
        let mut ry = 7u32;
        for _ in 0..100 {
            rx = rx.wrapping_add(ry).wrapping_add(1);
            ry = ry.wrapping_add(3);
        }
        assert_eq!(read_u32_le(&out_z32, 68), rx);
        assert_eq!(read_u32_le(&out_z32, 72), ry);
        assert_eq!(read_u32_le(&out_z32, 76), 1);

        // 4. Kind 4: gf2_affine (1 word = 64-bit xorshift32 embedded in low 32 bits)
        let n_words = 1usize;
        let len_gf2 = 68 + 8 + 8 + 8 * 64;
        let mut cap_gf2 = vec![0u8; len_gf2];
        cap_gf2[0..4].copy_from_slice(&VLKC_MAGIC);
        cap_gf2[4] = VLKC_VERSION;
        cap_gf2[5] = VLKC_KIND_GF2_AFFINE;
        cap_gf2[16..24].copy_from_slice(&1u64.to_le_bytes());
        cap_gf2[64] = n_words as u8;
        let x0 = 0xDEAD_BEEFu32;
        cap_gf2[68..76].copy_from_slice(&(x0 as u64).to_le_bytes());
        // Build xorshift32 column-major matrix
        let xorshift32 = |mut v: u32| -> u32 {
            v ^= v << 13;
            v ^= v >> 17;
            v ^= v << 5;
            v
        };
        for j in 0..32usize {
            let col = xorshift32(1u32 << j) as u64;
            cap_gf2[84 + 8 * j..84 + 8 * j + 8].copy_from_slice(&col.to_le_bytes());
        }
        for j in 32..64usize {
            let col = 1u64 << j;
            cap_gf2[84 + 8 * j..84 + 8 * j + 8].copy_from_slice(&col.to_le_bytes());
        }
        let mut out_gf2 = vec![0u8; len_gf2];
        assert_eq!(
            capsule_step_binary(&cap_gf2, 1000, &mut out_gf2, &mut dg),
            len_gf2 as i32
        );
        let mut expected = x0;
        for _ in 0..1000 {
            expected = xorshift32(expected);
        }
        assert_eq!(read_u64_le(&out_gf2, 68) as u32, expected);
    }

    #[test]
    fn test_streaming_structural_vision_modality_novelty_and_laws() {
        let dim = 64usize;
        let win_sz = 128usize;
        let mut fast = vec![0.0f64; dim];
        let mut slow = vec![0.0f64; dim];
        let mut cfg = [
            0.8, 0.35, 0.02, 0.60, 0.95, 0.20, 0.05, 1e-3, 2.0, 4.0, 1.25, 1e-3,
        ];
        let mut meta = [0u64; 10];

        // 8 repeated JSON windows followed by 1 sudden HTTP HTML shock window
        let json_win = format!("{:<128}", "{\"price\":49,\"tier\":\"pro\",\"ok\":true}");
        let http_win = format!(
            "{:<128}",
            "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html><body>Alert</body></html>"
        );
        let mut chunk = Vec::with_capacity(9 * win_sz);
        for _ in 0..8 {
            chunk.extend_from_slice(&json_win.as_bytes()[..win_sz]);
        }
        chunk.extend_from_slice(&http_win.as_bytes()[..win_sz]);

        let mut routes = [0u8; 9];
        let mut mods = [0u8; 9];
        let mut laws = [0u8; 9];
        let mut res = [0.0f64; 9];
        let mut surp = [0.0f64; 9];
        let mut last_dg = [0u8; 32];
        let mut written = 0usize;

        let rc = unsafe {
            vl_stream_vision_scan(
                chunk.as_ptr(),
                chunk.len(),
                win_sz,
                dim,
                fast.as_mut_ptr(),
                slow.as_mut_ptr(),
                cfg.as_mut_ptr(),
                meta.as_mut_ptr(),
                routes.as_mut_ptr(),
                mods.as_mut_ptr(),
                laws.as_mut_ptr(),
                res.as_mut_ptr(),
                surp.as_mut_ptr(),
                last_dg.as_mut_ptr(),
                9,
                &mut written as *mut usize,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(written, 9);
        assert_eq!(routes[0], ROUTE_WARMUP);
        for i in 1..8 {
            assert_eq!(routes[i], ROUTE_ROUTINE);
            assert_eq!(mods[i], MODALITY_JSON);
            assert_eq!(laws[i], LAW_REPEAT);
        }
        assert_eq!(mods[8], MODALITY_HTTP);
        assert_eq!(routes[8], ROUTE_NOVEL);
        assert_eq!(last_dg, sha256_bytes(&http_win.as_bytes()[..win_sz]));
        assert_eq!(meta[0], 9);
        assert_eq!(meta[2], (9 * win_sz) as u64);
        assert_eq!(meta[7], 7); // 7 repeated JSON law hits

        // Verify stride-law detection on binary counter windows
        let mut bin_stream = Vec::with_capacity(6 * 16);
        for k in 0..6u64 {
            let mut w = [0u8; 16];
            w[0..8].copy_from_slice(&(1000u64 + k * 37).to_le_bytes());
            w[8..16].copy_from_slice(&[0xFF, 0x01, 0x02, 0x03, 0x00, 0x7F, 0x80, 0xFE]);
            bin_stream.extend_from_slice(&w);
        }
        let mut fast2 = vec![0.0f64; 32];
        let mut slow2 = vec![0.0f64; 32];
        let mut cfg2 = [
            0.8, 0.35, 0.02, 0.60, 0.95, 0.20, 0.05, 1e-3, 2.0, 4.0, 1.25, 1e-3,
        ];
        let mut meta2 = [0u64; 10];
        let mut routes2 = [0u8; 6];
        let mut mods2 = [0u8; 6];
        let mut laws2 = [0u8; 6];
        let mut res2 = [0.0f64; 6];
        let mut surp2 = [0.0f64; 6];
        let mut written2 = 0usize;
        let rc2 = unsafe {
            vl_stream_vision_scan(
                bin_stream.as_ptr(),
                bin_stream.len(),
                16,
                32,
                fast2.as_mut_ptr(),
                slow2.as_mut_ptr(),
                cfg2.as_mut_ptr(),
                meta2.as_mut_ptr(),
                routes2.as_mut_ptr(),
                mods2.as_mut_ptr(),
                laws2.as_mut_ptr(),
                res2.as_mut_ptr(),
                surp2.as_mut_ptr(),
                last_dg.as_mut_ptr(),
                6,
                &mut written2 as *mut usize,
            )
        };
        assert_eq!(rc2, 0);
        assert_eq!(written2, 6);
        assert_eq!(laws2[2], LAW_STRIDE);
        assert_eq!(laws2[5], LAW_STRIDE);

        // NaN rejection in vl_active_observer_batch_f64
        let bad_vecs = [1.0f64, f64::NAN, 0.0, 0.0];
        let mut b_fast = [0.0f64; 2];
        let mut b_slow = [0.0f64; 2];
        let mut b_cfg = [
            0.8, 0.35, 0.02, 0.60, 0.95, 0.20, 0.05, 1e-3, 2.0, 4.0, 1.25, 1e-3,
        ];
        let mut b_meta = [0u64; 2];
        let mut b_routes = [0u8; 2];
        let mut b_res = [0.0f64; 2];
        let mut b_surp = [0.0f64; 2];
        let rc_bad = unsafe {
            vl_active_observer_batch_f64(
                bad_vecs.as_ptr(),
                2,
                2,
                b_fast.as_mut_ptr(),
                b_slow.as_mut_ptr(),
                b_cfg.as_mut_ptr(),
                b_meta.as_mut_ptr(),
                b_routes.as_mut_ptr(),
                b_res.as_mut_ptr(),
                b_surp.as_mut_ptr(),
            )
        };
        assert_eq!(rc_bad, -2);
    }

    #[test]
    fn test_stage9_hardening_flags_novelty_and_det_log() {
        // 1. VLKC flags bit 0 (RV32 origin) MUST be refused on Kind 1 (lcg_mod) and Kind 2 (cubic_shear)
        let mut cap_lcg = [0u8; 96];
        cap_lcg[0..4].copy_from_slice(&VLKC_MAGIC);
        cap_lcg[4] = VLKC_VERSION;
        cap_lcg[5] = VLKC_KIND_LCG_MOD;
        cap_lcg[6..8].copy_from_slice(&1u16.to_le_bytes());
        cap_lcg[16..24].copy_from_slice(&1u64.to_le_bytes());
        cap_lcg[80..88].copy_from_slice(&97u64.to_le_bytes());
        let mut out = [0u8; 96];
        let mut dg = [0u8; 32];
        assert_eq!(capsule_step_binary(&cap_lcg, 1, &mut out, &mut dg), -2);

        let mut cap_sh = [0u8; 72];
        cap_sh[0..4].copy_from_slice(&VLKC_MAGIC);
        cap_sh[4] = VLKC_VERSION;
        cap_sh[5] = VLKC_KIND_CUBIC_SHEAR_U32;
        cap_sh[6..8].copy_from_slice(&1u16.to_le_bytes());
        cap_sh[16..24].copy_from_slice(&1u64.to_le_bytes());
        let mut out_sh = [0u8; 72];
        assert_eq!(capsule_step_binary(&cap_sh, 1, &mut out_sh, &mut dg), -2);

        // 2. novelty_ratio <= 1.0 MUST be refused in validate_stream_cfg / vl_active_observer_batch_f64
        let mut bad_cfg = [
            0.8, 0.35, 0.02, 0.60, 0.95, 0.20, 0.05, 1e-3, 0.5, 1.0, 0.2, 1e-3,
        ];
        assert!(!validate_stream_cfg(&bad_cfg));
        bad_cfg[9] = 0.8;
        assert!(!validate_stream_cfg(&bad_cfg));
        let vecs = [0.0f64, 0.0, 1e-3, 1e-3];
        let mut b_fast = [0.0f64; 2];
        let mut b_slow = [0.0f64; 2];
        let mut b_meta = [0u64; 2];
        let mut b_routes = [0u8; 2];
        let mut b_res = [0.0f64; 2];
        let mut b_surp = [0.0f64; 2];
        bad_cfg[9] = 1.0;
        let rc_nov = unsafe {
            vl_active_observer_batch_f64(
                vecs.as_ptr(),
                2,
                2,
                b_fast.as_mut_ptr(),
                b_slow.as_mut_ptr(),
                bad_cfg.as_mut_ptr(),
                b_meta.as_mut_ptr(),
                b_routes.as_mut_ptr(),
                b_res.as_mut_ptr(),
                b_surp.as_mut_ptr(),
            )
        };
        assert_eq!(rc_nov, -2);

        // 3. Deterministic pure-IEEE-754 det_log2_f64 & det_ln1p_f64 accuracy (< 2e-15)
        for &p in &[1e-310_f64, 1e-9, 1.0 / 512.0, 0.125, 0.5, 0.75, 1.0] {
            assert!((det_log2_f64(p) - p.log2()).abs() < 2e-15);
        }
        for &x in &[0.0_f64, 1e-15, 1e-6, 0.1, 0.3999, 0.4, 1.0, 512.0, 1e6] {
            assert!((det_ln1p_f64(x) - x.ln_1p()).abs() < 2e-15);
        }
    }
}
